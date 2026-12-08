"""Train the well-pad verifier: stage two of the LiDAR detector (ADR 0007).

    python -m lidar.verify --view 64        # ~40 min on 4 CPU cores, minutes on a GPU
    python -m lidar.verify --view 128       # ~60 min on CPU

Stage one (lidar.pad) proposes small flat spots. Two verifiers look at each one, one at
64 m around it (pad shape, at 1 m) and one at 128 m (the track leading in, at 2 m), and
their probabilities are averaged. Each says whether the spot is a well pad: the detector
+ verifier design of Ramachandran et al. 2024 (Nat. Commun. 15, 7036). Each is the
U-Net's ResNet-34 encoder (already tuned to terrain) with a linear head, fine-tuned
on train-block chips:
  positives  candidates within POS_M of a DEP well, and DEP wells themselves (jittered)
  negatives  candidates and random points more than NEG_M from any DEP record
  ignored    anything in between, and wells on shared placeholder coordinates
             (DEP stacks up to 60 records on one point; they are not where a well is)
Validation: candidates on the val chips, merged across overlapping chips, scored against
unique well locations at 15/30/50 m with chance at each radius, using every verifier
trained so far. Writes data/lidar/verifier_<view>.pt and verifier.json. On 256 m chips the
128 m view is shifted inward near chip edges; full DEM tiles in scan/eval don't have that.
"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
import torch
from scipy.spatial import cKDTree
from shapely.geometry import box
from torch import nn

from lidar.chips import NOT_DRILLED
from lidar.pad import pad_candidates
from lidar.train import Chips, build_model, check_no_leakage, normalise

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "lidar"
PATCH = 64  # px fed to the encoder; a 128 m view is averaged down to 2 m pixels
VIEWS = (64, 128)
POS_M, NEG_M = 15, 40
TRAIN_PER_CHIP = 12  # strongest candidates per train chip: the look-alikes to learn
RADII = (15, 30, 50)
BUILDING_M, BUILDING_FACTOR = 30, 0.3  # flat yards look like pads; val top-100 50% -> 54%
TOP_K = (25, 50, 100, 200, 500)


class Verifier(nn.Module):
    def __init__(self, unet: Path | None = OUT / "unet.pt", view: int = 64):
        super().__init__()
        self.view = view
        u = build_model(None)
        if unet and unet.exists():
            u.load_state_dict(torch.load(unet, map_location="cpu"))
        self.encoder, self.head = u.encoder, nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(normalise(x))[-1].mean((2, 3)))[:, 0]


def crop(x: np.ndarray, r: float, c: float, view: int = 64) -> np.ndarray:
    """PATCH px patch showing `view` m around (r, c), shifted inside the array at its edges."""
    h, w, half, f = *x.shape[1:], view // 2, view // PATCH
    r, c = int(np.clip(round(r), half, h - half)), int(np.clip(round(c), half, w - half))
    a = x[:, r - half : r + half, c - half : c + half]
    if f == 1:
        return a
    return a.reshape(3, PATCH, f, PATCH, f).mean((2, 4), dtype=np.float32).round().astype(np.uint8)


def predict(model: nn.Module, patches: np.ndarray, device: str, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for i in range(0, len(patches), batch):
            xb = torch.from_numpy(np.ascontiguousarray(patches[i : i + batch])).to(device)
            out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def load_verifiers(device: str, tag: str = "") -> list[Verifier]:
    """Every trained view, in VIEWS order; `tag` picks an experimental set."""
    out = []
    for view in VIEWS:
        path = OUT / f"verifier_{view}{tag}.pt"
        if path.exists():
            m = Verifier(None, view).to(device)
            m.load_state_dict(torch.load(path, map_location=device))
            out.append(m)
    if not out:
        raise SystemExit("no data/lidar/verifier_<view>.pt; run python -m lidar.verify first")
    return out


def score_candidates(models: list[Verifier], x: np.ndarray, rc: np.ndarray, device: str):
    """Mean verifier probability for each (row, col) candidate in a (3, H, W) array, in
    chunks so a whole DEM tile's candidates never sit in memory as patches at once."""
    total = np.zeros(len(rc), np.float32)
    for m in models:
        for i in range(0, len(rc), 8192):
            patches = np.stack([crop(x, r, c, m.view) for r, c in rc[i : i + 8192]])
            total[i : i + 8192] += predict(m, patches, device)
    return total / len(models)


def near_buildings(x: np.ndarray, y: np.ndarray, crs) -> np.ndarray:
    """True where a point is within BUILDING_M of a building outline."""
    walls = gpd.read_parquet(DATA / "raw" / "buildings.parquet").to_crs(crs).boundary
    pts = gpd.points_from_xy(x, y, crs=crs)
    hit = walls.sindex.query(pts, predicate="dwithin", distance=BUILDING_M)[0]
    out = np.zeros(len(pts), bool)
    out[hit] = True
    return out


def well_points(crs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drilled wells at a coordinate of their own, placeholder stacks, and every record."""
    wells = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet").to_crs(crs)
    every = np.column_stack([wells.geometry.x, wells.geometry.y])
    drilled = wells[~wells["well_status"].isin(NOT_DRILLED)]
    xy = np.round(np.column_stack([drilled.geometry.x, drilled.geometry.y]), 1)
    loc, n = np.unique(xy, axis=0, return_counts=True)
    return loc[n == 1], loc[n > 1], every


def world(rc: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.column_stack([b[0] + rc[:, 1] + 0.5, b[3] - rc[:, 0] - 0.5])


def labels(xy: np.ndarray, trees: tuple[cKDTree, cKDTree, cKDTree]) -> np.ndarray:
    clean, stack, every = (t.query(xy)[0] for t in trees)
    y = np.full(len(xy), -1)
    y[clean <= POS_M] = 1
    y[(every > NEG_M) & (stack > NEG_M)] = 0
    return y


def training_patches(train: Chips, wells, rng, view: int) -> tuple[np.ndarray, np.ndarray]:
    clean, stack, every = wells
    half = view // 2
    trees = (cKDTree(clean), cKDTree(stack), cKDTree(every))
    xs, ys = [], []
    for i, x in enumerate(train.x):
        b = train.bounds[i]
        cand = pad_candidates(x)[:TRAIN_PER_CHIP, :2]
        rand = rng.uniform(half, 256 - half, (2, 2))
        inner = (clean[:, 0] > b[0] + half) & (clean[:, 0] < b[2] - half)
        inner &= (clean[:, 1] > b[1] + half) & (clean[:, 1] < b[3] - half)
        own = np.column_stack([b[3] - clean[inner, 1], clean[inner, 0] - b[0]])[:2]
        own = own + rng.integers(-5, 6, own.shape)
        for rc, keep in ((cand, (0, 1)), (rand, (0,))):  # random points: background only
            for (r, c), y in zip(rc, labels(world(rc, b), trees), strict=True):
                if y in keep:
                    xs.append(crop(x, r, c, view))
                    ys.append(y)
        for r, c in own:
            xs.append(crop(x, r, c, view))
            ys.append(1)
    return np.stack(xs), np.array(ys)


def detections(models: list[Verifier], chips: Chips, device: str) -> np.ndarray:
    """(n, 4) world x, y, verifier prob, pad score, highest prob first; one row per site
    after merging the overlaps of neighbouring chips."""
    rows = []
    for x, b in zip(chips.x, chips.bounds, strict=True):
        p = pad_candidates(x)
        p = p[((p[:, :2] >= 8) & (p[:, :2] < 248)).all(1)]  # edge: the overlapping chip sees it
        prob = score_candidates(models, x, p[:, :2], device)
        rows.append(np.column_stack([world(p[:, :2], b), prob, p[:, 2]]))
    det = np.concatenate(rows)
    det = det[np.argsort(-det[:, 2])]
    tree, keep = cKDTree(det[:, :2]), np.ones(len(det), bool)
    for i in range(len(det)):
        if keep[i]:
            keep[[j for j in tree.query_ball_point(det[i, :2], 10) if j > i]] = False
    return det[keep]


def world_scores(det: np.ndarray, truth: np.ndarray, region, every_well: np.ndarray) -> dict:
    """Precision@K, recall and AP at each radius; each well is found at most once.
    Chance = share of the region within r of a well, i.e. precision of random points."""
    rng = np.random.default_rng(0)
    x0, y0, x1, y1 = region.bounds
    rnd = np.column_stack([rng.uniform(x0, x1, 200_000), rng.uniform(y0, y1, 200_000)])
    rnd = rnd[shapely.contains_xy(region, rnd[:, 0], rnd[:, 1])]
    tree, out = cKDTree(truth), {}
    for r in RADII:
        used, hits = np.zeros(len(truth), bool), np.zeros(len(det), bool)
        for i, (x, y) in enumerate(det[:, :2]):
            free = [j for j in tree.query_ball_point((x, y), r) if not used[j]]
            if free:
                used[min(free, key=lambda j: np.hypot(*(truth[j] - (x, y))))] = True
                hits[i] = True
        tp = np.cumsum(hits)
        prec, rec = tp / np.arange(1, len(tp) + 1), tp / len(truth)
        out[f"{r}m"] = {
            "chance": float((cKDTree(every_well).query(rnd)[0] <= r).mean()),
            "ap": float(np.sum(np.diff(np.concatenate([[0], rec])) * prec)),
            "recall": float(rec[-1]),
            **{f"p@{k}": float(prec[min(k, len(prec)) - 1]) for k in TOP_K},
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--view", type=int, choices=VIEWS, default=64, help="metres seen")
    ap.add_argument("--tag", default="", help="suffix for an experimental set, e.g. _e10")
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    train = Chips(DATA / "chips" / "train.npz", augment=False)
    check_no_leakage(train)
    wells = well_points(train.crs)
    xs, ys = training_patches(train, wells, rng, args.view)
    print(f"{len(ys)} patches, {ys.mean():.1%} positive")

    model = Verifier(view=args.view).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    batch, steps = 128, len(ys) // 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps)
    pos_weight = torch.tensor((ys == 0).sum() / (ys == 1).sum(), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for epoch in range(args.epochs):
        model.train()
        order, total = rng.permutation(len(ys)), 0.0
        for s in range(steps):
            idx = order[s * batch : (s + 1) * batch]
            xb = np.rot90(xs[idx], rng.integers(4), (2, 3))
            xb = xb[..., ::-1] if rng.random() < 0.5 else xb
            xb = torch.from_numpy(xb.copy()).to(device)
            loss = loss_fn(model(xb), torch.from_numpy(ys[idx]).float().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / steps:.4f}")
    torch.save(model.state_dict(), OUT / f"verifier_{args.view}{args.tag}.pt")

    val = Chips(DATA / "chips" / "val.npz", augment=False)
    region = shapely.union_all([box(*b) for b in val.bounds])
    clean, stack, every = wells
    drilled = np.concatenate([clean, stack])
    truth = drilled[shapely.contains_xy(region, drilled[:, 0], drilled[:, 1])]
    models = load_verifiers(device, args.tag)
    det = detections(models, val, device)
    metrics = {
        "views": [m.view for m in models],
        "two_stage": world_scores(det, truth, region, drilled),
        "pad_only": world_scores(det[np.argsort(-det[:, 3])], truth, region, drilled),
        "n_wells": len(truth),
    }
    (OUT / f"verifier{args.tag}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
