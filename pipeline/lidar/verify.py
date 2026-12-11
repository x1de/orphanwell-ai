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
Validation (both use every verifier trained so far with the same --tag, and the building
down-weight): "chips" = candidates on the val chips, merged across overlaps; "tiles" =
whole DEM tiles over the val block, the code path eval/evaluate.py uses (no chip bias, no
shifted crops). Both score unique well locations at 15/30/50 m with chance at each radius.
Writes data/lidar/verifier_<view><tag>.pt and verifier<tag>.json.
--v2: only centred crops; positives are pad candidates near a clean well (no raw well
points, so listed wells with nothing visible are not positives); per-sample shift, rot90
and flip; dropout 0.3; negatives aimed at 0.05; best epoch by chip-val AP kept.
--score-only rescores a saved set, e.g. the first-round models on full tiles.
"""

import argparse
import copy
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import torch
import torch.nn.functional as F
from blocks import load_blocks
from rasterio.windows import Window, from_bounds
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
SHIFT_PX = 2  # v2: random +/-2 px shift at train time
CHOSEN = ",_v2,_v2i"  # verifier set(s) scan.py and eval use; tags as for --tag, e.g. ",_v2i"
NEG_SMOOTH = 0.05  # v2: negatives may be unlisted wells, so aim at 0.05, not 0
STEP, HALO = 2048, 80  # full-tile scoring window; HALO > half a 128 m view + pad ring


class Verifier(nn.Module):
    """ResNet-34 encoder + linear head on the averaged final 2x2 map. (A "centre" head was
    tried and dropped: layer3's centre cells see the whole 64 px patch as much as the
    average does, so it adds no position information.) init="unet" starts from
    the LiDAR U-Net's encoder, "imagenet" from ImageNet weights, "ssl" from lidar.pretrain."""

    def __init__(self, view: int = 64, init: str = "unet", drop: float = 0):
        super().__init__()
        self.config = {"view": view, "init": init, "drop": drop}
        self.view = view
        u = build_model("imagenet" if init == "imagenet" else None)
        if init == "unet" and (OUT / "unet.pt").exists():
            u.load_state_dict(torch.load(OUT / "unet.pt", map_location="cpu"))
        if init == "ssl":  # lidar.pretrain output
            u.encoder.load_state_dict(torch.load(OUT / "encoder_ssl.pt", map_location="cpu"))
        self.encoder, self.drop = u.encoder, nn.Dropout(drop)
        self.head = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encoder(normalise(x))[-1].mean((2, 3))
        return self.head(self.drop(f))[:, 0]


def crop(x: np.ndarray, r: float, c: float, view: int = 64, margin: int = 0) -> np.ndarray:
    """(PATCH + 2 margin) px patch showing `view` m around (r, c), pooled to view/PATCH m
    pixels; shifted inside the array at its edges."""
    f = view // PATCH
    h, w, half, n = *x.shape[1:], view // 2 + margin * f, PATCH + 2 * margin
    r, c = int(np.clip(round(r), half, h - half)), int(np.clip(round(c), half, w - half))
    a = x[:, r - half : r + half, c - half : c + half]
    if f == 1:
        return a
    return a.reshape(3, n, f, n, f).mean((2, 4), dtype=np.float32).round().astype(np.uint8)


def centred(rc: np.ndarray, view: int, margin: int = 0, size: int = 256) -> np.ndarray:
    """True where a crop around (r, c) fits inside the chip without being shifted."""
    half = view // 2 + margin * (view // PATCH)
    return ((rc >= half) & (rc <= size - half)).all(1)


def predict(model: nn.Module, patches: np.ndarray, device: str, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for i in range(0, len(patches), batch):
            xb = torch.from_numpy(np.ascontiguousarray(patches[i : i + batch])).to(device)
            out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def load_verifiers(device: str, tag: str = CHOSEN) -> list[Verifier]:
    """Every trained view, in VIEWS order; `tag` picks an experimental set, and a comma
    list of tags (",_v2i" = first-round set + _v2i) loads an ensemble of sets."""
    out = []
    for view, t in [(v, t) for t in tag.split(",") for v in VIEWS]:
        path = OUT / f"verifier_{view}{t}.pt"
        if path.exists():
            saved = torch.load(path, map_location=device)
            if "state" not in saved:  # first-round files: a bare state dict
                saved = {"state": saved, "config": {"view": view}}
            cfg = saved["config"]
            m = Verifier(cfg["view"], "none", cfg.get("drop", 0)).to(device)
            m.load_state_dict(saved["state"])
            m.config = saved["config"] | {"tag": t}  # as trained, not the reload's init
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


def training_patches(train: Chips, wells, rng, view: int, v2: bool) -> tuple[np.ndarray, ...]:
    if v2:
        return training_patches_v2(train, wells, rng, view)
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


def training_patches_v2(train: Chips, wells, rng, view: int) -> tuple[np.ndarray, np.ndarray]:
    """v2: only centred crops (no shifted patches); positives are pad candidates within
    POS_M of a clean well, so a listed well with no visible pad is never a positive; no
    raw well points. Patches carry SHIFT_PX extra on each side for the train-time shift."""
    clean, stack, every = wells
    trees = (cKDTree(clean), cKDTree(stack), cKDTree(every))
    xs, ys = [], []
    for i, x in enumerate(train.x):
        b = train.bounds[i]
        cand = pad_candidates(x)[:, :2]
        cand = cand[centred(cand, view, SHIFT_PX)]
        lab = labels(world(cand, b), trees)
        pick = np.concatenate([np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)[:TRAIN_PER_CHIP]])
        rand = rng.uniform(0, 256, (6, 2))
        rand = rand[centred(rand, view, SHIFT_PX)][:2]
        rlab = labels(world(rand, b), trees)
        rand, rlab = rand[rlab == 0], rlab[rlab == 0]  # random points: background only
        for (r, c), y in [*zip(cand[pick], lab[pick], strict=True), *zip(rand, rlab, strict=True)]:
            xs.append(crop(x, r, c, view, SHIFT_PX))
            ys.append(y)
    return np.stack(xs), np.array(ys)


def loss_targets(ys: np.ndarray, v2: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch BCE target and weight. Class balance is a per-sample weight, not BCE
    pos_weight: pos_weight would also scale the 0.05 soft target on negatives and pull
    them towards ~0.4."""
    target = np.where(ys == 1, 1.0, NEG_SMOOTH if v2 else 0.0).astype(np.float32)
    weight = np.where(ys == 1, (ys == 0).sum() / (ys == 1).sum(), 1.0).astype(np.float32)
    return target, weight


def weighted_bce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor):
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).mean()


def augment(xb: np.ndarray, rng, margin: int) -> np.ndarray:
    """Per-sample random shift (within margin), rot90 and flip."""
    out = np.empty((len(xb), 3, PATCH, PATCH), np.uint8)
    for k, a in enumerate(xb):
        if margin:
            dr, dc = rng.integers(0, 2 * margin + 1, 2)
            a = a[:, dr : dr + PATCH, dc : dc + PATCH]
        a = np.rot90(a, rng.integers(4), (1, 2))
        out[k] = a[:, :, ::-1] if rng.random() < 0.5 else a
    return out


def detections(models: list[Verifier], chips: Chips, device: str) -> np.ndarray:
    """(n, 4) world x, y, verifier prob, pad score, highest prob first; one row per site
    after merging the overlaps of neighbouring chips. Building down-weight applied."""
    rows = []
    for x, b in zip(chips.x, chips.bounds, strict=True):
        p = pad_candidates(x)
        p = p[((p[:, :2] >= 8) & (p[:, :2] < 248)).all(1)]  # edge: the overlapping chip sees it
        prob = score_candidates(models, x, p[:, :2], device)
        rows.append(np.column_stack([world(p[:, :2], b), prob, p[:, 2]]))
    return merge(np.concatenate(rows), chips.crs)


def tile_detections(models: list[Verifier], area, device: str) -> np.ndarray:
    """Same as detections, but over whole DEM tiles inside `area` (a shapely polygon in
    the tiles' CRS): the code path eval/evaluate.py uses, with no chip edges."""
    rows, crs = [], None
    for path in sorted((DATA / "dem" / "channels").glob("*.tif")):
        with rasterio.open(path) as ds:
            crs = ds.crs
            if not area.intersects(shapely.box(*ds.bounds)):
                continue
            win = from_bounds(*area.bounds, ds.transform).intersection(
                Window(0, 0, ds.width, ds.height)
            )
            r_end, c_end = int(win.row_off + win.height), int(win.col_off + win.width)
            for r0 in range(int(win.row_off), r_end, STEP):
                for c0 in range(int(win.col_off), c_end, STEP):
                    h, w = min(STEP, r_end - r0), min(STEP, c_end - c0)
                    x = ds.read(
                        window=Window(c0 - HALO, r0 - HALO, w + 2 * HALO, h + 2 * HALO),
                        boundless=True,
                        fill_value=0,
                    )
                    p = pad_candidates(x)
                    rc = p[:, :2].astype(int)
                    ok = (rc >= HALO).all(1) & (rc[:, 0] < HALO + h) & (rc[:, 1] < HALO + w)
                    p = p[ok]
                    p = p[x[0][p[:, 0].astype(int), p[:, 1].astype(int)] > 0]  # not nodata
                    xs, ys = rasterio.transform.xy(
                        ds.transform,
                        r0 - HALO + p[:, 0].astype(int),
                        c0 - HALO + p[:, 1].astype(int),
                    )
                    xs, ys = np.asarray(xs), np.asarray(ys)
                    inside = shapely.contains_xy(area, xs, ys)
                    if inside.any():
                        prob = score_candidates(models, x, p[inside, :2], device)
                        rows.append(np.column_stack([xs[inside], ys[inside], prob, p[inside, 2]]))
    return merge(np.concatenate(rows), crs)


def merge(det: np.ndarray, crs) -> np.ndarray:
    """Building down-weight, then one row per site (overlaps within 10 m), best first."""
    det[near_buildings(det[:, 0], det[:, 1], crs), 2] *= BUILDING_FACTOR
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


def key_wells(crs) -> dict[str, np.ndarray]:
    """Answer keys by how far a listed position can be trusted: "modern" = permitted 2000
    or later (GPS era) at a coordinate of its own; "pre_1980" = permitted before 1980."""
    w = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet").to_crs(crs)
    w = w[~w["well_status"].isin(NOT_DRILLED)]
    xy = np.round(np.column_stack([w.geometry.x, w.geometry.y]), 1)
    _, inv, n = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
    year = pd.to_datetime(w["permit_date"], errors="coerce").dt.year.to_numpy()
    own = n[inv.ravel()] == 1
    return {"modern": xy[own & (year >= 2000)], "pre_1980": xy[own & (year < 1980)]}


def found_share(det: np.ndarray, keys: dict[str, np.ndarray], area, n: int) -> dict:
    """Share of each key's wells in `area` with one of the top n detections within r."""
    out = {"list_length": n}
    tree = cKDTree(det[:n, :2])
    for name, xy in keys.items():
        xy = xy[shapely.contains_xy(area, xy[:, 0], xy[:, 1])]
        d = tree.query(xy)[0]
        out[name] = {"n_wells": len(xy), **{f"{r}m": float((d <= r).mean()) for r in RADII}}
    return out


def val_block(crs):
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet").to_crs(crs)
    return hucs[hucs["huc12"].isin(load_blocks()["val_huc12"])].union_all()


def score(models: list[Verifier], wells, device: str, chips: Chips | None, tiles: bool) -> dict:
    """Validation scores on the val chips and, if DEM tiles are here, on the whole block."""
    clean, stack, every = wells
    drilled = np.concatenate([clean, stack])
    out = {"views": [m.config for m in models]}
    if chips is not None:
        region = shapely.union_all([box(*b) for b in chips.bounds])
        truth = drilled[shapely.contains_xy(region, drilled[:, 0], drilled[:, 1])]
        det = detections(models, chips, device)
        out["chips"] = world_scores(det, truth, region, drilled) | {"n_wells": len(truth)}
    if tiles and any((DATA / "dem" / "channels").glob("*.tif")):
        with rasterio.open(next((DATA / "dem" / "channels").glob("*.tif"))) as ds:
            area = val_block(ds.crs)
        truth = drilled[shapely.contains_xy(area, drilled[:, 0], drilled[:, 1])]
        det = tile_detections(models, area, device)
        out["tiles"] = world_scores(det, truth, area, drilled) | {"n_wells": len(truth)}
        keys = key_wells(ds.crs)
        out["tiles"]["found"] = [found_share(det, keys, area, k * len(truth)) for k in (1, 2)]
    return out


def headline(s: dict) -> str:
    return " ".join(
        f"{r} AP {v['ap']:.3f} P@100 {v['p@100']:.2f} P@200 {v['p@200']:.2f}"
        for r, v in s.items()
        if r in ("15m", "30m")
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3, help="v2 at 128 m: use ~8 (fewer patches)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--view", type=int, choices=VIEWS, default=64, help="metres seen")
    ap.add_argument("--tag", default="", help="suffix for an experimental set, e.g. _e10")
    ap.add_argument(
        "--v2",
        action="store_true",
        help="centred crops, pad-snapped positives, "
        "per-sample augmentation, dropout, smoothed negatives, best epoch kept",
    )
    ap.add_argument("--init", choices=("unet", "imagenet", "ssl"), default="unet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-only", action="store_true", help="score the saved --tag set")
    args = ap.parse_args(argv)  # fmt: skip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    val = Chips(DATA / "chips" / "val.npz", augment=False)
    wells = well_points(val.crs)

    if not args.score_only:
        train = Chips(DATA / "chips" / "train.npz", augment=False)
        check_no_leakage(train)
        xs, ys = training_patches(train, wells, rng, args.view, args.v2)
        del train
        print(f"{len(ys)} patches, {ys.mean():.1%} positive", flush=True)
        model = Verifier(args.view, args.init, 0.3 if args.v2 else 0).to(device)
        opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
        batch, steps = 128, len(ys) // 128
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps)
        print(f"{int((ys == 1).sum())} positive, {int((ys == 0).sum())} negative", flush=True)
        target, weight = loss_targets(ys, args.v2)
        best, best_ap = None, -1.0
        for epoch in range(args.epochs):
            model.train()
            order, total = rng.permutation(len(ys)), 0.0
            for s in range(steps):
                idx = np.sort(order[s * batch : (s + 1) * batch])
                if args.v2:
                    xb = augment(xs[idx], rng, SHIFT_PX)
                else:
                    xb = np.rot90(xs[idx], rng.integers(4), (2, 3))
                    xb = xb[..., ::-1] if rng.random() < 0.5 else xb
                xb = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
                t, w = (torch.from_numpy(a[idx]).to(device) for a in (target, weight))
                loss = weighted_bce(model(xb), t, w)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item()
            line = f"epoch {epoch + 1}: loss {total / steps:.4f}"
            if args.v2:  # keep the epoch with the best chip-val AP at 30 m
                s = score([model], wells, device, val, tiles=False)["chips"]
                line += " | val " + headline(s)
                if s["30m"]["ap"] > best_ap:
                    best, best_ap = copy.deepcopy(model.state_dict()), s["30m"]["ap"]
            print(line, flush=True)
        state = best if best is not None else model.state_dict()
        path = OUT / f"verifier_{args.view}{args.tag}.pt"
        torch.save({"state": state, "config": model.config}, path)
        del xs

    models = load_verifiers(device, args.tag)
    metrics = score(models, wells, device, val, tiles=True)
    name = f"verifier{args.tag.replace(',', '+')}{'_scored' if args.score_only else ''}.json"
    (OUT / name).write_text(json.dumps(metrics, indent=1))
    for k in ("chips", "tiles"):
        if k in metrics:
            print(k, headline(metrics[k]), flush=True)


if __name__ == "__main__":
    main()
