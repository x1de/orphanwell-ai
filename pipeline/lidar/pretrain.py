"""Self-supervised pretraining of the verifier's ResNet-34 encoder on unlabeled terrain.

    uv run python -m lidar.pretrain [--epochs 20] [--tiles <other county>/data/dem/channels]

SimCLR (Chen et al. 2020): two random views of the same 64 m patch (shift, rot90, flip,
small brightness change per channel) are pulled together, other patches pushed apart.
No labels are used, so unlisted wells cannot mislead it. Pretraining on DEM derivatives
before fine-tuning helped in archaeological LiDAR (Huang et al. 2026, arXiv 2510.17644).

Patches come from the train chips (already outside the test and val blocks plus their
1 km buffer) and, optionally, whole DEM tiles of other counties (which have no held-out
blocks). Half are centred on pad candidates, half are random. Starts from ImageNet.
Writes data/lidar/encoder_ssl.pt; fine-tune with `lidar.verify --init ssl`.
"""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch import nn

from lidar.pad import pad_candidates
from lidar.train import Chips, build_model, check_no_leakage, normalise
from lidar.verify import DATA, OUT, PATCH

MARGIN = 4  # px of extra context for the random shift
SIZE = PATCH + 2 * MARGIN


def chip_patches(n: int, rng) -> np.ndarray:
    train = Chips(DATA / "chips" / "train.npz", augment=False)
    check_no_leakage(train)
    half, out = SIZE // 2, []
    per = max(1, n // len(train.x))
    for x in train.x:
        cand = pad_candidates(x)[:, :2].astype(int)
        cand = cand[((cand >= half) & (cand <= 256 - half)).all(1)]
        cand = cand[rng.permutation(len(cand))[: per // 2]]
        rand = rng.integers(half, 256 - half, (per - len(cand), 2))
        for r, c in np.concatenate([cand, rand]):
            a = x[:, r - half : r + half, c - half : c + half]
            if (a[0] > 0).all():
                out.append(a)
    return np.stack(out)


def tile_patches(folder: Path, n: int, rng) -> np.ndarray:
    paths, half, out = sorted(folder.glob("*.tif")), SIZE // 2, []
    per = max(1, n // max(1, len(paths)))
    for path in paths:
        with rasterio.open(path) as ds:
            for _ in range(per // 64):  # 64 patches per 1 km window read
                r0 = int(rng.integers(0, max(1, ds.height - 1024)))
                c0 = int(rng.integers(0, max(1, ds.width - 1024)))
                x = ds.read(window=rasterio.windows.Window(c0, r0, 1024, 1024))
                cand = pad_candidates(x)[:, :2].astype(int)
                cand = cand[((cand >= half) & (cand <= np.array(x.shape[1:]) - half)).all(1)]
                cand = cand[rng.permutation(len(cand))[:32]]
                hi = np.array(x.shape[1:]) - half
                rand = np.column_stack(
                    [rng.integers(half, hi[0], 64), rng.integers(half, hi[1], 64)]
                )
                for r, c in np.concatenate([cand, rand])[:64]:
                    a = x[:, r - half : r + half, c - half : c + half]
                    if a.shape[1:] == (SIZE, SIZE) and (a[0] > 0).all():
                        out.append(a)
    return np.stack(out) if out else np.zeros((0, 3, SIZE, SIZE), np.uint8)


def view(xb: torch.Tensor) -> torch.Tensor:
    """One random view per sample: shift, rot90, flip, +-10% per-channel brightness."""
    n = len(xb)
    sh = torch.randint(0, 2 * MARGIN + 1, (n, 2)).tolist()
    v = torch.stack(
        [a[:, r : r + PATCH, c : c + PATCH] for a, (r, c) in zip(xb, sh, strict=True)]
    ).float()
    k, flip = torch.randint(4, (n,)), torch.rand(n) < 0.5
    for i in range(4):
        m = (k == i).to(v.device)
        v[m] = torch.rot90(v[m], i, (2, 3))
    f = flip.to(v.device)
    v[f] = v[f].flip(3)
    v = v * (1 + 0.1 * (2 * torch.rand(n, 3, 1, 1, device=v.device) - 1))
    return normalise(v.clamp(0, 255))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, t: float = 0.2) -> torch.Tensor:
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / t
    sim.fill_diagonal_(-1e9)
    n = len(z1)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n", type=int, default=120_000, help="patches from the train chips")
    ap.add_argument("--tiles", type=Path, nargs="*", default=[], help="other counties' tiles")
    ap.add_argument("--per-county", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parts = [chip_patches(args.n, rng)]
    parts += [tile_patches(t, args.per_county, rng) for t in args.tiles]
    xs = np.concatenate(parts)
    print(f"{len(xs)} patches ({', '.join(str(len(p)) for p in parts)})", flush=True)

    encoder = build_model("imagenet").encoder.to(device)
    proj = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)).to(device)
    params = [*encoder.parameters(), *proj.parameters()]
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4)
    steps = len(xs) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=args.epochs * steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    for epoch in range(args.epochs):
        order, total = rng.permutation(len(xs)), 0.0
        for s in range(steps):
            xb = torch.from_numpy(xs[np.sort(order[s * args.batch : (s + 1) * args.batch])])
            xb = xb.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                z1 = proj(encoder(view(xb))[-1].mean((2, 3)))
                z2 = proj(encoder(view(xb))[-1].mean((2, 3)))
            loss = nt_xent(z1.float(), z2.float())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / steps:.4f}", flush=True)
        torch.save(encoder.state_dict(), OUT / "encoder_ssl.pt")


if __name__ == "__main__":
    main()
