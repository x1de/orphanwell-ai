"""Train the LiDAR U-Net on data/chips (Colab GPU; see notebooks/lidar_colab.ipynb).

    python -m lidar.train [--epochs 30] [--init data/lidar/unet.pt] [--feedback x.npz]

U-Net with an ImageNet ResNet-34 encoder (segmentation_models_pytorch), 3 terrain
channels, predicting a Gaussian heatmap around each well. Loss is the CenterNet
penalty-reduced focal loss (Zhou et al. 2019), the standard for point heatmaps: it
down-weights the huge easy background and the pixels next to a well. Checkpoint =
best point-level PR-AUC on the validation block. The logistic baseline is scored on
the same chips so the two numbers compare directly.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import geopandas as gpd
import numpy as np
import segmentation_models_pytorch as smp
import torch
from blocks import load_blocks
from shapely.geometry import box
from split import assert_no_leakage
from torch.utils.data import DataLoader, Dataset

from lidar.metrics import baseline_heatmap, find_peaks, fit_baseline, gaussian_target, point_ap

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "lidar"
HARD_WEIGHT = 2.0  # chips centred on buildings/roads/streams count double
FEEDBACK_WEIGHT = 5.0  # field-confirmed labels (nightly fine-tune)
BASELINE_CHIPS = 3_000  # pixels from this many chips are plenty for a 6-feature logistic


def build_model(weights: str | None = "imagenet") -> torch.nn.Module:
    model = smp.Unet("resnet34", encoder_weights=weights, in_channels=3, classes=1)
    # CenterNet prior: start every pixel at p=0.1, not 0.5, so the huge easy background
    # doesn't swamp the first epochs (Zhou et al. 2019); a loaded checkpoint overrides it
    torch.nn.init.constant_(model.segmentation_head[0].bias, -2.19)
    return model


def normalise(x: torch.Tensor) -> torch.Tensor:
    return (x.float() / 255 - 0.5) / 0.25


class Chips(Dataset):
    def __init__(self, path: Path, augment: bool, weight: float | None = None):
        z = np.load(path)
        self.x, self.kind, pts = z["x"], z["kind"], z["points"]
        self.points = [pts[pts[:, 0] == i, 1:] for i in range(len(self.x))]
        self.bounds, self.crs = z["bounds"], str(z["crs"])
        self.augment, self.weight = augment, weight

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        x = self.x[i]
        y = gaussian_target(self.points[i], x.shape[-1])[None]
        if self.augment:
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
        w = self.weight or (HARD_WEIGHT if self.kind[i] == "hard" else 1.0)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy()), torch.tensor(w)


def focal_loss(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = y.eq(1).float()
    loss = -(pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * (1 - y) ** 4 * p**2 * torch.log(1 - p))
    per_chip = loss.flatten(1).sum(1) / pos.flatten(1).sum(1).clamp(min=1)
    return (per_chip * w).mean()


def heatmaps(model: torch.nn.Module, x: np.ndarray, device: str, batch: int = 32) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for i in range(0, len(x), batch):
            xb = normalise(torch.from_numpy(x[i : i + batch]).to(device))
            out.append(torch.sigmoid(model(xb)).float().cpu().numpy()[:, 0])
    return np.concatenate(out)


def check_no_leakage(train: Chips) -> None:
    lock = load_blocks()
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet")
    foot = gpd.GeoDataFrame(geometry=[box(*b) for b in train.bounds], crs=train.crs)
    for held_out in ("test_huc12", "val_huc12"):
        assert_no_leakage(foot, hucs, set(lock[held_out]), lock["buffer_m"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", type=Path, help="start from this checkpoint (fine-tune)")
    ap.add_argument("--feedback", type=Path, help="extra chips from field feedback")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="other counties' train.npz")
    ap.add_argument("--out", type=Path, default=OUT / "unet.pt")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--max-train", type=int, help="random subset of train chips (CPU runs)")
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    train = Chips(DATA / "chips" / "train.npz", augment=True)
    val = Chips(DATA / "chips" / "val.npz", augment=False)
    check_no_leakage(train)
    sets: list[Dataset] = [train]
    if args.max_train and args.max_train < len(train):
        pick = np.random.default_rng(0).permutation(len(train))[: args.max_train]
        sets = [torch.utils.data.Subset(train, pick.tolist())]
    for path in args.extra:
        extra = Chips(path, augment=True)
        check_no_leakage(extra)  # neighbouring counties border Warren's held-out blocks
        sets.append(extra)
        print(f"+ {len(extra)} chips from {path}")
    if args.feedback:
        sets.append(Chips(args.feedback, augment=True, weight=FEEDBACK_WEIGHT))
    loader = DataLoader(
        torch.utils.data.ConcatDataset(sets), args.batch, shuffle=True,
        num_workers=0 if os.name == "nt" else 2,  # Windows spawn can't pickle GBs of chips
        drop_last=True,
    )  # fmt: skip

    metrics: dict = {}
    if not args.skip_baseline:
        sub = np.random.default_rng(0).permutation(len(train))[:BASELINE_CHIPS]
        ys = np.stack([gaussian_target(train.points[i], train.x.shape[-1]) for i in sub])
        logit = fit_baseline(train.x[sub], ys)
        (OUT / "baseline.pkl").write_bytes(pickle.dumps(logit))  # scored on the test block
        peaks = [find_peaks(baseline_heatmap(logit, x)) for x in val.x]
        metrics["baseline_val"] = point_ap(peaks, val.points)
        print("logistic baseline, val:", metrics["baseline_val"])

    model = build_model(None if args.init else "imagenet").to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(loader))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y, w in loader:
            x, y, w = normalise(x.to(device)), y.to(device), w.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
            loss = focal_loss(logits.float(), y, w)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        score = point_ap([find_peaks(h) for h in heatmaps(model, val.x, device)], val.points)
        print(f"epoch {epoch + 1}: loss {total / len(loader):.4f}, val {score}")
        if score["ap"] > best:
            best = score["ap"]
            metrics["unet_val"] = score | {"epoch": epoch + 1}
            torch.save(model.state_dict(), args.out)
    (args.out.with_suffix(".json")).write_text(json.dumps(metrics, indent=1))
    print("best:", metrics)


if __name__ == "__main__":
    main()
