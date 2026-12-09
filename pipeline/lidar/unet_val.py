"""Score a U-Net heatmap checkpoint on whole val-block tiles with the verifier's scorecard.

    uv run python -m lidar.unet_val data/lidar/unet_e30.pt
    uv run python -m lidar.unet_val data/lidar/unet_e30.pt --rerank ",_v2,_v2i"

With --rerank the verifier set (tags as for lidar.verify --tag) also scores every peak,
and the scorecard is written for the U-Net alone, the verifier alone on U-Net peaks,
and two blends (geometric mean, mean rank), so we see whether stage 2 still adds anything.

Heatmap peaks (15 px apart) are the ranked detections; the same building down-weight,
merge, AP/P@K and listed-wells-found (modern / pre-1980, 1x and 2x list) as
`lidar.verify`, so the U-Net and the two-stage detector compare like for like.
Writes data/lidar/unet_val_<checkpoint name>.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import shapely
import torch
from rasterio.windows import Window, from_bounds

from lidar.metrics import find_peaks
from lidar.train import build_model, normalise
from lidar.verify import (
    DATA,
    HALO,
    OUT,
    STEP,
    found_share,
    key_wells,
    load_verifiers,
    merge,
    score_candidates,
    val_block,
    well_points,
    world_scores,
)


def heat(model, x: np.ndarray, device: str) -> np.ndarray:
    h, w = x.shape[1:]
    ph, pw = -h % 32, -w % 32
    xb = torch.from_numpy(np.pad(x, ((0, 0), (0, ph), (0, pw))))[None].to(device)
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        p = torch.sigmoid(model(normalise(xb)).float()).cpu().numpy()[0, 0]
    return p[:h, :w]


def detections(model, area, device: str, verifiers=None) -> tuple[np.ndarray, object]:
    """Unmerged (n, 4) world x, y, U-Net peak, verifier prob (= peak without verifiers)."""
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
                    hm = heat(model, x, device)
                    hm[x[0] == 0] = 0
                    p = find_peaks(hm)
                    rc = p[:, :2].astype(int)
                    ok = (rc >= HALO).all(1) & (rc[:, 0] < HALO + h) & (rc[:, 1] < HALO + w)
                    p, rc = p[ok], rc[ok]
                    xs, ys = rasterio.transform.xy(
                        ds.transform, r0 - HALO + rc[:, 0], c0 - HALO + rc[:, 1]
                    )
                    xs, ys = np.asarray(xs), np.asarray(ys)
                    inside = shapely.contains_xy(area, xs, ys)
                    v = p[inside, 2]
                    if verifiers and inside.any():
                        v = score_candidates(verifiers, x, rc[inside], device)
                    rows.append(np.column_stack([xs[inside], ys[inside], p[inside, 2], v]))
    return np.concatenate(rows), crs


def rank01(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)


def scorecard(det, crs, truth, area, drilled, keys) -> dict:
    det = merge(det.copy(), crs)
    out = world_scores(det, truth, area, drilled) | {"n_wells": len(truth)}
    out["found"] = [found_share(det, keys, area, k * len(truth)) for k in (1, 2)]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rerank", default=None, help='verifier tags, e.g. ",_v2,_v2i"')
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(None)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.to(device).eval()
    with rasterio.open(next((DATA / "dem" / "channels").glob("*.tif"))) as ds:
        crs = ds.crs
    area = val_block(crs)
    clean, stack, every = well_points(crs)
    drilled = np.concatenate([clean, stack])
    truth = drilled[shapely.contains_xy(area, drilled[:, 0], drilled[:, 1])]
    verifiers = load_verifiers(device, args.rerank) if args.rerank is not None else None
    raw, crs = detections(model, area, device, verifiers)
    keys = key_wells(crs)
    u, v = raw[:, 2], raw[:, 3]
    blends = {"unet": u}
    if verifiers:
        blends |= {"verifier": v, "geomean": np.sqrt(u * v), "meanrank": rank01(u) + rank01(v)}
    out = {}
    for name, s in blends.items():
        out[name] = scorecard(np.column_stack([raw[:, :2], s, u]), crs, truth, area, drilled, keys)
        f = out[name]["found"]
        print(
            name,
            {r: round(x["ap"], 3) for r, x in out[name].items() if r.endswith("m")},
            "modern 30m 1x/2x",
            f[0]["modern"]["30m"],
            f[1]["modern"]["30m"],
            "pre1980",
            f[0]["pre_1980"]["30m"],
            f[1]["pre_1980"]["30m"],
            flush=True,
        )
    tag = "" if args.rerank is None else "_rerank" + args.rerank.replace(",", "+")
    path = OUT / f"unet_val_{args.checkpoint.stem}{tag}.json"
    path.write_text(json.dumps(out if verifiers else out["unet"], indent=1))


if __name__ == "__main__":
    main()
