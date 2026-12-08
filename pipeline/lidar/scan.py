"""Scan every terrain tile with the U-Net and the two-stage detector (Colab GPU).

    python -m lidar.scan [--model data/lidar/unet.pt] [--verifier data/lidar/verifier.pt]

Writes, under data/lidar/:
  heat/<tile>.tif     uint8 U-Net heatmap COG (probability x 255), native UTM
  peaks.parquet       two-stage detections (ADR 0007): flat-pad candidates whose verifier
                      prob >= MIN_VERIFIED, with `prob` (verifier), `pad`, `unet_prob`
                      and the 512-d U-Net encoder vector
  known_orphans.parquet  for each DEP Orphan/Abandoned List well, the strongest
                         heatmap point within 30 m, its prob and encoder vector
The vectors feed the instant refit (logistic head on encoder features).
"""

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.shutil import copy as rio_copy
from rasterio.windows import Window

from lidar.pad import pad_candidates
from lidar.train import build_model, normalise
from lidar.verify import BUILDING_FACTOR, Verifier, near_buildings, score_candidates

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "lidar"
WIN, MARGIN = 1024, 64  # window and discarded border; both multiples of the stride
STRIDE = 32  # deepest encoder stage
STEP = WIN - 2 * MARGIN
MIN_VERIFIED = 0.7  # ~7% of pad candidates; keeps peaks.parquet a few hundred MB
ORPHAN_RADIUS_PX = 30


def scan_tile(model, path: Path, device: str) -> tuple[np.ndarray, np.ndarray, rasterio.Affine]:
    deep = {}
    hook = model.encoder.register_forward_hook(lambda m, i, o: deep.update(f=o[-1]))
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        heat = np.zeros((h, w), np.float32)
        feats = np.zeros((512, -(-h // STRIDE), -(-w // STRIDE)), np.float16)
        for r0 in range(-MARGIN, h - MARGIN, STEP):
            for c0 in range(-MARGIN, w - MARGIN, STEP):
                x = ds.read(window=Window(c0, r0, WIN, WIN), boundless=True, fill_value=0)
                xb = normalise(torch.from_numpy(x)[None].to(device))
                with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
                    p = torch.sigmoid(model(xb)).float().cpu().numpy()[0, 0]
                f = deep["f"].float().cpu().numpy()[0]
                rows, cols = min(STEP, h - r0 - MARGIN), min(STEP, w - c0 - MARGIN)
                ri, ci = r0 + MARGIN, c0 + MARGIN
                heat[ri : ri + rows, ci : ci + cols] = p[
                    MARGIN : MARGIN + rows, MARGIN : MARGIN + cols
                ]
                fr, fc, m = ri // STRIDE, ci // STRIDE, MARGIN // STRIDE
                fh, fw = -(-rows // STRIDE), -(-cols // STRIDE)
                feats[:, fr : fr + fh, fc : fc + fw] = f[:, m : m + fh, m : m + fw]
        heat[ds.read(1) == 0] = 0  # nodata
        transform, profile = ds.transform, ds.profile
    hook.remove()

    out = OUT / "heat" / path.name
    tmp = out.with_suffix(".tmp.tif")
    profile |= {"count": 1, "dtype": "uint8", "nodata": None, "compress": "deflate"}
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(np.round(heat * 255).astype(np.uint8), 1)
    rio_copy(tmp, out, driver="COG", compress="deflate")
    tmp.unlink()
    return heat, feats, transform


def records(rc: np.ndarray, heat, feats, transform) -> pd.DataFrame:
    r, c = rc[:, 0].astype(int), rc[:, 1].astype(int)
    xs, ys = rasterio.transform.xy(transform, r, c)
    vec = feats[:, r // STRIDE, c // STRIDE].T.astype(np.float32)
    return pd.DataFrame({"x": xs, "y": ys, "prob": heat[r, c], "vector": list(vec)})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=OUT / "unet.pt")
    ap.add_argument("--verifier", type=Path, default=OUT / "verifier.pt")
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(None).to(device).eval()
    model.load_state_dict(torch.load(args.model, map_location=device))
    verifier = Verifier(None).to(device)
    verifier.load_state_dict(torch.load(args.verifier, map_location=device))
    (OUT / "heat").mkdir(parents=True, exist_ok=True)

    wells = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet")
    orphans = wells[wells["orphan_list"]]
    peaks, known = [], []
    tiles = sorted((DATA / "dem" / "channels").glob("*.tif"))
    for i, path in enumerate(tiles, 1):
        heat, feats, transform = scan_tile(model, path, device)
        with rasterio.open(path) as ds:
            x, tile_crs = ds.read(), ds.crs
        cand = pad_candidates(x)
        cand = cand[x[0][cand[:, 0].astype(int), cand[:, 1].astype(int)] > 0]  # not nodata
        prob = score_candidates(verifier, x, cand[:, :2], device)
        xs, ys = rasterio.transform.xy(transform, cand[:, 0].astype(int), cand[:, 1].astype(int))
        prob[near_buildings(np.asarray(xs), np.asarray(ys), tile_crs)] *= BUILDING_FACTOR
        cand, prob = cand[prob >= MIN_VERIFIED], prob[prob >= MIN_VERIFIED]
        rec = records(cand[:, :2], heat, feats, transform)
        peaks.append(rec.assign(unet_prob=rec["prob"], prob=prob, pad=cand[:, 2], tile=path.stem))

        with rasterio.open(path) as ds:
            crs, (h, w) = ds.crs, (ds.height, ds.width)
        o = orphans.to_crs(crs)
        r, c = rasterio.transform.rowcol(transform, o.geometry.x, o.geometry.y)
        for well_id, ri, ci in zip(o["well_id"], r, c, strict=True):
            if not (0 <= ri < h and 0 <= ci < w):
                continue
            k = ORPHAN_RADIUS_PX
            r0, c0 = max(ri - k, 0), max(ci - k, 0)
            win = heat[r0 : ri + k + 1, c0 : ci + k + 1]
            yy, xx = np.mgrid[r0 : r0 + win.shape[0], c0 : c0 + win.shape[1]]
            win = np.where(np.hypot(yy - ri, xx - ci) <= k, win, -1)
            dr, dc = np.unravel_index(win.argmax(), win.shape)
            rec = records(np.array([[r0 + dr, c0 + dc]]), heat, feats, transform)
            known.append(rec.assign(well_id=well_id))
        print(f"[{i}/{len(tiles)}] {path.name}: {len(peaks[-1])} peaks")

    known_df = pd.concat(known, ignore_index=True).sort_values("prob", ascending=False)
    tables = {"peaks": pd.concat(peaks, ignore_index=True),  # tile-edge duplicates merge in #6
              "known_orphans": known_df.drop_duplicates("well_id")}  # fmt: skip
    for name, df in tables.items():
        gdf = gpd.GeoDataFrame(
            df.drop(columns=["x", "y"]), geometry=gpd.points_from_xy(df.x, df.y), crs=crs
        )
        gdf.to_parquet(OUT / f"{name}.parquet")
        print(f"{name}: {len(gdf)} rows")


if __name__ == "__main__":
    main()
