"""Nightly: fine-tune the LiDAR U-Net on field feedback, then re-score the county.

    uv sync --group lidar && uv run python -m lidar.finetune
    # cron, 2 AM:
    0 2 * * * cd ~/orphanwell-ai/pipeline && uv run python -m lidar.finetune >>../data/ft.log 2>&1

1. Read the latest confirmed / no-well report per site from PostGIS.
2. Cut chips there: confirmed sites become targets, no-well sites hard negatives
   (and any DEP point within 15 m of one stops being a target in that chip).
   Reports in the test or validation block, or their buffer, are never used.
3. Fine-tune from data/lidar/unet.pt with those chips at FEEDBACK_WEIGHT, plus a
   sample of the original training chips so the model doesn't forget.
4. Promote the new weights only if validation PR-AUC stays within PROMOTE_TOLERANCE
   of the original model's; then scan, stack, rank, load a new pipeline run and
   refit on field feedback.
Runs on a laptop CPU in roughly an hour plus the scan; a GPU is faster.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from blocks import load_blocks
from rank import ranker, stack
from split import assert_no_leakage, assign_split
from sqlalchemy import create_engine

from lidar import chips, scan, train

DATA = Path(__file__).resolve().parents[2] / "data"
LIDAR = DATA / "lidar"
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://orphanwell:orphanwell@localhost:5432/orphanwell"
)
PROMOTE_TOLERANCE = 0.02
NO_WELL_CLEAR_M = 15

FEEDBACK_SQL = """
SELECT DISTINCT ON (f.cand_id) f.cand_id, f.outcome, c.geom
FROM feedback f JOIN candidates c USING (cand_id)
WHERE f.outcome IN ('confirmed', 'no_well')
ORDER BY f.cand_id, f.created_at DESC
"""


def feedback_chips(tiles: gpd.GeoDataFrame) -> Path | None:
    reports = gpd.read_postgis(FEEDBACK_SQL, create_engine(DATABASE_URL), geom_col="geom")
    if reports.empty:
        return None
    reports = reports.rename_geometry("geometry").to_crs(tiles.crs)
    confirmed = reports[reports.outcome == "confirmed"]
    no_well = reports[reports.outcome == "no_well"]

    wells = chips.load_wells(tiles.crs)
    if len(no_well):
        wells = wells[wells.distance(no_well.union_all()) > NO_WELL_CLEAR_M]
    targets = gpd.GeoDataFrame(
        pd.concat([wells[["geometry"]], confirmed[["geometry"]]], ignore_index=True)
    )

    rng = np.random.default_rng(chips.SEED)
    boxes = pd.concat(
        [chips.chip_boxes(g.geometry.reset_index(drop=True), kind, rng)
         for g, kind in ((confirmed, "well"), (no_well, "hard")) if len(g)],
        ignore_index=True,
    )  # fmt: skip
    boxes = gpd.GeoDataFrame(boxes, crs=tiles.crs)
    lock = load_blocks()
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet")
    test, val = set(lock["test_huc12"]), set(lock["val_huc12"])
    split = assign_split(boxes, hucs, test, val, lock["buffer_m"])["split"].to_numpy()
    inside = boxes.within(tiles.union_all()).to_numpy()  # chips must sit on the terrain tiles
    boxes = boxes[(split == "train") & inside].reset_index(drop=True)
    if boxes.empty:
        return None
    for held_out in (test, val):
        assert_no_leakage(boxes, hucs, held_out, lock["buffer_m"])

    arrays = chips.cut(boxes, tiles, targets)
    path = DATA / "chips" / "feedback.npz"
    np.savez_compressed(path, crs=tiles.crs.to_wkt(), **arrays)
    print(
        f"feedback chips: {len(arrays['x'])} ({len(confirmed)} confirmed, {len(no_well)} no well)"
    )
    return path


def main() -> None:
    fb = feedback_chips(chips.tile_index())
    if fb is None:
        print("no usable feedback; nothing to do")
        return
    candidate = LIDAR / "unet_ft.pt"
    train.main(["--init", str(LIDAR / "unet.pt"), "--feedback", str(fb), "--epochs", "2",
                "--lr", "1e-4", "--max-train", "1000", "--skip-baseline",
                "--out", str(candidate)])  # fmt: skip

    # Compare with the first promoted model, not last night's: a per-night tolerance
    # would let validation PR-AUC slide by PROMOTE_TOLERANCE every night.
    base = LIDAR / "unet_base.json"
    if not base.exists():
        shutil.copy(LIDAR / "unet.json", base)
    ref = json.loads(base.read_text())["unet_val"]["ap"]
    new = json.loads(candidate.with_suffix(".json").read_text())["unet_val"]["ap"]
    print(f"val PR-AUC: reference {ref:.3f}, fine-tuned {new:.3f}")
    if new < ref - PROMOTE_TOLERANCE:
        print("kept the current model")
        return
    shutil.copy(LIDAR / "unet.pt", LIDAR / "unet_prev.pt")
    shutil.copy(LIDAR / "unet.json", LIDAR / "unet_prev.json")
    shutil.move(candidate, LIDAR / "unet.pt")
    shutil.move(candidate.with_suffix(".json"), LIDAR / "unet.json")

    scan.main([])
    stack.main()
    ranker.main()
    api = Path(__file__).resolve().parents[2] / "api"
    out = DATA / "out" / "candidates.geojson"
    subprocess.run(["uv", "run", "python", "-m", "app.seed", str(out)], cwd=api, check=True)
    # the new run is now the latest: re-apply field reports on top of it
    subprocess.run(["uv", "run", "python", "-m", "app.refit"], cwd=api, check=True)


if __name__ == "__main__":
    main()
