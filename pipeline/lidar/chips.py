"""Cut LiDAR training chips from the terrain channels (local, CPU, after dem + blocks).

    uv run python -m lidar.chips        # writes data/chips/{train,val}.npz

Three kinds of 256 m chips:
  well    a DEP well at a random offset from the centre (so position isn't a cue)
  hard    centred on a building, road or stream bank at least 50 m from any DEP well:
          the things a U-Net most easily mistakes for a well pad
  random  anywhere, for plain background
Every DEP well inside a chip becomes a target point, so clusters are fully labelled.

Train chips never touch the test or validation block or their 1 km buffer; val chips
lie inside the validation block. Test-block terrain is never cut here (pipeline/eval/
owns it), and assert_no_leakage runs on the train chip footprints before saving.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from blocks import load_blocks
from rasterio.windows import Window
from shapely.geometry import box
from split import assert_no_leakage, assign_split

DATA = Path(__file__).resolve().parents[2] / "data"
CHIPS = DATA / "chips"
SIZE = 256  # px = m
MAX_OFFSET = SIZE // 2 - 32
HARD_MIN_DIST_M = 50
MAX_NODATA = 0.05
N_CHIPS = {"well": 9_000, "hard": 4_000, "random": 2_000}  # train; val gets 1/5
NOT_DRILLED = {"Operator Reported Not Drilled", "Proposed But Never Materialized"}
SEED = 0


def tile_index() -> gpd.GeoDataFrame:
    rows = []
    for path in sorted((DATA / "dem" / "channels").glob("*.tif")):
        with rasterio.open(path) as ds:
            rows.append({"path": str(path), "geometry": box(*ds.bounds), "crs": ds.crs.to_wkt()})
    if len({r["crs"] for r in rows}) != 1:
        raise RuntimeError("channel tiles span more than one CRS; chip each zone separately")
    return gpd.GeoDataFrame(rows, crs=rows[0]["crs"]).drop(columns="crs")


def load_wells(crs) -> gpd.GeoDataFrame:
    wells = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet")
    return wells[~wells["well_status"].isin(NOT_DRILLED)].to_crs(crs)


def hard_negative_points(crs, wells: gpd.GeoDataFrame, n: int, rng) -> gpd.GeoSeries:
    raw = DATA / "raw"
    geoms = []
    for name in ("buildings", "roads", "streams"):
        layer = gpd.read_parquet(raw / f"{name}.parquet").to_crs(crs)
        lines = layer.boundary if name == "buildings" else layer.geometry
        lines = lines[~lines.is_empty].sample(n, replace=True, random_state=SEED)
        geoms += [g.interpolate(rng.random(), normalized=True) for g in lines]
    pts = gpd.GeoSeries(geoms, crs=crs)
    far = pts.distance(wells.union_all()) >= HARD_MIN_DIST_M
    return pts[far].sample(min(n, int(far.sum())), random_state=SEED)


def random_points(tiles: gpd.GeoDataFrame, n: int, rng) -> gpd.GeoSeries:
    x0, y0, x1, y1 = tiles.total_bounds
    pts = gpd.GeoSeries(gpd.points_from_xy(rng.uniform(x0, x1, n * 3), rng.uniform(y0, y1, n * 3)))
    return pts.set_crs(tiles.crs)[pts.within(tiles.union_all())].iloc[:n]


def chip_boxes(centres: gpd.GeoSeries, kind: str, rng) -> gpd.GeoDataFrame:
    shift = rng.integers(-MAX_OFFSET, MAX_OFFSET + 1, (len(centres), 2)) if kind == "well" else 0
    # whole metres = the 1 m pixel grid, so cut() doesn't shift a chip after the split check
    xy = np.floor(np.column_stack([centres.x, centres.y])) + shift
    half = SIZE / 2
    geoms = [box(x - half, y - half, x + half, y + half) for x, y in xy]
    return gpd.GeoDataFrame({"kind": [kind] * len(geoms)}, geometry=geoms, crs=centres.crs)


def cut(chips: gpd.GeoDataFrame, tiles: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> dict:
    """Read each chip from the tile that fully contains it; drop chips with nodata."""
    xs, kinds, bounds, points = [], [], [], []
    tile_of = gpd.sjoin(chips, tiles, predicate="within").groupby(level=0)["path"].first()
    for path, group in chips.loc[tile_of.index].groupby(tile_of):
        with rasterio.open(path) as ds:
            for _, chip in group.iterrows():
                row, col = ds.index(chip.geometry.bounds[0], chip.geometry.bounds[3])
                x = ds.read(window=Window(col, row, SIZE, SIZE), boundless=True, fill_value=0)
                if (x[0] == 0).mean() > MAX_NODATA:
                    continue
                x0, y1 = ds.xy(row, col, offset="ul")  # snapped to the pixel grid
                x1, y0 = x0 + SIZE * ds.res[0], y1 - SIZE * ds.res[1]
                inside = wells.cx[x0:x1, y0:y1]
                r = (y1 - inside.geometry.y.to_numpy()) / ds.res[1]
                c = (inside.geometry.x.to_numpy() - x0) / ds.res[0]
                points += [(len(xs), ri, ci) for ri, ci in zip(r, c, strict=True)]
                xs.append(x)
                kinds.append(chip["kind"])
                bounds.append((x0, y0, x1, y1))
    return {
        "x": np.stack(xs),
        "kind": np.array(kinds),
        "bounds": np.array(bounds),
        "points": np.array(points, dtype=np.float32).reshape(-1, 3),  # chip, row, col
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    CHIPS.mkdir(parents=True, exist_ok=True)
    tiles = tile_index()
    wells = load_wells(tiles.crs)
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet")
    lock = load_blocks()
    test, val = set(lock["test_huc12"]), set(lock["val_huc12"])

    centres = {
        "well": wells.geometry,
        "hard": hard_negative_points(tiles.crs, wells, 2 * N_CHIPS["hard"], rng),
        "random": random_points(tiles, 2 * N_CHIPS["random"], rng),
    }
    chips = []
    for kind, pts in centres.items():
        boxes = chip_boxes(pts.reset_index(drop=True), kind, rng)
        boxes["split"] = assign_split(boxes, hucs, test, val, lock["buffer_m"])["split"].values
        for split, frac in (("train", 1), ("val", 0.2)):
            pool = boxes[boxes["split"] == split]
            n = min(len(pool), int(N_CHIPS[kind] * frac))
            chips.append(pool.sample(n, random_state=SEED))
    chips = pd.concat(chips, ignore_index=True)

    train = chips[chips["split"] == "train"]
    assert_no_leakage(train, hucs, test, lock["buffer_m"])
    assert_no_leakage(train, hucs, val, lock["buffer_m"])
    assert_no_leakage(chips[chips["split"] == "val"], hucs, test, buffer_m=0)
    for split in ("train", "val"):
        part = chips[chips["split"] == split].reset_index(drop=True)
        arrays = cut(part, tiles, wells)
        np.savez_compressed(CHIPS / f"{split}.npz", crs=tiles.crs.to_wkt(), **arrays)
        kinds = dict(zip(*np.unique(arrays["kind"], return_counts=True), strict=True))
        print(f"{split}: {len(arrays['x'])} chips {kinds}, {len(arrays['points'])} well points")


if __name__ == "__main__":
    main()
