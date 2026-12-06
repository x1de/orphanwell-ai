"""Pick and lock the held-out test and validation blocks, once, before any training.

    uv run python -m blocks     # needs data/raw/{county,huc12,dep_wells}.parquet

Blocks are whole HUC-10 watersheds (or two touching ones), so each is contiguous and
follows terrain rather than a grid. Test = the block holding closest to 20% of the
county's DEP wells; validation = closest to 10% among blocks that don't touch it.
The choice is written to blocks.json and committed; rerunning never overwrites it.
"""

import json
from itertools import combinations
from pathlib import Path

import geopandas as gpd
from common.crs import local_utm

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LOCK = Path(__file__).resolve().parent / "blocks.json"
TEST_SHARE, VAL_SHARE = 0.20, 0.10
BUFFER_M = 1_000


def load_blocks() -> dict:
    """{"test_huc12": [...], "val_huc12": [...], "buffer_m": 1000}"""
    return json.loads(LOCK.read_text())


def candidate_blocks(hucs: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Every HUC-10 and every pair of touching HUC-10s, with their well share."""
    hucs = hucs.assign(huc10=hucs["huc12"].str[:10])
    n = gpd.sjoin(wells[["geometry"]], hucs[["huc12", "geometry"]]).groupby("huc12").size()
    hucs["wells"] = hucs["huc12"].map(n).fillna(0)
    h10 = hucs.dissolve("huc10", aggfunc={"wells": "sum", "huc12": list})
    total = hucs["wells"].sum()

    rows = [(a,) for a in h10.index]
    rows += [
        (a, b) for a, b in combinations(h10.index, 2) if h10.geometry[a].touches(h10.geometry[b])
    ]
    return gpd.GeoDataFrame(
        {
            "huc10": rows,
            "huc12": [sorted(sum((h10.at[x, "huc12"] for x in r), [])) for r in rows],
            "share": [h10.loc[list(r), "wells"].sum() / total for r in rows],
            "geometry": [h10.loc[list(r)].union_all() for r in rows],
        },
        crs=hucs.crs,
    )


def main() -> None:
    if LOCK.exists():
        raise SystemExit(f"{LOCK.name} is locked: {load_blocks()}")
    county = gpd.read_parquet(RAW / "county.parquet")
    utm = local_utm(county)
    hucs = gpd.read_parquet(RAW / "huc12.parquet").to_crs(utm)
    hucs = hucs[hucs.intersection(county.to_crs(utm).union_all()).area > 0.5 * hucs.area]
    wells = gpd.read_parquet(RAW / "dep_wells.parquet").to_crs(utm)

    blocks = candidate_blocks(hucs, wells)
    test = blocks.loc[(blocks["share"] - TEST_SHARE).abs().idxmin()]
    far = blocks[blocks.distance(test.geometry) > 0]
    val = far.loc[(far["share"] - VAL_SHARE).abs().idxmin()]

    lock = {
        "test_huc12": test.huc12,
        "val_huc12": val.huc12,
        "buffer_m": BUFFER_M,
        "test_huc10": list(test.huc10),
        "val_huc10": list(val.huc10),
        "test_well_share": round(test.share, 3),
        "val_well_share": round(val.share, 3),
    }
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")
    print(json.dumps(lock, indent=1))
    print(f"Commit {LOCK.name} now. HUC-12s kept (>50% inside county): {len(hucs)}")


if __name__ == "__main__":
    main()
