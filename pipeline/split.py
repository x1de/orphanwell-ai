"""Train / validation / test split by HUC-12 blocks, with a buffer around held-out
blocks so no training well sits next to a test well.

The pipeline calls assert_no_leakage on the real Warren training table before every
training run; CI runs the same check on tests/fixtures/split_*.geojson."""

import geopandas as gpd
from common.crs import STORAGE_CRS, local_utm


def assign_split(
    wells: gpd.GeoDataFrame,
    hucs: gpd.GeoDataFrame,
    test_hucs: set[str],
    val_hucs: set[str],
    buffer_m: float = 1_000,
) -> gpd.GeoDataFrame:
    """Add a `split` column: test, val, buffer (dropped from training) or train."""
    utm = local_utm(hucs)
    w = wells.to_crs(utm)
    h = hucs.to_crs(utm)
    test = h[h["huc12"].isin(test_hucs)].union_all()
    val = h[h["huc12"].isin(val_hucs)].union_all()
    held_out_buffer = test.union(val).buffer(buffer_m)

    w["split"] = "train"
    w.loc[w.intersects(held_out_buffer), "split"] = "buffer"
    w.loc[w.intersects(val), "split"] = "val"
    w.loc[w.intersects(test), "split"] = "test"
    return w.to_crs(STORAGE_CRS)


def assert_no_leakage(
    train: gpd.GeoDataFrame,
    hucs: gpd.GeoDataFrame,
    test_hucs: set[str],
    buffer_m: float = 1_000,
) -> None:
    utm = local_utm(hucs)
    h = hucs.to_crs(utm)
    zone = h[h["huc12"].isin(test_hucs)].union_all().buffer(buffer_m)
    leaked = train.to_crs(utm).intersects(zone)
    if leaked.any():
        raise AssertionError(f"{int(leaked.sum())} training rows fall in or near the test block")
