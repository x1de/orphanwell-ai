"""Registry match: distance from each map symbol to its nearest DEP well.

TODO(soham): measured cutoff (95% of clear matches, rounded up to 10 m, min 50 m;
report 50/100/150 m) and the spud-date filter (only wells drilled before the map edition)."""

import geopandas as gpd
from common.crs import STORAGE_CRS, local_utm


def nearest_well(symbols: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return symbols (EPSG:4326) with the nearest well's `well_id` and `dist_m`."""
    utm = local_utm(wells)
    joined = gpd.sjoin_nearest(
        symbols.to_crs(utm),
        wells[["well_id", "geometry"]].to_crs(utm),
        how="left",
        distance_col="dist_m",
    ).drop(columns="index_right")
    return joined.to_crs(STORAGE_CRS)
