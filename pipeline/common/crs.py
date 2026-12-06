"""CRS rules: PostGIS and the API use EPSG:4326. Metric work in the pipeline happens in
the county's own UTM zone, picked from the data, never hardcoded (PA spans 17N and 18N).
Rasters stay in the DEM tile's native UTM: reprojecting 1 m elevation blurs well pads."""

import geopandas as gpd
from pyproj import CRS

STORAGE_CRS = CRS.from_epsg(4326)


def local_utm(gdf: gpd.GeoDataFrame) -> CRS:
    return gdf.to_crs(STORAGE_CRS).estimate_utm_crs()
