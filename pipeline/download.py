"""Download the vector layers for one county into data/raw/*.parquet (county UTM).

    uv run python -m download            # Warren (FIPS 42123)
    uv run python -m download 42031      # Clarion, for the mining-flag check

Every ArcGIS layer is paged by its server's page size, ordered by object id, until an
empty page, then gated: the row count must equal the server's returnCountOnly.

Only whitelisted fields are kept, so no addresses, owner, operator or contact names are
ever written (DEP well names are usually the landowner's name, so they are dropped too).
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from common.crs import STORAGE_CRS, local_utm

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
EDGE_BUFFER_M = 1_000  # keep context features just outside the county line

COUNTY = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/1"
DEP = "https://gis.dep.pa.gov/depgisprd/rest/services"
WELLS = f"{DEP}/OilGas_Collector/OG_Layers_OG_Well_Data/FeatureServer/0"
EMAPPA = f"{DEP}/emappa/eMapPA_External_Buffer_Attributes/MapServer"
PAGWIS = (
    "https://maps.dcnr.pa.gov/agsprod/rest/services/GeologicalSurvey/BGS_PAGWISWells/MapServer/0"
)
STRUCTURES = (
    "https://services2.arcgis.com/FiaPA4ga0iQKduv3/ArcGIS/rest/services/"
    "USA_Structures_View/FeatureServer/0"
)
PWS_AREAS = "https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/DEP2/MapServer/8"
AML = "https://conservationexplorer.dcnr.pa.gov/arcgis/rest/services/PA_Public/AML_Points/MapServer"
WBD_HUC12 = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/6"
NHD_FLOWLINES = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6"
# census.gov refuses scripted downloads of the 2025 files; 2024 roads are fine for this.
ROADS_ZIP = "https://www2.census.gov/geo/tiger/TIGER2024/ROADS/tl_2024_{fips}_roads.zip"

# name -> (layer url, kept fields). Fields are matched case-insensitively.
LAYERS: dict[str, tuple[str, list[str]]] = {
    "pagwis": (
        PAGWIS,
        [
            "PAWellID",
            "LatitudeDD",
            "LongitudeDD",
            "Site_Type",
            "Water_Use",
            "Well_Use",
            "Well_Depth",
            "Location_Method",
        ],
    ),  # fmt: skip
    "buildings": (STRUCTURES, ["BUILD_ID", "OCC_CLS", "PRIM_OCC", "OUTBLDG", "SQMETERS"]),
    "pws_areas": (PWS_AREAS, ["PWS_ID", "NAME", "GW_SOURCE", "SW_SOURCE"]),
    "pws_intakes": (f"{EMAPPA}/2", ["PWS_ID", "SYSTEM_NAME", "ACTIVITY"]),
    "pws_wells": (f"{EMAPPA}/3", ["PWS_ID", "SYSTEM_NAME", "ACTIVITY"]),
    "aml_points": (f"{AML}/0", ["sf_name", "sf_type", "sf_status"]),
    "aml_polygons": (f"{AML}/1", ["sf_name", "sf_type", "sf_status", "sf_prior_1", "sf_probl_1"]),
    "huc12": (WBD_HUC12, ["huc12", "name", "areasqkm"]),
    "streams": (NHD_FLOWLINES, ["permanent_identifier", "gnis_name", "ftype", "fcode"]),
}
# PaGWIS's ESRI_OID is virtual and changes between requests, so page it by stable fields
# instead (PAWellID repeats, so the coordinates break ties).
ORDER_BY = {"pagwis": ["PAWellID", "LatitudeDD", "LongitudeDD"]}
WELL_FIELDS = [
    "PERMIT_NUMBER", "WELL_TYPE", "WELL_STATUS", "PERMIT_DATE", "SPUD_DATE", "DATE_PLUGGED",
    "UNCONVENTIONAL_IND", "COAL_IND", "WELL_CONFIG_CODE", "SURFACE_ELEVATION", "HUC_CODE",
]  # fmt: skip


def _get(url: str, **params: str | int) -> dict:
    r = requests.get(url, params={"f": "json", **params}, timeout=120)
    r.raise_for_status()
    body = r.json()
    if "error" in body:
        raise RuntimeError(f"{url}: {body['error']}")
    return body


def arcgis_layer(
    url: str, fields: list[str], order_by: list[str] | None = None, **query: str
) -> gpd.GeoDataFrame:
    """All features matching `query`, paged until an empty page, gated on returnCountOnly.
    Exact duplicate rows (same attributes and point) are dropped after the gate."""
    meta = _get(url)
    known = {f["name"].lower(): f["name"] for f in meta["fields"]}
    # MapServer layers may omit objectIdField; the OID-typed field is the same thing.
    oid = meta.get("objectIdField") or next(
        f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeOID"
    )
    order = [known[f.lower()] for f in order_by] if order_by else [oid]
    page_size = meta.get("maxRecordCount", 1000)
    out_fields = [known[f.lower()] for f in fields] + ([] if order_by else [oid])
    base = {"where": "1=1", "outSR": 4326, **query}

    frames, offset = [], 0
    while True:
        page = _get(
            f"{url}/query",
            **base,
            outFields=",".join(out_fields),
            orderByFields=",".join(order),
            resultOffset=offset,
            resultRecordCount=page_size,
            f="geojson",
        )
        if not page["features"]:
            break
        frames.append(gpd.GeoDataFrame.from_features(page["features"], crs=STORAGE_CRS))
        offset += len(page["features"])

    expected = _get(f"{url}/query", **base, returnCountOnly="true")["count"]
    if not frames:
        if expected:
            raise RuntimeError(f"{url}: got 0 rows, server count is {expected}")
        return gpd.GeoDataFrame(columns=[f.lower() for f in fields], geometry=[], crs=STORAGE_CRS)
    gdf = pd.concat(frames, ignore_index=True)
    if len(gdf) != expected or (not order_by and gdf[oid].duplicated().any()):
        raise RuntimeError(f"{url}: got {len(gdf)} rows, server count is {expected}")
    gdf = gdf.drop(columns=[] if order_by else [oid])
    key = gdf.drop(columns="geometry").astype(str).assign(wkb=gdf.geometry.to_wkb())
    gdf = gpd.GeoDataFrame(gdf[~key.duplicated()], geometry="geometry", crs=STORAGE_CRS)
    gdf.columns = [c.lower() if c != "geometry" else c for c in gdf.columns]
    return gdf


def main(fips: str = "42123") -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    county = arcgis_layer(COUNTY, ["GEOID", "NAME"], where=f"GEOID='{fips}'")
    name = county["name"].iloc[0].removesuffix(" County")
    utm = local_utm(county)
    area = county.to_crs(utm).buffer(EDGE_BUFFER_M).to_crs(STORAGE_CRS)
    w, s, e, n = area.total_bounds
    bbox = {"geometry": f"{w},{s},{e},{n}", "geometryType": "esriGeometryEnvelope", "inSR": 4326}

    def save(layer: str, gdf: gpd.GeoDataFrame) -> None:
        gdf.to_crs(utm).to_parquet(RAW / f"{layer}.parquet")
        print(f"{layer:14} {len(gdf):>7,} rows")

    save("county", county)
    wells = arcgis_layer(WELLS, WELL_FIELDS, where=f"COUNTY='{name}'")
    wells.insert(0, "well_id", wells.pop("permit_number"))
    for col in ("permit_date", "spud_date", "date_plugged"):  # ArcGIS dates are epoch ms
        wells[col] = pd.to_datetime(wells[col], unit="ms")
    wells["orphan_list"] = wells["well_status"].isin(["DEP Orphan List", "DEP Abandoned List"])
    save("dep_wells", wells)

    for layer, (url, fields) in LAYERS.items():
        gdf = arcgis_layer(url, fields, ORDER_BY.get(layer), **bbox)
        if len(gdf):  # a few building footprints are invalid and break the clip
            gdf = gdf.set_geometry(gdf.make_valid()).clip(area)
        save(layer, gdf)

    roads = gpd.read_file(ROADS_ZIP.format(fips=fips), columns=["LINEARID", "FULLNAME", "MTFCC"])
    roads.columns = [c.lower() if c != "geometry" else c for c in roads.columns]
    save("roads", roads.to_crs(STORAGE_CRS))


if __name__ == "__main__":
    main(*sys.argv[1:])
