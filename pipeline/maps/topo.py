"""Download the USGS 1:24,000 historical topo sheets (1947-1992) that cover a county.

    uv run python -m maps.topo               # Warren (FIPS 42123): every sheet
    uv run python -m maps.topo 42031 --one   # Clarion: one sheet, for the mining-flag check

1947-1992 is the window where USGS drew oil and gas wells with one consistent symbol
(a hollow circle), which is what the LBNL U-Net was trained on.

Safe to stop and rerun: finished sheets are skipped and partial downloads resume.
Output:
  data/maps/sheets/<file>.tif   the USGS GeoTIFF as served (its own CRS, NAD27 on most)
  data/maps/sheets.parquet      one row per sheet, footprint polygon in the county's UTM;
                                columns sheet, quad, state, year, edition, fips, url, path
`edition` = quad + year, the key rank.stack counts as `n_editions`. A rerun for another
county adds its rows and keeps the rest.
"""

import argparse
import time
from pathlib import Path
from urllib.parse import unquote

import geopandas as gpd
import pandas as pd
import requests
from common.crs import local_utm
from dem import fetch
from download import COUNTY, arcgis_layer
from shapely.geometry import box

DATA = Path(__file__).resolve().parents[2] / "data"
SHEETS = DATA / "maps" / "sheets"
INDEX = DATA / "maps" / "sheets.parquet"
TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
DATASET = "Historical Topographic Maps"
SCALE = "24000"
FIRST_YEAR, LAST_YEAR = 1947, 1992


def parse_name(url: str) -> dict:
    """PA_Warren_225743_1967_24000_geo.tif -> state, quad, year, scale."""
    stem = unquote(Path(url).stem)  # "Cherry%20Grove" -> "Cherry Grove"
    parts = stem.split("_")
    return {
        "sheet": stem,
        "state": parts[0],
        "quad": " ".join(parts[1:-4]),
        "year": int(parts[-3]),
        "scale": parts[-2],
    }


def list_sheets(county: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One sheet per quad edition whose footprint touches the county (not just its bbox)."""
    shape = county.to_crs(4326).union_all()
    w, s, e, n = shape.bounds
    items: list[dict] = []
    while True:
        r = requests.get(
            TNM,
            params={"datasets": DATASET, "bbox": f"{w},{s},{e},{n}", "max": 100,
                    "offset": len(items)},
            timeout=120,
        )  # fmt: skip
        r.raise_for_status()
        body = r.json()
        if "items" not in body:  # TNM sometimes answers 200 with an error body; ask again
            time.sleep(5)
            continue
        items += body["items"]
        if not body["items"] or len(items) >= body["total"]:
            break

    rows, no_tiff = [], 0
    for it in items:
        url = it.get("urls", {}).get("GeoTIFF")  # downloadURL is the GeoPDF
        if not url:
            no_tiff += 1
            continue
        meta = parse_name(url)
        b = it["boundingBox"]
        foot = box(b["minX"], b["minY"], b["maxX"], b["maxY"])
        if (
            meta["scale"] == SCALE
            and FIRST_YEAR <= meta["year"] <= LAST_YEAR
            and foot.intersects(shape)
        ):
            rows.append(meta | {"url": url, "updated": it["lastUpdated"], "geometry": foot})
    if no_tiff:
        print(f"skipped {no_tiff} items with no GeoTIFF")

    sheets = gpd.GeoDataFrame(rows, crs=4326)
    sheets["edition"] = sheets["quad"] + "_" + sheets["year"].astype(str)
    # Some editions were scanned more than once; keep the newest scan of each.
    sheets = sheets.sort_values("updated").drop_duplicates(["state", "edition"], keep="last")
    return sheets.drop(columns=["scale", "updated"]).sort_values("sheet").reset_index(drop=True)


def pick_one(sheets: gpd.GeoDataFrame, county: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The newest edition of the quad with the most area inside the county."""
    utm = local_utm(county)
    inside = sheets.to_crs(utm).intersection(county.to_crs(utm).union_all()).area
    best_quad = sheets.loc[inside.idxmax(), "quad"]
    same = sheets[sheets["quad"] == best_quad]
    return same.loc[[same["year"].idxmax()]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fips", nargs="?", default="42123")
    ap.add_argument("--one", action="store_true", help="download a single sheet")
    args = ap.parse_args()

    SHEETS.mkdir(parents=True, exist_ok=True)
    county = arcgis_layer(COUNTY, ["GEOID", "NAME"], where=f"GEOID='{args.fips}'")
    sheets = list_sheets(county)
    if args.one:
        sheets = pick_one(sheets, county)
    sheets["fips"] = args.fips
    years = f"{sheets.year.min()}-{sheets.year.max()}"
    print(f"{len(sheets)} sheets, {sheets.quad.nunique()} quads, editions {years}")

    paths = []
    for i, row in enumerate(sheets.itertuples(), 1):
        paths.append(str(fetch(row.url, SHEETS / f"{row.sheet}.tif").relative_to(DATA)))
        print(f"[{i}/{len(sheets)}] {row.sheet}")
    sheets["path"] = paths

    sheets = sheets.to_crs(local_utm(county))
    if INDEX.exists():
        old = gpd.read_parquet(INDEX).to_crs(sheets.crs)
        sheets = pd.concat([old[~old["sheet"].isin(sheets["sheet"])], sheets])
    gpd.GeoDataFrame(sheets, crs=sheets.crs).to_parquet(INDEX)
    print(f"-> {INDEX.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
