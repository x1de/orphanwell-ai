"""Per-candidate pictures for the detail panel: historic map crop, LiDAR chip, aerial photo.

    uv run python -m assets                               # candidates from the API on :8000
    uv run python -m assets http://localhost:8000         # the same, explicit
    uv run python -m assets ../tests/fixtures/candidates.geojson   # no API needed

Run it after the API has loaded a run, because detected sites get their cand_id from
the loader (15 m stable IDs, ADR 0003). Writes data/assets/{cand_id}/map.png and
lidar.png, which the API serves under ASSETS_BASE_URL. A candidate with no sheet or no
DEM tile under it gets no file, and the web app shows "not available". Existing files
are kept unless --force.

map.png    300 m square from the OLDEST edition that covers the point (the strongest
           historic evidence), titled with the edition, red ring at the centre.
lidar.png  150 m square of the hillshade band of data/dem/channels (1 m), where a pad,
           pit or road cut shows best, red ring at the centre. With no local DEM tile
           under the point, the same square from the USGS 3DEP hillshade service.
aerial.png 300 m square of today's USGS NAIP aerial photo (about 0.6 m), so a reviewer
           sees what is on the ground now: woods, a field, a house.
"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import rasterio
import requests
from common.crs import STORAGE_CRS, local_utm
from rasterio.windows import from_bounds
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "assets"
SHEETS = DATA / "maps" / "sheets.parquet"
CHANNELS = DATA / "dem" / "channels"
MAP_M, LIDAR_M, AERIAL_M = 300, 150, 300
DEP_3D = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
NAIP = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
)
HILLSHADE_BAND = 3  # dem.py: relief, slope, hillshade
RING_FRACTION = 0.12  # ring radius as a share of the crop width (36 m on the map crop)


def candidates(source: str) -> gpd.GeoDataFrame:
    if source.startswith("http"):
        r = requests.get(f"{source.rstrip('/')}/candidates", params={"limit": 10_000}, timeout=60)
        r.raise_for_status()
        fc = r.json()
    else:
        fc = json.loads(Path(source).read_text())
    gdf = gpd.GeoDataFrame.from_features(fc["features"], crs=STORAGE_CRS)
    return gdf[["cand_id", "geometry"]]


def crop(path: Path, point, half_m: float, bands: list[int]):
    """(h, w, bands) array of the square around a point, or None when off the raster."""
    with rasterio.open(path) as ds:
        p = gpd.GeoSeries([point], crs=STORAGE_CRS).to_crs(ds.crs).iloc[0]
        sq = box(p.x - half_m, p.y - half_m, p.x + half_m, p.y + half_m)
        if not box(*ds.bounds).contains(sq):
            return None
        win = from_bounds(*sq.bounds, ds.transform).round_offsets().round_lengths()
        return ds.read(bands, window=win).transpose(1, 2, 0)


def service_crop(url: str, point, crs, half_m: float, extra: dict | None = None):
    """(h, w, 3) array of the square around a point from a USGS ImageServer, or None on failure."""
    p = gpd.GeoSeries([point], crs=STORAGE_CRS).to_crs(crs).iloc[0]
    bbox = f"{p.x - half_m},{p.y - half_m},{p.x + half_m},{p.y + half_m}"
    params = {"bbox": bbox, "bboxSR": crs.to_epsg(), "imageSR": crs.to_epsg(), "size": "600,600",
              "format": "png", "f": "image", **(extra or {})}  # fmt: skip
    try:
        r = requests.get(url, params=params, timeout=120)
        r.raise_for_status()
        if not r.headers.get("content-type", "").startswith("image/"):
            return None
        with rasterio.MemoryFile(r.content) as mem, mem.open() as ds:
            img = ds.read()[:3].transpose(1, 2, 0)
        return img if img.max() > 0 else None  # all black: outside the service's coverage
    except (requests.RequestException, rasterio.errors.RasterioIOError):
        return None


def save(img, title: str, dest: Path, cmap: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(3, 3.2))
    ax.imshow(img.squeeze(), cmap=cmap, interpolation="nearest")
    h, w = img.shape[:2]
    ax.add_patch(plt.Circle((w / 2, h / 2), RING_FRACTION * w, fill=False, color="red", lw=1.5))
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="http://localhost:8000")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cands = candidates(args.source)
    sheets = gpd.read_parquet(SHEETS).to_crs(STORAGE_CRS).sort_values("year")
    tiles = sorted(CHANNELS.glob("*.tif"))
    utm = local_utm(cands)
    made = {"map": 0, "lidar": 0, "aerial": 0}
    for c in cands.itertuples():
        dest = OUT / c.cand_id
        if args.force or not (dest / "map.png").exists():
            for s in sheets[sheets.contains(c.geometry)].itertuples():  # oldest first
                img = crop(DATA / s.path, c.geometry, MAP_M / 2, [1, 2, 3])
                if img is not None:
                    save(img, f"USGS 1:24k, {s.quad} {s.year}", dest / "map.png")
                    made["map"] += 1
                    break
        if args.force or not (dest / "lidar.png").exists():
            for t in tiles:
                img = crop(t, c.geometry, LIDAR_M / 2, [HILLSHADE_BAND])
                if img is not None:
                    save(img, "LiDAR hillshade, 1 m", dest / "lidar.png", cmap="gray")
                    made["lidar"] += 1
                    break
            else:  # no local tile: the 3DEP service's hillshade of the same square
                rule = json.dumps({"rasterFunction": "Hillshade Gray"})
                img = service_crop(DEP_3D, c.geometry, utm, LIDAR_M / 2, {"renderingRule": rule})
                if img is not None:
                    save(
                        img[..., :1], "LiDAR hillshade, USGS 3DEP", dest / "lidar.png", cmap="gray"
                    )
                    made["lidar"] += 1
        if args.force or not (dest / "aerial.png").exists():
            img = service_crop(NAIP, c.geometry, utm, AERIAL_M / 2)
            if img is not None:
                save(img, "Aerial photo today, USGS NAIP", dest / "aerial.png")
                made["aerial"] += 1
    print(
        f"{len(cands)} candidates: {made['map']} map crops, {made['lidar']} LiDAR chips, "
        f"{made['aerial']} aerial photos -> {OUT}"
    )


if __name__ == "__main__":
    main()
