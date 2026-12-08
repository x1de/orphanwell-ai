"""Per-candidate pictures for the detail panel: a historic map crop and a LiDAR chip.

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
           pit or road cut shows best, red ring at the centre.
"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import rasterio
import requests
from common.crs import STORAGE_CRS
from rasterio.windows import from_bounds
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "assets"
SHEETS = DATA / "maps" / "sheets.parquet"
CHANNELS = DATA / "dem" / "channels"
MAP_M, LIDAR_M = 300, 150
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
    made = {"map": 0, "lidar": 0}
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
    print(f"{len(cands)} candidates: {made['map']} map crops, {made['lidar']} LiDAR chips -> {OUT}")


if __name__ == "__main__":
    main()
