"""Download the USGS 1 m DEM tiles for the county and build the LiDAR U-Net input.

    uv run python -m dem      # needs data/raw/county.parquet from `python -m download`

Safe to stop and rerun: finished tiles are skipped and partial downloads resume.
Tiles stay in their native UTM (reprojecting 1 m elevation blurs well pads).

Output per tile, data/dem/channels/<tile>.tif, a 3-band uint8 cloud-optimized GeoTIFF:
  1 relief    = DEM minus its 15 m mean, clipped to +-RELIEF_M
  2 slope     = degrees, clipped to 0..SLOPE_MAX_DEG
  3 hillshade = sun from the NW at 45 degrees
Clip bounds are fixed county-wide (never per tile), so the same value means the same
terrain everywhere. Value 0 is nodata; real values are scaled to 1..255.
"""

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.shutil import copy as rio_copy
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
from shapely.geometry import box

DATA = Path(__file__).resolve().parents[1] / "data"
TILES = DATA / "dem" / "tiles"
CHANNELS = DATA / "dem" / "channels"
TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
DATASET = "Digital Elevation Model (DEM) 1 meter"

RELIEF_WINDOW_PX = 15  # 15 m at 1 m
RELIEF_M = 1.5
SLOPE_MAX_DEG = 45.0
SUN_AZIMUTH_DEG, SUN_ALTITUDE_DEG = 315.0, 45.0
STRIP, HALO = 2048, 16  # rows per block, overlap so filters see past the block edge


def list_tiles(county: gpd.GeoDataFrame) -> list[dict]:
    """Newest 1 m tile per grid cell that touches the county."""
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
        items += body["items"]
        if not body["items"] or len(items) >= body["total"]:
            break

    newest: dict[str, dict] = {}
    for it in items:
        b = it["boundingBox"]
        if not box(b["minX"], b["minY"], b["maxX"], b["maxY"]).intersects(shape):
            continue
        m = re.search(r"\d+ x\d+y\d+", it["title"])  # grid cell, e.g. "17 x61y461"
        cell = m.group() if m else it["title"]
        if cell not in newest or it["publicationDate"] > newest[cell]["publicationDate"]:
            newest[cell] = it
    return sorted(newest.values(), key=lambda it: it["title"])


def remote_size(url: str) -> int:
    """Byte size from the server. TNM's sizeInBytes is stale for many tiles."""
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def download(item: dict) -> Path:
    url = item["urls"].get("TIFF", item["downloadURL"])
    return fetch(url, TILES / Path(url).name)


def fetch(url: str, dest: Path) -> Path:
    """Resumable download to dest, checked against the server's Content-Length."""
    if dest.exists():
        return dest  # only ever renamed from a complete .part
    size = remote_size(url)
    part = dest.with_suffix(".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        with requests.get(url, headers=headers, stream=True, timeout=120) as r:
            r.raise_for_status()
            mode = "ab" if r.status_code == 206 else "wb"
            with part.open(mode) as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
    if part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: {part.stat().st_size} of {size} bytes, rerun to resume")
    part.rename(dest)
    return dest


def _scale(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (1 + np.round(254 * np.clip((v - lo) / (hi - lo), 0, 1))).astype(np.uint8)


def terrain_channels(z: np.ndarray, valid: np.ndarray, res: float) -> np.ndarray:
    """(3, rows, cols) uint8 relief, slope, hillshade for a float DEM block."""
    w = valid.astype(np.float32)
    smooth = uniform_filter(z * w, RELIEF_WINDOW_PX) / np.maximum(
        uniform_filter(w, RELIEF_WINDOW_PX), 1e-6
    )
    z = np.where(valid, z, smooth)  # fill holes so gradients stay finite at their edges
    relief = z - smooth

    d_row, d_col = np.gradient(z, res)
    d_east, d_north = d_col, -d_row  # rows run south
    slope = np.degrees(np.arctan(np.hypot(d_east, d_north)))

    az, alt = np.radians(SUN_AZIMUTH_DEG), np.radians(SUN_ALTITUDE_DEG)
    sun = (np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt))
    shade = (-d_east * sun[0] - d_north * sun[1] + sun[2]) / np.sqrt(1 + d_east**2 + d_north**2)

    out = np.stack(
        [
            _scale(relief, -RELIEF_M, RELIEF_M),
            _scale(slope, 0, SLOPE_MAX_DEG),
            _scale(shade, 0, 1),
        ]
    )
    out[:, ~valid] = 0
    return out


def build_channels(src: Path, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp.tif")
    with rasterio.open(src) as ds:
        h, w = ds.height, ds.width
        profile = ds.profile | {
            "driver": "GTiff", "dtype": "uint8", "count": 3, "nodata": 0, "tiled": True,
            "blockxsize": 512, "blockysize": 512, "compress": "deflate", "BIGTIFF": "IF_SAFER",
        }  # fmt: skip
        with rasterio.open(tmp, "w", **profile) as out:
            out.descriptions = ("relief", "slope", "hillshade")
            for row in range(0, h, STRIP):
                r0, r1 = max(0, row - HALO), min(h, row + STRIP + HALO)
                block = ds.read(1, window=Window(0, r0, w, r1 - r0), masked=True)
                z = block.filled(0).astype(np.float32)
                valid = ~np.ma.getmaskarray(block)
                bands = terrain_channels(z, valid, ds.res[0])
                keep = slice(row - r0, row - r0 + min(STRIP, h - row))
                out.write(bands[:, keep], window=Window(0, row, w, keep.stop - keep.start))
    rio_copy(tmp, dst, driver="COG", compress="deflate")
    tmp.unlink()


def main() -> None:
    TILES.mkdir(parents=True, exist_ok=True)
    CHANNELS.mkdir(parents=True, exist_ok=True)
    county = gpd.read_parquet(DATA / "raw" / "county.parquet")
    tiles = list_tiles(county)
    total_gb = sum(it.get("sizeInBytes") or 0 for it in tiles) / 1e9  # TNM estimate, may be stale
    print(f"{len(tiles)} tiles, {total_gb:.1f} GB")
    for i, item in enumerate(tiles, 1):
        src = download(item)
        dst = CHANNELS / src.name
        if not dst.exists():
            build_channels(src, dst)
        print(f"[{i}/{len(tiles)}] {src.name}")


if __name__ == "__main__":
    main()
