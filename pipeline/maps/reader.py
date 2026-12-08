"""Read oil and gas well symbols off the 1:24k topo sheets with LBNL's U-Net (Colab).

    python -m maps.reader                      # every sheet in data/maps/sheets.parquet
    python -m maps.reader --sheets PA_Warren_223604_1954_24000_geo   # one or more sheets

Needs `python -m maps.topo` first, and LBNL's unet_model.h5 (Ciulla et al. 2024, NETL
EDX, public domain) at data/maps/unet_model.h5. The model was saved with Keras 2.8, so
it loads through tf_keras (the Keras 2 API) on Colab's current TensorFlow.

Method, as in LBNL's predict.ipynb: 256 px RGB tiles padded with white, resnet34
preprocessing (identity), sigmoid > 0.5, 4-connected blobs of >= 45 px, the blob centre
is the symbol. Two changes: tiles step 231 px everywhere (25 px overlap; their notebook
overlaps only the first pair), and each pixel is taken from the tile in which it sits
furthest from an edge, so a symbol cut by a tile edge is read whole by its neighbour.
Only the part of the sheet inside its quad footprint is read, so the legend in the
collar never counts.

Output data/maps/symbols.parquet, one row per symbol per sheet, in the county's UTM:
sheet, edition, year, conf (mean probability over the blob), area_px, geometry.
A run with --sheets replaces only those sheets' rows.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

DATA = Path(__file__).resolve().parents[2] / "data"
INDEX = DATA / "maps" / "sheets.parquet"
OUT = DATA / "maps" / "symbols.parquet"
MODEL = DATA / "maps" / "unet_model.h5"

TILE, OVERLAP = 256, 25
STEP = TILE - OVERLAP  # 231
THRESHOLD, MIN_AREA_PX = 0.5, 45  # LBNL's values
BATCH = 64

Predict = Callable[[np.ndarray], np.ndarray]  # (n, 256, 256, 3) uint8 -> (n, 256, 256) prob


def tile_starts(length: int) -> list[int]:
    """Tile origins along one axis; the last tile may run past the end (padded)."""
    n = max(1, -(-(length - OVERLAP) // STEP))
    return [i * STEP for i in range(n)]


def keep_range(i: int, n: int) -> tuple[int, int]:
    """Rows (or columns) of tile i that it owns: split each overlap down the middle."""
    lo = 0 if i == 0 else OVERLAP // 2
    hi = TILE if i == n - 1 else TILE - (OVERLAP - OVERLAP // 2)
    return lo, hi


def predict_image(img: np.ndarray, predict: Predict) -> np.ndarray:
    """(h, w) probability map for an (h, w, 3) uint8 image, tiled and stitched."""
    h, w = img.shape[:2]
    rows, cols = tile_starts(h), tile_starts(w)
    hp, wp = rows[-1] + TILE, cols[-1] + TILE
    padded = np.full((hp, wp, 3), 255, np.uint8)
    padded[:h, :w] = img
    prob = np.zeros((hp, wp), np.float32)

    tiles = [(i, j) for i in range(len(rows)) for j in range(len(cols))]
    for b in range(0, len(tiles), BATCH):
        chunk = tiles[b : b + BATCH]
        batch = np.stack(
            [padded[rows[i] : rows[i] + TILE, cols[j] : cols[j] + TILE] for i, j in chunk]
        )
        for (i, j), p in zip(chunk, predict(batch), strict=True):
            r0, r1 = keep_range(i, len(rows))
            c0, c1 = keep_range(j, len(cols))
            prob[rows[i] + r0 : rows[i] + r1, cols[j] + c0 : cols[j] + c1] = p[r0:r1, c0:c1]
    return prob[:h, :w]


def find_symbols(prob: np.ndarray) -> pd.DataFrame:
    """Blob centres (row, col in pixels), mean probability and area of each symbol."""
    mask = prob > THRESHOLD
    labels, n = ndimage.label(mask)  # default structure = 4-connected
    if n == 0:
        return pd.DataFrame(columns=["row", "col", "conf", "area_px"])
    idx = np.arange(1, n + 1)
    area = ndimage.sum(mask, labels, idx)
    centres = np.array(ndimage.center_of_mass(mask, labels, idx))
    conf = ndimage.mean(prob, labels, idx)
    df = pd.DataFrame(
        {"row": centres[:, 0], "col": centres[:, 1], "conf": conf, "area_px": area.astype(int)}
    )
    return df[df.area_px >= MIN_AREA_PX].reset_index(drop=True)


def read_sheet(path: Path, footprint: gpd.GeoSeries, predict: Predict) -> gpd.GeoDataFrame:
    """Symbols inside the sheet's quad footprint, in the footprint's CRS."""
    with rasterio.open(path) as ds:
        bounds = transform_bounds(footprint.crs, ds.crs, *footprint.total_bounds)
        win = from_bounds(*bounds, ds.transform).round_offsets().round_lengths()
        img = ds.read([1, 2, 3], window=win, boundless=True, fill_value=255).transpose(1, 2, 0)
        sym = find_symbols(predict_image(img, predict))
        # pixel centre of the blob centre, in the full sheet's grid
        xs, ys = xy(ds.transform, sym.row + win.row_off, sym.col + win.col_off)
        pts = gpd.GeoDataFrame(
            sym[["conf", "area_px"]], geometry=gpd.points_from_xy(xs, ys), crs=ds.crs
        )
    pts = pts.to_crs(footprint.crs)
    return pts[pts.within(footprint.iloc[0])].reset_index(drop=True)


def load_predict(path: Path) -> Predict:
    try:
        import tf_keras as keras  # Keras 2 API: reads LBNL's Keras 2.8 .h5
    except ImportError:
        from tensorflow import keras
    model = keras.models.load_model(str(path), compile=False)
    return lambda batch: model.predict(batch.astype("float32"), batch_size=32, verbose=0)[..., 0]


def run(names: list[str] | None, predict: Predict, out_path: Path) -> None:
    """Read the named sheets (default: all in the index) and write or update out_path."""
    sheets = gpd.read_parquet(INDEX)
    if names:
        sheets = sheets[sheets.sheet.isin(names)]
        if len(sheets) != len(names):
            raise SystemExit(f"not in {INDEX.name}: {set(names) - set(sheets.sheet)}")

    found = []
    for k, s in enumerate(sheets.itertuples(), 1):
        foot = gpd.GeoSeries([s.geometry], crs=sheets.crs)
        sym = read_sheet(DATA / s.path, foot, predict)
        found.append(sym.assign(sheet=s.sheet, edition=s.edition, year=s.year))
        print(f"[{k}/{len(sheets)}] {s.sheet}: {len(sym)} symbols")
    out = gpd.GeoDataFrame(pd.concat(found, ignore_index=True), crs=sheets.crs)
    out = out[["sheet", "edition", "year", "conf", "area_px", "geometry"]]

    if names and out_path.exists():
        old = gpd.read_parquet(out_path).to_crs(out.crs)
        out = gpd.GeoDataFrame(pd.concat([old[~old.sheet.isin(out.sheet)], out]), crs=out.crs)
    out.to_parquet(out_path)
    print(f"{len(out)} symbols on {out.sheet.nunique()} sheets -> {out_path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--sheets", nargs="*", help="sheet names; default all in the index")
    args = ap.parse_args()
    run(args.sheets, load_predict(args.model), OUT)


if __name__ == "__main__":
    main()
