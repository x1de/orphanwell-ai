"""Hand-check sample: 200 random map-reader detections to label by eye (#17).

    python -m maps.handcheck                     # U-Net symbols
    python -m maps.handcheck --symbols ../data/maps/symbols_hough.parquet

Draws the sample from outside the test block, so the fine-tune decision never sees it.
It needs only the HUC-12 blocks (data/raw/huc12.parquet), not the DEP wells.
Detections 1-100 are Soham's, 101-200 Rishi's. Writes to data/maps/handcheck/:
  handcheck.html                  open in a browser: one crop at a time, press Y / N
                                  (U = unsure, not scored), then "Download CSV"
  sheet_01.png ... sheet_08.png   5 x 5 numbered crops, 100 m across, detection at the
                                  centre of the red ring
  handcheck.csv                   n, sheet, conf, x, y (county UTM), is_symbol (empty)
Save the downloaded CSV over handcheck.csv. Fill is_symbol with y (an oil or gas well
symbol) or n (anything else). eval.maps reports precision from the filled file.
Plan: fine-tune if more than 10% are n.
"""

import argparse
import base64
import io
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from maps import reader
from maps.match import PILOT_FIPS, drop_test_block

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N, PER_PAGE, SEED = 200, 25, 0
HALF_PX = 25  # 50 px = about 100 m
WIDE_PX = 75  # 150 px = about 300 m, for context
RING_PX = 9  # the red ring's radius, as on the contact sheets


def sample_symbols(path: Path) -> gpd.GeoDataFrame:
    """Detections on the pilot county's sheets, test block dropped, then 200 at random."""
    raw = reader.DATA / "raw"
    sym = gpd.read_parquet(path)
    fips = gpd.read_parquet(raw / "county.parquet")["geoid"].iloc[0]
    sheets = gpd.read_parquet(reader.INDEX)
    sym = sym[sym["sheet"].isin(sheets.loc[sheets["fips"] == fips, "sheet"])]
    if fips == PILOT_FIPS:
        sym = drop_test_block(sym, gpd.read_parquet(raw / "huc12.parquet"))
    sym = sym.sort_values(["sheet", "conf"], ascending=[True, False]).reset_index(drop=True)
    sample = sym.sample(min(N, len(sym)), random_state=SEED).reset_index(drop=True)
    sample.insert(0, "n", range(1, len(sample) + 1))
    return sample


def read_crop(ds: rasterio.DatasetReader, point, crs, half: int) -> np.ndarray:
    p = gpd.GeoSeries([point], crs=crs).to_crs(ds.crs).iloc[0]
    r, c = ds.index(p.x, p.y)
    win = Window(c - half, r - half, 2 * half, 2 * half)
    return ds.read([1, 2, 3], window=win, boundless=True, fill_value=255).transpose(1, 2, 0)


def page_png(img: np.ndarray) -> str:
    """The crop at full resolution as a data: URL; the page enlarges it and draws the ring."""
    buf = io.BytesIO()
    Image.fromarray(img).convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def write_html(out: Path, items: list[dict]) -> None:
    template = (Path(__file__).with_name("handcheck_template.html")).read_text()
    rings = {"close": RING_PX / HALF_PX, "wide": RING_PX / WIDE_PX}  # ring radius / half-width
    page = template.replace("/*ITEMS*/[]", json.dumps(items)).replace(
        "/*RINGS*/{}", json.dumps(rings)
    )
    (out / "handcheck.html").write_text(page)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=Path, default=reader.OUT)
    args = ap.parse_args()
    out = reader.DATA / "maps" / "handcheck"
    out.mkdir(parents=True, exist_ok=True)

    sample = sample_symbols(args.symbols)
    sheets = gpd.read_parquet(reader.INDEX).set_index("sheet")
    items: list[dict] = []
    for page in range(0, len(sample), PER_PAGE):
        fig, axes = plt.subplots(5, 5, figsize=(10, 10.6))
        for ax in axes.flat:
            ax.axis("off")
        rows = sample.iloc[page : page + PER_PAGE].itertuples()
        for ax, row in zip(axes.flat, rows, strict=False):  # last page may be short
            with rasterio.open(reader.DATA / sheets.loc[row.sheet, "path"]) as ds:
                img = read_crop(ds, row.geometry, sample.crs, HALF_PX)
                wide = read_crop(ds, row.geometry, sample.crs, WIDE_PX)
            ax.imshow(img)
            ax.add_patch(plt.Circle((HALF_PX, HALF_PX), RING_PX, fill=False, color="red", lw=1))
            ax.set_title(f"{row.n}", fontsize=11)
            items.append(
                {
                    "n": int(row.n),
                    "sheet": row.sheet,
                    "conf": round(float(row.conf), 3),
                    "x": round(row.geometry.x, 1),
                    "y": round(row.geometry.y, 1),
                    "close": page_png(img),
                    "wide": page_png(wide),
                }
            )
        fig.tight_layout()
        fig.savefig(out / f"sheet_{page // PER_PAGE + 1:02d}.png", dpi=90)
        plt.close(fig)

    csv = sample.assign(x=sample.geometry.x.round(1), y=sample.geometry.y.round(1), is_symbol="")
    csv[["n", "sheet", "conf", "x", "y", "is_symbol"]].to_csv(out / "handcheck.csv", index=False)
    write_html(out, items)
    print(f"{len(sample)} detections -> {out} (open handcheck.html)")


if __name__ == "__main__":
    main()
