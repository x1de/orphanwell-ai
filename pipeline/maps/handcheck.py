"""Hand-check sample: 200 random map-reader detections to label by eye (#17).

    python -m maps.handcheck                     # U-Net symbols
    python -m maps.handcheck --symbols ../data/maps/symbols_hough.parquet

Draws the sample from outside the test block, so the fine-tune decision never sees it.
Detections 1-100 are Soham's, 101-200 Rishi's. Writes to data/maps/handcheck/:
  sheet_01.png ... sheet_08.png   5 x 5 numbered crops, 100 m across, detection at the
                                  centre of the red ring
  handcheck.csv                   n, sheet, conf, x, y (county UTM), is_symbol (empty)
Fill is_symbol with y (an oil or gas well symbol) or n (anything else). eval.maps
reports precision from the filled file. Plan: fine-tune if more than 10% are n.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib
import rasterio
from rasterio.windows import Window

from maps import reader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N, PER_PAGE, SEED = 200, 25, 0
HALF_PX = 25  # 50 px = about 100 m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=Path, default=reader.OUT)
    args = ap.parse_args()
    out = reader.DATA / "maps" / "handcheck"
    out.mkdir(parents=True, exist_ok=True)

    matched = args.symbols.with_name(f"{args.symbols.stem}_match.parquet")
    if not matched.exists():  # maps.match drops the test block, so sample from its output
        raise SystemExit(f"run python -m maps.match --symbols {args.symbols} first")
    sym = gpd.read_parquet(matched)
    sample = sym.sample(min(N, len(sym)), random_state=SEED).reset_index(drop=True)
    sample.insert(0, "n", range(1, len(sample) + 1))

    sheets = gpd.read_parquet(reader.INDEX).set_index("sheet")
    for page in range(0, len(sample), PER_PAGE):
        fig, axes = plt.subplots(5, 5, figsize=(10, 10.6))
        for ax in axes.flat:
            ax.axis("off")
        rows = sample.iloc[page : page + PER_PAGE].itertuples()
        for ax, row in zip(axes.flat, rows, strict=False):  # last page may be short
            with rasterio.open(reader.DATA / sheets.loc[row.sheet, "path"]) as ds:
                p = gpd.GeoSeries([row.geometry], crs=sample.crs).to_crs(ds.crs).iloc[0]
                r, c = ds.index(p.x, p.y)
                win = Window(c - HALF_PX, r - HALF_PX, 2 * HALF_PX, 2 * HALF_PX)
                img = ds.read([1, 2, 3], window=win, boundless=True, fill_value=255)
            ax.imshow(img.transpose(1, 2, 0))
            ax.add_patch(plt.Circle((HALF_PX, HALF_PX), 9, fill=False, color="red", lw=1))
            ax.set_title(f"{row.n}", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"sheet_{page // PER_PAGE + 1:02d}.png", dpi=90)
        plt.close(fig)

    csv = sample.assign(x=sample.geometry.x.round(1), y=sample.geometry.y.round(1), is_symbol="")
    csv[["n", "sheet", "conf", "x", "y", "is_symbol"]].to_csv(out / "handcheck.csv", index=False)
    print(f"{len(sample)} detections -> {out}")


if __name__ == "__main__":
    main()
