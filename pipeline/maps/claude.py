"""Claude vision baseline: ask Claude to point at well symbols on the test-block tiles.

    uv run --group claude python -m maps.claude submit --dry-run   # count tiles and tokens
    uv run --group claude python -m maps.claude submit             # send one Message Batch
    uv run --group claude python -m maps.claude collect            # wait, parse, write

Needs ANTHROPIC_API_KEY exported in the shell (keep it in the git-ignored .env). Uses
the Message Batches API: half price, results within 24 h, usually within an hour.
Warren's test block is about 3,100 tiles, 2 M input tokens, 3 batches.

Same tiles as the U-Net: 256 px, step 231, on every sheet, kept where the tile touches
the test block (tiles are imagery, not labels). Each tile goes up 2x to 512 px so a
symbol is about 20 px wide. Claude returns pixel centres with a 0-1 confidence; a point
is kept only in the tile's own part of the overlap (reader.keep_range), so a symbol on
a seam counts once. Output data/maps/symbols_claude.parquet, same columns as the other
readers (area_px = 0: Claude gives points, not blobs). eval.maps scores it like the
U-Net, on the test block only.
"""

import argparse
import base64
import io
import json
import os
import re
import time

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from blocks import load_blocks
from rasterio.transform import xy
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from shapely.geometry import box

from maps import reader

MODEL = "claude-sonnet-5-5"
WORK = reader.DATA / "maps" / "claude"
OUT = reader.DATA / "maps" / "symbols_claude.parquet"
SCALE = 2
BATCH_MB = 200  # the API takes up to 256 MB per batch
PROMPT = """This is a 512 x 512 px crop of a 1:24,000 USGS topographic map, scanned and \
enlarged 2x. Find every oil or gas well symbol: a small OPEN circle about 16-24 px \
across with a thin ring and an empty centre, black or purple, often with no label.

Do not mark: letters or digits (o, O, 0, 6, 8, 9, e), filled dots, squares (buildings), \
benchmarks (X or triangle), contour lines or road ends.

Reply with JSON only: {"wells": [[x, y, confidence], ...]} where x, y are the pixel \
centre (x right, y down) and confidence is 0-1. Reply {"wells": []} if there are none."""


def tiles() -> pd.DataFrame:
    """Every tile touching the test block: sheet, window offsets, tile row/col index."""
    sheets = gpd.read_parquet(reader.INDEX)
    hucs = gpd.read_parquet(reader.DATA / "raw" / "huc12.parquet").to_crs(sheets.crs)
    test = hucs[hucs.huc12.isin(load_blocks()["test_huc12"])].union_all()
    rows = []
    for s in sheets[sheets.intersects(test)].itertuples():
        with rasterio.open(reader.DATA / s.path) as ds:
            bounds = transform_bounds(sheets.crs, ds.crs, *s.geometry.bounds)
            win = from_bounds(*bounds, ds.transform).round_offsets().round_lengths()
            area = gpd.GeoSeries([test.intersection(s.geometry)], crs=sheets.crs).to_crs(ds.crs)
            r_starts, c_starts = reader.tile_starts(win.height), reader.tile_starts(win.width)
            for i, r in enumerate(r_starts):
                for j, c in enumerate(c_starts):
                    r0, c0 = win.row_off + r, win.col_off + c
                    x0, y0 = ds.transform * (c0, r0)
                    x1, y1 = ds.transform * (c0 + reader.TILE, r0 + reader.TILE)
                    if area.intersects(box(x0, y1, x1, y0)).iloc[0]:
                        rows.append((s.sheet, s.edition, s.year, s.path, r0, c0, i, len(r_starts),
                                     j, len(c_starts)))  # fmt: skip
    cols = ["sheet", "edition", "year", "path", "row0", "col0", "i", "ni", "j", "nj"]
    return pd.DataFrame(rows, columns=cols)


def tile_png(path: str, row0: int, col0: int) -> str:
    with rasterio.open(reader.DATA / path) as ds:
        win = rasterio.windows.Window(col0, row0, reader.TILE, reader.TILE)
        img = ds.read([1, 2, 3], window=win, boundless=True, fill_value=255).transpose(1, 2, 0)
    buf = io.BytesIO()
    plt.imsave(buf, img.repeat(SCALE, 0).repeat(SCALE, 1), format="png")
    return base64.standard_b64encode(buf.getvalue()).decode()


def request(custom_id: str, png: str) -> dict:
    image = {"type": "base64", "media_type": "image/png", "data": png}
    return {
        "custom_id": custom_id,
        "params": {
            "model": MODEL,
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": image},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
        },
    }


def parse(text: str) -> list[tuple[float, float, float]]:
    found = re.search(r"\{.*\}", text, re.S)
    try:
        wells = json.loads(found.group(0))["wells"] if found else []
        return [(float(w[0]), float(w[1]), float(w[2]) if len(w) > 2 else 1.0) for w in wells]
    except (ValueError, KeyError, TypeError, IndexError):
        return []


def submit(dry_run: bool) -> None:
    import anthropic

    t = tiles()
    mb = np.mean([len(tile_png(r.path, r.row0, r.col0)) for r in t.head(10).itertuples()]) / 1e6
    print(f"{len(t)} tiles on {t.sheet.nunique()} sheets, about {len(t) * 650:,} input tokens,")
    print(f"{len(t) * mb:.0f} MB of requests in {-(-len(t) * mb // BATCH_MB):.0f} batch(es)")
    if dry_run:
        return
    WORK.mkdir(parents=True, exist_ok=True)
    t.to_parquet(WORK / "tiles.parquet")
    client, ids, reqs, size = anthropic.Anthropic(), [], [], 0
    for k, r in t.iterrows():
        reqs.append(request(f"t{k}", tile_png(r.path, r.row0, r.col0)))
        size += len(reqs[-1]["params"]["messages"][0]["content"][0]["source"]["data"])
        if size > BATCH_MB * 1e6 or k == t.index[-1]:
            ids.append(client.messages.batches.create(requests=reqs).id)
            reqs, size = [], 0
    (WORK / "batch.json").write_text(json.dumps({"ids": ids, "model": MODEL}))
    print(f"batches {ids} submitted")


def collect() -> None:
    import anthropic

    client = anthropic.Anthropic()
    ids = json.loads((WORK / "batch.json").read_text())["ids"]
    for batch_id in ids:
        while (b := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
            print(f"{batch_id} {b.processing_status}: {b.request_counts}")
            time.sleep(60)
    t = pd.read_parquet(WORK / "tiles.parquet")
    pts, failed = [], 0
    results = (res for batch_id in ids for res in client.messages.batches.results(batch_id))
    for res in results:
        if res.result.type != "succeeded":
            failed += 1
            continue
        r = t.loc[int(res.custom_id[1:])]
        text = "".join(c.text for c in res.result.message.content if c.type == "text")
        r_lo, r_hi = reader.keep_range(r.i, r.ni)
        c_lo, c_hi = reader.keep_range(r.j, r.nj)
        for x, y, conf in parse(text):
            col, row = x / SCALE, y / SCALE
            if r_lo <= row < r_hi and c_lo <= col < c_hi:
                pts.append((r.sheet, r.edition, r.year, r.path, r.row0 + row, r.col0 + col, conf))
    df = pd.DataFrame(pts, columns=["sheet", "edition", "year", "path", "row", "col", "conf"])
    if df.empty:
        raise SystemExit(f"no symbols parsed from {len(t)} tiles ({failed} failed)")
    sheets = gpd.read_parquet(reader.INDEX)
    out = []
    for path, g in df.groupby("path"):
        with rasterio.open(reader.DATA / path) as ds:
            xs, ys = xy(ds.transform, g.row.to_numpy(), g.col.to_numpy())
            out.append(gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(xs, ys), crs=ds.crs)
                       .to_crs(sheets.crs))  # fmt: skip
    sym = gpd.GeoDataFrame(pd.concat(out, ignore_index=True), crs=sheets.crs)
    foot = gpd.GeoSeries(sym.sheet.map(sheets.set_index("sheet").geometry), crs=sheets.crs)
    sym = sym[sym.within(foot)]
    sym = sym.assign(area_px=0, conf=sym.conf.clip(0, 1))
    sym[["sheet", "edition", "year", "conf", "area_px", "geometry"]].to_parquet(OUT)
    print(f"{len(sym)} symbols from {len(t)} tiles ({failed} failed) -> {OUT.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["submit", "collect"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if "ANTHROPIC_API_KEY" not in os.environ and not args.dry_run:
        raise SystemExit("export ANTHROPIC_API_KEY first")
    submit(args.dry_run) if args.step == "submit" else collect()


if __name__ == "__main__":
    main()
