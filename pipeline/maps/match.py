"""Registry match: which map symbols are wells DEP already knows, and the cutoff that decides.

    python -m maps.match                                  # U-Net symbols, Warren
    python -m maps.match --symbols ../data/maps/symbols_hough.parquet
    python -m maps.match --raw ../data/raw_42031          # Clarion (mining check only)

1. Spud-date filter. A symbol on an edition of year Y can match only a DEP well drilled
   in or before Y (spud date, else permit date; a well with neither stays eligible).
   Wells DEP lists as never drilled are left out.
2. Clear matches. A symbol and a well that are each other's nearest within 300 m.
   Their distances show how far DEP's coordinates sit from the printed symbol, plus a
   flat tail of chance pairs (a symbol with no DEP well still has a nearest one).
3. Background. The same symbols moved 0.5-1.5 km in random directions, 20 times, give
   the chance-pair distances; subtracting them leaves the true matches.
4. Cutoff = the distance holding 95% of the true matches, rounded up to 10 m, never
   below 50 m. A symbol with an eligible well inside it is a known well; the rest are
   candidates. Without step 3 the tail pushes the cutoff to about 260 m (ADR 0006).

Symbols and wells in the test block are dropped first, so no test label is read here.

Writes, next to the symbols file (for symbols.parquet: symbols_match.parquet, ...; outside
Warren the county FIPS joins the name, e.g. symbols_42031_cutoff.json):
  *_match.parquet    symbols with well_id, dist_m, clear, matched
  *_cutoff.json      cutoff and the shares matched at 50, 100 and 150 m; rank.stack reads
                     symbols_cutoff.json (the U-Net run)
  *_distances.png    histogram of clear-match distances
With AML layers in the raw folder it also reports symbols in or near mapped mine
features, which the ranker flags (the Clarion check, ADR 0006).
"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from blocks import load_blocks
from common.crs import STORAGE_CRS, local_utm
from lidar.chips import NOT_DRILLED
from split import assign_split

from maps import reader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PILOT_FIPS = "42123"  # the county blocks.json splits
CLEAR_MAX_M = 300
QUANTILE, ROUND_M, MIN_CUTOFF_M = 0.95, 10, 50
NULL_DRAWS, NULL_SHIFT_M, SEED = 20, (500, 1500), 0
REPORT_M = (50, 100, 150)
AML_POINT_M = 100  # same reach as rank.ranker


def nearest_well(symbols: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return symbols (EPSG:4326) with the nearest well's `well_id` and `dist_m`."""
    utm = local_utm(wells)
    joined = gpd.sjoin_nearest(
        symbols.to_crs(utm),
        wells[["well_id", "geometry"]].to_crs(utm),
        how="left",
        distance_col="dist_m",
    ).drop(columns="index_right")
    return joined.to_crs(STORAGE_CRS)


def eligible(wells: gpd.GeoDataFrame, year: int) -> gpd.GeoDataFrame:
    """Drilled wells that could be on an edition of `year`."""
    drilled = wells["spud_date"].fillna(wells["permit_date"])
    ok = ~wells["well_status"].isin(NOT_DRILLED) & (drilled.isna() | (drilled.dt.year <= year))
    return wells[ok]


def match_sheet(sym: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Nearest well and distance per symbol, and whether the pair is a clear match.
    Both inputs in the same metric CRS; `sym` must have a unique index."""
    w = wells[["well_id", "geometry"]]
    fwd = gpd.sjoin_nearest(sym, w, how="left", distance_col="dist_m")
    fwd = fwd[~fwd.index.duplicated()].drop(columns="index_right")  # equal-distance ties
    back = gpd.sjoin_nearest(w, sym[["geometry"]], max_distance=CLEAR_MAX_M)
    back = back[~back.index.duplicated()]
    nearest_sym = pd.Series(back["index_right"].to_numpy(), index=back["well_id"].to_numpy())
    nearest_sym = nearest_sym[~nearest_sym.index.duplicated()]
    fwd["clear"] = (fwd["dist_m"] <= CLEAR_MAX_M) & (fwd["well_id"].map(nearest_sym) == fwd.index)
    return fwd


def match_all(sym: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    parts = [match_sheet(g, eligible(wells, year)) for year, g in sym.groupby("year")]
    return gpd.GeoDataFrame(pd.concat(parts).sort_index(), geometry="geometry", crs=sym.crs)


def null_distances(sym: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> pd.Series:
    """Clear-match distances of the symbols moved at random, all NULL_DRAWS draws."""
    rng, out = np.random.default_rng(SEED), []
    for _ in range(NULL_DRAWS):
        a = rng.uniform(0, 2 * np.pi, len(sym))
        r = rng.uniform(*NULL_SHIFT_M, len(sym))
        x, y = sym.geometry.x + r * np.cos(a), sym.geometry.y + r * np.sin(a)
        m = match_all(sym.set_geometry(gpd.points_from_xy(x, y), crs=sym.crs), wells)
        out.append(m.loc[m["clear"], "dist_m"])
    return pd.concat(out)


def measure_cutoff(clear_m: pd.Series, null_m: pd.Series, draws: int = NULL_DRAWS) -> int:
    """Distance holding QUANTILE of the true matches: clear-match counts minus the mean
    chance-pair counts, per ROUND_M bin, accumulated."""
    bins = np.arange(0, CLEAR_MAX_M + ROUND_M, ROUND_M)
    excess = np.histogram(clear_m, bins)[0] - np.histogram(null_m, bins)[0] / draws
    cum = np.cumsum(excess)
    if cum.max() <= 0:
        raise SystemExit("no matches above chance: check the symbols and the wells' county")
    first = int(np.argmax(cum >= QUANTILE * cum.max()))
    return max(MIN_CUTOFF_M, int(bins[first + 1]))


def drop_test_block(gdf: gpd.GeoDataFrame, hucs: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    b = load_blocks()
    split = assign_split(gdf, hucs, set(b["test_huc12"]), set(b["val_huc12"]), b["buffer_m"])
    return gdf[(split["split"] != "test").to_numpy()]


def mining_report(m: gpd.GeoDataFrame, raw: Path) -> dict:
    poly, pts = (gpd.read_parquet(raw / f"aml_{k}.parquet") for k in ("polygons", "points"))
    near = m.intersects(poly.to_crs(m.crs).union_all()) if len(poly) else False
    if len(pts):
        near = near | (m.distance(pts.to_crs(m.crs).union_all()) <= AML_POINT_M)
    near = pd.Series(near, index=m.index)
    return {
        "symbols_near_mine_features": int(near.sum()),
        "unmatched_near_mine_features": int((near & ~m["matched"]).sum()),
    }


def plot(clear: pd.Series, null: pd.Series, cutoff: int, title: str, path: Path) -> None:
    bins = np.arange(0, CLEAR_MAX_M + ROUND_M, ROUND_M)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(clear, bins=bins, color="#5b7a99", label="clear matches")
    w = np.full(len(null), 1 / NULL_DRAWS)
    ax.hist(null, bins=bins, weights=w, histtype="step", color="k", lw=1.5, label="by chance")
    for d in REPORT_M:
        ax.axvline(d, color="grey", ls=":", lw=1)
    ax.axvline(cutoff, color="#c0392b", lw=2, label=f"cutoff {cutoff} m")
    ax.set(xlabel="symbol to DEP well (m)", ylabel="pairs per 10 m", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=Path, default=reader.OUT)
    ap.add_argument("--raw", type=Path, default=reader.DATA / "raw")
    args = ap.parse_args()

    fips = gpd.read_parquet(args.raw / "county.parquet")["geoid"].iloc[0]
    wells = gpd.read_parquet(args.raw / "dep_wells.parquet")
    utm = local_utm(wells)
    sheets = gpd.read_parquet(reader.INDEX)
    sym = gpd.read_parquet(args.symbols)
    sym = sym[sym["sheet"].isin(sheets.loc[sheets["fips"] == fips, "sheet"])]
    if fips == PILOT_FIPS:
        hucs = gpd.read_parquet(args.raw / "huc12.parquet")
        sym, wells = drop_test_block(sym, hucs), drop_test_block(wells, hucs)
    sym, wells = sym.to_crs(utm).reset_index(drop=True), wells.to_crs(utm)

    m = match_all(sym, wells)
    clear, null = m.loc[m["clear"], "dist_m"], null_distances(sym, wells)
    cutoff = measure_cutoff(clear, null)
    m["matched"] = m["dist_m"] <= cutoff

    stem = args.symbols.stem + ("" if fips == PILOT_FIPS else f"_{fips}")
    report = {
        "symbols": args.symbols.name,
        "fips": fips,
        "cutoff_m": cutoff,
        "rule": f"{QUANTILE:.0%} of matches above chance, up to {ROUND_M} m, min {MIN_CUTOFF_M}",
        "n_symbols": len(m),
        "n_clear": len(clear),
        "clear_p95_m_without_background": round(float(np.quantile(clear, QUANTILE)), 1),
        "share_matched_at_m": {d: round(float((m["dist_m"] <= d).mean()), 3) for d in REPORT_M},
        "test_block": "excluded" if fips == PILOT_FIPS else "none in this county",
    }
    if (args.raw / "aml_points.parquet").exists():
        report |= mining_report(m, args.raw)
    out = args.symbols.parent
    m.to_parquet(out / f"{stem}_match.parquet")
    (out / f"{stem}_cutoff.json").write_text(json.dumps(report, indent=1))
    plot(clear, null, cutoff, f"{stem}: {len(clear)} clear matches", out / f"{stem}_distances.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
