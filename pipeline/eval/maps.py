"""Map-reader metrics on the held-out test block. Lives in eval/ because it reads
test-block labels; the readers and the cutoff never see them.

    uv run python -m eval.maps        # after maps.reader (Colab), maps.hough and maps.match

For each reader output present, inside the test block, with the cutoff that maps.match
measured outside it:
  map_recall      of DEP wells drilled in or before a sheet's year and inside its
                  footprint, the share with a symbol on that sheet within the cutoff
                  (counted per well and edition)
  matched_share   symbols with such a well within the cutoff: a lower bound on precision,
                  since an unmatched symbol may be an undocumented well
  loc_err_median  median distance of clear matches (the median, because chance pairs
                  make a flat tail out to 300 m)
Hand-check precision (data/maps/handcheck/handcheck.csv, labelled outside the test block)
is added when the file is filled. Writes data/eval/maps.json.
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from blocks import load_blocks
from maps.match import eligible, match_sheet

DATA = Path(__file__).resolve().parents[2] / "data"
READERS = {
    "unet": "symbols.parquet",
    "hough": "symbols_hough.parquet",
    "claude": "symbols_claude.parquet",
}


def reader_metrics(sym, wells, sheets, test_area, cutoff: float) -> dict:
    sym = sym[sym.within(test_area)].reset_index(drop=True)
    pairs, matches = [], []
    for s in sheets.itertuples():
        on = sym[sym.sheet == s.sheet]
        well = eligible(wells, s.year)
        well = well[well.within(s.geometry.intersection(test_area))]
        if len(well):
            d = well.distance(on.union_all()) if len(on) else pd.Series(np.inf, well.index)
            pairs.append(d <= cutoff)
        if len(on):
            matches.append(match_sheet(on, eligible(wells, s.year)))
    hit = pd.concat(pairs) if pairs else pd.Series(dtype=bool)
    m = pd.concat(matches) if matches else pd.DataFrame(columns=["dist_m", "clear"])
    clear = m.loc[m["clear"].astype(bool), "dist_m"]
    return {
        "n_symbols": len(m),
        "n_well_editions": len(hit),
        "map_recall": round(float(hit.mean()), 3) if len(hit) else None,
        "matched_share": round(float((m["dist_m"] <= cutoff).mean()), 3) if len(m) else None,
        "n_clear": len(clear),
        "loc_err_median_m": round(float(clear.median()), 1) if len(clear) else None,
    }


def handcheck_precision(path: Path) -> dict | None:
    if not path.exists():
        return None
    lab = pd.read_csv(path, dtype={"is_symbol": str})["is_symbol"].str.strip().str.lower()
    lab = lab[lab.isin(["y", "n"])]
    if lab.empty:
        return None
    return {"n_labelled": len(lab), "precision": round(float((lab == "y").mean()), 3)}


def main() -> None:
    maps = DATA / "maps"
    cutoff = json.loads((maps / "symbols_cutoff.json").read_text())["cutoff_m"]
    wells = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet")
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet").to_crs(wells.crs)
    test_area = hucs[hucs.huc12.isin(load_blocks()["test_huc12"])].union_all()
    sheets = gpd.read_parquet(maps / "sheets.parquet").to_crs(wells.crs)
    sheets = sheets[sheets.intersects(test_area)]

    out = {"cutoff_m": cutoff, "test_sheets": sorted(sheets.sheet), "readers": {}}
    for name, file in READERS.items():
        if (maps / file).exists():
            sym = gpd.read_parquet(maps / file).to_crs(wells.crs)
            out["readers"][name] = reader_metrics(sym, wells, sheets, test_area, cutoff)
    out["handcheck"] = handcheck_precision(maps / "handcheck" / "handcheck.csv")

    (DATA / "eval").mkdir(exist_ok=True)
    (DATA / "eval" / "maps.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
