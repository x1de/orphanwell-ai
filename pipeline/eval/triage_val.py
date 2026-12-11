"""Is the triage agent useful, or decoration? Score its demotions on the validation block.

    uv run --group claude python -m eval.triage_val            # top 50 val-block sites
    uv run --group claude python -m eval.triage_val --top 100

Takes the most likely detections inside the validation block (data/rank/sites.parquet),
runs the same agent with DEP records hidden (they are the labels here), and compares
its demotions with the truth: a drilled DEP well within LABEL_M. Never reads the test
block. Writes data/eval/triage_val.json.

Useful means: demoted sites are wells less often than kept ones, and precision of the
kept list beats precision before triage, without losing many real wells.
"""

import argparse
import json

import anthropic
import geopandas as gpd
from blocks import load_blocks
from common.crs import STORAGE_CRS
from lidar.chips import NOT_DRILLED
from rank.stack import LABEL_M
from triage.agent import DATA, MODEL, Context, triage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=50)
    args = ap.parse_args()

    ctx = Context(show_dep=False)
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet").to_crs(ctx.utm)
    val_area = hucs[hucs.huc12.isin(load_blocks()["val_huc12"])].union_all()
    wells = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet").to_crs(ctx.utm)
    drilled = wells[~wells.well_status.isin(NOT_DRILLED)].union_all()

    sites = gpd.read_parquet(DATA / "rank" / "sites.parquet").to_crs(ctx.utm)
    sites = sites[sites.within(val_area)].nlargest(args.top, "prob")
    sites["is_well"] = sites.distance(drilled) <= LABEL_M

    client, rows = anthropic.Anthropic(), []
    for rank, s in enumerate(sites.itertuples(), 1):
        facts = {"rank": rank, "kind": s.kind, "probability": round(float(s.prob), 3)}
        p4326 = gpd.GeoSeries([s.geometry], crs=ctx.utm).to_crs(STORAGE_CRS).iloc[0]
        v = triage(client, ctx, facts, p4326)
        rows.append({"rank": rank, "is_well": bool(s.is_well),
                     "verdict": v.verdict if v else "none",
                     "lookalike": v.lookalike if v else None,
                     "reason": v.reason if v else None})  # fmt: skip
        print(rows[-1])

    def share(rs: list[dict]) -> float | None:
        return round(sum(r["is_well"] for r in rs) / len(rs), 3) if rs else None

    kept = [r for r in rows if r["verdict"] != "demote"]
    demoted = [r for r in rows if r["verdict"] == "demote"]
    n_wells = sum(r["is_well"] for r in rows)
    out = {
        "model": MODEL,
        "n_sites": len(rows),
        "label": f"drilled DEP well within {LABEL_M} m",
        "precision_before": share(rows),
        "precision_kept": share(kept),
        "well_share_demoted": share(demoted),
        "n_demoted": len(demoted),
        "wells_wrongly_demoted": sum(r["is_well"] for r in demoted),
        "wells_total": n_wells,
        "sites": rows,
    }
    (DATA / "eval").mkdir(exist_ok=True)
    (DATA / "eval" / "triage_val.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "sites"})


if __name__ == "__main__":
    main()
