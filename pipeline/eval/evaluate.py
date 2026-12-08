"""The evaluation: every metric in the plan's Evaluation table that this side owns, on
the held-out test block. The only module allowed to read test-block labels.

    uv run python -m eval.evaluate        # once, Tue Dec 8 4 PM, after the final scan
    uv run python -m eval.evaluate --again   # only to re-render, never to tune

Needs data/lidar/{heat/,baseline.pkl}, data/rank/sites.parquet, data/out/
candidates.geojson and data/raw/. Writes data/eval/metrics.json and figures.
Map-reader metrics (symbol precision, map recall, readers compared, location error)
are in eval/maps.py.
"""

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path

import download
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import torch
from blocks import load_blocks
from common.crs import local_utm
from lidar.chips import NOT_DRILLED
from lidar.metrics import baseline_heatmap, find_peaks, ranked_hits
from lidar.pad import pad_candidates
from lidar.verify import BUILDING_FACTOR, Verifier, near_buildings, score_candidates
from rank.ranker import AML_POINT_M, MIN_PROB
from rank.stack import LABEL_M, logit
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "eval"
EJ_AREAS = "https://imagery.pasda.psu.edu/arcgis/rest/services/pasda/DEP/MapServer/12"
TOP_K = 100
WIN = 1024
HALO = 32  # > the baseline's widest filter (LoG at sigma 5 reaches ~20 px)
REVEAL, DRAWS, TOP_PRECISION = 20, 20, 50  # simulated feedback
LIDAR_FOUND = 0.5
RADII_M = (30, 50)  # DEP coordinates are off by up to ~75 m (Boutot et al. 2026); ADR 0007


def pr_summary(hits: np.ndarray, n_true: int) -> dict:
    tp = np.cumsum(hits)
    precision, recall = tp / np.arange(1, len(tp) + 1), tp / max(n_true, 1)
    k = min(TOP_K, len(hits))
    return {
        "pr_auc": float(np.sum(np.diff(np.concatenate([[0], recall])) * precision)),
        f"precision_top{TOP_K}": float(hits[:k].mean()) if k else 0.0,
        f"recall_top{TOP_K}": float(hits[:k].sum() / max(n_true, 1)),
        "n_peaks": int(len(hits)),
        "n_wells": int(n_true),
        "_curve": (recall, precision),
    }


def lidar_detector(area, wells: gpd.GeoDataFrame) -> dict:
    """Two-stage detector vs U-Net vs logistic baseline over the whole test block.
    Each well location counts once (DEP stacks records on placeholder points). Scored at
    15 m (top level) and at RADII_M, each with chance = share of the block within r m of
    a well, which is the precision random points would get."""
    baseline = pickle.loads((DATA / "lidar" / "baseline.pkl").read_bytes())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    verifier = Verifier(None).to(device)
    verifier.load_state_dict(torch.load(DATA / "lidar" / "verifier.pt", map_location=device))
    peaks = {"two_stage": [], "unet": [], "baseline": []}
    truths, near, n_px = [], {r: 0 for r in (15, *RADII_M)}, 0
    for heat_path in sorted((DATA / "lidar" / "heat").glob("*.tif")):
        chan_path = DATA / "dem" / "channels" / heat_path.name
        with rasterio.open(heat_path) as hs, rasterio.open(chan_path) as cs:
            block = gpd.GeoSeries([area], crs=wells.crs).to_crs(hs.crs)
            if not block.iloc[0].intersects(box(*hs.bounds)):
                continue
            win = (
                from_bounds(*block.total_bounds, hs.transform)
                .intersection(Window(0, 0, hs.width, hs.height))
                .round_offsets()
                .round_lengths()
            )
            t = hs.window_transform(win)
            inside = ~geometry_mask(block, (win.height, win.width), t)
            heat = hs.read(1, window=win).astype(np.float32) / 255
            peaks["unet"].append(find_peaks(np.where(inside, heat, 0)))

            base = np.zeros_like(heat)
            for r in range(0, win.height, WIN):
                for c in range(0, win.width, WIN):
                    h_, w_ = min(WIN, win.height - r), min(WIN, win.width - c)
                    # read a halo so the baseline's filters don't see fake block edges
                    w = Window(win.col_off + c - HALO, win.row_off + r - HALO,
                               w_ + 2 * HALO, h_ + 2 * HALO)  # fmt: skip
                    x = cs.read(window=w, boundless=True, fill_value=0)
                    tile = baseline_heatmap(baseline, x)
                    base[r : r + h_, c : c + w_] = tile[HALO : HALO + h_, HALO : HALO + w_]
            base[cs.read(1, window=win) == 0] = 0
            peaks["baseline"].append(find_peaks(np.where(inside, base, 0)))

            halo = Window(win.col_off - HALO, win.row_off - HALO,
                          win.width + 2 * HALO, win.height + 2 * HALO)  # fmt: skip
            x = cs.read(window=halo, boundless=True, fill_value=0)
            cand = pad_candidates(x)[:, :2]
            rc = cand.astype(int) - HALO
            ok = (rc >= 0).all(1) & (rc[:, 0] < win.height) & (rc[:, 1] < win.width)
            rc, cand = rc[ok], cand[ok]
            ci = cand.astype(int)
            keep = inside[rc[:, 0], rc[:, 1]] & (x[0][ci[:, 0], ci[:, 1]] > 0)
            cand, rc = cand[keep], rc[keep]  # in the block and not on nodata
            prob = score_candidates(verifier, x, cand, device)
            xs, ys = rasterio.transform.xy(t, rc[:, 0], rc[:, 1])
            prob[near_buildings(np.asarray(xs), np.asarray(ys), hs.crs)] *= BUILDING_FACTOR
            order = np.argsort(-prob)
            peaks["two_stage"].append(np.column_stack([rc, prob]).astype(np.float32)[order])

            w_utm = wells.to_crs(hs.crs)
            rows, cols = rasterio.transform.rowcol(t, w_utm.geometry.x, w_utm.geometry.y)
            rc = np.column_stack([rows, cols]).astype(np.float32).reshape(-1, 2)
            h, w = win.height, win.width
            rc = rc[(rc[:, 0] >= 0) & (rc[:, 0] < h) & (rc[:, 1] >= 0) & (rc[:, 1] < w)]
            rc = np.unique(rc[inside[rc[:, 0].astype(int), rc[:, 1].astype(int)]], axis=0)
            truths.append(rc)
            well_px = np.ones((h, w), bool)
            well_px[rc[:, 0].astype(int), rc[:, 1].astype(int)] = False
            dist = distance_transform_edt(well_px) if len(rc) else np.full((h, w), np.inf)
            n_px += int(inside.sum())
            for r in near:
                near[r] += int((inside & (dist <= r)).sum())
    chance = {f"{r}m": near[r] / max(n_px, 1) for r in near}
    out = {}
    for k, v in peaks.items():
        out[k] = pr_summary(*ranked_hits(v, truths)) | {"chance_15m": chance["15m"]}
        for r in RADII_M:
            s = pr_summary(*ranked_hits(v, truths, r))
            out[k][f"at_{r}m"] = {m: s[m] for m in s if not m.startswith("_")} | {
                "chance": chance[f"{r}m"]
            }
    return out


def stacker_on_test(sites: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> dict:
    y = (sites.distance(wells.union_all()) <= LABEL_M).to_numpy()
    scores = {"stacker": sites.prob, "lidar_only": sites.lidar_prob, "map_only": sites.map_conf}
    frac, pred = calibration_curve(y, sites.prob, n_bins=10, strategy="quantile")

    def found_by(s: gpd.GeoDataFrame) -> np.ndarray:
        return (
            (wells.distance(s.union_all()) <= LABEL_M).to_numpy()
            if len(s)
            else np.zeros(len(wells), bool)
        )

    by_map = found_by(sites[sites.has_map > 0])
    by_lidar = found_by(sites[sites.lidar_prob >= LIDAR_FOUND])
    return {
        "n_sites": int(len(sites)),
        "positive_rate": float(y.mean()),
        "average_precision": {k: float(average_precision_score(y, v)) for k, v in scores.items()},
        "brier": float(brier_score_loss(y, sites.prob)),
        "_reliability": (pred, frac),
        "wells_found": {
            "map_only": int((by_map & ~by_lidar).sum()),
            "lidar_only": int((~by_map & by_lidar).sum()),
            "both": int((by_map & by_lidar).sum()),
            "neither": int((~by_map & ~by_lidar).sum()),
        },
    }


def feedback_effect(sites: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> dict:
    """Reveal REVEAL test sites, refit the head as api/app/refit.py does, and compare
    precision of the top TOP_PRECISION unrevealed sites before and after."""
    s = sites[sites.vector.notna()].reset_index(drop=True)
    y = (s.distance(wells.union_all()) <= LABEL_M).to_numpy()
    X = np.column_stack([logit(s.prob.to_numpy()), s.lidar_logit, s.map_conf, s.n_editions,
                         s.has_map, np.stack(s.vector.to_numpy())])  # fmt: skip
    rng = np.random.default_rng(0)
    before, after = [], []
    for _ in range(DRAWS):
        shown = rng.choice(len(s), REVEAL, replace=False)
        if y[shown].min() == y[shown].max():
            continue
        head = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                                  max_iter=1000))  # fmt: skip
        head.fit(X[shown], y[shown])
        w = REVEAL / (REVEAL + 20)
        new = w * head.predict_proba(X)[:, 1] + (1 - w) * s.prob.to_numpy()
        rest = np.setdiff1d(np.arange(len(s)), shown)
        for scores, out in ((s.prob.to_numpy(), before), (new, after)):
            top = rest[np.argsort(-scores[rest])[:TOP_PRECISION]]
            out.append(y[top].mean())
    return {
        "draws": len(before),
        f"precision_top{TOP_PRECISION}_before": float(np.mean(before)) if before else None,
        f"precision_top{TOP_PRECISION}_after": float(np.mean(after)) if after else None,
        "change_sd": float(np.std(np.array(after) - np.array(before))) if before else None,
    }


def candidate_counts(sites, drilled, aml_poly, aml_pts) -> dict:
    s = sites[sites.prob >= MIN_PROB]
    d = s.distance(drilled.union_all())
    mined = s.intersects(aml_poly.union_all()) if len(aml_poly) else np.zeros(len(s), bool)
    if len(aml_pts):
        mined |= s.distance(aml_pts.union_all()) <= AML_POINT_M
    return {
        f"beyond_{m}m": {"all": int((d > m).sum()), "not_mined": int(((d > m) & ~mined).sum())}
        for m in (50, 100, 150)
    }


def exposure_and_fairness(utm, county_area) -> dict:
    fc = json.loads((DATA / "out" / "candidates.geojson").read_text())
    c = gpd.GeoDataFrame.from_features(fc["features"], crs=4326).to_crs(utm)
    exp = {}
    for kind, g in c.groupby("kind"):
        exp[kind] = {
            "total": int(len(g)),
            "within_61m_water_well": int((g.dist_water_well_m <= 61).sum()),
            "within_61m_building": int((g.dist_building_m <= 61).sum()),
            "within_30m_stream": int((g.dist_stream_m <= 30).sum()),
        }
    w, s, e, n = gpd.GeoSeries([county_area], crs=utm).to_crs(4326).total_bounds
    box_query = {"geometry": f"{w},{s},{e},{n}", "geometryType": "esriGeometryEnvelope",
                 "inSR": 4326}  # fmt: skip
    ej = download.arcgis_layer(EJ_AREAS, ["GEOID", "EJAREA"], **box_query).to_crs(utm)
    ej = ej[ej.ejarea.astype(str).str.upper().str.startswith("Y")]
    in_ej = c.intersects(ej.union_all()) if len(ej) else np.zeros(len(c), bool)
    top = c.sort_values("rank").head(TOP_PRECISION).index
    return {
        "exposure": exp,
        "fairness": {
            "ej_block_groups_in_county_box": int(len(ej)),
            f"share_top{TOP_PRECISION}_in_ej": float(np.asarray(in_ej)[top].mean()),
            "share_all_in_ej": float(np.mean(in_ej)),
        },
    }


def figures(lidar: dict, stack: dict) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, label in (("two_stage", "Pad filter + verifier"), ("unet", "LiDAR U-Net"),
                        ("baseline", "Terrain features + logistic")):  # fmt: skip
        r, p = lidar[name]["_curve"]
        ax.plot(r, p, label=f"{label} (PR-AUC {lidar[name]['pr_auc']:.2f})")
    ax.set(xlabel="Recall of test-block DEP wells", ylabel="Precision",
           title="Finding known wells in unseen terrain")  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_lidar_pr.png", dpi=200)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    pred, frac = stack["_reliability"]
    ax.plot([0, 1], [0, 1], ls="--", c="grey", label="Perfectly calibrated")
    ax.plot(pred, frac, marker="o", label=f"Stacker (Brier {stack['brier']:.3f})")
    ax.set(xlabel="Predicted probability", ylabel="Share that is a DEP well",
           title="Calibration on the test block")  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_calibration.png", dpi=200)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--again", action="store_true", help="overwrite an earlier test run")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "metrics.json").exists() and not args.again:
        raise SystemExit("The test block was already scored; see data/eval/metrics.json")

    raw = DATA / "raw"
    county = gpd.read_parquet(raw / "county.parquet")
    utm = local_utm(county)
    hucs = gpd.read_parquet(raw / "huc12.parquet").to_crs(utm)
    area = hucs[hucs.huc12.isin(load_blocks()["test_huc12"])].union_all()
    wells = gpd.read_parquet(raw / "dep_wells.parquet").to_crs(utm)
    drilled = wells[~wells.well_status.isin(NOT_DRILLED)]
    test_wells = drilled[drilled.within(area)]
    sites = gpd.read_parquet(DATA / "rank" / "sites.parquet").to_crs(utm)

    lidar = lidar_detector(area, test_wells)
    stack = stacker_on_test(sites[sites.within(area)], test_wells)
    metrics = {
        "run_at": datetime.now().isoformat(timespec="minutes"),
        "lidar_detector": lidar,
        "stacker": stack,
        "feedback_effect": feedback_effect(sites[sites.within(area)], test_wells),
        "candidates": candidate_counts(
            sites,
            drilled,
            *(
                gpd.read_parquet(raw / f"{n}.parquet").to_crs(utm)
                for n in ("aml_polygons", "aml_points")
            ),
        ),  # fmt: skip
        **exposure_and_fairness(utm, county.to_crs(utm).union_all()),
    }
    figures(lidar, stack)
    clean = json.loads(json.dumps(metrics, default=lambda o: None))
    for part in (*clean["lidar_detector"].values(), clean["stacker"]):
        for k in [k for k in part if k.startswith("_")]:
            del part[k]
    (OUT / "metrics.json").write_text(json.dumps(clean, indent=1))
    print(json.dumps(clean, indent=1))


if __name__ == "__main__":
    main()
