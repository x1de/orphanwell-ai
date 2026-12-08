"""Merge map symbols and LiDAR peaks into sites and give each a calibrated probability.

    uv run python -m rank.stack     # after lidar.scan (and maps, when Soham's output exists)

Inputs (county UTM or any CRS; reprojected here):
  data/lidar/peaks.parquet     prob, vector (512-d), from lidar.scan
  data/lidar/heat/*.tif        heatmaps, to read LiDAR evidence at map-only sites
  data/maps/symbols.parquet    optional, from pipeline/maps: one row per symbol per map
                               edition, columns `conf` (0-1) and `edition` (sheet+year)
Output: data/rank/sites.parquet, data/rank/stacker.json, data/rank/reliability.png

Sites: evidence points within MERGE_M of each other form one site. The site sits on its
strongest LiDAR peak (1 m precise) or else the mean of its map symbols.
Stacker: logistic regression on [LiDAR logit, best map conf, n editions, has map],
fit on the VALIDATION block only (the U-Net saw the train block, so its scores there
are over-confident). Label = a drilled DEP well within LABEL_M. Out-of-fold predictions
give the reliability curve and Brier score. Test-block labels are never read here.
"""

import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from blocks import load_blocks
from common.crs import local_utm
from lidar.chips import NOT_DRILLED
from rasterio.windows import Window
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import cross_val_predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "rank"
MERGE_M = 30
CUTOFF = DATA / "maps" / "symbols_cutoff.json"  # from maps.match on the U-Net symbols
LABEL_M = json.loads(CUTOFF.read_text())["cutoff_m"] if CUTOFF.exists() else 50  # ADR 0006
HEAT_RADIUS_M = 15
FEATURES = ["lidar_logit", "map_conf", "n_editions", "has_map"]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def heat_at(points: gpd.GeoSeries) -> np.ndarray:
    """Max LiDAR heatmap value within HEAT_RADIUS_M of each point (0 off the tiles)."""
    out = np.zeros(len(points), np.float32)
    for path in sorted((DATA / "lidar" / "heat").glob("*.tif")):
        with rasterio.open(path) as ds:
            pts = points.to_crs(ds.crs)
            k = int(HEAT_RADIUS_M / ds.res[0])
            for i, (x, y) in enumerate(zip(pts.x, pts.y, strict=True)):
                r, c = ds.index(x, y)
                if 0 <= r < ds.height and 0 <= c < ds.width:
                    win = ds.read(1, window=Window(c - k, r - k, 2 * k + 1, 2 * k + 1),
                                  boundless=True, fill_value=0)  # fmt: skip
                    out[i] = max(out[i], win.max() / 255)
    return out


def build_sites(utm) -> gpd.GeoDataFrame:
    peaks = gpd.read_parquet(DATA / "lidar" / "peaks.parquet").to_crs(utm)
    ev = [peaks.assign(src="lidar", conf=np.nan, edition=None)]
    sym_path = DATA / "maps" / "symbols.parquet"
    if sym_path.exists():
        sym = gpd.read_parquet(sym_path).to_crs(utm)
        ev.append(sym[["conf", "edition", "geometry"]].assign(src="map", prob=np.nan))
    ev = gpd.GeoDataFrame(pd.concat(ev, ignore_index=True), crs=utm)

    merged = gpd.GeoSeries([ev.buffer(MERGE_M / 2).union_all()], crs=utm).explode()
    clusters = gpd.GeoDataFrame(geometry=merged.reset_index(drop=True))
    ev["site"] = gpd.sjoin(ev, clusters, predicate="within")["index_right"]

    rows = []
    for site, g in ev.groupby("site"):
        lidar, maps = g[g.src == "lidar"], g[g.src == "map"]
        best = lidar.loc[lidar.prob.idxmax()] if len(lidar) else None
        rows.append(
            {
                "site": site,
                "geometry": best.geometry if best is not None else maps.union_all().centroid,
                "lidar_prob": best.prob if best is not None else np.nan,
                "vector": best.vector if best is not None else None,
                "map_conf": maps.conf.max() if len(maps) else 0.0,
                "n_editions": maps.edition.nunique(),
                "has_map": float(len(maps) > 0),
            }
        )
    sites = gpd.GeoDataFrame(rows, crs=utm)
    missing = sites.lidar_prob.isna()
    if missing.any():
        sites.loc[missing, "lidar_prob"] = heat_at(sites.geometry[missing])
    sites["lidar_logit"] = logit(sites.lidar_prob.to_numpy())
    sites["kind"] = np.where(sites.has_map > 0, "map", "lidar")
    return sites


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    county = gpd.read_parquet(DATA / "raw" / "county.parquet")
    utm = local_utm(county)
    sites = build_sites(utm)

    lock = load_blocks()
    hucs = gpd.read_parquet(DATA / "raw" / "huc12.parquet").to_crs(utm)
    val_area = hucs[hucs.huc12.isin(lock["val_huc12"])].union_all()
    wells = gpd.read_parquet(DATA / "raw" / "dep_wells.parquet").to_crs(utm)
    val_wells = wells[~wells.well_status.isin(NOT_DRILLED) & wells.within(val_area)]

    val = sites[sites.within(val_area)].copy()
    val["label"] = val.distance(val_wells.union_all()) <= LABEL_M
    X, y = val[FEATURES].to_numpy(), val["label"].to_numpy()
    model = LogisticRegression(max_iter=1000)
    oof = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    model.fit(X, y)
    sites["prob"] = model.predict_proba(sites[FEATURES].to_numpy())[:, 1]

    frac_pos, mean_pred = calibration_curve(y, oof, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], ls="--", c="grey")
    ax.plot(mean_pred, frac_pos, marker="o")
    ax.set(xlabel="predicted probability", ylabel="observed share with a DEP well",
           title="Stacker reliability (validation block)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "reliability.png", dpi=150)

    lidar_only = cross_val_predict(model, X[:, :1], y, cv=5, method="predict_proba")[:, 1]
    report = {
        "features": FEATURES,
        "coef": model.coef_[0].round(4).tolist(),
        "intercept": float(model.intercept_[0]),
        "n_val_sites": int(len(val)),
        "val_positive_rate": float(y.mean()),
        "brier_oof": float(brier_score_loss(y, oof)),
        "brier_oof_lidar_only": float(brier_score_loss(y, lidar_only)),
        "label_m": LABEL_M,
    }
    (OUT / "stacker.json").write_text(json.dumps(report, indent=1))
    sites.to_parquet(OUT / "sites.parquet")
    print(json.dumps(report, indent=1))
    print(f"{len(sites)} sites ({(sites.kind == 'map').sum()} with map evidence)")


if __name__ == "__main__":
    main()
