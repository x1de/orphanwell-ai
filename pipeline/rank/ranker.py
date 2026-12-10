"""Rank likely undocumented wells and known orphan wells by risk, with reason lines.

    uv run python -m rank.ranker
    cd ../api && uv run python -m app.seed ../data/out/candidates.geojson   # load into PostGIS

risk = P(well) x (FLOOR + (1 - FLOOR) x danger)              (docs/decisions/0008)
danger = (4 water + 3 buildings + 2 streams) / 9: what a leak here would reach. Each
proximity term is 1 at the site and falls linearly to 0 at its reach. P(well) is the
stacker's calibrated probability, and 1 for DEP Orphan/Abandoned List wells. Risk is
the expected harm, so a 20% site counts a fifth of a sure one at the same spot; FLOOR
keeps some risk for a sure well with no people or water nearby (methane still escapes).

Candidates = stacker sites with prob >= MIN_PROB and no drilled DEP well within
REGISTRY_M (those are documented already), plus every DEP Orphan/Abandoned List well.
Mining flag: inside an AML polygon or within AML_POINT_M of an AML point.
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from common.crs import STORAGE_CRS, local_utm
from lidar.chips import NOT_DRILLED

from rank.stack import FEATURES, LABEL_M, logit

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "out"
DANGER_WEIGHTS = {"water": 4 / 9, "building": 3 / 9, "stream": 2 / 9}
FLOOR = 0.1  # share of the risk a sure well keeps even with no people or water nearby
REACH_M = {"water": 1_000, "building": 500, "stream": 300}
MIN_PROB = 0.5
REGISTRY_M = LABEL_M
AML_POINT_M = 100


def nearest_m(points: gpd.GeoSeries, layers: list[gpd.GeoDataFrame]) -> np.ndarray:
    geoms = pd.concat([g.geometry for g in layers if len(g)], ignore_index=True)
    target = gpd.GeoDataFrame(geometry=geoms, crs=points.crs)
    joined = gpd.sjoin_nearest(points.to_frame("geometry"), target, distance_col="d")
    return joined.groupby(level=0)["d"].min().reindex(points.index).to_numpy()


def reasons(row: pd.Series) -> list[str]:
    out = []
    if row.kind == "known_orphan":
        out.append(f"On DEP's {row.well_status.removeprefix('DEP ')} (permit {row.cand_id})")
    else:
        bits = [f"LiDAR score {row.lidar_prob:.2f}"]
        if row.n_editions:
            bits.append(f"on {int(row.n_editions)} old map edition(s)")
        out.append(f"{row.prob:.0%} likely a well: " + ", ".join(bits))
    for key, label in (("water", "water well or intake"), ("building", "building"),
                       ("stream", "stream")):  # fmt: skip
        d = row[f"dist_{key}_m"]
        if d <= REACH_M[key]:
            out.append(f"{d:,.0f} m from a {label}")
    if row.in_mined_area:
        out.append("In a mapped coal-mining area: may be a mine feature, check before visiting")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = DATA / "raw"
    utm = local_utm(gpd.read_parquet(raw / "county.parquet"))
    read = lambda name: gpd.read_parquet(raw / f"{name}.parquet").to_crs(utm)  # noqa: E731
    wells = read("dep_wells")
    drilled = wells[~wells.well_status.isin(NOT_DRILLED)]

    sites = gpd.read_parquet(DATA / "rank" / "sites.parquet").to_crs(utm)
    sites = sites[sites.prob >= MIN_PROB]
    sites = sites[sites.distance(drilled.union_all()) > REGISTRY_M].copy()
    sites["cand_id"] = None  # the loader keeps IDs stable by 15 m match
    sites["well_status"] = None

    orphans = wells[wells.orphan_list].copy()
    lidar = gpd.read_parquet(DATA / "lidar" / "known_orphans.parquet")
    lidar = lidar.drop_duplicates("well_id").set_index("well_id")
    orphans = orphans.assign(
        cand_id=orphans.well_id,
        kind="known_orphan",
        prob=1.0,
        lidar_prob=orphans.well_id.map(lidar.prob).fillna(0.0),
        vector=orphans.well_id.map(lidar.vector),
        map_conf=0.0,
        n_editions=0,
        has_map=0.0,
    )
    orphans["lidar_logit"] = logit(orphans.lidar_prob.to_numpy())

    cols = ["cand_id", "kind", "well_status", "prob", *FEATURES, "lidar_prob", "vector",
            "geometry"]  # fmt: skip
    c = gpd.GeoDataFrame(pd.concat([sites[cols], orphans[cols]], ignore_index=True), crs=utm)
    c["dist_water_m"] = nearest_m(c.geometry, [read("pagwis"), read("pws_wells"),
                                              read("pws_intakes")])  # fmt: skip
    c["dist_building_m"] = nearest_m(c.geometry, [read("buildings")])
    c["dist_stream_m"] = nearest_m(c.geometry, [read("streams")])
    aml_poly, aml_pts = read("aml_polygons"), read("aml_points")
    mined = c.intersects(aml_poly.union_all()) if len(aml_poly) else False
    near_pt = c.distance(aml_pts.union_all()) <= AML_POINT_M if len(aml_pts) else False
    c["in_mined_area"] = mined | near_pt

    prox = {k: 1 - np.minimum(c[f"dist_{k}_m"], r) / r for k, r in REACH_M.items()}
    c["danger"] = sum(DANGER_WEIGHTS[k] * prox[k] for k in REACH_M)
    c["risk_score"] = c["prob"] * (FLOOR + (1 - FLOOR) * c["danger"])
    c = c.sort_values("risk_score", ascending=False).reset_index(drop=True)
    c["rank"] = np.arange(1, len(c) + 1)
    c["reasons"] = c.apply(reasons, axis=1)

    out = c.to_crs(STORAGE_CRS)
    features = []
    for row in out.itertuples():
        vec = None
        if isinstance(row.vector, (list, np.ndarray)):  # map-only sites have no LiDAR vector
            stack_inputs = [row.lidar_logit, row.map_conf, row.n_editions, row.has_map]
            vec = np.round(np.concatenate([stack_inputs, row.vector]), 4).tolist()
        props = {
            "kind": row.kind,
            "rank": int(row.rank),
            "probability": round(float(row.prob), 4),
            "risk_score": round(float(row.risk_score), 4),
            "danger": round(float(row.danger), 4),
            "reasons": row.reasons,
            "dist_water_well_m": round(float(row.dist_water_m), 1),
            "dist_building_m": round(float(row.dist_building_m), 1),
            "dist_stream_m": round(float(row.dist_stream_m), 1),
            "in_mined_area": bool(row.in_mined_area),
            "vector": vec,
        }
        if row.cand_id:
            props["cand_id"] = row.cand_id
        point = {"type": "Point", "coordinates": [row.geometry.x, row.geometry.y]}
        features.append({"type": "Feature", "properties": props, "geometry": point})
    stacker = json.loads((DATA / "rank" / "stacker.json").read_text())
    collection = {
        "type": "FeatureCollection",
        "model_versions": {
            "stacker": stacker,
            "danger_weights": DANGER_WEIGHTS,
            "floor": FLOOR,
            "reach_m": REACH_M,
        },
        "metrics": {"n_candidates": len(features), "n_known_orphans": int(len(orphans))},
        "features": features,
    }
    (OUT / "candidates.geojson").write_text(json.dumps(collection))
    print(c.kind.value_counts().to_dict(), "->", OUT / "candidates.geojson")
    print(c[["rank", "kind", "risk_score", "prob", "danger"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
