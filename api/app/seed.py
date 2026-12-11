"""Load scored candidates (GeoJSON, EPSG:4326) as a new pipeline run. The pipeline's
ranker writes this file; tests/fixtures/candidates.geojson is a small example.
Usage: uv run python -m app.seed ../data/out/candidates.geojson

Per feature: kind, rank, probability, risk_score, reasons, dist_*_m, danger,
in_mined_area, and
optionally `vector` (U-Net encoder features, used by the refit). `cand_id` is the DEP
permit number for known orphan wells. Detections may leave it out: they keep the ID of
an existing detection within 15 m, or get a new UUID (docs/decisions/0003).
Optional top-level `model_versions` and `metrics` go on the model_runs row.

Candidates are upserted, never deleted, so feedback always keeps its candidate."""

import json
import sys
import uuid

from geoalchemy2.elements import WKTElement
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.actions import recommend
from app.db import SessionLocal
from app.models import Candidate, CandidateFeature, CandidateScore, ModelRun

MATCH_M = 15


def stable_id(session: Session, geom: WKTElement, claimed: set[str]) -> str:
    """ID of the nearest unclaimed earlier detection within MATCH_M, else a new UUID."""
    here = func.ST_GeogFromText(f"SRID=4326;{geom.data}")
    near = (
        select(Candidate.cand_id)
        .where(
            Candidate.kind != "known_orphan",
            func.ST_DWithin(func.geography(Candidate.geom), here, MATCH_M),
        )
        .order_by(func.ST_Distance(func.geography(Candidate.geom), here))
        .limit(5)
    )
    unclaimed = (c for c in session.scalars(near) if c not in claimed)
    return next(unclaimed, None) or str(uuid.uuid4())


def seed(path: str) -> uuid.UUID:
    with open(path) as f:
        collection = json.load(f)
    features = collection["features"]
    with SessionLocal() as session:
        run = ModelRun(
            kind="pipeline",
            notes=f"loaded from {path}",
            model_versions=collection.get("model_versions", {}),
            metrics=collection.get("metrics", {}),
        )
        session.add(run)
        session.flush()
        claimed: set[str] = set()
        for feat in features:
            p = feat["properties"]
            lon, lat = feat["geometry"]["coordinates"]
            geom = WKTElement(f"POINT({lon} {lat})", srid=4326)
            cand_id = p.get("cand_id") or stable_id(session, geom, claimed)
            claimed.add(cand_id)
            values = {
                "cand_id": cand_id,
                "kind": p["kind"],
                "geom": geom,
                "dist_water_well_m": p.get("dist_water_well_m"),
                "dist_building_m": p.get("dist_building_m"),
                "dist_stream_m": p.get("dist_stream_m"),
                "danger": p.get("danger"),
                "in_mined_area": p.get("in_mined_area", False),
            }
            session.execute(
                insert(Candidate)
                .values(values)
                .on_conflict_do_update(
                    index_elements=["cand_id"],
                    set_={k: v for k, v in values.items() if k != "cand_id"},
                )
            )
            action = recommend(
                p["kind"], p["probability"], p.get("danger"), None, p.get("in_mined_area", False)
            )
            session.add(
                CandidateScore(
                    run_id=run.run_id,
                    cand_id=cand_id,
                    probability=p["probability"],
                    risk_score=p["risk_score"],
                    rank=p["rank"],
                    reasons=p.get("reasons", []),
                    action=action,
                )
            )
            if p.get("vector"):
                session.add(
                    CandidateFeature(run_id=run.run_id, cand_id=cand_id, vector=p["vector"])
                )
            session.flush()  # the next feature's 15 m match must see this one
        session.commit()
        run_id = run.run_id
    print(f"loaded {len(features)} candidates as run {run_id}")
    return run_id


if __name__ == "__main__":
    seed(sys.argv[1])
