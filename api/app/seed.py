"""Load a GeoJSON of scored candidates (the format of tests/fixtures/candidates.geojson)
as a new pipeline run. Used by CI and to give the web app data before the pipeline
produces real results.
Usage: uv run python -m app.seed ../tests/fixtures/candidates.geojson"""

import json
import sys

from geoalchemy2.elements import WKTElement
from sqlalchemy.dialects.postgresql import insert

from app.db import SessionLocal
from app.models import Candidate, CandidateScore, ModelRun


def seed(path: str) -> None:
    with open(path) as f:
        features = json.load(f)["features"]
    with SessionLocal() as session:
        run = ModelRun(kind="pipeline", notes=f"seeded from {path}")
        session.add(run)
        session.flush()
        for feat in features:
            p = feat["properties"]
            lon, lat = feat["geometry"]["coordinates"]
            values = {
                "cand_id": p["cand_id"],
                "kind": p["kind"],
                "geom": WKTElement(f"POINT({lon} {lat})", srid=4326),
                "dist_water_well_m": p.get("dist_water_well_m"),
                "dist_building_m": p.get("dist_building_m"),
                "dist_stream_m": p.get("dist_stream_m"),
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
            session.add(
                CandidateScore(
                    run_id=run.run_id,
                    cand_id=p["cand_id"],
                    probability=p["probability"],
                    risk_score=p["risk_score"],
                    rank=p["rank"],
                    reasons=p.get("reasons", []),
                )
            )
        session.commit()
    print(f"seeded {len(features)} candidates as run {run.run_id}")


if __name__ == "__main__":
    seed(sys.argv[1])
