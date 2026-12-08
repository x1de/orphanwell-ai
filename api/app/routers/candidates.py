import csv
import io
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.auth import Role, get_role
from app.config import get_settings
from app.db import get_session
from app.models import AuditLog, Candidate, CandidateScore
from app.queries import latest_scored_run, latest_verdicts, ranked_candidates, to_feature
from app.schemas import CandidateCollection, CandidateDetail, CandidateKind, TriageOut

router = APIRouter(tags=["candidates"])
SessionDep = Annotated[Session, Depends(get_session)]
RoleDep = Annotated[Role, Depends(get_role)]


@router.get("/candidates", response_model=CandidateCollection)
def list_candidates(
    session: SessionDep,
    kind: CandidateKind | None = None,
    min_probability: Annotated[float, Query(ge=0, le=1)] = 0.0,
    bbox: Annotated[
        str | None, Query(description="minLon,minLat,maxLon,maxLat in EPSG:4326")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 1_000,
) -> CandidateCollection:
    run_id = latest_scored_run(session)
    if run_id is None:
        return CandidateCollection(run_id=None, features=[])
    stmt = ranked_candidates(run_id)
    if kind:
        stmt = stmt.where(Candidate.kind == kind)
    if min_probability:
        stmt = stmt.where(CandidateScore.probability >= min_probability)
    if bbox:
        try:
            x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
        except ValueError as e:
            raise HTTPException(422, "bbox must be minLon,minLat,maxLon,maxLat") from e
        stmt = stmt.where(Candidate.geom.intersects(func.ST_MakeEnvelope(x0, y0, x1, y1, 4326)))
    rows = session.execute(stmt.limit(limit)).all()
    return CandidateCollection(run_id=run_id, features=[to_feature(*r) for r in rows])


@router.get("/candidates/{cand_id}", response_model=CandidateDetail)
def get_candidate(cand_id: str, session: SessionDep, role: RoleDep) -> CandidateDetail:
    run_id = latest_scored_run(session)
    row = None
    if run_id is not None:
        row = session.execute(ranked_candidates(run_id).where(Candidate.cand_id == cand_id)).first()
    if row is None:
        raise HTTPException(404, "candidate not found")
    session.add(AuditLog(role=role, action="view", cand_id=cand_id))
    session.commit()
    feature = to_feature(*row)
    verdict = latest_verdicts(session, [cand_id]).get(cand_id)
    base = get_settings().assets_base_url.rstrip("/")
    return CandidateDetail(
        **feature.model_dump(),
        map_crop_url=f"{base}/{cand_id}/map.png",
        lidar_chip_url=f"{base}/{cand_id}/lidar.png",
        triage=TriageOut.model_validate(verdict, from_attributes=True) if verdict else None,
    )


@router.get("/export")
def export(
    session: SessionDep, role: RoleDep, format: Literal["csv", "geojson"] = "csv"
) -> StreamingResponse:
    run_id = latest_scored_run(session)
    rows = session.execute(ranked_candidates(run_id)).all() if run_id else []
    features = [to_feature(*r) for r in rows]
    session.add(AuditLog(role=role, action="export", detail={"format": format, "n": len(rows)}))
    session.commit()
    if format == "geojson":
        body = CandidateCollection(run_id=run_id, features=features).model_dump_json()
        return StreamingResponse(
            iter([body]),
            media_type="application/geo+json",
            headers={"Content-Disposition": "attachment; filename=orphanwell.geojson"},
        )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["rank", "cand_id", "kind", "lon", "lat", "probability", "risk_score", "reasons"]
    )
    for f in features:
        p = f.properties
        lon, lat = f.geometry.coordinates
        writer.writerow(
            [p.rank, p.cand_id, p.kind, lon, lat, p.probability, p.risk_score, "; ".join(p.reasons)]
        )
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=orphanwell.csv"},
    )
