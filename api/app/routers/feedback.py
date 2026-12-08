from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from geoalchemy2.elements import WKTElement
from sqlalchemy.orm import Session

from app.auth import Role, get_role
from app.db import get_session
from app.models import AuditLog, Candidate, Feedback, ModelRun
from app.queries import latest_scored_run
from app.refit import RefitService, get_refit_service
from app.schemas import FeedbackIn, FeedbackOut, RankMove, RunSummary

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackOut)
def post_feedback(
    body: FeedbackIn,
    background: BackgroundTasks,
    session: Annotated[Session, Depends(get_session)],
    role: Annotated[Role, Depends(get_role)],
    refit: Annotated[RefitService, Depends(get_refit_service)],
) -> FeedbackOut:
    if session.get(Candidate, body.cand_id) is None:
        raise HTTPException(404, "candidate not found")
    user_geom = (
        WKTElement(f"POINT({body.lon} {body.lat})", srid=4326)
        if body.lon is not None and body.lat is not None
        else None
    )
    fb = Feedback(
        cand_id=body.cand_id, outcome=body.outcome, role=role, user_geom=user_geom, note=body.note
    )
    session.add(fb)
    session.add(
        AuditLog(
            role=role, action="feedback", cand_id=body.cand_id, detail={"outcome": body.outcome}
        )
    )
    session.commit()
    background.add_task(refit.request_refit)
    return FeedbackOut(feedback_id=fb.feedback_id, created_at=fb.created_at, refit_queued=True)


@router.get("/runs/latest", response_model=RunSummary)
def latest_run(session: Annotated[Session, Depends(get_session)]) -> RunSummary:
    """The run the app is showing, with what changed if it was a refit."""
    run_id = latest_scored_run(session)
    run = session.get(ModelRun, run_id) if run_id else None
    if run is None:
        raise HTTPException(404, "no scored run yet")
    return RunSummary(
        run_id=run.run_id,
        kind=run.kind,
        started_at=run.started_at,
        summary=run.notes if run.kind == "refit" else None,
        moves=[RankMove(**m) for m in run.metrics.get("changes", [])],
    )
