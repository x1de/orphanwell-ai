from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from geoalchemy2.elements import WKTElement
from sqlalchemy.orm import Session

from app.auth import Role, get_role
from app.db import get_session
from app.models import AuditLog, Candidate, Feedback
from app.refit import RefitService, get_refit_service
from app.schemas import FeedbackIn, FeedbackOut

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
