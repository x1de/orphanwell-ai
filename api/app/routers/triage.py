"""Triage agent verdicts in, crew-day route out (ADR 0010)."""

from math import asin, cos, radians, sin, sqrt
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import Role, get_role
from app.db import get_session
from app.models import AuditLog, Candidate, TriageVerdict
from app.queries import latest_scored_run, latest_verdicts, ranked_candidates, to_feature
from app.refit import RefitService, get_refit_service
from app.schemas import Route, RouteStop, TriageIn, WorkOrder

router = APIRouter(tags=["triage"])
SessionDep = Annotated[Session, Depends(get_session)]
VISIT_ACTIONS = ("plug_urgent", "methane_test", "ground_visit")  # need a crew on site


@router.post("/triage", status_code=204)
def post_triage(
    body: list[TriageIn],
    background: BackgroundTasks,
    session: SessionDep,
    role: Annotated[Role, Depends(get_role)],
    refit: Annotated[RefitService, Depends(get_refit_service)],
) -> None:
    ids = {v.cand_id for v in body}
    found = set(session.scalars(select(Candidate.cand_id).where(Candidate.cand_id.in_(ids))))
    if missing := ids - found:
        raise HTTPException(404, f"unknown candidates: {sorted(missing)}")
    for v in body:
        session.add(TriageVerdict(**v.model_dump(mode="json")))
    session.add(AuditLog(role=role, action="triage", detail={"n": len(body)}))
    session.commit()
    background.add_task(refit.request_refit)  # demotions take effect in the next ranking


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    (lon1, lat1), (lon2, lat2) = map(lambda p: (radians(p[0]), radians(p[1])), (a, b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))


@router.get("/route", response_model=Route)
def route(session: SessionDep, n: Annotated[int, Query(ge=1, le=20)] = 6) -> Route:
    """A crew day: the n highest-risk sites that need someone on site, in nearest-next
    order from the top one. Straight-line legs; good enough to group a day's visits."""
    run_id = latest_scored_run(session)
    rows = session.execute(ranked_candidates(run_id)).all() if run_id else []
    sites = [f for f in (to_feature(*r) for r in rows) if f.properties.action in VISIT_ACTIONS]
    todo, stops = sites[:n], []
    here = todo[0].geometry.coordinates if todo else (0.0, 0.0)
    verdicts = latest_verdicts(session, [f.id for f in todo])
    while todo:
        nxt = min(todo, key=lambda f: _km(here, f.geometry.coordinates))
        todo.remove(nxt)
        v = verdicts.get(nxt.id)
        leg = round(_km(here, nxt.geometry.coordinates), 2)
        order = WorkOrder(**v.work_order) if v else None
        stops.append(RouteStop(order=len(stops) + 1, leg_km=leg, site=nxt, work_order=order))
        here = nxt.geometry.coordinates
    return Route(total_km=round(sum(s.leg_km for s in stops), 2), stops=stops)
