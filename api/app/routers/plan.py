"""Budget plan: which sites to fund for the most risk removed per dollar (ADR 0008)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db import get_session
from app.queries import latest_scored_run, ranked_candidates, to_feature
from app.schemas import CandidateFeature, Plan

router = APIRouter(tags=["plan"])


def _fill(sites: list[CandidateFeature], budget: float) -> list[CandidateFeature]:
    """Take sites in order while they fit; skip any that would overrun the budget."""
    chosen, spent = [], 0.0
    for f in sites:
        cost = f.properties.expected_cost_usd or 0.0
        if spent + cost <= budget:
            chosen.append(f)
            spent += cost
    return chosen


@router.get("/plan", response_model=Plan)
def plan(
    session: Annotated[Session, Depends(get_session)],
    budget_usd: Annotated[float, Query(gt=0, description="Dollars to spend")] = 1_000_000,
) -> Plan:
    run_id = latest_scored_run(session)
    rows = session.execute(ranked_candidates(run_id)).all() if run_id else []
    sites = [f for f in (to_feature(*r) for r in rows) if f.properties.action not in (None, "none")]

    def per_dollar(f: CandidateFeature) -> float:
        return f.properties.risk_score / max(f.properties.expected_cost_usd or 0.0, 1.0)

    # Reported leaks are not optional: they go first, then the best risk per dollar.
    order = sorted(sites, key=lambda f: (f.properties.action != "plug_urgent", -per_dollar(f)))
    chosen = _fill(order, budget_usd)
    by_rank = _fill(sites, budget_usd)  # baseline: walk down the risk ranking
    return Plan(
        budget_usd=budget_usd,
        spent_usd=sum(f.properties.expected_cost_usd or 0.0 for f in chosen),
        expected_wells=sum(f.properties.probability for f in chosen),
        risk_covered=sum(f.properties.risk_score for f in chosen),
        risk_covered_by_rank=sum(f.properties.risk_score for f in by_rank),
        risk_total=sum(f.properties.risk_score for f in sites),
        sites=chosen,
    )
