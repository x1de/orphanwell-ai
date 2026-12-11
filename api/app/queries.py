import uuid
from typing import Any

from sqlalchemy import Select, exists, func, select
from sqlalchemy.orm import Session

from app.actions import LABELS, expected_cost
from app.models import Candidate, CandidateScore, ModelRun, TriageVerdict
from app.schemas import CandidateFeature, CandidateProperties, Point


def latest_scored_run(session: Session) -> uuid.UUID | None:
    has_scores = exists().where(CandidateScore.run_id == ModelRun.run_id)
    stmt = select(ModelRun.run_id).where(has_scores).order_by(ModelRun.started_at.desc())
    return session.scalars(stmt.limit(1)).first()


def ranked_candidates(run_id: uuid.UUID) -> Select[Any]:
    return (
        select(
            Candidate,
            CandidateScore,
            func.ST_X(Candidate.geom).label("lon"),
            func.ST_Y(Candidate.geom).label("lat"),
        )
        .join(CandidateScore, CandidateScore.cand_id == Candidate.cand_id)
        .where(CandidateScore.run_id == run_id)
        .order_by(CandidateScore.rank)
    )


def to_feature(cand: Candidate, score: CandidateScore, lon: float, lat: float) -> CandidateFeature:
    return CandidateFeature(
        id=cand.cand_id,
        geometry=Point(coordinates=(lon, lat)),
        properties=CandidateProperties(
            cand_id=cand.cand_id,
            kind=cand.kind,  # type: ignore[arg-type]
            probability=score.probability,
            risk_score=score.risk_score,
            rank=score.rank,
            reasons=score.reasons,
            dist_water_well_m=cand.dist_water_well_m,
            dist_building_m=cand.dist_building_m,
            dist_stream_m=cand.dist_stream_m,
            danger=cand.danger,
            in_mined_area=cand.in_mined_area,
            action=score.action,
            action_label=LABELS[score.action] if score.action else None,
            expected_cost_usd=expected_cost(score.action, score.probability)
            if score.action
            else None,
        ),
    )


def latest_verdicts(
    session: Session, cand_ids: list[str] | None = None
) -> dict[str, TriageVerdict]:
    """The triage agent's latest verdict per site."""
    stmt = select(TriageVerdict).order_by(TriageVerdict.created_at)
    if cand_ids is not None:
        stmt = stmt.where(TriageVerdict.cand_id.in_(cand_ids))
    return {v.cand_id: v for v in session.scalars(stmt)}
