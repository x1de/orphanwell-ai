"""Instant refit after a feedback press.

The refit is a plain def, so FastAPI runs it in a thread pool and it never blocks the
event loop. A burst of presses causes one refit (debounce), and a Postgres advisory
lock makes sure only one refit runs at a time. Moving to Celery or another queue
later changes only this module."""

import logging
import re
import threading
import time
from typing import Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import exists, select, text
from sqlalchemy.orm import Session

from app.actions import recommend
from app.config import get_settings
from app.db import SessionLocal
from app.models import Candidate, CandidateFeature, CandidateScore, Feedback, ModelRun
from app.queries import latest_scored_run, latest_verdicts

log = logging.getLogger(__name__)
REFIT_LOCK_ID = 42_001
RISK_FLOOR = 0.1  # risk = P(well) x (FLOOR + (1 - FLOOR) x danger); same as the ranker, ADR 0007
MIN_LABELS = 4  # field labels (with vectors, both outcomes) before the head is trained
PRIOR_LABELS = 20  # shrink toward the pipeline: head weight = n / (n + PRIOR_LABELS)
FIELD_TRUTH = {"confirmed": 1.0, "leaking": 1.0, "no_well": 0.0}  # inaccessible: no label
REPORT_LINE = {
    "confirmed": "Field report: well found",
    "leaking": "Field report: well found leaking",
    "no_well": "Field report: no well found",
    "inaccessible": "Field report: crew could not get access",
}
DEMOTE_FACTOR = 0.5  # a site the triage agent doubts keeps half its risk (ADR 0009)
N_MOVES = 10  # biggest rank moves kept in the "what changed" summary


class RefitService(Protocol):
    def request_refit(self) -> None: ...


class LocalRefitService:
    def __init__(self, debounce_seconds: float) -> None:
        self.debounce_seconds = debounce_seconds
        self._last_request = 0.0
        self._lock = threading.Lock()

    def request_refit(self) -> None:
        with self._lock:
            self._last_request = mine = time.monotonic()
        time.sleep(self.debounce_seconds)
        with self._lock:
            if self._last_request != mine:
                return  # a later press will run the refit
        with SessionLocal() as session:
            got_lock = session.execute(
                text("SELECT pg_try_advisory_lock(:id)"), {"id": REFIT_LOCK_ID}
            ).scalar_one()
            if not got_lock:
                log.info("refit already running; skipping")
                return
            try:
                self.refit(session)
            finally:
                session.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": REFIT_LOCK_ID})

    def refit(self, session: Session) -> None:
        refit(session)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def refit(session: Session) -> None:
    """New scores from the latest pipeline run plus all field feedback.

    Field truth overrides the model for the sites it covers. With enough labels, a
    logistic head on [pipeline logit, stacker inputs, U-Net encoder vector] re-scores
    the rest, blended with the pipeline's calibrated probability by label count."""
    has_scores = exists().where(CandidateScore.run_id == ModelRun.run_id)
    base = session.scalars(
        select(ModelRun.run_id)
        .where(ModelRun.kind == "pipeline", has_scores)
        .order_by(ModelRun.started_at.desc())
        .limit(1)
    ).first()
    if base is None:
        log.info("refit: no pipeline run yet")
        return
    scores = session.scalars(select(CandidateScore).where(CandidateScore.run_id == base)).all()
    prev_run = latest_scored_run(session)  # what the app showed before this refit
    prev = {
        s.cand_id: s
        for s in session.scalars(select(CandidateScore).where(CandidateScore.run_id == prev_run))
    }
    known = set(session.scalars(select(Candidate.cand_id).where(Candidate.kind == "known_orphan")))
    truth: dict[str, float] = {}  # latest report per site wins
    outcome_of: dict[str, str] = {}
    for cand_id, outcome in session.execute(
        select(Feedback.cand_id, Feedback.outcome).order_by(Feedback.created_at)
    ):
        outcome_of[cand_id] = outcome
        if outcome in FIELD_TRUTH:
            truth[cand_id] = FIELD_TRUTH[outcome]
    # Vectors from the base run only: each run's U-Net encoder (and so its feature space)
    # can differ, so mixing runs would train and score the head on incomparable inputs.
    vectors = dict(
        session.execute(
            select(CandidateFeature.cand_id, CandidateFeature.vector).where(
                CandidateFeature.run_id == base
            )
        ).all()
    )

    base_p = np.array([s.probability for s in scores])
    new_p = base_p.copy()
    labelled = [c for c in truth if c in vectors]
    skipped = sorted(set(truth) - set(vectors))
    if skipped:
        log.info("refit: %d labelled sites have no feature vector: %s", len(skipped), skipped)
    y = np.array([truth[c] for c in labelled])
    head_trained = bool(len(labelled) >= MIN_LABELS and 0 < y.sum() < len(y))
    if head_trained:
        p_of = {s.cand_id: s.probability for s in scores}
        X = np.array([[_logit(np.array(p_of.get(c, 0.5))), *vectors[c]] for c in labelled])
        head = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
        ).fit(X, y)
        idx = [i for i, s in enumerate(scores) if s.cand_id in vectors and s.cand_id not in known]
        Xa = np.array([[_logit(base_p[i]), *vectors[scores[i].cand_id]] for i in idx])
        w = len(labelled) / (len(labelled) + PRIOR_LABELS)
        new_p[idx] = w * head.predict_proba(Xa)[:, 1] + (1 - w) * base_p[idx]
    for i, s in enumerate(scores):
        if s.cand_id in truth:
            new_p[i] = truth[s.cand_id]

    cands = {
        c.cand_id: c
        for c in session.scalars(
            select(Candidate).where(Candidate.cand_id.in_([s.cand_id for s in scores]))
        )
    }
    danger = np.array([cands[s.cand_id].danger or 0.0 for s in scores])
    risk = new_p * (RISK_FLOOR + (1 - RISK_FLOOR) * danger)
    # The agent may only push a site down, and only until a crew has reported on it.
    verdicts = latest_verdicts(session)
    agent_line = {
        c: f"Agent check: may be a {v.lookalike.replace('_', ' ')}. {v.reason}"
        if v.verdict == "demote" and c not in known
        else f"Agent check: consistent with a well. {v.reason}"
        for c, v in verdicts.items()
        if c not in outcome_of
    }
    demoted = {
        c
        for c, v in verdicts.items()
        if v.verdict == "demote" and c not in outcome_of and c not in known
    }
    risk = risk * np.array([DEMOTE_FACTOR if s.cand_id in demoted else 1.0 for s in scores])
    new_rank = {scores[i].cand_id: r for r, i in enumerate(np.argsort(-risk), 1)}
    p_now = {s.cand_id: float(new_p[i]) for i, s in enumerate(scores)}
    summary, moves = explain(
        prev, new_rank, p_now, outcome_of, len(labelled), head_trained, agent_line
    )
    run = ModelRun(
        kind="refit",
        notes=summary,
        model_versions={"base_run": str(base), "prior_labels": PRIOR_LABELS},
        metrics={"n_labels": len(truth), "n_with_vectors": len(labelled),
                 "head_trained": head_trained, "skipped_no_vector": skipped, "changes": moves},
    )  # fmt: skip
    session.add(run)
    session.flush()
    for rank, i in enumerate(np.argsort(-risk), 1):
        s = scores[i]
        # keep the "NN% likely a well" line in step with the new probability
        reasons = [re.sub(r"^\d+% likely", f"{new_p[i]:.0%} likely", r) for r in s.reasons]
        if s.cand_id in outcome_of:
            reasons.insert(0, REPORT_LINE[outcome_of[s.cand_id]])
        elif s.cand_id in agent_line:
            reasons.insert(0, agent_line[s.cand_id])
        c = cands[s.cand_id]
        action = recommend(c.kind, float(new_p[i]), c.danger, outcome_of.get(s.cand_id),
                           c.in_mined_area, doubted=s.cand_id in demoted)  # fmt: skip
        session.add(
            CandidateScore(run_id=run.run_id, cand_id=s.cand_id, probability=float(new_p[i]),
                           risk_score=float(risk[i]), rank=rank, reasons=reasons, action=action)
        )  # fmt: skip
    session.commit()
    log.info("refit %s: %d labels, head trained: %s", run.run_id, len(truth), head_trained)


def explain(
    prev: dict[str, CandidateScore],
    new_rank: dict[str, int],
    new_p: dict[str, float],
    outcome_of: dict[str, str],
    n_trained: int,
    head_trained: bool,
    agent_line: dict[str, str],
) -> tuple[str, list[dict[str, object]]]:
    """Plain-English summary of this refit and the sites that moved most."""
    counts = {o: list(outcome_of.values()).count(o) for o in REPORT_LINE}
    names = {"confirmed": "found", "leaking": "leaking", "no_well": "no well",
             "inaccessible": "no access"}  # fmt: skip
    parts = [f"{n} {names[o]}" for o, n in counts.items() if n]
    text_ = "Re-ranked."
    if outcome_of:
        text_ += f" Used {len(outcome_of)} field report(s) ({', '.join(parts)})."
        if counts["inaccessible"]:
            text_ += " Sites the crew could not reach were not used as labels."
        if head_trained:
            text_ += (
                f" The model retrained on {n_trained} found/no-well results, so unvisited"
                " sites that look like the found ones moved up and look-alikes of the empty"
                " ones moved down."
            )
        else:
            text_ += (
                " Only the reported sites changed: the model retrains once it has at least"
                f" {MIN_LABELS} found/no-well results with both outcomes."
            )
    if agent_line:
        n_doubt = sum(line.startswith("Agent check: may be") for line in agent_line.values())
        text_ += (
            f" The triage agent checked {len(agent_line)} unvisited site(s) and doubted"
            f" {n_doubt}; each doubted site keeps half its risk until a crew reports."
        )
    moves = []
    for cand_id, rank in new_rank.items():
        old = prev.get(cand_id)
        if old is None or old.rank == rank:
            continue
        if cand_id in outcome_of:
            why = REPORT_LINE[outcome_of[cand_id]]
        elif cand_id in agent_line and agent_line[cand_id].startswith("Agent check: may be"):
            why = agent_line[cand_id]
        elif abs(new_p[cand_id] - old.probability) >= 0.01:
            why = "Looks like sites crews " + (
                "found wells at" if new_p[cand_id] > old.probability else "found empty"
            )
        else:
            why = "Other sites moved past it"
        moves.append({"cand_id": cand_id, "old_rank": old.rank, "new_rank": rank,
                      "old_probability": round(old.probability, 3),
                      "new_probability": round(new_p[cand_id], 3), "why": why})  # fmt: skip
    up = sum(m["new_rank"] < m["old_rank"] for m in moves)  # type: ignore[operator]
    text_ += f" {up} site(s) moved up and {len(moves) - up} moved down."
    moves.sort(key=lambda m: -abs(m["new_rank"] - m["old_rank"]))  # type: ignore[operator]
    return text_, moves[:N_MOVES]


_service: RefitService | None = None


def get_refit_service() -> RefitService:
    global _service
    if _service is None:
        _service = LocalRefitService(get_settings().refit_debounce_seconds)
    return _service


if __name__ == "__main__":
    # After loading a new pipeline run: `uv run python -m app.refit` re-applies field
    # reports, otherwise the new run (shown as the latest) would hide them until the
    # next feedback arrives.
    logging.basicConfig(level=logging.INFO)
    with SessionLocal() as session:
        refit(session)
