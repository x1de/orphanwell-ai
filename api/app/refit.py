"""Instant refit after a feedback press.

The refit is a plain def, so FastAPI runs it in a thread pool and it never blocks the
event loop. A burst of presses causes one refit (debounce), and a Postgres advisory
lock makes sure only one refit runs at a time. Moving to Celery or another queue
later changes only this module."""

import logging
import threading
import time
from typing import Protocol

from sqlalchemy import text

from app.config import get_settings
from app.db import SessionLocal

log = logging.getLogger(__name__)
REFIT_LOCK_ID = 42_001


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

    def refit(self, session) -> None:
        # TODO(rishi): refit the stacker and the logistic head on candidate_features,
        # using only feedback rows that have a feature vector (log the ones skipped),
        # write a new model_runs row (kind='refit') and new candidate_scores.
        log.info("refit requested; not implemented yet")


_service: RefitService | None = None


def get_refit_service() -> RefitService:
    global _service
    if _service is None:
        _service = LocalRefitService(get_settings().refit_debounce_seconds)
    return _service
