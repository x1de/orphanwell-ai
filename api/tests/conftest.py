"""API smoke test setup: migrate a real PostGIS (DATABASE_URL) and seed the fixture."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("REFIT_DEBOUNCE_SECONDS", "0")

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from app.db import engine  # noqa: E402
from app.main import app  # noqa: E402
from app.seed import seed  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

API_DIR = Path(__file__).resolve().parents[1]
FIXTURE = API_DIR.parent / "tests" / "fixtures" / "candidates.geojson"


@pytest.fixture(scope="session")
def client() -> TestClient:
    command.upgrade(Config(str(API_DIR / "alembic.ini")), "head")
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE triage_verdicts, feedback, candidate_scores, candidate_features, "
                "model_runs, candidates, audit_log"
            )
        )
    seed(str(FIXTURE))
    return TestClient(app)
