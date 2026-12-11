import json

from app.schemas import CandidateCollection, CandidateDetail, FeedbackOut, Plan, RunSummary
from app.seed import seed


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_candidates_match_schema(client):
    r = client.get("/candidates")
    assert r.status_code == 200
    body = CandidateCollection.model_validate(r.json())
    assert len(body.features) == 8
    assert [f.properties.rank for f in body.features] == list(range(1, 9))

    cand_id = body.features[0].id
    detail = CandidateDetail.model_validate(client.get(f"/candidates/{cand_id}").json())
    assert detail.map_crop_url.endswith(f"/{cand_id}/map.png")


def test_feedback(client):
    cand_id = client.get("/candidates").json()["features"][0]["id"]
    r = client.post(
        "/feedback",
        json={"cand_id": cand_id, "outcome": "confirmed", "lon": -79.27, "lat": 41.84},
        headers={"X-Role": "contractor"},
    )
    assert r.status_code == 200
    FeedbackOut.model_validate(r.json())
    # the refit runs in the background task (debounce 0 in tests) and explains itself
    run = RunSummary.model_validate(client.get("/runs/latest").json())
    assert run.kind == "refit" and run.summary


def test_reload_keeps_ids_of_moved_detections(client, tmp_path):
    """ADR 0003: a detection that moves < 15 m keeps its cand_id (and so its feedback)."""
    before = client.get("/candidates").json()["features"]
    moved = [f for f in before if f["properties"]["kind"] != "known_orphan"]
    for f in moved:
        del f["properties"]["cand_id"]
        lon, lat = f["geometry"]["coordinates"]
        f["geometry"]["coordinates"] = [lon + 0.0001, lat]  # ~8 m east
    path = tmp_path / "run2.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": moved}))
    seed(str(path))

    after = client.get("/candidates").json()["features"]
    assert sorted(f["id"] for f in after) == sorted(
        f["id"] for f in before if f["properties"]["kind"] != "known_orphan"
    )


def test_plan_stays_in_budget(client):
    body = Plan.model_validate(client.get("/plan", params={"budget_usd": 250_000}).json())
    assert 0 < body.spent_usd <= 250_000
    assert body.risk_covered <= body.risk_total
