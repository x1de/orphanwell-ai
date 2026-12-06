from app.schemas import CandidateCollection, CandidateDetail, FeedbackOut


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
