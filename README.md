# OrphanWell AI

Finds and ranks likely undocumented orphan oil and gas wells in Pennsylvania, starting
with Warren County, by reading historic USGS topo maps and 1 m LiDAR terrain, then
scoring each site by how close it is to drinking-water wells, buildings and streams.
Field users mark sites Confirmed, No well or Inaccessible, and the model refits.

Built for the Nittany AI Challenge by Rishi and Soham.

## Quick start
```bash
cp .env.example .env
docker compose up --build
docker compose exec api uv run --no-sync python -m app.seed /fixtures/candidates.geojson
```
Web app: http://localhost:5173 · API docs: http://localhost:8000/docs

## Repo
- `pipeline/` data, models and scoring (Python, uv)
- `api/` FastAPI over PostGIS
- `web/` React + TypeScript + MapLibre
- `infra/` deployment beyond the laptop
- `docs/decisions/` architecture decision records

How we work (branches, PRs, checks, agent rules): [AGENTS.md](AGENTS.md).
