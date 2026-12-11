# OrphanWell AI

Finds and ranks likely undocumented orphan oil and gas wells in Pennsylvania, starting
with Warren County, by reading historic USGS topo maps and 1 m LiDAR terrain, then
scoring each site by how close it is to drinking-water wells, buildings and streams.
Each site gets a risk score (chance it is a well times the danger if it is), a recommended
next step with a cited cost, and a place in a budget plan. Field users mark sites Found,
Leaking, No well or Inaccessible, and the model refits and says what changed.

Built for the Nittany AI Challenge by Rishi and Soham.

## Quick start
```bash
cp .env.example .env
docker compose up --build
docker compose exec api uv run --no-sync python -m app.seed /fixtures/candidates.geojson
```
Web app: http://localhost:5173 · API docs: http://localhost:8000/docs

## What each part does
- **`pipeline/`** (Python, uv) turns public data into ranked sites. It downloads the
  DEP well records, 1 m LiDAR elevation and county layers; `maps/` reads well symbols off
  1947-1992 USGS topo maps with a U-Net; `lidar/` finds leveled well pads in the terrain
  with a second U-Net; `rank/` combines both into a calibrated chance that a well is
  there and multiplies it by danger (nearby water wells, buildings, streams);
  `triage/` is a Claude agent that double-checks top sites and drafts work orders.
  `eval/` scores everything once on a held-out block of watersheds.
- **`api/`** (FastAPI over PostGIS) serves the ranked sites, each site's evidence, next
  step and cost, the budget plan and the crew-day route, and takes field feedback. Each
  report refits the model at once and stores a plain-English note of what changed.
- **`web/`** (React, TypeScript, MapLibre) is the app reviewers and field crews use: a
  linked map and ranked table, a "why this site" panel with old-map, LiDAR and aerial
  pictures, the budget plan, a printable crew day, and the feedback buttons.
- **`infra/`** holds deployment beyond a laptop (Docker Compose runs it all locally).
- **`docs/decisions/`** records each method, cutoff and model choice as a short ADR.

How we work (branches, PRs, checks, agent rules): [AGENTS.md](AGENTS.md).
