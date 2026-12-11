# AGENTS.md

Rules for every coding agent (Claude Code, Copilot, Cursor, Codex) and every human
working in this repo. `CLAUDE.md` imports this file, so there is one source of truth.

## What this is
OrphanWell AI finds and ranks likely undocumented orphan oil and gas wells in
Pennsylvania (pilot: Warren County) from historic topo maps and 1 m LiDAR, and lets
field users send feedback that refits the model. Overview: `README.md`. Decisions:
`docs/decisions/`.

## Layout
| Folder | What | Owner |
|---|---|---|
| `pipeline/` | Data downloads, ML, scoring. `maps/` map reader + registry match, `lidar/` LiDAR U-Net, `rank/` stacker + ranker, `triage/` triage agent, `eval/` held-out scores, `split.py` train/val/test blocks. Run order: `pipeline/README.md` | Rishi (`maps/`: Soham) |
| `api/` | FastAPI + SQLAlchemy 2 + GeoAlchemy2 + Alembic over PostGIS | Rishi |
| `web/` | React + TypeScript (Vite), MapLibre, TanStack Query | Soham |
| `infra/` | Deployment beyond the laptop | Rishi |
| `tests/fixtures/` | Tiny made-up GeoJSON used by CI | both |
| `docs/` | ADRs (`decisions/`), submission text and fact sheet (`submission/`), logo (`assets/`) | both |

## How to run
- Everything: `docker compose up --build` (web :5173, API :8000/docs, PostGIS :5432).
  Seed demo data: `docker compose exec api uv run --no-sync python -m app.seed /fixtures/candidates.geojson`
- API alone: `docker compose up db -d`, then `cd api && uv sync && uv run alembic upgrade head && uv run uvicorn app.main:app --reload`
- API checks: `cd api && uv run pytest` (needs PostGIS running) and `uv run alembic check`
- Pipeline: `cd pipeline && uv sync && uv run pytest`. Download county layers: `uv run python -m download` (Warren; pass a FIPS such as 42031 for Clarion). GPU training (TensorFlow for LBNL, PyTorch + smp for LiDAR) runs on Colab, never in this environment.
- Web: `cd web && npm ci && npm run dev`. Lint `npm run lint`, types `npm run typecheck`.
- Changed an endpoint? `cd api && uv run python -m app.export_openapi ../web/openapi.json && cd ../web && npm run gen:api`. CI fails if these are stale.
- New table or column? Edit `api/app/models.py`, then `cd api && uv run alembic revision --autogenerate -m "..."` and read the generated file before committing.

## Data rules
- PostGIS and the API store and return EPSG:4326 only. Measure metres in SQL with `geom::geography` (e.g. `ST_DWithin(geom::geography, ..., 61)`).
- In the pipeline, do metric work in the county's UTM zone from `common.crs.local_utm`. Never hardcode a CRS such as EPSG:26917: PA spans zones 17N and 18N. Keep rasters in the DEM tile's native UTM.
- Files between pipeline steps: GeoParquet (vectors), cloud-optimized GeoTIFF (rasters), under `data/` (git-ignored). The API reads only PostGIS.
- Never read test-block labels outside `pipeline/eval/`. Run `split.assert_no_leakage` on the real training table before every training run.
- Never store addresses or owner names (drop PaGWIS `WellAddress` on download).
- Feedback rows are never deleted by a pipeline reload. Model outputs go to `model_runs`, `candidate_scores` and `candidate_features`, keyed by run.
- Detected candidates keep their `cand_id` across runs by matching within 15 m; known orphan wells use the DEP permit number (ADR 0003).
- Map crops and LiDAR chips are referenced through `ASSETS_BASE_URL`, never a hardcoded path.

## Code rules
- Python 3.11, type hints everywhere, Pydantic v2 models at the API boundary. ruff (config in `ruff.toml`).
- TypeScript strict. Use the generated types in `web/src/api/schema.d.ts`; never hand-write API types.
- No new dependency without one line in the PR saying why.
- Keep it simple: no abstraction until there is a second use. But never trade away result quality for simplicity: a stronger model wins if evidence shows it is better; keep a simple baseline to compare against.

## Testing rule
We test only what would silently ruin results:
1. DEP row count equals the server's `returnCountOnly` (pipeline gate, local, needs network).
2. Matcher distances on `tests/fixtures/matcher_*.geojson` (CI).
3. No test-block leakage on `tests/fixtures/split_*.geojson` (CI) and on the real table (pipeline).
4. API smoke test against PostGIS (CI).
5. LiDAR verifier: negatives trained towards 0.05 and crops centred on their candidate (`pipeline/tests/test_verify.py`, local, needs torch; run before every training run).
Add a test only for logic that could silently corrupt results. No edge-case tests for situations that will not occur at this scale. Everything else gets an eyeball check (QGIS or the app). CI only ever sees committed fixtures.

## Git and PRs
- Never push to `main`. One short branch per issue, named `feat/12-lidar-unet` or `fix/7-dep-paging`, merged within a day.
- Conventional Commits for commits and PR titles: `feat(api): add /feedback`, `fix(pipeline): page DEP wells by 1,000`. Scopes: pipeline, maps, lidar, api, web, infra, docs, ci.
- Open a draft PR early. Keep PRs under ~400 changed lines, link the issue (`Closes #12`), fill in the template. Squash-merge only.
- Review comments use Conventional Comments labels: `issue:`, `suggestion:`, `question:`, `nitpick (non-blocking):`, `praise:`.
- Record decisions (method, cutoff, weights, model choice) as a short ADR in `docs/decisions/`.
- Secrets only in GitHub Secrets and local `.env` (git-ignored). Copy `.env.example`.
