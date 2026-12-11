<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/orphanwell-lockup-dark.svg">
    <img src="docs/assets/orphanwell-lockup-light.svg" alt="OrphanWell AI" width="360">
  </picture>
</p>

<p align="center"><strong>Hidden oil wells leak gas. Our AI finds them and ranks the risk.</strong></p>

<p align="center">
  <a href="https://github.com/x1de/orphanwell-ai/actions/workflows/ci.yml"><img src="https://github.com/x1de/orphanwell-ai/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

OrphanWell AI finds old oil and gas wells that are missing from Pennsylvania's records,
ranks them by risk, and plans which ones field crews should visit first. The pilot
covers Warren County. Built for the Nittany AI Challenge 2026-27 (prototype phase).

## Contents

- [Why it matters](#why-it-matters)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Data sources](#data-sources)
- [Safety and ethics](#safety-and-ethics)
- [Status and limits](#status-and-limits)
- [Documentation](#documentation)
- [Team](#team)
- [License](#license)

## Why it matters

An orphan well is an old well with no owner left to plug it. Unplugged wells can leak
methane into the air and gas into homes and drinking water.

- Pennsylvania's Department of Environmental Protection (DEP) already tracks more than
  27,000 orphan and abandoned wells.
- DEP estimates that 100,000 to 560,000 more are missing from its records.
- DEP can only plug a well it knows about. Today most unrecorded wells are found after
  they leak or after a landowner calls.

The evidence still exists. USGS topographic maps from 1947 to 1992 mark each well with
a small symbol. 1 m LiDAR shows the flat drill pads that wells left under the forest.
Nobody can read thousands of map sheets and a whole county of terrain by hand. A
computer can.

## How it works

```mermaid
flowchart TB
    mapnet["<b>Map U-Net</b><br/>well symbols on USGS maps, 1947-1992"] --> match
    lidarnet["<b>LiDAR U-Net</b><br/>drill pads in 1 m terrain"] --> match
    match["<b>Registry match</b><br/>set aside wells DEP already knows"] --> rank
    rank["<b>Risk ranking</b><br/>P(well) x danger to water, homes, streams"] --> triage
    triage["<b>Triage agent</b><br/>checks top sites, drafts work orders"] --> planner
    planner["<b>Planner</b><br/>budget plan and crew day"] --> api
    api[("<b>FastAPI + PostGIS</b>")] --> app
    app["<b>React app</b><br/>map, ranked list, plan"] --> field
    field["<b>Field reports</b><br/>Found, Leaking, No well, Inaccessible"] -. "refit in seconds" .-> rank
```

| Step | What it does | Code |
|---|---|---|
| Map reader | A U-Net from Lawrence Berkeley National Lab (public domain) finds well symbols on scanned topo sheets. | `pipeline/maps/` |
| LiDAR detector | A U-Net (ResNet-34 encoder) we trained on 1 m terrain finds the flat pads old wells left behind. | `pipeline/lidar/` |
| Registry match | Symbols and pads within 50 m of a drilled DEP well are already known, so they are set aside. The cutoff is measured, not guessed. | `pipeline/maps/match.py` |
| Risk ranking | A calibrated stacker merges the evidence into P(well). Risk = P(well) x (0.1 + 0.9 x danger). Danger weighs distance to water wells, buildings and streams 4:3:2. Known DEP orphan wells are ranked in the same list. | `pipeline/rank/` |
| Triage agent | An AI agent looks at each top site's map crop, LiDAR views and nearby records, then keeps or demotes it with a cited reason and drafts a work order. | `pipeline/triage/` |
| Planner | Picks the sites that remove the most risk per dollar for a given budget, and orders a crew's stops by driving distance. | `api/app/routers/plan.py`, `triage.py` |
| Feedback loop | Each field report refits the ranking about 5 seconds later, and the app says in plain English what changed. | `api/app/refit.py` |

The design choices and the evidence behind them are recorded as short
[decision records](docs/decisions/).

## Results

All numbers come from parts of Warren County that the models never saw in training.
Labels are strict: a site counts as a well only if DEP has a well on record nearby, so
a real undocumented well counts as a miss.

| Test | OrphanWell AI | Baseline |
|---|---|---|
| LiDAR: known modern wells flagged within 30 m (1 / 2 flags per well) | **43% / 54%** | 33% / 38% (our first model) |
| LiDAR: wells drilled before 1980, within 30 m | 11% | 8% (our first model) |
| Old maps: wells DEP recorded in each map's era, found on the map within 50 m | **18.5%** | 11.9% (Hough circle method) |
| Blind check: top unrecorded sites that show a drill pad on aerial photos | **12 of 22** | 0 of 36 random spots |

What these numbers mean:

- The two models split the work. LiDAR is strong on modern wells. Many pre-1980 wells
  left no visible pad, and the old maps fill that gap.
- The map score looks low because many old wells were never drawn on any map. A 2026
  field study matched only 6 of 31 wells to map symbols, so even a perfect reader would
  score far below 100%.
- The blind check was judged by an AI reviewer on a small sample. It suggests that some
  "misses" are real unrecorded wells. Only a field visit can confirm one.

## Quick start

You need Docker with Compose. This runs PostGIS, the API and the web app on your
machine with an 8-site made-up demo set.

```bash
git clone https://github.com/x1de/orphanwell-ai.git
cd orphanwell-ai
cp .env.example .env
docker compose up --build
```

In a second terminal, load the demo sites:

```bash
docker compose exec api uv run --no-sync python -m app.seed /fixtures/candidates.geojson
```

Then open the app at `http://localhost:5173`. The interactive API reference is at
`http://localhost:8000/docs`.

To run the full pipeline on real county data (downloads, model training on Colab,
scoring), see [pipeline/README.md](pipeline/README.md).

## Repository layout

```
pipeline/   Data downloads, models and scoring (Python 3.11, uv)
  maps/       Map reader, Hough baseline, registry match
  lidar/      LiDAR U-Net: chips, training, county scan
  rank/       Stacker (P(well)) and risk ranker
  triage/     Triage agent
  eval/       Held-out evaluation (the only code that reads test labels)
api/        FastAPI, SQLAlchemy and Alembic over PostGIS
web/        React, TypeScript and MapLibre app
infra/      Deployment beyond one machine (planned)
tests/      Small made-up GeoJSON fixtures used by CI
docs/       Decision records, submission material, logo
```

| Layer | Stack |
|---|---|
| Models | TensorFlow (map U-Net), PyTorch + segmentation_models_pytorch (LiDAR U-Net), scikit-learn (stacker). GPU training runs on Google Colab or a laptop GPU. |
| Geo data | GeoPandas, rasterio, GeoParquet and cloud-optimized GeoTIFF |
| Backend | FastAPI, Pydantic v2, SQLAlchemy 2, GeoAlchemy2, Alembic, PostgreSQL + PostGIS |
| Frontend | React, TypeScript, Vite, MapLibre GL, TanStack Query, API types generated from OpenAPI |
| Tooling | Docker Compose, uv, ruff, oxlint, GitHub Actions |

## Data sources

All data is free and public.

| Data | Source |
|---|---|
| Historic topo maps, 1:24,000, 1947-1992 | USGS Historical Topographic Map Collection |
| Map-reading model | LBNL U-Net (Ciulla et al., ES&T 2024), public domain on NETL EDX |
| 1 m LiDAR elevation | USGS 3DEP |
| Oil and gas wells, orphan and abandoned lists | PA DEP |
| Water wells | PA DCNR PaGWIS |
| Public water supply wells and intakes | PA DEP |
| Buildings | FEMA USA Structures |
| Streams | USGS National Hydrography Dataset |
| Roads | Census TIGER |
| Abandoned mine features (look-alikes) | PA DCNR Abandoned Mine Land inventory |

Endpoints and fields are in [`pipeline/download.py`](pipeline/download.py).

## Safety and ethics

- **Not a public map.** Well locations are for DEP and its contractors only, to keep
  sites safe from tampering.
- **No personal data.** Addresses, owner and operator names are dropped on download.
  They are never stored or sent to the agent.
- **The agent has firm limits, enforced in code.** It can only lower a site's risk, by
  half at most. It can never raise a score or remove a site.
- **People decide.** A crew's field report always overrides the models and the agent.
- **Honest limits.** A low score never means a site is safe. Accuracy is reported
  separately for old and modern wells.

## Status and limits

- Prototype for one county (Warren, PA). The app ships with an 8-site demo set; the
  real county results load through the same pipeline.
- Not yet measured: stacker calibration (Brier score) and the triage agent's accuracy
  on the validation block. The evaluation code is in `pipeline/eval/`.
- LiDAR finds few wells drilled before 1980. The map reader covers part of that gap.
- Next: more Pennsylvania oil counties, usability tests with DEP planners, then a field
  pilot with a DEP district office.

## Documentation

- [AGENTS.md](AGENTS.md): how we work (data rules, code rules, testing, Git and PRs)
- [CONTRIBUTING.md](CONTRIBUTING.md): how to propose a change
- [docs/](docs/README.md): decision records and submission material
- [pipeline/README.md](pipeline/README.md): running the data and model pipeline

## Team

- **Rishi Raj**: data, LiDAR model, ranking, API ([@x1de](https://github.com/x1de))
- **Soham Gosaliya**: map reader, registry match, web app ([@sohm-14](https://github.com/sohm-14))

## License

Copyright (c) 2026 Rishi Raj and Soham Gosaliya. All rights reserved. The code is
public to read, but it may not be copied, changed or redistributed without written
permission. The LBNL map model and all input data are public and keep their own terms.
