# 0001. Stack: FastAPI + PostGIS + React/TypeScript monorepo

- Status: accepted
- Date: 2026-12-06
- Deciders: Rishi, Soham

## Context
OrphanWell must outlive the prototype (statewide, roles, audit, field use). All ML and
geo code is Python. The app needs an interactive map with a linked ranked table.

## Decision
- One monorepo: `pipeline/`, `api/`, `web/`, `infra/`.
- FastAPI + Pydantic v2 + SQLAlchemy 2 + GeoAlchemy2 + Alembic, on PostgreSQL/PostGIS.
- React + TypeScript built with Vite; MapLibre GL JS; TanStack Query/Table.
- Frontend types generated from FastAPI's OpenAPI schema with openapi-typescript; CI
  fails when they are stale.
- Docker Compose runs PostGIS, API and web the same way on both laptops.
- Linting: ruff for Python; oxlint (Vite's current default) + Prettier for TypeScript.
- TypeScript pinned to 5.9 because openapi-typescript does not support TypeScript 7 yet.

Rejected: Streamlit/Dash (thrown away after the prototype), Django/GeoDjango (second
choice; heavier for a read-mostly map API), Next.js (still needs a Python service),
Leaflet (slow with thousands of points), Mapbox GL (paid licence).

## Consequences
Auth, admin and job queues are added as separate pieces when needed. Statewide scale
adds Martin vector tiles and a job queue without a rewrite.
