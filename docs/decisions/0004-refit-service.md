# 0004. Instant refit behind a RefitService seam

- Status: accepted
- Date: 2026-12-06

## Context
Each feedback press should refit the stacker and a logistic head on U-Net encoder
features within seconds, without a queue system for one county.

## Decision
`api/app/refit.py`: a plain `def` run as a FastAPI background task (thread pool), with
a ~5 s debounce so a burst of presses causes one refit and a Postgres advisory lock so
only one refit runs at a time. Each refit writes a new `model_runs` row. It trains only
on feedback rows that have a feature vector and logs the ones it skips. The nightly U-Net
fine-tune is a separate cron job.

## Consequences
Moving to Celery or another queue later changes only `refit.py`.
