# docs

| Path | What |
|---|---|
| [decisions/](decisions/) | Architecture decision records (ADRs): one short file per method, cutoff, weight or model choice |
| [submission/](submission/) | Nittany AI Challenge prototype submission: portal text and the fact sheet every number comes from |
| [assets/](assets/) | Logo files used by the README |

## Decision records

| # | Decision |
|---|---|
| [0001](decisions/0001-stack.md) | Stack: FastAPI + PostGIS + React/TypeScript monorepo |
| [0002](decisions/0002-crs.md) | EPSG:4326 in the database, local UTM in the pipeline |
| [0003](decisions/0003-stable-candidate-ids.md) | Stable candidate IDs across runs |
| [0004](decisions/0004-refit-service.md) | Instant refit after each field report |
| [0005](decisions/0005-ranker-weights.md) | Risk ranker weights and reaches (superseded in part by 0008) |
| [0006](decisions/0006-registry-match-cutoff.md) | Registry match cutoff and spud-date filter |
| [0007](decisions/0007-two-stage-lidar-detector.md) | LiDAR detector: two-stage trial, then the U-Net heatmap |
| [0008](decisions/0008-risk-is-likelihood-times-danger.md) | Risk is likelihood times danger |
| [0009](decisions/0009-actions-costs-budget-plan.md) | Next action per site, cost estimates and the budget plan |
| [0010](decisions/0010-triage-agent.md) | Triage agent: demote only, scored on the validation block |

To add one, copy [decisions/0000-template.md](decisions/0000-template.md) and take the
next number. Keep it short: context, decision, consequences.
