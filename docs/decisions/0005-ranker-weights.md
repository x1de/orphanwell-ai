# 0005. Risk ranker weights, reaches and candidate cut

- Status: superseded by 0008 (weights and reaches still apply)
- Date: 2026-12-06
- Deciders: Rishi

## Context
Field crews can visit only a few sites. The ranking should put likely wells near people
and water first, and every number in it should be explainable in one line.

## Decision
`risk = 0.4 water + 0.3 buildings + 0.2 streams + 0.1 evidence` (plan weights).
Each proximity term is 1 at the site and falls linearly to 0 at its reach:
- water 1,000 m: nearest PaGWIS private well, public supply well or surface intake.
  Methane in drinking-water wells is markedly higher within 1 km of gas wells
  (Jackson et al. 2013, PNAS).
- buildings 500 m, about three times PA's 500 ft (152 m) building setback for
  unconventional wells (Act 13), to cover gas migrating into basements.
- streams 300 m.
Evidence is the stacker's calibrated probability; known DEP Orphan/Abandoned List wells
get 1. Detected sites enter the list only when `prob >= 0.5` and no drilled DEP well is
within the registry cutoff (50 m until the measured cutoff lands). Sites in or within
100 m of mapped abandoned coal-mine features are flagged, not dropped.

## Consequences
Constants live in `pipeline/rank/ranker.py`. Changing a weight or reach is a one-line
change plus an update here. The 0.5 cut trades recall for crew time; the eval notebook
reports how many test-block wells it keeps.
