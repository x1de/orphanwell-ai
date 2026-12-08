# 0007. Risk is likelihood times danger

- Status: accepted
- Date: 2026-12-08
- Deciders: Rishi

## Context
ADR 0005 added "is it a well" as only 10% of the score:
`0.4 water + 0.3 buildings + 0.2 streams + 0.1 P(well)`. A review found that a site with
P(well) 0.5 next to a house outranks a sure well 300 m away, so crews would drive to
look-alikes near homes first. A crew's visit is worth the harm it prevents, which is
the chance there is a well times the harm a leaking well there would do.

## Decision
`risk = P(well) x (0.1 + 0.9 x danger)`, with
`danger = (4 water + 3 buildings + 2 streams) / 9`, keeping 0005's 4:3:2 receptor weights
and reaches (water 1,000 m, buildings 500 m, streams 300 m). These are the receptors DEP
already scores its Abandoned Orphan list on (proximity to surface water, buildings and
water supply wells; DEP IIJA page, pa.gov legacy-wells/infrastructure-investment-and-jobs-act-iija).
The 0.1 floor keeps a sure well with nothing nearby on the list, since it still vents
methane. Danger is stored per candidate; the refit recomputes risk with the same formula
after field reports change P(well).

Age is not a factor: detections have no drill date, and about 25% of DEP spud dates are
the 1800-01-01 placeholder.

## Consequences
On the fixture, a known orphan well and the 0.9 map site lead, and the 0.34 LiDAR site
is last although its danger (0.65) is close to the others'. Constants live in
`pipeline/rank/ranker.py` (`DANGER_WEIGHTS`, `FLOOR`) and `api/app/refit.py`
(`RISK_FLOOR`); change both together.
