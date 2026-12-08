# 0008. Next action per site, cost estimates and the budget plan

- Status: accepted
- Date: 2026-12-08
- Deciders: Rishi

## Context
A ranked list says where to look, not what to do or what it costs. DEP plans plugging
in funded contracts, so each site needs a next step, an expected cost, and a way to pick
sites for a given budget.

## Decision
Next action (`api/app/actions.py`), from the latest field report, else the site:
- Leaking reported: plug now. Well confirmed or a DEP-listed orphan: test for methane,
  then plug, if danger >= 0.5; otherwise add to the next plugging contract.
- No well found: no action. Inaccessible: ask the landowner for access.
- Detection with P(well) >= 0.7 outside mined areas: ground visit with a magnetometer
  and methane meter. Otherwise: a drone magnetometer check first (steel casing shows up
  in magnetic surveys; mine features can too, so mined areas are flown first).

Plugging cost, one shallow western-PA well:
- Typical $92,000: DEP contract OOGM FS22-14, Venango Co., $1,756,185 low bid for 19
  wells (DEP status report to the Climate Change Advisory Committee, Apr 22, 2025).
- Low $22,000: 2025 MERP grants, $7.24M for 329 wells across 35 small-plugger projects
  incl. Warren (DEP news, Aug 7, 2025).
- High $110,000: first IIJA grant, $25M for 227 wells (DEP IIJA page).
Check costs (drone $1,000, ground visit $800, methane test $1,500, landowner $300) are
planning assumptions, not sourced; they are about 1% of a plug, so the plan barely moves
if they are off by 2x. Expected cost = check + P(well) x $92,000.

Budget plan (`GET /plan?budget_usd=`): reported leaks first, then sites by risk score
per expected dollar, taking each site that still fits. It also reports the risk the same
budget would cover walking straight down the risk ranking, as a baseline.

Funding context: Pennsylvania is eligible for $305.6M in IIJA formula grants; DEP
received Phase 1 ($76.4M, Sep 2024) and Phase 2 ($114.6M, Mar 2026) (DEP IIJA page,
pa.gov/agencies/dep/programs-and-services/oil-and-gas/legacy-wells/infrastructure-investment-and-jobs-act-iija).

## Consequences
Costs are averages, not quotes; contract-level numbers from DEP should replace them.
Greedy by ratio is not an exact knapsack, but with site costs far below any real budget
the gap is negligible. Constants live in `api/app/actions.py`.
