# 0010. Claude triage agent: demote only, scored on the validation block

- Status: accepted
- Date: 2026-12-08
- Deciders: Rishi

## Context
Each wasted crew trip costs a day. Some top detections are look-alikes (house lots,
road cuts, pond banks, mine features) or a documented well whose DEP coordinates are
off by 10-75 m. A person would catch many of these by looking at the map crop, the
LiDAR hillshade and what is nearby, but not for every site.

## Decision
`pipeline/triage/agent.py` runs Claude (`claude-opus-5-5`, plain Anthropic SDK, manual
tool loop, Pydantic `Verdict` via structured output) on the top detected sites. Tools:
`look` (map crop, LiDAR 150 m, LiDAR 400 m) and `nearby` (DEP records, buildings, roads,
streams, water wells, mine features). Output: keep or demote, the suspected look-alike,
confidence, a cited reason, and a draft inspection work order.

Guardrails, enforced in the API, not the prompt:
- Demote only: a demoted site keeps half its risk (`DEMOTE_FACTOR`), is never removed,
  and its next step becomes a drone check instead of a walk-in.
- Field reports override the agent.
- Verdicts are append-only (`triage_verdicts`), shown with the site, and every refit
  says how many sites the agent doubted.

`GET /route?n=` plans a crew day over the top sites that need someone on site
(nearest-next from the highest-risk one, straight-line km) with each site's work order.

Evidence it helps: `pipeline/eval/triage_val.py` runs the same agent on the top
validation-block detections with DEP records hidden (they are the labels there) and
reports precision before triage, precision of the kept list, the well share among
demoted sites, and real wells wrongly demoted. If demoted sites are not clearly less
often wells than kept ones, the factor goes to 1 (no effect) and the agent only drafts
work orders.

## Consequences
Needs an Anthropic API key on the machine that runs it. Cost is small (tens of sites,
a few tool calls each). The validation label (a DEP record within the registry cutoff)
counts real undocumented wells as non-wells, so the scores are conservative.
