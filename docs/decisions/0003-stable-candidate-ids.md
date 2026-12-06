# 0003. Stable candidate IDs across runs

- Status: accepted
- Date: 2026-12-06

## Context
Feedback is keyed by `cand_id`. A retrained model can move a detection by a few metres,
so hashing rounded coordinates would mint new IDs and cut sites off from their feedback.

## Decision
Known orphan wells use the DEP permit number. Each new run matches its detections to
existing candidates within 15 m (about the measured location error) and keeps their IDs;
only unmatched detections get new UUIDs. Model outputs live in `candidate_scores` and
`candidate_features` per `model_runs` row; `feedback` is never deleted by a reload.

## Consequences
The loader must do the 15 m match before inserting. History and feedback survive refits.
