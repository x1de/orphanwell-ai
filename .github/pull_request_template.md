<!-- Title: Conventional Commits, e.g. feat(api): add /feedback  ·  fix(pipeline): page DEP wells by 1,000 -->

## What and why


## Linked issue
Closes #

## How I tested
<!-- Commands run, what you looked at (QGIS overlay, app screenshot), numbers that changed. -->


## Screenshots (UI changes)


## Checklist
- [ ] CI passes
- [ ] No secrets, addresses or owner names in the diff
- [ ] Under ~400 changed lines (or explained why not)
- [ ] If an endpoint changed: `web/openapi.json` and `web/src/api/schema.d.ts` regenerated
- [ ] If a migration was added: `alembic check` passes
- [ ] Docs or an ADR in `docs/decisions/` updated if a decision changed
