# Contributing

OrphanWell AI is built by a two-person team. Issues and questions are welcome. Code
changes from outside the team need our agreement first, because the code is not
licensed for reuse (see the [README](README.md#license)).

## For the team

1. Pick or open an issue.
2. Branch from `main` as `feat/<issue>-<topic>` or `fix/<issue>-<topic>`.
3. Open a draft pull request early. Title it in Conventional Commits form, for example
   `feat(api): add /feedback`.
4. Keep it under about 400 changed lines and fill in the template.
5. CI must pass (Pipeline, API, Web, PR title). Squash-merge after one approval.

Data rules, code rules and the short list of tests we keep are in
[AGENTS.md](AGENTS.md). Record any method or model choice as a decision record in
[docs/decisions/](docs/decisions/).
