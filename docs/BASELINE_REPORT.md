# Baseline report: AlphaGo 3.1 before the upgrade

Measured on the unmodified 3.1 source (`Alpha-3.1/Alpha-3.1`), on this PC, with Python 3.11 and the project's venv.

| Measure | 3.1 result |
|---|---|
| Test suite (`pytest -q`) | **385 passed**, 0 failed |
| Ruff findings (`ruff check alphago tests`) | **109** (mostly long lines, E501) |
| Pages in navigation | 23 |
| Generator arms | llm, template, mutation (+ evolution as a research task) |
| Generator allocation | static mix (`research.generator_mix`) |
| Candidate identity | `origin` only; no seed, generator version, lineage root or generation |
| Pre-simulation review | FASTEXPR validation + optional AI self-check |
| Headline KPI | not computed |
| Prompt versioning | versions stored; no test cases, scoring or A/B |
| Autopilot controls | start / stop; Assisted approval |

## What could not be measured

- **Alpha output per 1,000 simulations on BRAIN, before or after the upgrade.** This needs your BRAIN account and live simulations, and no live BRAIN run was made during the upgrade.
- **Use your own data to measure it.** The 4.0 Command Center computes this KPI from your own history: run 3.1-style batches (adaptive allocation off) and 4.0 batches over comparable periods and compare the two. Each figure comes with a 90% interval and a small-sample flag.
