# AlphaGo 4.0 implementation report

**Source:** AlphaGo 3.1 (`Alpha-3.1/Alpha-3.1`), with selected ideas from `alpha-harness`.
**Output:** this folder.
**Version:** 4.0.0.

## What was done

**Engine**

AlphaGo 3.1 was upgraded in place into a research platform.

- A new package, `alphago/engine/v4/`, holds 19 modules. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- Every candidate now goes through one pipeline: allocation → generation → two-stage critic → prepare → approval → simulation → diagnosis / repair → robustness → certification.
- Every candidate carries a full identity and its lineage.

**Changes to 3.1 files** (all additive):
- `db/models.py`: new tables and columns.
- `db/migrations.py` (new) and `db/engine.py`: migrations, with a backup first.
- `config.py`: `TargetSettings` and `V4Settings`.
- `engine/simulator.py`: lineage, `cancel_queued`.
- `engine/autopilot.py` (Autopilot 2.0):
  - pause / resume, emergency stop, time limit, approval gate;
  - allowed moves and generators, adaptive allocation, the REPAIR move, an activity log.
- `engine/research.py`: task kind `tpe`.
- `engine/generators.py`: the DECORRELATE move.
- `llm/schemas.py`, `llm/prompts.py` and `llm/prompts/*.j2`: 5 new prompts, with a purpose and schema for each prompt.
- `services.py`: registers the 4.0 jobs.
- `ui/layout.py` and `ui/pages/autopilot.py`: navigation and Autopilot 2.0 controls.
- New UI: `ui/pages/v4.py` (11 pages).

## Verification (measured)

| Check | Result |
|---|---|
| Full test suite | **427 passed**, 0 failed (3.1: 385) |
| New tests | 42 in `tests/test_v4.py` covering:<ul><li>migrations, allocation, KPIs, certification (missing ≠ pass);</li><li>robustness splits, decorrelation judge, TPE and stall detection;</li><li>hypotheses (including malformed output), grammar, Pareto, field scoring;</li><li>Prompt Lab (mocked LLM), redaction, memory export, pipeline, approve / reject of pending candidates;</li><li>Autopilot pause / resume, the no-submit guard, performance;</li><li>a UI smoke test for every new page.</li></ul> |
| Lint | 109 findings, the same as 3.1; the new modules have none |
| App start | started headless on a fresh profile; migrations 1–3 applied; all 12 new or changed pages rendered (screenshots in `docs/user-guide/v4/`) |
| Engine benchmark | [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) |

## Constraints kept

- **Never auto-submits.** Submission stays the 3.1 manual flow, confirmed by you.
- **Unknown stays unknown.** Missing, pending or errored checks are never counted as a pass. Unknown metadata is shown as unknown.
- **No invented BRAIN behaviour.**
  - Official limits come from your own BRAIN check results.
  - Field metadata comes from the synced BRAIN catalogue.
  - Built-in fallbacks are labelled as built-in.
- **No secrets stored.** Credentials stay in Windows Credential Manager. Traces are redacted. Exports exclude raw payloads. The ZIP excludes databases, logs, settings and `.venv`.
- **Mocks are labelled and no live BRAIN validation is claimed.** No live BRAIN run was made.
- **3.1 features and data preserved.** All 23 3.1 pages remain, and migrations only add. Existing databases are backed up first.

## Known limitations

- **Alpha yield on BRAIN is untested.** The 4.0 KPI is in place to measure it from your own runs.
- **Stage B critique is off by default** (`v4.critic_stage_b`) because it costs one LLM call per batch.
- **Prompt Lab scores measure output shape and validity only.**
- **Relevance in Field Intelligence is a word-overlap heuristic,** and the page says so.

## Note from the build session

While checking the CLI, the app was started once by mistake without `ALPHAGO_HOME`. That run created a new, empty profile at `%APPDATA%\AlphaGo`: a fresh database with migrations 1–3 and a log. No profile existed there before, so no existing data was touched. You can delete that folder if you don't use it.
