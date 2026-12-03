# AlphaGo 4.0 — Architecture

AlphaGo 4.0 is AlphaGo 3.1 with a research platform built on top (`alphago/engine/v4/`). No 3.1 module was removed. The 3.1 engine (simulator, evaluator, refinement, research tasks, Autopilot, BRAIN client) is still the base. The 4.0 modules wrap it and feed it.

## 1. One pipeline

Every candidate is made through one path, whichever screen starts it: Autopilot, Generator Dashboard, Hypothesis Studio or Evolution Lab.

```
allocate (Thompson-sampling bandit over generator arms, floor/cap, override)      v4/allocation.py
   → generate (arms: llm, template, mutation, evolution, crossover, grammar,        v4/generators.py
               hypothesis; each stamps generator, version, seed, move, params)
   → critic.review   Stage A deterministic (always): syntax, fields, operators,     v4/critic.py
                     settings, BRAIN op count, exact + near duplicates
                     Stage B AI economic critique (opt-in) — can only drop/revise
   → simulator.prepare  validate, de-duplicate, caps, lineage (root_id, generation) engine/simulator.py
   → approval (status "new") or enqueue (status "approved")                         engine/simulator.py
   → BRAIN simulation → evaluator verdict                                           3.1 engine
   → diagnosis + repair bandit / decorrelation                                      v4/diagnosis.py, v4/correlation.py
   → robustness evidence (train / validation / held-out test)                       v4/robustness.py
   → certification (official | targets | robustness kept apart)                     v4/certification.py
```

The pipeline is `v4/pipeline.py`: `generate_batch` and `run_pipeline`. **Nothing in the pipeline submits an alpha.** A test (`test_nothing_in_v4_submits`) guards this.

## 2. Modules

| Module | Purpose (master prompt part) |
|---|---|
| `trace.py` | AI decisions, the activity log and user decisions. `redact()` strips credential-like keys before anything is stored. |
| `capabilities.py` | Metadata freshness and its source (live / cached / built-in / unknown). Official limits are those observed in your own BRAIN check results. You can confirm capabilities. |
| `hypotheses.py` | Structured economic hypotheses: mechanism, direction, horizon, falsification. Modes are EXPLORE, EXPLOIT, RECOMBINE, SIMPLIFY and DECORRELATE. Cards are validated against the synced catalogue, and status is set from evidence. |
| `fields.py` | Field intelligence. Novelty and quality come from BRAIN metadata, success from your outcomes, relevance from word overlap. Unknown parts are excluded from the score. |
| `generators.py` | Generator arms with a shared identity stamp. Includes AST-aware crossover and a typed grammar. |
| `allocation.py` | Adaptive allocation. Falls back to your static mix until an arm has `allocation_min_samples` simulations. |
| `kpi.py` | Headline KPI: unique submission-ready alphas per 1,000 simulations, with Wilson 90% intervals. Also per-generator KPIs. |
| `critic.py` | Two-stage critic. |
| `diagnosis.py` | Diagnosis report: failing checks, gaps, causes marked measured / modelled / assumed. Repairs are ranked by your own success record. |
| `correlation.py` | Self-correlation and production correlation handled as different problems. The decorrelation judge requires a *measured* drop with quality kept. |
| `robustness.py` | Free evidence from PnL (train / validation / test split, yearly stability) and simulated neighbour tests. |
| `certification.py` | Missing, pending and errored checks are never a pass. The outcome is one of *blocked*, *incomplete*, *official_only* or *certified*. |
| `memory.py` | Search, lineage, knowledge graph, lessons and a versioned JSON export (BRAIN raw payloads excluded by default). |
| `tpe.py` | Parameter Search Lab: a Tree-structured Parzen Estimator with a held-out split and stall detection, run as research task kind `tpe`. |
| `evolution.py` | Pareto frontier: maximise Sharpe and Fitness; minimise turnover, operator count and correlation. Breeding goes through the pipeline. |
| `promptlab.py` | Prompt test cases, scored runs, A/B comparison, rollback, and export of the prompt library. |
| `pipeline.py` | The unified pipeline and research-move selection, including REPAIR. |
| `jobs.py` | Background jobs: decorrelate, correlation profile, free robustness, hypothesis status. |

## 3. Autopilot 2.0 (`engine/autopilot.py`)

- **Modes:** Manual (nothing runs on its own), Assisted (every batch waits for approval) and Full (batches run within the daily cap).
- **Limits:**
  - `v4.autopilot_max_minutes` (time limit);
  - `v4.approval_gate_sims` (in Full mode, a batch larger than this waits for approval);
  - allowed research moves;
  - allowed generators;
  - the 3.1 quota share and empty-batch stop.
- **Controls:** pause / resume (the current step finishes first) and **emergency stop**. Emergency stop halts the run and removes *every* queued simulation; simulations already running on BRAIN finish.
- **Logging:** every batch is written to the activity log with *why*, *expected*, *outcome* and *next step*.
- **Never auto-submits.**

## 4. Data

- SQLite through SQLAlchemy async.
- New tables:
  - `hypotheses`, `ai_decisions`, `activity_log`, `allocation_decisions`;
  - `robustness_evidence`, `correlation_records`, `certifications`;
  - `user_decisions`, `prompt_test_cases`, `prompt_runs`, `schema_migrations`.
- New candidate columns: `generator`, `generator_version`, `seed`, `params`, `root_id`, `generation`, `novelty`, `critique`, `research_mode`, `hypothesis_id`.
- Migrations: see [MIGRATIONS.md](MIGRATIONS.md).

## 5. UI

- Built with NiceGUI.
- 11 new pages are in `ui/pages/v4.py`: `/command`, `/ideation`, `/fields`, `/generators`, `/evolution`, `/tpe`, `/repair`, `/certify`, `/memory`, `/prompts` and `/platform`.
- Autopilot 2.0 controls are on `/autopilot`.
- All 3.1 pages are unchanged.

## 6. Honesty rules enforced in code

- **Unknown stays unknown.** KPIs show "unknown"; field scores use `None`; robustness shows `UNAVAILABLE`.
- **Structural novelty is never treated as evidence of low correlation.**
- **Prompt Lab scores measure output shape and validity only, not alpha quality.**
- **Secrets are kept out of stored data.** `redact()` runs before every trace. The memory export excludes BRAIN raw payloads. Credentials stay in Windows Credential Manager.
