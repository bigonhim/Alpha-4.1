# AlphaGo 4.0 implementation checklist

`[x]` = built and covered by tests or a page. `[~]` = built, with the limitation stated.

## Platform
- [x] Unified pipeline with shared candidate identity (generator, version, seed, move, params) and lineage (root, generation): `v4/pipeline.py`, `simulator.prepare`
- [x] Non-destructive versioned migrations with automatic pre-migration backup: `db/migrations.py`
- [x] Traceability: AI decisions, activity log, user decisions; secrets redacted: `v4/trace.py`
- [x] BRAIN capability service: metadata freshness and source, observed official limits, user confirmation: `v4/capabilities.py`

## Research
- [x] Hypothesis ideation (EXPLORE / EXPLOIT / RECOMBINE / SIMPLIFY / DECORRELATE), validated cards, malformed output rejected, status from evidence
- [x] Dataset and field intelligence (BRAIN metadata + own outcomes + relevance; unknown excluded)
- [x] Generators: LLM, template, mutation, evolution, crossover (AST-aware), grammar (typed), hypothesis
- [x] Power Pool filter in the pipeline (3.1 shape rules)
- [x] TPE Parameter Search Lab with a held-out split and stall detection (task kind `tpe`)
- [x] Evolution Lab: Pareto frontier and frontier-led breeding
- [x] Two-stage critic (Stage A always; Stage B opt-in, cannot override A)
- [x] Diagnosis-driven repair ranked by own success record; REPAIR research move
- [x] Decorrelation: self and production correlation kept apart; success needs a measured drop with quality kept
- [x] Adaptive allocation (Thompson sampling, floor, cap, override, fallback to static mix)
- [x] KPI: unique submission-ready alphas per 1,000 simulations with Wilson intervals; per-generator KPIs
- [x] Robustness / out-of-sample evidence with train / validation / test splits; simulated neighbour tests
- [x] Certification: missing, pending or errored is never a pass
- [x] Research memory: search, lineage, knowledge graph, lessons, versioned export (raw payloads excluded)
- [x] Prompt Lab: versions, test cases, scoring, A/B comparison, rollback, prompt-library export

## Autopilot 2.0
- [x] Manual / Assisted / Full modes
- [x] Time limit, approval gate, allowed moves and generators, adaptive allocation switch
- [x] Pause / resume, emergency stop (clears the whole queue)
- [x] Activity log per batch; last allocation shown
- [x] Never auto-submits (test `test_nothing_in_v4_submits`)

## UI (11 areas)
- [x] Command Center, Hypothesis Studio, Field Intelligence, Generator Dashboard, Evolution Lab, Parameter Search Lab, Repair & Decorrelation, Certification, Research Memory, Prompt Lab, BRAIN Platform
- [x] Autopilot 2.0 controls on the Autopilot page
- [x] Pending approval panel (Generator Dashboard) for candidates made by the 4.0 pages
- [x] All 3.1 pages kept

## Quality
- [x] 42 new tests; full suite 427 passed
- [x] No new lint findings
- [~] Live BRAIN validation: not performed (needs your account); all BRAIN-facing tests use mocks

## Docs and packaging
- [x] README section, IMPLEMENTATION_REPORT.md, ARCHITECTURE, MIGRATIONS, BASELINE and BENCHMARK reports, PROMPT_LIBRARY
- [x] `.env.example`, `settings.example.json`
- [x] PDF user guide with screenshots of the 4.0 pages (`docs/AlphaGo_4.0_User_Guide.pdf`)
- [x] ZIP without `.venv`, caches, databases, logs or secrets
