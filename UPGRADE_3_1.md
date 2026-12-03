# Alpha-3.1 — what changed

Alpha-3.0's generation, optimisation and prompts, upgraded with the techniques of Alpha Harness, rebuilt on Alpha-3.0's own
FASTEXPR AST, catalogue and database. No new heavy dependencies.

## Generation
- **BRAIN-exact operator counting** (`engine/opcount.py`): every call, infix, comparison, logic, `?:` and minus sign counts,
  repeats each time; `ts_backfill`/`group_backfill` and grouping fields don't. Power Pool (≤8 operators, ≤3 fields) is now
  checked this way everywhere, and the LLM is told the same rules and filtered by them before any simulation.
- **Prompts rewritten** (`llm/prompts.py`): ideation (BRAIN primer, hypothesis mode, evidence-weighted WORKED/MISSED examples,
  unused-operator hints, long/short statement), refine, repair, self_check, describe (3 parts ≥100 chars). New prompts:
  `field_pick`, `evolve_ideas`, `decorrelate`. Same names, versioning and Jinja mechanism as before.
- **Truncation agent** (`engine/truncation.py`): 0.08 broad, 0.06 mid, 0.05 narrow / multi-country / Delay 0.
- **Feedback loop** (`knowledge/pack.py`): `feedback_examples`, `unused_operators`, BRAIN primer in the cached prefix.
- Category-aware backfill helper `backfill_for` (63 days for fundamentals/analyst, 5 for options); legacy templates keep 120.

## Optimisation
- **Evolution Lab** (new task kind `evolve`, `engine/evolve.py`): gene-level mutation, uniform and graft crossover,
  tournament selection, PnL-correlation-diverse parents, train-years-only scoring with the last 2 years held out, early stop
  after 1,000 simulations without a new best. Also feeds Autopilot mutations.
- **Correlation breaker recipes** (`engine/recipes.py`) as new repair fixes: residualize against returns / size, orthogonalize
  against momentum / size, trade the innovation, event gate, country/sector/volatility cluster neutralization. Each notes
  when it leaves Power Pool shape.
- **Field swap by meaning** (`engine/fieldswap.py`): TF-IDF similarity over id and description, tiered by dataset →
  subcategory → category → market, with diverse picks; replaces id-string similarity.
- **Scoring** (`engine/objectives.py`): blended utility × (1 + pass rate), structural-check penalties, implausible-Sharpe (>10)
  rejection in the evaluator, train-figures when a test period exists.
- **Refusal learning** (`engine/refusals.py`): a setting BRAIN refuses in one market is held back for that market only.

## Settings (Screening card)
`truncation_agent`, `learn_refusals`, `implausible_guard`, `power_pool_strict`, `favour_unused_operators`, `evolve_holdout`,
plus `evolve_population`, `evolve_mutation_rate`, `evolve_max_corr`, `evolve_keep_decay` in settings.json.

## Added in the second pass
- **Settings Sweep** (`engine/sweep.py`, task kind `sweep`, "Sweep markets…" on the Alphas page): a proven alpha, unchanged,
  in every market where all its fields (grouping fields too) are synced. One run per market first, then the other
  neutralizations and the maxTrade/maxPosition pairs BRAIN accepts (never both ON; NONE neutralization skipped unless a
  constraint holds the book), truncation from the agent, optional decay sweep, batches of ten kept in one market and shuffled.
  `maxPosition` now counts in the settings hash.
- **Shape Lab** (`engine/shapes.py`, task kind `shapes`): the six shapes cs / ts / group / cs(ts) / ts(ts) / group(ts) written
  from this account's own operator catalogue, with category-aware backfill, sampled adaptively (every field once, then
  Thompson sampling per slot on the utility score; no Optuna). Near misses are repaired like a Search Lab.
- **PnL-correlation parent filter**: Evolution Lab and Autopilot mutations keep parents apart by the correlation of their daily
  PnL (`evolve_max_corr`, default 0.5; missing PnL is fetched for the best few, no simulation cost).
- **Prompts now called**: `decorrelate` drives AI repair of a correlation failure (settings stay untouched); `evolve_ideas`
  writes a share of each Evolution Lab generation (`evolve_llm_share`, default 25%, validated and Power-Pool-counted);
  `field_pick` (`generators.pick_fields`: TF-IDF shortlist, then the AI, invented ids dropped) shortlists fields for the
  hypothesis typed into the new Autopilot "Your hypothesis" box.
- **Category backfill** is an opt-in switch (`category_backfill`, Screening card) for the template factory, so existing
  expressions and history stay identical by default. Shape Lab always uses it.

## Still not done
A UI screen for field_pick on its own (it works through the hypothesis box), and the Harness "Fields Sampler" as a separate
task (the similarity engine behind it powers the repair field swap). Neither needs more than a dialog on top of
`generators.pick_fields` / `engine.fieldswap`.

Tests: `tests/test_upgrade_31.py` (33 new); full suite 371 passing (one Windows-only test excluded on Linux).

## Third pass: catalogue sync, taxonomy, search, and everything wired together

**Sync.** `sync_all_markets` (Sync page → "Sync ALL markets", also run once automatically on first start) reads every offered
market in one bulk `GET /data-fields` request at `version=3.0`, derives datasets from the fields, enriches them from one
details read per region, prunes rows BRAIN no longer lists, and retries. Region ALL is paged per dataset. The number of
markets side by side is `brain.catalog_markets`.

**Taxonomy.** `knowledge/taxonomy.py` is the single source for a dataset's kind (fundamental, analyst, ..., macro): speed,
decay, neutralization, truncation, NaN handling, windows and back-fill all come from it. `classify` accepts a category, a
subcategory, a name, a description, or a kind key.

**Search and pyramids.** `engine/fieldsearch.py` (BM25 with region/delay/universe/dataset/kind/type/new/coverage filters,
shown in Dataset Intel → "Find fields…"); `engine/pyramids.py` (open pyramid grid).

**Wired together.**
- The stored `op_count` of every alpha and candidate is now the BRAIN-exact count (`opcount.brain_op_count`); a one-time
  recount (`ingest.recount_operators`, KV flag `opcount_v2`) runs at startup, so Genius, Power Pool, AQP and the tables agree.
- Research tasks, the Shape Lab and idea generation take their settings, windows and back-fill from the dataset's taxonomy kind.
- AI prompts see each dataset's kind, subcategory, "NEW" fields and per-field subcategory.
- Field swaps and the Fields Sampler use the subcategory tier of the field text.
- The dataset opportunity score gives new fields a bonus (up to +15%).
- New setting `auto_followups` (Screening card; default off): the daily plan also queues a Settings Sweep and a Fields
  Sampler over the best new alphas, once each.
- The alpha detail page has "Sweep markets…" and "Swap fields…" beside Repair; the new-task dialog hides the dataset picker
  for the Evolution Lab.
