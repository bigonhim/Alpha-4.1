# AlphaGo 4.1: upgrades from the BRAIN training material

**Starting point:** AlphaGo 4.0, copied from `Desktop\New-Q\app`.

**Sources:** the 14 training zips, about 87 articles in all. Folders: `n1`, `n2`, `n3`, `n4`, `n5`, `adv1`, `adv2`, `bg`, `cons 1`, `cons 2`, `data1`, `data2`, `further docs`, and the ACE API library (`ACE_API__Gold_`). `n1 (1).zip` is an identical copy of `n1.zip`. `further docs` was added in the third pass (below).

**Rule kept from 4.0:** BRAIN's own check results stay authoritative. Every number in this document is a *fallback* used to:
- pre-screen before spending a simulation;
- explain a failure;
- choose a repair.

When BRAIN reports a limit, that limit wins. Wherever the sources disagree or are unclear, the value is kept configurable and marked as such.

---

## Part 1: Upgrade outline

The upgrades are grouped by what they improve.

### A. Correct rules: one rulebook for every test (`knowledge/rulebook.py`)

4.0 spread its fallback thresholds across several files, and some were wrong for consultants. For example, the evaluator fell back to Sharpe 1.25 at D1, which is the *user* limit, not the consultant one.

4.1 adds one rulebook. It covers every rule below, by account tier (user or consultant), region, delay and alpha type.

| Rule | Value (from the sources) |
|---|---|
| IS Sharpe / Fitness (user) | D1: > 1.25 / > 1.0. D0: > 2.0 / > 1.3 |
| IS Sharpe / Fitness (consultant) | D1: > 1.58 / > 1.0. D0: > 2.69 / > 1.5 |
| CHN | D1: Sharpe ≥ 2.08, Returns ≥ 8%, Fitness ≥ 1.0. D0: 3.5 / 12% / 1.5 |
| CHN robust universe | the robust universe keeps at least 40% of returns and Sharpe |
| Turnover | regular: 1%–70%. SuperAlpha: 2%–40%. IND: cap 40% |
| Weight | max weight < 10% (OS: < 8% in USA) |
| Sub-universe | TOPxxx: `sub ≥ 0.75·√(sub_size/size)·Sharpe`. Fixed ratios: ASI MINVOL1M 0.295, USA ILLIQUID_MINVOL1M 0.41, EUR ILLIQUID_MINVOL1M 0.355 |
| IS-Ladder (consultant) | Exact D1/D0 tables for 2–10 years. Pass thresholds × 0.85 when turnover < 30% |
| ATOM (single dataset) | instead of the IS-Ladder: last-2-year Sharpe ≥ 2.38 (D1) / 3.96 (D0), × 0.85 when turnover < 30% |
| Self / prod correlation | < 0.7, or Sharpe at least 10% above every alpha it correlates with |
| GLB | Sharpe ≥ 1 in each of AMER, APAC and EMEA |
| ASI | Japan robustness Sharpe ≥ 1. Robust universe keeps at least 90% |
| ASI, JPN, HKG, KOR, TWN | Max Trade ON, or investability-constrained Sharpe > 0.7 × Sharpe |
| ILLIQUID universes | the most illiquid half keeps at least 52.5% of after-cost Sharpe |
| Classification tags (never block submission) | Cluster (≥ 1.58, or ≥ 1 in KOR/TWN/HKG/IND/GBR/DEU) and Pool Orthogonal (≥ 1.58) |
| Margin | `returns / (504 × turnover)` |

**Status messages.** BRAIN reports failures in a fixed 9-step order. The rulebook reproduces that order, so the app reports the *first* thing BRAIN will complain about, for example "Improve Sharpe or reduce turnover".

### B. A local pre-test before every check and submit (`engine/pretest.py`)

Every alpha is pre-tested locally from its IS stats, yearly stats and expression. The pre-test needs no simulation quota. It reports:
- **IS-Ladder:** the exact evaluation from yearly Sharpe, including the 0.85 relief.
- **ATOM:** the dataset count, ignoring grouping fields. `inst_pnl` and `convert` count as pv1. Then the 2-year Sharpe test.
- **Power Pool shape:**
  - at most 8 operators (backfills exempt) and at most 3 non-grouping fields;
  - Sharpe ≥ 1;
  - a description with the three required parts.
- **Pyramids:** at most 2 per alpha, each pyramid being region × delay × category.
- **Region checks:** BRAIN's own check values are read where they exist, for example:
  - `LOW_GLB_AMER_SHARPE`;
  - `LOW_ASI_JPN_SHARPE`;
  - `LOW_ROBUST_UNIVERSE_SHARPE`.
- **High-turnover classes:** the base rule, then classes 1–4, with the re-simulations each class needs.
- **Margin:** must be > 4 bps for Fast D1, ≥ 10 bps (advised) in TWN, and > 5 bps (advised) for EUR TOPCS1600.

### C. Settings sanity (the pre-simulation linter, `engine/v4/capabilities.py`)

The linter now flags these settings problems:
- `group_neutralize` as the last operator requires Neutralization NONE, Decay 0 and Truncation 0.
- Nested `group_neutralize(group_neutralize(...))` is an anti-pattern: the second neutralization partly undoes the first.
- Max Trade must be ON in HKG, KOR and TWN, and is recommended in ASI and JPN.
- maxTrade and maxPosition cannot both be ON.
- GLB and ASI are D1 only. Delay 0 is available in USA, EUR and CHN, as BRAIN's options confirm.
- Lookbacks outside the simple set (5, 20/21/22, 60/63/66, 120/126, 250/252) are flagged.
- Fast D1:
  - Delay must be 1, in USA.
  - Returns and price must come from the mandatory fields `pv98_vwap_15m_delay_minus_1_returns_fast_d1` and `usa_vwap_15m_delay_minus_1_fast_d1`.
  - Vector `_fast_d1` fields must be wrapped in `vec_*`.

### D. Neutralization intelligence (`knowledge/rulebook.py`, `knowledge/taxonomy.py`)

- **First neutralization by dataset category,** from the "Neutralization" article:

  | Category | Neutralization |
  |---|---|
  | fundamental, analyst, earnings, short interest | Industry |
  | news | Subindustry |
  | option | Market or Sector |
  | price/volume | Market or Sector |
  | sentiment, social media, insiders | Industry or Subindustry |
  | institutions | Sector or Industry |
  | macro | Market or Sector |
  | model | sweep all |

- **Multi-country regions** (EUR, ASI, GLB, AMR) try COUNTRY first, plus double-neutralization variants:
  - `group_neutralize(x, densify(group_cartesian_product(industry, country)))`;
  - USA: sector × grouping field.
- **Risk-model neutralization** (SLOW, FAST, SLOW_AND_FAST, REVERSION_AND_MOMENTUM, STATISTICAL, CROWDING) is chosen by turnover:
  - SLOW for slow alphas.
  - FAST or SLOW_AND_FAST only when turnover is high.
  - RAM for price-contaminated fundamental ratios.
  - STATISTICAL is avoided in ASI because of robust-universe failures.
- **Repair moves for correlation failures:** STATISTICAL, CROWDING or RAM; a double-neutralization wrapper; or a Fast D1 delta.

### E. Region profiles (`knowledge/regions.py`)

There is one profile per region: USA, EUR, ASI, GLB, CHN, JPN, HKG, KOR, TWN, IND, AMR, GBR and DEU. Each profile records:
- the delays BRAIN allows;
- the mandatory and recommended Max Trade setting;
- turnover caps (hard and advised);
- the margin target;
- whether `-1 × alpha` mirrors the alpha. In CHN, KOR and TWN it does not, so a negative alpha is *re-simulated* there, never assumed flipped;
- the region-specific checks;
- the recommended datasets from the articles;
- the porting paths:
  - EUR TOP1200 → TOP2500 / TOPCS1600;
  - EUR → GBR / DEU;
  - ASI → IND / HKG / KOR / TWN;
  - USA, EUR, ASI → GLB TOPDIV3000;
  - CHN TOP2000 → TOP2000U;
  - USA TOP3000/1000/500 → TOPSP500;
  - JPN → ASI.

The profiles feed the evaluator, the linter, the LLM prompt and the robustness and porting tasks.

### F. Template and idea library (`knowledge/library.py`)

The library holds **24 runnable templates** (written in the app's `{f}`, `{f2}`, `{d}`, `{g}` placeholders) and **18 reference examples** (verbatim or article expressions with real field names). The runnable templates join the template factory used by research tasks and the Autopilot; both sets go into the LLM knowledge pack with their economic hypothesis. Ideas that need a specific dataset or a multi-step program stay references rather than templates. The material covers:
- **Template articles (n3):**
  - CAPM residual and beta via `ts_regression`;
  - option Greeks put–call spread;
  - estimate vs actual;
  - DuPont;
  - Gordon growth;
  - PEG;
  - analyst term structure;
  - profit-to-size;
  - the generic `<group_op>(<ts_op>(<fundamental>, d), <group>)`.
- **Inspirations (n4):**
  - 12-month cycle, Beneish M-score, FSCORE + reversal, CAGR;
  - credit quality, currency momentum, Donchian channels, downside beta;
  - fund holdings, low volatility, PEAD, R&D;
  - reversal during earnings, short interest, trade momentum;
  - cross-sectional vs time-series rules.
- **Power Pool workshops (n2):**
  - ASI templates 1–5 (profitability efficiency, robust double-country z-score, revisions, short-interest variance, country × industry);
  - GLB T1–T7;
  - Workshop-01 T1–T9: event / `trade_when`, `if_else` broadening, regression slope, peer gap, `vector_neut`.
- **Double neutralization and Fast D1 delta** (`x_fast_d1 - x`) wrappers.

### G. Competitions and alpha types (research goals)

The Autopilot goals grow from 4 to 10 (the nine below plus `theme`). Each goal changes the LLM brief; `power_pool` and `fast_d1` also filter out ideas that cannot count before they are simulated.

| Goal | What it targets |
|---|---|
| `general` | every regular submission test |
| `power_pool` | Sharpe ≥ 1, ≤ 8 operators, ≤ 3 fields, correlation < 0.5, theme match, three-part description |
| `pyramid` / `genius` | as in 4.0, plus the Genius tie-breakers: few operators and fields per alpha, many distinct ones overall |
| **`atom`** (new) | one dataset, last-2-year Sharpe ≥ 2.38 / 3.96 |
| **`high_turnover`** (new) | USA, turnover > 20%, built from changes, surprises and events (not noise); classes 1–4 |
| **`fast_d1`** (new) | USA `_fast_d1` fields, mandatory price/return fields, must beat its D1 twin, margin > 4 bps |
| **`d0`** (new) | USA/EUR/CHN, liquid universes, event `trade_when` ideas, 5 D0 submissions a month |
| **`region_agnostic`** (new) | D1, SMALL/MEDIUM/LARGE universe mapping, fields covering ≥ 2 regions, ≥ 2 children must pass |

**Power Pool quotas for pure Power Pool alphas:**
- weeks 1–2: 4 a day;
- weeks 3–4: 2 a day;
- weeks 5–6: 1 a day;
- after that: 1 a day, 10 a month per scope, and the alpha must match a theme.

A hybrid alpha (Power Pool + Regular or ATOM) is exempt from these quotas.

**Themes.**
- A parser for BRAIN's theme rule text `region in (...), delay in (...), category in (...)` is available (`engine.themes.parse_rule` / `rule_matches`).
- The current **ASI/D1 Power Pool Dec'26** theme (23 Nov – 20 Dec 2026) is seeded with its gates and recommended settings: MINVOL1M, SLOW or COUNTRY neutralization, decay 4, truncation 0.08, Max Trade ON.

### H. LLM knowledge pack (`knowledge/pack.py`)

The fixed rules text is rewritten from the rulebook, so the AI is given the exact consultant thresholds, the ladder, the ATOM, Power Pool and high-turnover rules, and the neutralization table. Each prompt also gets that region's profile, for example:
- "CHN: Returns ≥ 8%, −alpha is not a mirror";
- "GLB: AMER/APAC/EMEA ≥ 1".

It also gets the do's and don'ts:
- simple windows;
- refine ideas, not parameters;
- no added noise to beat correlation;
- no `^` operator;
- change one thing per iteration;
- decide the sign before testing.

### I. API reliability (from the ACE library)

- BRAIN's per-second and per-minute headers (`x-ratelimit-remaining-second`, `x-ratelimit-remaining-minute`) are now read. Requests pause *before* a 429 instead of after one.
- The simulation payload matches ACE's `generate_alpha` defaults, which are already in place.

### J. Evaluator fixes (`engine/evaluator.py`)

- **Fallback limits** follow the account tier: consultant by default (configurable in `brain.account_tier`: `consultant` or `user`).
- **CHN returns check:** a missing CHN returns check is treated as a failure when returns are below 8% / 12%.
- **No automatic sign flip** in CHN, KOR or TWN.
- **The rulebook's status message** (the first message BRAIN would show) is part of every pre-test.

---

## Part 2: What was implemented

Version **4.1.0**. Full test suite: **455 passed** (427 from 4.0, plus 28 new in `tests/test_upgrade_41.py`; four older Python-alpha tests were updated to BRAIN's documented contract).

### New modules

| File | What it holds |
|---|---|
| `alphago/knowledge/rulebook.py` | Every submission rule as data and pure functions: tier/region/delay/type thresholds (CHN returns, IND turnover cap, SuperAlpha turnover), IS ladder (`is_ladder`, low-turnover relief), ATOM 2-year limit, sub-universe cut-off (TOP formula and fixed MINVOL/ILLIQUID ratios), correlation rule (< 0.7 or Sharpe +10%), BRAIN's status-message order, margin, HTVR classes 1–4, Fast D1 rules, D0 regions and quota, Power Pool shape / quota / three-part description, region-agnostic children, neutralization order by dataset category, double and partial-country neutralization, simple windows, Osmosis and Genius constants, and `rules_text()` for the LLM. |
| `alphago/knowledge/regions.py` | Profiles for USA, EUR, ASI, GLB, CHN, JPN, HKG, KOR, TWN, IND, AMR, GBR, DEU: Max Trade (required / recommended / optional), turnover caps, sign-mirror, multi-country, extra checks, datasets, porting paths, tips. |
| `alphago/knowledge/library.py` | 24 runnable templates (`lib_<id>` families) and 18 reference examples, with source and hypothesis. |
| `alphago/engine/pretest.py` | `pretest()` (pure) and `pretest_alpha(alpha_id)` (reads the local database): every test BRAIN will run, with BRAIN's own value or limit used whenever it reported one, plus classes (Regular, ATOM, Power Pool, HTVR, Pyramid), the status message and fix playbooks. |
| `alphago/engine/followups.py` | Follow-up simulations that settle special classifications: HTVR re-runs (Max Trade ON, TOP200, TOP500, REVERSION_AND_MOMENTUM), region-agnostic children (same alpha in USA / EUR / ASI / GLB on the mapped universe size), the D0 twin and the Fast D1 plain-D1 twin. Runs as the `followups` job through the normal simulator; results are stored and read by the pre-test. Also counts D0 submissions this month. |
| `alphago/knowledge/python_spec.py` | BRAIN's Python Alpha contract (third pass). |
| `tests/test_upgrade_41.py` | 28 tests covering all of the above. |

### Changed behaviour

| Area | Change |
|---|---|
| Fallback limits (`engine/evaluator.py`) | When BRAIN's checks give no limit, the account tier's limit is used (consultant: Sharpe 1.58 D1 / 2.69 D0; user: 1.25 / 2.0). New setting `brain.account_tier`, default `consultant`. BRAIN's limits still win. |
| CHN | A missing returns check fails below 8% (D1) / 12% (D0). |
| Sign flip | Uses the region profile: no automatic −alpha in CHN, KOR, TWN. |
| Neutralization defaults | By dataset category, per the training article: fundamental / analyst / institutions → INDUSTRY; news / social → SUBINDUSTRY; option / price-volume → SECTOR. Multi-country regions (ASI, EUR, GLB, AMR) start with COUNTRY unless a theme forces another. |
| Max Trade | Research tasks turn Max Trade ON where it is required or recommended (if your account offers the setting). The linter errors when it is required and off; the pre-test advises when it is recommended. |
| Linter (`engine/v4/capabilities.py`) | New rule lints: `group_neutralize` last but settings still neutralize / decay / truncate; nested `group_neutralize`; unusual windows; Max Trade; Fast D1 field rules. |
| Template factory | The 24 library templates are enumerated **after** the core window sweep (one window each), so a small budget still reaches the core sweep's near misses. They are left out of the short catalog text, since the pack lists them separately. |
| Autopilot goals | New: `atom`, `high_turnover`, `fast_d1`, `d0`, `region_agnostic`, `theme`. `power_pool` and `fast_d1` drop ineligible ideas before simulation. |
| LLM pack | The rulebook text, a region brief, the library and the region's reference examples go into every prompt prefix. |
| Themes | The ASI/D1 Power Pool Dec'26 theme (23 Nov – 20 Dec 2026, MINVOL1M, SLOW, decay 4) is added at start-up if missing. Theme-rule parser added. |
| API pacing (`brain/ratelimit.py`, `brain/client.py`) | After each response, the client reads `x-ratelimit-remaining-second` / `-minute`: no requests left this second → the bucket waits 1 s; ≤ 1 left this minute → it waits 60 s. This mirrors the ACE library. |
| Alpha detail dialog | New **Submission pre-test** panel: every test with value, limit and source, the status message BRAIN would show, and next steps. It is read-only and never submits. |

### Second pass: the items left open in the first pass

| Item | Now |
|---|---|
| HTVR classes 2–4, region-agnostic children, D0, Fast D1 twin | **Run follow-up simulations** button in the alpha's pre-test (job `followups`). Classes, children passing, D0 limits and "beats its twin" appear in the pre-test and in the alpha's classes. They use simulation quota, and a run done before is reused. |
| D0 monthly quota | The pre-test counts this calendar month's D0 submissions against the quota of 5. |
| IS ladder / ATOM without PnL | **Load PnL & re-test** button: downloads the daily PnL, stores it, and re-runs the pre-test. |
| Themes | **Paste announcement…** on the Themes page reads name, dates, region, delay, universe, neutralization, decay, multiplier and the rule. The rule's categories now steer which dataset a theme task researches. Themes have a new `rule` field. |
| Osmosis | Osmosis Review adds the allocation-guide checks: at least 3 full scopes (≥ 10 alphas, exactly 100,000 points), alphas above 20% turnover, Max Trade OFF in regions where it is advised, and alphas that lose ≥ 60% of Sharpe under investability constraints (when BRAIN reported that Sharpe). |
| Genius | The tie-breakers are also worked out locally from this quarter's submitted expressions (backfills not counted), and the page shows the level access table. |
| Account type | Toggle on the **BRAIN Platform** page; switching it re-works the verdicts of unsubmitted alphas. |

### Still limited by what BRAIN provides

- **HTVR class 1 (after-cost Sharpe)** is filled in only when BRAIN's IS summary carries an after-cost Sharpe; otherwise the pre-test lists it as needed.
- **Themes** still come from BRAIN's notifications; there is no theme API, so the announcement has to be pasted.
- **Thresholds** are fallbacks transcribed from the training material (Dec 2026). BRAIN's own check answers override them; update the rulebook after any announced change.

### Third pass: `further docs.zip`

This zip was missed in the first two passes. It holds 7 saved BRAIN articles:

| Article | Used for |
|---|---|
| Brain Python Alphas | `knowledge/python_spec.py`: the `@alpha(data, store)` contract. It is now the built-in reference for the AI, so pasting docs is optional. The **code check enforces it**: an `@alpha` entry point, exactly two parameters, no `"universe"` in data, only `from brain.alphas import alpha` from BRAIN, NumPy-scalar `extend` values, no writes into the read-only data arrays, and returns ending in `.astype(np.float32)` (a warning). GLB is refused. Lookback is set to the largest window used when BRAIN's options list it. |
| How to translate Fast Expression Alpha into Python Alpha | The translation prompt now has the article's five parts: the expression, the **descriptions of its operators and fields from the synced catalogue**, the contract, and an example. VECTOR fields are flagged. Enter an alpha id to translate it; the Python alpha is then **tagged `from_<id>`** on BRAIN, as the article asks. |
| What is a SuperAlpha? | The SuperAlpha page has a **Component activation** choice (IS / OS) and an **OS reality check** that simulates the SuperAlpha both ways and flags an OS Sharpe below 70% of the IS one. The AI rules state the IS-then-OS workflow. |
| Sentiment1 dataset | Three reference ideas with the real field names (`snt1_cored1_score`, `snt1_d1_earningssurprise`, `snt1_d1_buyrecpercent` / `snt1_d1_analystcoverage`), and the article's advice in the AI rules (decay fast sentiment; lookbacks above ~63 days go stale; check long/short counts). |
| How can you avoid duplicate simulations? | Already done, and more precisely: the app hashes the canonical expression together with the settings, reuses the existing alpha id and never pays twice. No change needed. |
| Documentation for ACE API Library | Same content as `ACE_API__Gold_.zip`, already used (rate-limit pacing, payload defaults). |
| Global SuperAlphas | The saved page has **no article text**: it was saved before its content loaded, so only the menu and scripts are in the zip. Save it again from BRAIN to have it used. |

### Environment

`OVJ-Q\.venv` is installed and the test suite runs with it (498 passed, including the UI tests below). The network kept truncating downloads (pip received a cut-off package index), so the packages were copied from the working `New-Q` environment (same Python 3.11.9), and the project folder was registered with a `.pth` file instead of `pip install -e` (which needs the `wheel` package, not downloadable at the time). When the connection is stable, `AlphaGo.bat --update` does a normal reinstall.

### UI check

- **UI tests (`tests/test_ui_41.py`, 43 tests).** These open every page in the menu in NiceGUI's user simulation and fail on any logged error. They also drive the 4.1 controls: the pre-submission test, follow-up simulations, Paste announcement, and the account-type toggle.
- **Real browser.** The app ran headless with a separate data folder. Every one of the 34 pages, plus the three collapsed sections that hold tables, was opened in Edge and read through the DevTools protocol. Each page showed its content, with no JavaScript errors or warnings, no error popups, and no warnings in the app log.
- **Fixed during this check (also present in 4.0).** Three tables start hidden: the Autopilot approval list, the batch history and its detail, and the Osmosis allocation history. AG Grid sized their columns while they had no width and logged warning #29 in the browser console. They are now sized when they become visible (`ui/pages/autopilot.py`, `ui/pages/osmosis_review.py`).
- **Data compatibility.** 4.0 loads a `settings.json` saved by 4.1 without error, ignoring the new fields. The database schema is unchanged.
- [RUN_GUIDE.md](RUN_GUIDE.md) is updated for 4.1.
