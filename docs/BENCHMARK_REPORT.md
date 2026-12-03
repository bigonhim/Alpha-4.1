# Benchmark report: AlphaGo 4.0 (final)

All numbers below were measured offline on this PC. **None comes from live BRAIN simulation**; see the last section.

## 1. Tests and lint

| Measure | 3.1 baseline | 4.0 |
|---|---|---|
| `pytest -q` | 385 passed | **427 passed**, 0 failed (163 s) |
| New 4.0 tests (`tests/test_v4.py`) | — | 42 |
| `ruff check alphago tests` | 109 findings | **109 findings** (no new findings; all new modules are clean) |

Mocked parts of the tests are labelled in `tests/test_v4.py`:
- LLM answers in the Prompt Lab tests;
- generator and critic stand-ins in the pipeline test.

The 3.1 FakeBrain is used where a BRAIN response is needed. The test harness blocks the real network.

## 2. Engine benchmark (`scripts/benchmark_v4.py`)

```json
{
 "grammar": {"generated": 2000, "valid": 2000, "valid_rate": 1.0, "unique_canonical": 1422},
 "tpe_vs_random": {"runs": 30, "tpe_median_sims": 45.0, "random_median_sims": 92.5,
                   "tpe_mean": 43.5, "random_mean": 116.2},
 "timings": {"pareto_600_alphas_s": 0.4, "tpe_100_asks_s": 0.081, "frontier_size": 109},
 "duplicates": {"exact_duplicates_planted": 3, "caught_by_canonical_hash": 3}
}
```

What each figure means:

- **Grammar arm.**
  - All 2,000 generated expressions passed the local FASTEXPR validator (built-in operator table, not BRAIN).
  - 71% of them were structurally unique.
- **Parameter Search Lab.**
  - The test objective is synthetic (one optimum over a 50 × 21 × 4 grid).
  - TPE reached within 5% of the optimum in a median of **45** evaluations, against **92.5** for random search (30 seeds).
  - This shows the sampler works. It does not predict how many BRAIN simulations a real search will need.
- **Speed.**
  - The Pareto ranking of 600 alphas takes 0.4 s.
  - 100 TPE proposals take 0.08 s.
- **Critic Stage A.** All three planted exact duplicates (whitespace and formatting variants) were caught by the canonical hash.

## 3. What is not claimed

- **No claim about BRAIN alpha yield.** Whether 4.0 raises unique submission-ready alphas per 1,000 simulations can only be measured with your account. The Command Center tracks that KPI from your history with 90% intervals; compare a period with adaptive allocation off against one with it on.
- **No live BRAIN validation was run** for any 4.0 feature.
