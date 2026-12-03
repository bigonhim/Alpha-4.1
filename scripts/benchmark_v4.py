"""Offline benchmark of the AlphaGo 4.0 engine pieces that can be measured without BRAIN.

Run:  .venv\\Scripts\\python.exe scripts\\benchmark_v4.py

It does NOT measure alpha quality on BRAIN (that needs your account and live simulations); it measures
  1. grammar generator validity (local FASTEXPR validator, built-in operator table),
  2. TPE vs random search on a synthetic objective (simulations needed to get within 5% of the optimum),
  3. Pareto-frontier and TPE runtime,
  4. critic stage A duplicate detection on a synthetic batch.
Output: JSON on stdout (pasted into docs/BENCHMARK_REPORT.md).
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ALPHAGO_HOME", tempfile.mkdtemp(prefix="alphago-bench-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from alphago.engine.v4.evolution import Point, pareto_ranks  # noqa: E402
from alphago.engine.v4.generators import grammar_expression  # noqa: E402
from alphago.engine.v4.tpe import TPE, Space  # noqa: E402
from alphago.fastexpr import canonical_hash, validate  # noqa: E402


def grammar_validity(n: int = 2000) -> dict:
    rng = random.Random(0)
    fields = ["close", "open", "high", "low", "volume", "returns", "vwap", "cap", "adv20"]
    exprs = [grammar_expression(rng, fields, slow=bool(i % 2)) for i in range(n)]
    ok = sum(validate(e).ok for e in exprs)
    return {"generated": n, "valid": ok, "valid_rate": round(ok / n, 4),
            "unique_canonical": len({canonical_hash(e) for e in exprs})}


def objective(p: dict) -> float:
    # smooth synthetic landscape with one optimum (w=120, d=6, g=2) plus noise-free ridges
    return -((p["w"] - 120) / 60) ** 2 - ((p["d"] - 6) / 5) ** 2 - (0 if p["g"] == 2 else 0.6)


def sims_to_target(sampler: str, seed: int, budget: int = 300) -> int:
    space = Space("f({w},{d},{g})", {"w": list(range(5, 255, 5)), "d": list(range(0, 21)), "g": [0, 1, 2, 3]})
    best_possible = 0.0
    target = best_possible - 0.05 * 3          # within 5% of the objective's range (≈3)
    if sampler == "tpe":
        t = TPE(space, startup=20, seed=seed)
        for i in range(budget):
            p = t.ask(1)[0]
            v = objective(p)
            t.tell(p, v)
            if v >= target:
                return i + 1
        return budget
    rng = random.Random(seed)
    for i in range(budget):
        p = {k: rng.choice(v) for k, v in space.params.items()}
        if objective(p) >= target:
            return i + 1
    return budget


def tpe_vs_random(runs: int = 30) -> dict:
    tpe = [sims_to_target("tpe", s) for s in range(runs)]
    rnd = [sims_to_target("random", s) for s in range(runs)]
    return {"runs": runs, "tpe_median_sims": statistics.median(tpe), "random_median_sims": statistics.median(rnd),
            "tpe_mean": round(statistics.mean(tpe), 1), "random_mean": round(statistics.mean(rnd), 1)}


def timings() -> dict:
    rng = np.random.default_rng(0)
    pts = [Point(str(i), {"sharpe": float(rng.normal(1.3, .3)), "fitness": float(rng.normal(1, .2)),
                          "turnover": float(rng.uniform(.05, .6)), "ops": float(rng.integers(2, 9)),
                          "corr": float(rng.uniform(.2, .8))}, None, None, None) for i in range(600)]
    t0 = time.perf_counter()
    pareto_ranks(pts)
    pareto = time.perf_counter() - t0
    t = TPE(Space("f({a},{b})", {"a": list(range(40)), "b": list(range(40))}), startup=10, seed=1)
    t0 = time.perf_counter()
    for _ in range(100):
        p = t.ask(1)[0]
        t.tell(p, -abs(p["a"] - 20))
    return {"pareto_600_alphas_s": round(pareto, 3), "tpe_100_asks_s": round(time.perf_counter() - t0, 3),
            "frontier_size": sum(p.rank == 1 for p in pts)}


def duplicate_detection() -> dict:
    base = ["rank(-ts_delta(close, 5))", "rank(ts_mean(volume, 20))", "group_rank(ts_rank(cap, 252), industry)"]
    variants = ["rank(-ts_delta(close,5))", "rank( ts_mean(volume , 20) )", "group_rank(ts_rank(cap,252),industry)"]
    seen = {canonical_hash(e) for e in base}
    caught = sum(canonical_hash(v) in seen for v in variants)
    return {"exact_duplicates_planted": len(variants), "caught_by_canonical_hash": caught}


if __name__ == "__main__":
    print(json.dumps({"grammar": grammar_validity(), "tpe_vs_random": tpe_vs_random(), "timings": timings(),
                      "duplicates": duplicate_detection()}, indent=1))
