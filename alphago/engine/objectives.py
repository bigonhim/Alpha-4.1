"""What a search is trying to maximise, and how a finished alpha is scored for it.

Three ideas from Alpha Harness (`labs/objectives.py`, `labs/ga.py`), none of which Alpha-3.0 had:

1. **A broken or implausible trial is never mistaken for a good one.** A missing number scores `FAILURE` (-10), not 0, and
   an alpha whose Sharpe is beyond ±`IMPLAUSIBLE_SHARPE` (10) in any period is a straight line or a step, not a signal:
   consultants found nearly every one so. It stays in the database, it is never offered for submission, and a search
   scores it as a failure.
2. **Structural failures cost score.** `HIGH_TURNOVER`, `LOW_TURNOVER`, `CONCENTRATED_WEIGHT` and
   `LOW_SUB_UNIVERSE_SHARPE` are about *how the alpha trades*: more Sharpe never passes them, so a search that scores on
   Sharpe alone keeps spending simulations around them. Each one costs `STRUCTURAL_PENALTY` points (about the distance
   from a passing figure to a failing one), so such a child ranks below clean children near the cut-off without vanishing
   from what the search learns.
3. **A blended utility for choosing parents** (the research notes' curves): fitness 30%, Sharpe 25%, turnover 15%,
   margin, drawdown and returns 10% each. Sharpe is rewarded on a log curve up to a ceiling, turnover on a quadratic fall
   past a point, and the whole is scaled by the share of BRAIN's checks passed. When the alpha was simulated with a
   held-out test period, the figures are read over the *train* years only, so the search never sees the test years.
"""

from __future__ import annotations

import math
from typing import Any, Callable

FAILURE = -10.0
IMPLAUSIBLE_SHARPE = 10.0
STRUCTURAL_CHECKS = frozenset({"HIGH_TURNOVER", "LOW_TURNOVER", "CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE_SHARPE"})
STRUCTURAL_PENALTY = 1.0
#: Checks that label an alpha rather than judge it, and checks that measure the held-out years.
LABEL_CHECKS = frozenset({"PROD_CORRELATION", "MATCHES_COMPETITION", "MATCHES_PYRAMID", "MATCHES_THEMES",
                          "CLUSTER_TEST", "POWER_POOL_CORRELATION", "REGULAR_SUBMISSION", "SUPER_SUBMISSION",
                          "D0_SUBMISSION"})
TEST_YEAR_CHECKS = frozenset({"LOW_2Y_SHARPE", "IS_LADDER_SHARPE"})
#: The check whose limit is BRAIN's own cut-off for a metric (USA D1 asks less than CHN or Delay 0).
CUTOFFS = {"sharpe": "LOW_SHARPE", "fitness": "LOW_FITNESS"}


def implausible(*sharpes: Any) -> bool:
    """Whether any of these Sharpe figures (missing ones skipped) is beyond ±IMPLAUSIBLE_SHARPE."""
    return any(isinstance(s, (int, float)) and not isinstance(s, bool) and abs(s) > IMPLAUSIBLE_SHARPE for s in sharpes)


# --- the notes' curves ---------------------------------------------------------------------------------------------

_CURVE = 2.42                      # Sharpe reward phase: ln(x - 0.58) from 1.58 to 4.0
_SLOPE = 27.5 / 3                  # turnover: 0.5 a point past 40% against a best of 1.5 over 27.5 points


def more(x: float, low: float, high: float) -> float:
    """Punished below `low`, a log reward up to `high`, then flat."""
    t = (x - low) / (high - low)
    if t < 0:
        return -0.5 * (_CURVE * t) ** 2 / math.log1p(_CURVE)
    return math.log1p(_CURVE * min(t, 1.0)) / math.log1p(_CURVE)


def less(x: float, best: float, worst: float) -> float:
    """Full reward to `best`, a quadratic fall to `worst`, then a steep line."""
    t = (x - best) / (worst - best)
    if t <= 0:
        return 1.0
    if t <= 1:
        return 1.0 - t * t
    return -_SLOPE * (t - 1.0)


#: weight, curve, low/best anchor, high/worst anchor. Returns plateau at 15% so a volatile alpha cannot buy rank with
#: returns alone.
UTILITY: dict[str, tuple[float, Callable[[float, float, float], float], float, float]] = {
    "fitness": (0.30, more, 1.0, 2.5),
    "sharpe": (0.25, more, 1.58, 4.0),
    "turnover": (0.15, less, 0.125, 0.40),
    "margin": (0.10, more, 0.0005, 0.0020),
    "drawdown": (0.10, less, 0.05, 0.20),
    "returns": (0.10, more, 0.05, 0.15),
}


# --- reading an alpha ----------------------------------------------------------------------------------------------

def _f(x: Any) -> float | None:
    try:
        v = None if x is None else float(x)
    except (TypeError, ValueError):
        return None
    return v if v is None or math.isfinite(v) else None


def checks_of(alpha: Any) -> list[dict[str, Any]]:
    checks = getattr(alpha, "checks", None) or getattr(alpha, "is_checks", None) or []
    return [c for c in checks if isinstance(c, dict)]


def limits_of(checks: list[dict[str, Any]]) -> dict[str, float]:
    return {str(c.get("name")): v for c in checks if (v := _f(c.get("limit"))) is not None}


def train_block(alpha: Any) -> dict[str, Any]:
    """The train-years statistics BRAIN reports when a test period was held out (kept in `raw["train"]` by ingest)."""
    raw = getattr(alpha, "raw", None) or {}
    block = raw.get("train") if isinstance(raw, dict) else None
    return block if isinstance(block, dict) else {}


def test_block(alpha: Any) -> dict[str, Any]:
    raw = getattr(alpha, "raw", None) or {}
    block = raw.get("test") if isinstance(raw, dict) else None
    return block if isinstance(block, dict) else {}


def row_of(alpha: Any) -> dict[str, Any]:
    """An Alpha row as a plain dict of the figures a search scores on; `train_*` keys when a split exists."""
    row = {k: _f(getattr(alpha, k, None)) for k in ("sharpe", "fitness", "turnover", "returns", "drawdown", "margin")}
    for k, v in train_block(alpha).items():
        if k in ("sharpe", "fitness", "turnover", "returns", "drawdown", "margin") and _f(v) is not None:
            row[f"train_{k}"] = _f(v)
    row["checks"] = checks_of(alpha)
    return row


def figure(row: dict[str, Any], key: str) -> float | None:
    """`key` over the train years when the alpha has them, so the held-out years pick nothing."""
    train = row.get(f"train_{key}")
    return row.get(key) if train is None else train


def search_sharpe(row: dict[str, Any]) -> float | None:
    return figure(row, "sharpe")


def is_implausible(row: dict[str, Any]) -> bool:
    return implausible(row.get("sharpe"), row.get("train_sharpe"), row.get("test_sharpe"))


def structural_failures(checks: list[dict[str, Any]]) -> list[str]:
    return [str(c.get("name")) for c in checks
            if str(c.get("result", "")).upper() == "FAIL" and str(c.get("name")) in STRUCTURAL_CHECKS]


def penalty_of(checks: list[dict[str, Any]]) -> float:
    return STRUCTURAL_PENALTY * len(structural_failures(checks))


def pass_rate(checks: list[dict[str, Any]]) -> float | None:
    """Share of judged checks passed; labels, pending checks and the test-year checks are not judged."""
    skipped = LABEL_CHECKS | TEST_YEAR_CHECKS
    judged = [str(c.get("result", "")).upper() for c in checks if str(c.get("name", "")).upper() not in skipped]
    judged = [r for r in judged if r in ("PASS", "FAIL", "WARNING", "ERROR")]
    return sum(r == "PASS" for r in judged) / len(judged) if judged else None


def utility(row: dict[str, Any]) -> float:
    """The weighted utility of an alpha's figures. A missing metric leaves its weight out of the average."""
    total = weight = 0.0
    limits = limits_of(row.get("checks") or [])
    for key, (share, curve, low, high) in UTILITY.items():
        cutoff = limits.get(CUTOFFS.get(key, ""))
        if cutoff is not None:
            low, high = cutoff, high + cutoff - low           # the whole curve moves; the reward phase keeps its width
        value = figure(row, key)
        if value is not None:
            total += share * curve(float(value), low, high)
            weight += share
    return total / weight if weight else -math.inf


def seed_score(row: dict[str, Any]) -> float:
    """Utility scaled by the checks passed: S × (1 + passed/total). A negative score is divided instead, so passing more
    checks always ranks higher. An implausible alpha is worth `FAILURE`."""
    if is_implausible(row):
        return FAILURE
    score = utility(row)
    rate = pass_rate(row.get("checks") or [])
    if rate is None or not math.isfinite(score):
        return score
    return score * (1 + rate) if score >= 0 else score / (1 + rate)


def search_score(row: dict[str, Any], objective: str = "fitness") -> float:
    """What a search is told a trial scored: the objective less its structural penalty, or `FAILURE` outright for an
    implausible or empty one. `objective` is `sharpe`, `fitness` or `utility`."""
    if is_implausible(row):
        return FAILURE
    if objective == "utility":
        s = seed_score(row)
        return FAILURE if not math.isfinite(s) else s - penalty_of(row.get("checks") or []) * 0.25
    raw = figure(row, "sharpe" if objective == "sharpe" else "fitness")
    if raw is None:
        return FAILURE
    return raw - penalty_of(row.get("checks") or [])


def summarise(alpha: Any) -> dict[str, Any]:
    """The per-trial figures the UI and the journal show, with nothing dropped."""
    row = row_of(alpha)
    return {"sharpe": row.get("sharpe"), "train_sharpe": row.get("train_sharpe"),
            "implausible": is_implausible(row),
            "structural_failures": structural_failures(row["checks"]), "penalty": penalty_of(row["checks"]),
            "utility": None if not math.isfinite(utility(row)) else round(utility(row), 4),
            "seed_score": None if not math.isfinite(seed_score(row)) else round(seed_score(row), 4)}
