"""Research KPIs (AlphaGo 4.0, Part 20). Every rate is reported with its sample size and a 90% Wilson interval.

The headline: ROBUST, UNIQUE, SUBMISSION-READY ALPHAS PER 1,000 SIMULATIONS
  - submission-ready = BRAIN's own /check passed (verdict ready) or already submitted;
  - robust          = the app's robustness test did not mark it fragile (unknown counts as robust: no evidence
                      against it, and the report shows how many were never tested);
  - unique          = one per lineage (repairs of one idea count once) and not flagged as a near-duplicate.
Simulations = candidates actually sent to BRAIN (done or errored), repairs and robustness tests included, because
they spend the same quota.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select

from ...db import db
from ...db.models import Alpha, Candidate, Certification, Hypothesis, Job, OptimizationAttempt

GOOD = ("strong", "ready", "submitted")
READY = ("ready", "submitted")
Z90 = 1.6449


def wilson(k: int, n: int, z: float = Z90) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def rate(k: int, n: int, per: float = 1.0) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "value": (k / n * per) if n else None,
            "lo": lo * per if lo is not None else None, "hi": hi * per if hi is not None else None,
            "small_sample": n < 30}


def quantiles(values: list[float]) -> dict[str, float | None]:
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "mean": None}

    def q(p: float) -> float:
        i = (len(v) - 1) * p
        lo = math.floor(i)
        return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo)
    return {"n": len(v), "p10": round(q(0.1), 3), "p50": round(q(0.5), 3), "p90": round(q(0.9), 3),
            "mean": round(sum(v) / len(v), 3)}


def _check(checks: Any, name: str) -> str | None:
    for c in checks or []:
        if c.get("name") == name:
            return str(c.get("result") or "").upper()
    return None


async def _rows(since: datetime, region: str | None, delay: int | None) -> list[tuple]:
    async with db.session() as s:
        q = (select(Candidate.id, Candidate.generator, Candidate.status, Candidate.novelty, Candidate.root_id,
                    Candidate.created_at, Candidate.hypothesis_id, Alpha.id, Alpha.verdict, Alpha.sharpe,
                    Alpha.fitness, Alpha.turnover, Alpha.robust_state, Alpha.checks, Alpha.cluster)
             .outerjoin(Alpha, Alpha.id == Candidate.alpha_id).where(Candidate.created_at >= since))
        if region:
            q = q.where(Candidate.region == region)
        if delay is not None:
            q = q.where(Candidate.delay == delay)
        return [tuple(r) for r in (await s.execute(q)).all()]


def compute(rows: list[tuple]) -> dict[str, Any]:
    """Pure KPI computation over candidate rows (see `_rows` for the column order)."""
    generated = len(rows)
    invalid = sum(1 for r in rows if r[2] == "invalid")
    sent = [r for r in rows if r[2] in ("done", "error")]
    simulated = [r for r in sent if r[2] == "done" and r[9] is not None]
    reused = sum(1 for r in rows if r[2] == "reused")
    dup = sum(1 for r in rows if r[2] == "reused" or r[3] in ("duplicate", "near_duplicate"))
    good = [r for r in simulated if r[8] in GOOD]
    ready_roots: dict[Any, tuple] = {}
    never_tested = 0
    for r in simulated:
        if r[8] in READY and r[3] not in ("near_duplicate", "duplicate") and r[12] != "fragile":
            ready_roots.setdefault(r[4] or r[0], r)
            never_tested += r[12] in (None, "unknown")
    unique_ready = len(ready_roots)
    n_sims = len(sent)
    self_pass = sum(1 for r in simulated if _check(r[13], "SELF_CORRELATION") == "PASS")
    self_fail = sum(1 for r in simulated if _check(r[13], "SELF_CORRELATION") == "FAIL")
    prod_pass = sum(1 for r in simulated if _check(r[13], "PROD_CORRELATION") == "PASS")
    prod_fail = sum(1 for r in simulated if _check(r[13], "PROD_CORRELATION") == "FAIL")
    robust = sum(1 for r in simulated if r[12] == "robust")
    fragile = sum(1 for r in simulated if r[12] == "fragile")
    mechanisms = {r[14] or "other" for r in good}
    out = {
        "generated": generated, "simulations": n_sims, "simulated_ok": len(simulated), "reused": reused,
        "headline": rate(unique_ready, n_sims, 1000.0),
        "unique_ready": unique_ready, "unique_ready_never_robustness_tested": never_tested,
        "valid_per_attempt": rate(generated - invalid, generated),
        "pass_rate": rate(len(good), len(simulated)),
        "sims_per_success": (n_sims / unique_ready) if unique_ready else None,
        "duplicate_rate": rate(dup, generated),
        "error_rate": rate(sum(1 for r in sent if r[2] == "error"), n_sims),
        "self_corr_pass": rate(self_pass, self_pass + self_fail),
        "prod_corr_pass": rate(prod_pass, prod_pass + prod_fail),
        "robust_pass": rate(robust, robust + fragile),
        "unique_mechanism_rate": rate(len(mechanisms), len(good)),
        "sharpe": quantiles([r[9] for r in simulated]),
        "fitness": quantiles([r[10] for r in simulated if r[10] is not None]),
        "turnover": quantiles([r[11] for r in simulated if r[11] is not None]),
    }
    return out


def per_generator(rows: list[tuple]) -> list[dict[str, Any]]:
    by: dict[str, list[tuple]] = defaultdict(list)
    for r in rows:
        by[r[1] or "unknown"].append(r)
    out = []
    for arm, rs in by.items():
        k = compute(rs)
        out.append({"generator": arm, "generated": k["generated"], "simulations": k["simulations"],
                    "valid_rate": k["valid_per_attempt"]["value"], "pass_rate": k["pass_rate"]["value"],
                    "strong_or_better": round((k["pass_rate"]["value"] or 0) * k["simulated_ok"]),
                    "unique_ready": k["unique_ready"], "per_1000": k["headline"]["value"],
                    "per_1000_lo": k["headline"]["lo"], "per_1000_hi": k["headline"]["hi"],
                    "duplicate_rate": k["duplicate_rate"]["value"], "small_sample": k["headline"]["small_sample"]})
    return sorted(out, key=lambda x: (-(x["per_1000"] or 0), -x["simulations"]))


async def repair_success(since: datetime) -> dict[str, Any]:
    async with db.session() as s:
        rows = (await s.execute(select(OptimizationAttempt.outcome, func.count()).where(
            OptimizationAttempt.created_at >= since, OptimizationAttempt.outcome.is_not(None))
            .group_by(OptimizationAttempt.outcome))).all()
    counts = {o: n for o, n in rows}
    n = sum(counts.values())
    return rate(counts.get("success", 0), n)


async def job_failure(since: datetime) -> dict[str, Any]:
    async with db.session() as s:
        rows = (await s.execute(select(Job.status, func.count()).where(Job.created_at >= since)
                                .group_by(Job.status))).all()
    counts = {st: n for st, n in rows}
    finished = counts.get("done", 0) + counts.get("failed", 0)
    return rate(counts.get("failed", 0), finished)


async def hypothesis_to_certified(since: datetime) -> dict[str, Any]:
    """Hours from a hypothesis being recorded to the first certified alpha that tests it."""
    async with db.session() as s:
        rows = (await s.execute(select(Hypothesis.id, Hypothesis.created_at, func.min(Certification.created_at))
                                .join(Candidate, Candidate.hypothesis_id == Hypothesis.id)
                                .join(Certification, Certification.alpha_id == Candidate.alpha_id)
                                .where(Hypothesis.created_at >= since, Certification.state == "certified")
                                .group_by(Hypothesis.id, Hypothesis.created_at))).all()
    hours = []
    for _hid, created, cert in rows:
        if created and cert:
            c = created if created.tzinfo else created.replace(tzinfo=timezone.utc)
            d = cert if cert.tzinfo else cert.replace(tzinfo=timezone.utc)
            hours.append((d - c).total_seconds() / 3600)
    return quantiles(hours)


async def report(days: int = 30, region: str | None = None, delay: int | None = None) -> dict[str, Any]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = await _rows(since, region, delay)
    out = compute(rows)
    out["generators"] = per_generator(rows)
    out["repair_success"] = await repair_success(since)
    out["job_failure"] = await job_failure(since)
    out["hypothesis_to_certified_hours"] = await hypothesis_to_certified(since)
    out["period_days"] = days
    out["scope"] = {"region": region, "delay": delay}
    return out
