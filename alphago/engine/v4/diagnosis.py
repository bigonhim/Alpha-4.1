"""Evidence-driven diagnosis (AlphaGo 4.0, Part 10).

The repair engine of 3.x (engine/refine.py + engine/playbook.py) already measures why checks fail, ranks moves by
"chance of working × share of the distance to passing removed" with a Beta prior updated by recorded outcomes
(a Thompson-sampling contextual bandit over fix families, per target check, root cause and region), runs bounded
best-first / beam rounds within a budget and records every attempt. This module makes that evidence inspectable
and adds what 4.0 needs around it:

- every failing or weak metric with its gap, the root cause and a confidence level
  (measured = fitted on this alpha's own decay curve / yearly PnL; modelled = playbook constants; assumed);
- official BRAIN failures first, then the gaps to your own research targets (gap-based prioritisation), clearly
  separated — targets never become BRAIN failures;
- ranked repairs with expected benefit, risk and simulation cost, and the record behind each (successes / failures);
- moves that already failed on this alpha or its lineage are marked and ranked last (`retry_only_with_new_evidence`);
- the parent-versus-child comparison for every repair already simulated.
Starting a repair uses the existing "Repair near misses" task (bounded budget, stops when improvement stalls).
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from ...config import settings
from ...db import db
from ...db.models import Alpha, OptimizationAttempt
from .. import playbook
from ..evaluator import CORRELATION_CHECKS
from ..refine import (
    PRIOR_STRENGTH,
    RECORD_ENOUGH,
    load_fix_stats,
    measure,
    rank_fixes,
    repairable,
)

RISK = {
    "sign": "low", "turnover": "low", "weight": "low", "liquidity": "medium", "neutral": "medium",
    "group": "medium", "windows": "medium", "data": "medium", "event": "medium", "swap": "high", "llm": "high",
    "residual": "high (embeds another alpha; may leave Power Pool shape)", "resid": "medium (adds a regression)",
    "orthogonal": "medium", "innovation": "medium", "cluster": "medium", "stack": "medium",
}
COST = {"compound": 1, "llm_refine": 1}


def target_gaps(a: Alpha) -> list[dict[str, Any]]:
    """Gaps to the researcher's own targets (never BRAIN rules)."""
    t = settings.targets
    out = []
    for name, value, goal, upper in (("Sharpe", a.sharpe, t.sharpe_min, False),
                                     ("Fitness", a.fitness, t.fitness_min, False),
                                     ("Turnover", a.turnover, t.turnover_max, True),
                                     ("Self-correlation", a.self_corr if a.self_corr is not None else a.est_self_corr,
                                      t.self_corr_max, True),
                                     ("Production correlation", a.prod_corr, t.prod_corr_max, True),
                                     ("Drawdown", a.drawdown, t.drawdown_max or None, True),
                                     ("Returns", a.returns, t.returns_min or None, False)):
        if goal is None:
            continue
        if value is None:
            out.append({"metric": name, "value": None, "target": goal, "status": "UNKNOWN", "gap": None})
            continue
        gap = (value - goal) / max(abs(goal), 1e-6) if upper else (goal - value) / max(abs(goal), 1e-6)
        out.append({"metric": name, "value": round(float(value), 4), "target": goal,
                    "status": "MET" if gap <= 0 else "MISSED", "gap": round(gap, 3)})
    out.sort(key=lambda x: -(x["gap"] or -9))
    return out


async def lineage_attempts(a: Alpha) -> list[OptimizationAttempt]:
    root = a.id
    async with db.session() as s:
        first = await s.scalar(select(OptimizationAttempt.root_alpha_id).where(
            OptimizationAttempt.child_alpha_id == a.id).limit(1))
        root = first or a.id
        return list(await s.scalars(select(OptimizationAttempt).where(
            (OptimizationAttempt.root_alpha_id == root) | (OptimizationAttempt.parent_alpha_id == a.id))
            .order_by(OptimizationAttempt.id.desc()).limit(400)))


async def report(alpha_id: str, *, fetch_pnl: bool = False) -> dict[str, Any]:
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None:
        raise KeyError(alpha_id)
    d = await measure(a, fetch_pnl=fetch_pnl)
    stats = await load_fix_stats()
    region = a.region
    attempts = await lineage_attempts(a)
    failed_here: dict[str, int] = {}
    worked_here: dict[str, int] = {}
    for at in attempts:
        if at.fix and at.outcome == "failure":
            failed_here[at.fix] = failed_here.get(at.fix, 0) + 1
        elif at.fix and at.outcome == "success":
            worked_here[at.fix] = worked_here.get(at.fix, 0) + 1
    # measured: fitted on this alpha's own decay curve, or read from its yearly PnL; else the playbook's constants
    measured = d.profile.elasticity.fitted or d.profile.yearly.shape != "unknown"
    failures = []
    for name in d.targets or d.failing:
        cause = d.profile.causes.get(name)
        failures.append({
            "check": name, "gap": round(d.gaps.get(name, 0.0), 3), "value": d.values.get(name),
            "limit": d.limits.get(name), "cause": cause,
            "cause_text": playbook.CAUSE_TEXT.get(cause, "") if cause else "",
            "confidence": "measured" if measured and cause else ("modelled" if cause else "assumed"),
            "kind": "correlation" if name in CORRELATION_CHECKS else "metric"})
    repairs = []
    if not d.flip or d.targets:
        for fx, target in rank_fixes(d, stats, region, None, allow_llm=True):
            succ, fail = stats.get(fx.key, target, region, d.profile.causes.get(target))
            a0, b0 = PRIOR_STRENGTH * fx.prior + succ, PRIOR_STRENGTH * (1 - fx.prior) + fail
            p = a0 / (a0 + b0)
            gain = 0.3 if fx.key == "llm_refine" or d.flip else playbook.predicted_gain(fx.key, target, d.gaps,
                                                                                        d.profile, d.targets)
            lineage_failed = failed_here.get(fx.key, 0)
            repairs.append({
                "fix": fx.key, "family": fx.family, "target": target, "p_success": round(p, 3),
                "record": f"{succ}✓ / {fail}✗", "record_n": succ + fail,
                "evidence": "your outcomes" if succ + fail >= RECORD_ENOUGH else "prior (few outcomes)",
                "predicted_gain": round(gain, 3), "expected_benefit": round(p * max(gain, 0.0), 4),
                "risk": RISK.get(fx.family, "medium"), "cost_sims": COST.get(fx.key, 1),
                "failed_in_lineage": lineage_failed, "worked_in_lineage": worked_here.get(fx.key, 0),
                "retry_only_with_new_evidence": lineage_failed > 0 and worked_here.get(fx.key, 0) == 0})
        repairs.sort(key=lambda r: (r["retry_only_with_new_evidence"], -r["expected_benefit"]))
    kids = [at.child_alpha_id for at in attempts if at.child_alpha_id]
    async with db.session() as s:
        children = {k.id: k for k in await s.scalars(select(Alpha).where(Alpha.id.in_(kids or ["-"])))}
    history = []
    for at in attempts[:100]:
        ch = children.get(at.child_alpha_id or "")
        snap = at.parent_snapshot or {}
        history.append({
            "id": at.id, "fix": at.fix or at.kind, "target": at.target_check, "depth": at.depth,
            "outcome": at.outcome or "pending", "parent": at.parent_alpha_id, "child": at.child_alpha_id,
            "parent_sharpe": snap.get("sharpe"), "child_sharpe": ch.sharpe if ch else None,
            "parent_fitness": snap.get("fitness"), "child_fitness": ch.fitness if ch else None,
            "parent_turnover": snap.get("turnover"), "child_turnover": ch.turnover if ch else None,
            "child_verdict": ch.verdict if ch else None, "detail": at.detail})
    return {
        "alpha_id": a.id, "expression": a.code, "verdict": a.verdict, "distance": round(d.distance, 3),
        "flip": d.flip, "repairable": repairable(a), "repair_state": a.repair_state, "repair_note": a.repair_note,
        "out_of_reach": playbook.beyond_reach(d.gaps), "official_failures": failures,
        "prescription": playbook.prescription(d.failing, d.gaps, d.values, d.profile, d.limits),
        "target_gaps": target_gaps(a), "repairs": repairs[:15], "history": history,
        "correlation_only": bool(d.failing) and set(d.failing) <= CORRELATION_CHECKS,
        "budget_hint": settings.research.repair_task_sims}


async def start_repair(alpha_ids: list[str], budget: int, *, start: bool = True) -> int:
    """Queue a bounded "Repair near misses" task on these alphas (the 3.x engine runs it)."""
    from ..research import research
    if not alpha_ids:
        raise ValueError("no alphas selected")
    async with db.session() as s:
        a = await s.get(Alpha, alpha_ids[0])
    region = (a.region if a else None) or settings.research.region
    delay = (a.delay if a and a.delay is not None else settings.research.delay)
    universe = (a.universe if a else None) or settings.research.universe
    tid = await research.create(kind="repair", region=region, delay=int(delay), universe=universe, dataset_ids=[],
                                planned_sims=int(budget), source="manual", alpha_ids=list(alpha_ids),
                                reason="Repair & Decorrelation Center", status="queued")
    if start:
        await research.start(tid)
    from .trace import activity
    await activity("Repair task queued", why=f"{len(alpha_ids)} alpha(s) selected for evidence-driven repair",
                   expect=f"at most {budget} simulations; stops when no move closes the gap", actor="you",
                   refs={"task_id": tid, "alpha_ids": alpha_ids[:20]})
    return tid
