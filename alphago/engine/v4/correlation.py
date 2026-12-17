"""Advanced decorrelation (AlphaGo 4.0, Part 11): self-correlation and production correlation are different problems.

- SELF_CORRELATION compares the alpha's PnL with *your own* submitted alphas. BRAIN's self list names the alpha it
  collides with, so the cure is to change the information or mechanism *relative to that alpha* (other data, other
  horizon, conditioning) or, as a last resort, residualise against it.
- PROD_CORRELATION compares it with the *whole platform's* production alphas. It names no alpha. Crowded data and
  crowded constructions are the likely cause, so the cure is less-used fields / datasets (BRAIN's own user and alpha
  counts) and genuinely different signal construction.

Changing INDUSTRY to SECTOR, shifting windows or rewriting syntax rarely moves either; this module never assumes it
does. A decorrelation child counts as a success only when the *measured* correlation of the same kind fell and the
child kept acceptable quality; every trade-off (Sharpe, Fitness, turnover, returns, robustness) is shown next to it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from ...db import db
from ...db.models import Alpha, CorrelationRecord, DataField
from ..evaluator import check_map, limits_for
from ..similarity import jaccard
from .trace import activity

log = logging.getLogger(__name__)

MIN_DROP = 0.02            # a correlation must fall at least this much to count as moved
KEEP_SHARPE = 0.9          # ... while keeping at least this share of the parent's Sharpe
STATUSES = ("PASS", "FAIL", "PENDING", "ERROR", "UNAVAILABLE")


def check_status(a: Alpha, name: str) -> dict[str, Any]:
    c = check_map(a.checks).get(name)
    if c is None:
        return {"status": "UNAVAILABLE", "value": None, "limit": None}
    res = str(c.get("result") or "").upper()
    return {"status": res if res in STATUSES else "PENDING", "value": c.get("value"), "limit": c.get("limit")}


def problem_kind(self_st: str, prod_st: str) -> str:
    """self | prod | both | none | unknown — from BRAIN's check results only."""
    s_fail, p_fail = self_st == "FAIL", prod_st == "FAIL"
    if s_fail and p_fail:
        return "both"
    if s_fail:
        return "self"
    if p_fail:
        return "prod"
    if self_st == "PASS" and prod_st in ("PASS", "UNAVAILABLE"):
        return "none"
    return "unknown"


async def record(alpha_id: str, kind: str, value: float | None, source: str, *, other_id: str | None = None,
                 parent_alpha_id: str | None = None, detail: Any = None) -> None:
    if value is None:
        return
    async with db.write() as s:
        s.add(CorrelationRecord(alpha_id=alpha_id, kind=kind, value=float(value), source=source, other_id=other_id,
                                parent_alpha_id=parent_alpha_id, detail=detail))


def overlap(a: Alpha, b: Alpha) -> dict[str, Any]:
    """Why two alphas may move together: shared mechanism, datasets, fields, skeleton."""
    return {"other": b.id, "same_mechanism": (a.cluster or "") == (b.cluster or "") and bool(a.cluster),
            "mechanism": b.cluster, "dataset_overlap": round(jaccard(set(a.dataset_ids or []), set(b.dataset_ids or [])), 2),
            "field_overlap": round(jaccard(set(a.fields or []), set(b.fields or [])), 2),
            "same_skeleton": bool(a.skeleton_hash) and a.skeleton_hash == b.skeleton_hash,
            "other_sharpe": b.sharpe, "other_code": b.code}


async def crowding(a: Alpha) -> list[dict[str, Any]]:
    """How crowded the alpha's fields are on BRAIN (BRAIN's own user / alpha counts per field)."""
    if not a.fields:
        return []
    async with db.session() as s:
        rows = list(await s.scalars(select(DataField).where(
            DataField.id.in_(list(a.fields)), DataField.region == a.region, DataField.delay == a.delay,
            DataField.universe == a.universe)))
    return sorted(({"field": r.id, "dataset": r.dataset_id, "users": r.user_count, "alphas": r.alpha_count}
                   for r in rows), key=lambda x: -(x["alphas"] or 0))


async def less_crowded(a: Alpha, limit: int = 8) -> list[dict[str, Any]]:
    """Fields of the same dataset that BRAIN reports as far less used (production-correlation alternatives)."""
    ds = str((a.dataset_ids or [""])[0] or "").split(",")[0]
    if not ds:
        return []
    async with db.session() as s:
        rows = list(await s.scalars(select(DataField).where(
            DataField.dataset_id == ds, DataField.region == a.region, DataField.delay == a.delay,
            DataField.universe == a.universe, DataField.type == "MATRIX", (DataField.coverage >= 0.5))))
    used = set(a.fields or [])
    rows = [r for r in rows if r.id not in used]
    rows.sort(key=lambda r: ((r.alpha_count or 0), -(r.coverage or 0)))
    return [{"field": r.id, "alphas": r.alpha_count, "users": r.user_count, "coverage": r.coverage}
            for r in rows[:limit]]


def strategies(kind: str, overlaps: list[dict[str, Any]], crowded: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Mechanism-level moves for the problem at hand (never cosmetic syntax)."""
    out: list[dict[str, str]] = []
    if kind in ("self", "both"):
        top = overlaps[0] if overlaps else None
        if top and top["same_mechanism"]:
            out.append({"move": "change mechanism", "why": f"It shares the '{top['mechanism']}' mechanism with "
                        f"{top['other']}: test a different economic idea on this data instead."})
        if top and top["field_overlap"] >= 0.5:
            out.append({"move": "change information", "why": f"{int(top['field_overlap'] * 100)}% of its fields are "
                        f"shared with {top['other']}: replace the shared field with another dataset's measure."})
        out.append({"move": "change horizon / conditioning", "why": "A much longer or shorter horizon, or an event "
                    "gate, changes when it trades relative to the colliding alpha."})
        if top and top.get("other_code"):
            out.append({"move": "residualise (last resort)", "why": f"Regress out {top['other']}: terminal, adds its "
                        "data and operators, may leave single-dataset and Power Pool shape."})
        out.append({"move": "outperform (unverified)", "why": "A community-reported rule lets a correlated alpha pass "
                    "with ≥10% more Sharpe; BRAIN's check decides."})
    if kind in ("prod", "both"):
        if crowded and (crowded[0]["alphas"] or 0) > 0:
            out.append({"move": "less-crowded data", "why": f"{crowded[0]['field']} appears in "
                        f"{crowded[0]['alphas']} BRAIN alphas: use fields few alphas use (list below)."})
        out.append({"move": "different construction", "why": "Production correlation names no alpha: change what is "
                    "measured (level vs change vs peer-relative), not window lengths."})
        out.append({"move": "crowding-aware neutralization", "why": "CROWDING neutralization removes common crowded "
                    "exposure where your account allows it; verify with BRAIN's check."})
    out.append({"move": "not recommended", "why": "INDUSTRY→SECTOR swaps, small window shifts and syntax rewrites "
                "rarely change either correlation."})
    return out


async def profile(alpha_id: str, *, fetch: bool = True) -> dict[str, Any]:
    """Self vs production correlation diagnosis for one alpha, from BRAIN's checks, lists and the local estimate."""
    from ...brain import brain
    from .. import actions
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None:
        raise KeyError(alpha_id)
    self_c, prod_c = check_status(a, "SELF_CORRELATION"), check_status(a, "PROD_CORRELATION")
    kind = problem_kind(self_c["status"], prod_c["status"])
    lists: dict[str, Any] = {"self": None, "prod": None}
    notes: list[str] = []
    if fetch and brain.client.logged_in:
        for k in ("self", "prod"):
            try:
                res = await actions.correlations(alpha_id, k)
                recs = res.get("records") or []
                lists[k] = {"max": res.get("max"), "min": res.get("min"), "records": recs[:15]}
                await record(alpha_id, k, res.get("max"), "brain_list",
                             other_id=_top_other(recs) if k == "self" else None)
            except Exception as exc:
                notes.append(f"BRAIN {k} correlation list unavailable: {getattr(exc, 'message', exc)}")
    elif fetch:
        notes.append("Signed out: BRAIN's correlation lists were not fetched (check results shown as stored).")
    for k, c in (("self", self_c), ("prod", prod_c)):
        if isinstance(c["value"], (int, float)):
            await record(alpha_id, k, c["value"], "brain_check")
    others: list[str] = []
    if lists["self"] and lists["self"]["records"]:
        others = [o for o in (_rec_id(r) for r in lists["self"]["records"]) if o][:5]
    if a.est_corr_with and a.est_corr_with not in others:
        others.append(a.est_corr_with)
    async with db.session() as s:
        rows = {r.id: r for r in await s.scalars(select(Alpha).where(Alpha.id.in_(others or ["-"])))}
    overlaps = [overlap(a, rows[o]) for o in others if o in rows]
    crowded = await crowding(a)
    return {"alpha_id": a.id, "problem": kind, "self": self_c, "prod": prod_c,
            "brain_lists": lists, "local_estimate": {"value": a.est_self_corr, "with": a.est_corr_with,
                                                     "note": "PnL-based estimate against your submitted alphas"},
            "overlaps": overlaps, "crowding": crowded, "alternatives": await less_crowded(a) if kind in
            ("prod", "both") else [], "strategies": strategies(kind, overlaps, crowded), "notes": notes,
            "history": await history(alpha_id)}


def _rec_id(rec: dict) -> str | None:
    v = rec.get("id") or rec.get("alphaId") or rec.get("alpha_id")
    return str(v) if v else None


def _top_other(recs: list[dict]) -> str | None:
    best = None
    for r in recs:
        corr = next((v for k, v in r.items() if "corr" in k.lower() and isinstance(v, (int, float))), None)
        if corr is not None and (best is None or corr > best[0]):
            best = (corr, _rec_id(r))
    return best[1] if best else None


@dataclass
class Judgement:
    success: bool
    corr_moved: bool
    quality_kept: bool
    reason: str
    tradeoffs: dict[str, dict[str, float | None]]


def judge(parent: Alpha, child: Alpha, kind: str, parent_corr: float | None, child_corr: float | None) -> Judgement:
    """A decorrelation child succeeds only if the measured correlation fell and quality held."""
    trade = {}
    for name in ("sharpe", "fitness", "turnover", "returns", "drawdown"):
        p, c = getattr(parent, name), getattr(child, name)
        trade[name] = {"parent": p, "child": c, "delta": (c - p) if p is not None and c is not None else None}
    trade["robust_ratio"] = {"parent": parent.robust_ratio, "child": child.robust_ratio,
                             "delta": (child.robust_ratio - parent.robust_ratio)
                             if parent.robust_ratio is not None and child.robust_ratio is not None else None}
    trade[f"{kind}_corr"] = {"parent": parent_corr, "child": child_corr,
                             "delta": (child_corr - parent_corr) if parent_corr is not None and child_corr is not None
                             else None}
    if parent_corr is None or child_corr is None:
        return Judgement(False, False, False, "No measured correlation of the same kind for both: not judged "
                                              "(structural difference is not evidence).", trade)
    moved = child_corr <= parent_corr - MIN_DROP
    sh_lim, fit_lim = limits_for(child.checks, child.delay, child.region)
    keep = (child.sharpe or 0) >= KEEP_SHARPE * (parent.sharpe or 0) and (child.fitness or 0) >= min(
        fit_lim, (parent.fitness or 0) * KEEP_SHARPE) and (child.turnover or 0) <= max(0.7, parent.turnover or 0)
    if not moved:
        return Judgement(False, False, keep, f"{kind} correlation did not fall ({parent_corr:.3f} → {child_corr:.3f}).",
                         trade)
    if not keep:
        return Judgement(False, True, False, f"{kind} correlation fell ({parent_corr:.3f} → {child_corr:.3f}) but "
                                             "quality was lost (see trade-offs).", trade)
    return Judgement(True, True, True, f"{kind} correlation fell {parent_corr:.3f} → {child_corr:.3f} with quality "
                                       "kept.", trade)


async def history(alpha_id: str) -> list[dict[str, Any]]:
    """Decorrelation children of this alpha with the measured correlation change and the trade-offs."""
    async with db.session() as s:
        recs = list(await s.scalars(select(CorrelationRecord).where(
            (CorrelationRecord.alpha_id == alpha_id) | (CorrelationRecord.parent_alpha_id == alpha_id))
            .order_by(CorrelationRecord.id.desc()).limit(200)))
        ids = {r.alpha_id for r in recs} | {alpha_id}
        alphas = {a.id: a for a in await s.scalars(select(Alpha).where(Alpha.id.in_(list(ids))))}
    parent = alphas.get(alpha_id)
    latest: dict[tuple[str, str], float] = {}
    for r in reversed(recs):
        latest[(r.alpha_id, r.kind)] = r.value
    out = []
    for r in recs:
        if r.parent_alpha_id != alpha_id or parent is None or r.alpha_id not in alphas:
            continue
        j = judge(parent, alphas[r.alpha_id], r.kind, latest.get((alpha_id, r.kind)), r.value)
        out.append({"child": r.alpha_id, "kind": r.kind, "parent_corr": latest.get((alpha_id, r.kind)),
                    "child_corr": r.value, "success": j.success, "reason": j.reason, "tradeoffs": j.tradeoffs,
                    "measured_at": r.measured_at.isoformat() if r.measured_at else None})
    return out


async def record_children(parent_id: str, child_ids: list[str]) -> None:
    """Store the measured correlations of decorrelation children (from their BRAIN check results)."""
    async with db.session() as s:
        kids = list(await s.scalars(select(Alpha).where(Alpha.id.in_(child_ids or ["-"]))))
    for k in kids:
        for kind, name in (("self", "SELF_CORRELATION"), ("prod", "PROD_CORRELATION")):
            v = check_status(k, name)["value"]
            if isinstance(v, (int, float)):
                await record(k.id, kind, v, "brain_check", parent_alpha_id=parent_id)


async def run_decorrelation(alpha_id: str, budget: int) -> dict[str, Any]:
    """Bounded decorrelation of one alpha with the 3.x engine (engine/decorrelate.py), metered by its own task."""
    from ...llm import llm
    from ..decorrelate import decorrelate
    from ..refine import RefineContext, repair_spent
    from ..research import research
    from ..simulator import simulator
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None:
        raise KeyError(alpha_id)
    tid = await research.create(kind="repair", region=a.region or "USA", delay=int(a.delay or 1),
                                universe=a.universe or "TOP3000", dataset_ids=[], planned_sims=budget,
                                source="manual", alpha_ids=[alpha_id], status="running",
                                reason=f"Decorrelation of {alpha_id} (Repair & Decorrelation Center)")
    simulator.set_task_cores(tid, 2)
    await research._set(tid, stage="optimizing", started_at=datetime.now(timezone.utc),
                        message=f"Decorrelating {alpha_id} within {budget} simulations.")

    async def allowance() -> int:
        return budget - await repair_spent(tid)

    ctx = RefineContext(task_id=tid, use_llm=llm.configure(), allowance=allowance, max_depth=3)
    before = {"self": check_status(a, "SELF_CORRELATION")["value"], "prod": check_status(a, "PROD_CORRELATION")["value"]}
    passed: list[str] = []
    try:
        passed = await decorrelate(a, ctx, cap=3)
    finally:
        from ...db.models import Candidate
        async with db.session() as s:
            kids = [k for k in await s.scalars(select(Candidate.alpha_id).where(
                Candidate.task_id == tid, Candidate.alpha_id.is_not(None)))]
        await record_children(alpha_id, kids)
        spent = await repair_spent(tid)
        await research._set(tid, status="complete", stage="completed", finished_at=datetime.now(timezone.utc),
                            message=f"Decorrelation done: {spent} simulations, {len(passed)} child(ren) passed "
                                    "BRAIN's check (submission stays manual).")
    await activity("Decorrelation finished", why=f"{alpha_id} failed a correlation check", actor="you",
                   outcome=f"{len(passed)} passed of {len(kids)} children ({spent} simulations)",
                   next_step="Review the trade-offs on the Repair & Decorrelation Center",
                   refs={"alpha_id": alpha_id, "task_id": tid, "passed": passed, "before": before})
    return {"task_id": tid, "passed": passed, "children": kids, "spent": spent}
