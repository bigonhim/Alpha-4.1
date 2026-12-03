"""Robustness and certification report (AlphaGo 4.0, Parts 9, 13 and 17.8).

Four separate blocks, each with explicit PASS / FAIL / PENDING / ERROR / UNAVAILABLE states:
  1. official   — BRAIN's own checks (the latest full /check, else the simulation's IS checks, labelled as such);
  2. targets    — your research targets (MET / MISSED / UNKNOWN), never BRAIN rules;
  3. robustness — stored evidence (engine/v4/robustness.py), never mixed with the metrics above;
  4. unknowns   — what could not be established.

Overall state:
  certified      BRAIN's /check passed, no robustness FAIL, at least one robustness PASS, every target met;
  official_only  BRAIN's /check passed but targets or robustness evidence are missing or not met;
  blocked        BRAIN's check reports a blocking FAIL;
  incomplete     BRAIN's /check has not answered (missing, PENDING or ERROR never counts as a pass).
Certification is information for *your* decision; it never submits anything.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from ...db import db
from ...db.models import Alpha, Certification
from ..evaluator import CORRELATION_CHECKS, NON_BLOCKING
from .diagnosis import target_gaps
from .robustness import evidence as robustness_evidence

STATES = ("PASS", "FAIL", "PENDING", "ERROR", "UNAVAILABLE")
REQUIRED_OFFICIAL = ("LOW_SHARPE", "LOW_FITNESS", "LOW_TURNOVER", "HIGH_TURNOVER", "SELF_CORRELATION")


def _state(result: Any) -> str:
    r = str(result or "").upper()
    if r == "WARNING":
        return "PASS"
    return r if r in STATES else "PENDING"


def official_block(a: Alpha) -> dict[str, Any]:
    full = a.check_state in ("pass", "fail", "pending") and a.checked_at is not None
    checks = list(a.checks or []) if full else list(a.is_checks or a.checks or [])
    rows = []
    names = set()
    for c in checks:
        name = str(c.get("name"))
        names.add(name)
        rows.append({"name": name, "status": _state(c.get("result")), "value": c.get("value"), "limit": c.get("limit"),
                     "blocking": name not in NON_BLOCKING, "message": c.get("message")})
    for name in REQUIRED_OFFICIAL:
        if name not in names:
            rows.append({"name": name, "status": "UNAVAILABLE", "value": None, "limit": None, "blocking": True,
                         "message": "BRAIN returned no result for this check yet."})
    blocking = [r for r in rows if r["blocking"]]
    if any(r["status"] == "FAIL" for r in blocking):
        overall = "FAIL"
    elif not full:
        overall = "PENDING"
    elif any(r["status"] in ("PENDING", "ERROR", "UNAVAILABLE") for r in blocking
             if r["name"] not in ("PROD_CORRELATION",)):
        overall = "PENDING"
    else:
        overall = "PASS" if a.check_state == "pass" else "PENDING"
    return {"source": "BRAIN /check" if full else "simulation IS checks (BRAIN's /check not run yet)",
            "checked_at": a.checked_at.isoformat() if a.checked_at else None, "overall": overall, "checks": rows,
            "correlation": [r for r in rows if r["name"] in CORRELATION_CHECKS]}


def robustness_block(rows: list[Any]) -> dict[str, Any]:
    items = [{"test": r.test, "split": r.split, "status": r.status, "source": r.source, "from": r.date_from,
              "to": r.date_to, "metrics": r.metrics, "detail": r.detail,
              "at": r.created_at.isoformat() if r.created_at else None} for r in rows]
    statuses = [i["status"] for i in items]
    if not items:
        overall = "UNAVAILABLE"
    elif "FAIL" in statuses:
        overall = "FAIL"
    elif "PASS" in statuses:
        overall = "PASS"
    else:
        overall = "PENDING" if "PENDING" in statuses else "UNAVAILABLE"
    return {"overall": overall, "items": items, "n_pass": statuses.count("PASS"), "n_fail": statuses.count("FAIL"),
            "n_unavailable": statuses.count("UNAVAILABLE")}


def overall_state(official: str, targets: list[dict[str, Any]], robustness: str) -> tuple[str, list[str]]:
    reasons = []
    if official == "FAIL":
        return "blocked", ["BRAIN's check reports a blocking failure."]
    if official != "PASS":
        return "incomplete", ["BRAIN's /check has not passed yet (missing / pending / error never counts as a pass)."]
    missed = [t["metric"] for t in targets if t["status"] == "MISSED"]
    unknown = [t["metric"] for t in targets if t["status"] == "UNKNOWN"]
    if missed:
        reasons.append("Research targets missed: " + ", ".join(missed))
    if unknown:
        reasons.append("Research targets not measured: " + ", ".join(unknown))
    if robustness != "PASS":
        reasons.append(f"Robustness evidence: {robustness}")
    return ("certified" if not reasons else "official_only"), reasons or ["Official pass, targets met, robust."]


async def report(alpha_id: str) -> dict[str, Any]:
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None:
        raise KeyError(alpha_id)
    off = official_block(a)
    tg = target_gaps(a)
    rob = robustness_block(await robustness_evidence(alpha_id))
    state, reasons = overall_state(off["overall"], tg, rob["overall"])
    unknowns = [c["name"] for c in off["checks"] if c["status"] == "UNAVAILABLE"] + \
               [t["metric"] for t in tg if t["status"] == "UNKNOWN"] + \
               [i["test"] for i in rob["items"] if i["status"] == "UNAVAILABLE"]
    return {"alpha_id": a.id, "expression": a.code, "verdict": a.verdict, "status": a.status, "state": state,
            "reasons": reasons, "official": off, "targets": tg, "robustness": rob, "unknowns": unknowns,
            "fragile_badge": a.robust_state == "fragile",
            "metrics": {"sharpe": a.sharpe, "fitness": a.fitness, "turnover": a.turnover, "returns": a.returns,
                        "drawdown": a.drawdown}}


async def snapshot(alpha_id: str) -> int:
    """Store the current certification report (history; KPI 'time from hypothesis to certified')."""
    rep = await report(alpha_id)
    async with db.write() as s:
        row = Certification(alpha_id=alpha_id, state=rep["state"], report=rep)
        s.add(row)
        await s.flush()
        return row.id


async def history(alpha_id: str) -> list[Certification]:
    async with db.session() as s:
        return list(await s.scalars(select(Certification).where(Certification.alpha_id == alpha_id)
                                    .order_by(Certification.id.desc()).limit(50)))


async def queue(limit: int = 200) -> list[dict[str, Any]]:
    """Alphas worth certifying: strong / ready / unsubmitted, best score first, with their current state."""
    async with db.session() as s:
        rows = list(await s.scalars(select(Alpha).where(Alpha.verdict.in_(["strong", "ready"]),
                                                        Alpha.status == "UNSUBMITTED")
                                    .order_by(Alpha.score.desc().nulls_last()).limit(limit)))
    out = []
    for a in rows:
        off = official_block(a)
        out.append({"alpha_id": a.id, "verdict": a.verdict, "official": off["overall"], "sharpe": a.sharpe,
                    "fitness": a.fitness, "turnover": a.turnover, "robust": a.robust_state or "unknown",
                    "region": a.region, "expression": a.code})
    return out
