"""Robustness and out-of-sample validation 2.0 (AlphaGo 4.0, Part 13).

Two kinds of evidence, never mixed with the ordinary simulation metrics and stored with their exact settings, date
ranges and source (`RobustnessEvidence`):

Free (no simulations) — from the alpha's daily in-sample PnL (BRAIN's `pnl` record set, a GET):
  - split:        train | validation | test. The last `settings.v4.robustness_test_years` years are the TEST split:
                  shown, never used by any generator or repair to choose anything (the Evolution Lab likewise breeds on
                  train years only). The rest is split 60/40 into train / validation.
  - yearly:       Sharpe year by year, share of positive years.
  - walk_forward: Sharpe of the last 20% of the in-sample period ÷ the first 80% (engine/honesty.py).
  - drawdown:     maximum drawdown of the cumulative PnL.
  - sub_universe: BRAIN's own LOW_SUB_UNIVERSE_SHARPE check, when BRAIN returned it.
  - regime:       UNAVAILABLE — the integration has no market-regime series; nothing is simulated or invented.

Simulated (spends quota; you confirm the count first) — neighbours of the alpha's settings and parameters:
  decay ±, truncation ±, two other neutralizations, other allowed universes, windows × 0.75 / × 1.25.
  Each neighbour PASSes when it keeps ≥ 80% of the alpha's Sharpe (the same rule as the 3.x robustness badge).

Thresholds here are internal heuristics, labelled as such; BRAIN's checks stay authoritative.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import numpy as np
from sqlalchemy import select

from ...brain import brain
from ...brain.simulations import normalize_settings
from ...config import settings
from ...db import db
from ...db.models import Alpha, Candidate, RobustnessEvidence
from ...jobs.queue import JobContext, jobs
from .. import pnl as pnl_mod
from ..evaluator import check_map
from ..honesty import walk_forward_ratio
from .trace import activity

log = logging.getLogger(__name__)

KEEP = 0.8               # a neighbour must keep this share of the Sharpe (heuristic, same as engine/refine.py)
TEST_MIN_RATIO = 0.5     # held-out Sharpe must be > 0 and ≥ this share of the train Sharpe (alpha-harness rule)
POSITIVE_YEARS = 0.7     # share of positive years for the yearly test to pass


def _sh(x: np.ndarray) -> float | None:
    return pnl_mod.sharpe(x) if x.size >= 60 else None


def splits(dates: list[str], daily: list[float], test_years: int) -> dict[str, dict[str, Any]]:
    """train / validation / test blocks of a daily PnL series (pure)."""
    if not dates or len(dates) < 250:
        return {}
    d = [date.fromisoformat(x[:10]) for x in dates]
    arr = np.asarray(daily, dtype=float)
    last = d[-1]
    cut = date(last.year - test_years, last.month, min(last.day, 28))
    test_idx = [i for i, x in enumerate(d) if x > cut]
    rest = [i for i, x in enumerate(d) if x <= cut]
    out: dict[str, dict[str, Any]] = {}
    if len(rest) >= 250:
        k = int(len(rest) * 0.6)
        tr, va = rest[:k], rest[k:]
        out["train"] = {"from": dates[tr[0]][:10], "to": dates[tr[-1]][:10], "sharpe": _sh(arr[tr]), "days": len(tr)}
        out["validation"] = {"from": dates[va[0]][:10], "to": dates[va[-1]][:10], "sharpe": _sh(arr[va]),
                             "days": len(va)}
    if test_idx:
        out["test"] = {"from": dates[test_idx[0]][:10], "to": dates[test_idx[-1]][:10], "sharpe": _sh(arr[test_idx]),
                       "days": len(test_idx)}
    return out


def yearly(dates: list[str], daily: list[float]) -> dict[str, float | None]:
    by: dict[str, list[float]] = {}
    for dt, v in zip(dates, daily):
        by.setdefault(dt[:4], []).append(v)
    return {y: (pnl_mod.sharpe(np.asarray(v)) if len(v) >= 60 else None) for y, v in sorted(by.items())}


def free_evidence(a: Alpha, dates: list[str], daily: list[float], test_years: int) -> list[dict[str, Any]]:
    """Evidence rows from PnL alone (pure: no database, no BRAIN)."""
    out: list[dict[str, Any]] = []
    sp = splits(dates, daily, test_years)
    tr, va, te = sp.get("train"), sp.get("validation"), sp.get("test")
    if tr and va:
        ok = (tr["sharpe"] or 0) > 0 and (va["sharpe"] or 0) >= TEST_MIN_RATIO * (tr["sharpe"] or 0)
        out.append({"test": "validation", "split": "validation", "status": "PASS" if ok else "FAIL",
                    "date_from": va["from"], "date_to": va["to"], "source": "brain_pnl",
                    "metrics": {"train_sharpe": tr["sharpe"], "validation_sharpe": va["sharpe"],
                                "train_period": f"{tr['from']}–{tr['to']}"},
                    "detail": f"Validation Sharpe must be > 0 and ≥ {TEST_MIN_RATIO:.0%} of train (heuristic)."})
    if te and tr:
        if te["sharpe"] is None:
            out.append({"test": "holdout", "split": "test", "status": "UNAVAILABLE", "date_from": te["from"],
                        "date_to": te["to"], "source": "brain_pnl", "metrics": {"days": te["days"]},
                        "detail": "Too few test days for a Sharpe."})
        else:
            base = tr["sharpe"] or 0
            ok = te["sharpe"] > 0 and te["sharpe"] >= TEST_MIN_RATIO * base
            out.append({"test": "holdout", "split": "test", "status": "PASS" if ok else "FAIL",
                        "date_from": te["from"], "date_to": te["to"], "source": "brain_pnl",
                        "metrics": {"train_sharpe": tr["sharpe"], "test_sharpe": te["sharpe"], "days": te["days"]},
                        "detail": "Held-out last years of in-sample PnL — reported only, never optimised on."})
    years = yearly(dates, daily)
    scored = [v for v in years.values() if v is not None]
    if scored:
        pos = sum(v > 0 for v in scored) / len(scored)
        out.append({"test": "yearly", "split": "full", "status": "PASS" if pos >= POSITIVE_YEARS else "FAIL",
                    "date_from": dates[0][:10], "date_to": dates[-1][:10], "source": "brain_pnl",
                    "metrics": {"by_year": years, "positive_share": round(pos, 3)},
                    "detail": f"Pass when ≥ {POSITIVE_YEARS:.0%} of years have a positive Sharpe (heuristic)."})
    ratio, first, last = walk_forward_ratio(daily)
    out.append({"test": "walk_forward", "split": "full", "status": "UNAVAILABLE" if ratio is None else
                ("PASS" if ratio >= 0.5 else "FAIL"), "date_from": dates[0][:10] if dates else None,
                "date_to": dates[-1][:10] if dates else None, "source": "brain_pnl",
                "metrics": {"ratio": ratio, "first_80_sharpe": first, "last_20_sharpe": last},
                "detail": "Sharpe of the last 20% ÷ first 80% of in-sample (≥ 0.5 passes, heuristic)."})
    if daily:
        arr = np.asarray(daily, dtype=float)
        dd = pnl_mod.max_drawdown(arr)
        out.append({"test": "drawdown", "split": "full", "status": "PASS", "date_from": dates[0][:10],
                    "date_to": dates[-1][:10], "source": "brain_pnl",
                    "metrics": {"max_drawdown_usd": round(float(dd), 2), "brain_drawdown": a.drawdown},
                    "detail": "Informational: compare with your drawdown target."})
    out.append({"test": "regime", "split": "full", "status": "UNAVAILABLE", "source": "local",
                "detail": "No market-regime series is available through the BRAIN integration; not simulated or "
                          "inferred."})
    return out


def sub_universe_evidence(a: Alpha) -> dict[str, Any]:
    c = check_map(a.checks or a.is_checks).get("LOW_SUB_UNIVERSE_SHARPE")
    if c is None:
        return {"test": "sub_universe", "split": "full", "status": "UNAVAILABLE", "source": "brain_check",
                "detail": "BRAIN returned no sub-universe check for this alpha."}
    res = str(c.get("result") or "").upper()
    return {"test": "sub_universe", "split": "full", "status": res if res in ("PASS", "FAIL", "PENDING", "ERROR")
            else "PENDING", "source": "brain_check", "metrics": {"value": c.get("value"), "limit": c.get("limit")},
            "detail": "BRAIN's own sub-universe Sharpe check."}


async def _store(alpha_id: str, rows: list[dict[str, Any]], st: dict[str, Any] | None) -> None:
    async with db.write() as s:
        for r in rows:
            s.add(RobustnessEvidence(alpha_id=alpha_id, test=r["test"], split=r.get("split"), status=r["status"],
                                     source=r["source"], settings=r.get("settings", st), date_from=r.get("date_from"),
                                     date_to=r.get("date_to"), metrics=r.get("metrics"), detail=r.get("detail"),
                                     candidate_ids=r.get("candidate_ids")))


async def run_free(alpha_id: str, *, fetch: bool = True) -> list[dict[str, Any]]:
    """Free evidence for one alpha (fetches its daily PnL once when signed in)."""
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None:
        raise KeyError(alpha_id)
    row = (await pnl_mod.stored([alpha_id])).get(alpha_id)
    if row is None and fetch and brain.client.logged_in:
        try:
            row = await pnl_mod.fetch(alpha_id, keep_raw=False)
        except Exception as exc:
            log.info("PnL for %s unavailable: %s", alpha_id, getattr(exc, "message", exc))
    rows: list[dict[str, Any]]
    if row is None or not row.dates:
        rows = [{"test": t, "split": "full", "status": "UNAVAILABLE", "source": "brain_pnl",
                 "detail": "No daily PnL stored for this alpha" + ("" if brain.client.logged_in else
                                                                   " (sign in to fetch it).")}
                for t in ("validation", "holdout", "yearly", "walk_forward")]
    else:
        rows = free_evidence(a, list(row.dates), list(row.daily), settings.v4.robustness_test_years)
    rows.append(sub_universe_evidence(a))
    await _store(alpha_id, rows, normalize_settings(a.settings or {}))
    return rows


def neighbours(a: Alpha, *, universes: list[str], neutralizations: list[str]) -> list[tuple[str, str, dict[str, Any]]]:
    """(test, expression, settings) neighbours of an alpha (pure)."""
    from ...fastexpr import transforms
    st = normalize_settings(a.settings or {})
    code = a.code or ""
    out: list[tuple[str, str, dict[str, Any]]] = []
    d = int(st.get("decay") or 0)
    for nd in sorted({max(0, d - 2), d + 4} - {d}):
        out.append(("decay", code, {**st, "decay": nd}))
    t = float(st.get("truncation") or 0.08)
    for nt in sorted({round(max(0.01, t - 0.03), 3), round(min(0.1, t + 0.02), 3)} - {round(t, 3)}):
        out.append(("truncation", code, {**st, "truncation": nt}))
    others = [n for n in neutralizations if n != st.get("neutralization") and n != "NONE"][:2]
    for n in others:
        out.append(("neutralization", code, {**st, "neutralization": n}))
    for u in [u for u in universes if u != st.get("universe")][:2]:
        out.append(("universe", code, {**st, "universe": u}))
    for factor in (0.75, 1.25):
        try:
            e = transforms.scale_windows(code, factor).to_source()
        except Exception:
            continue
        if e != code:
            out.append(("parameter", e, dict(st)))
    return out


async def plan_simulated(alpha_id: str) -> list[dict[str, Any]]:
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None or not a.code:
        return []
    st = normalize_settings(a.settings or {})
    return [{"test": t, "expression": e, "settings": x} for t, e, x in neighbours(
        a, universes=brain.options.universes(st["region"]), neutralizations=brain.options.neutralizations(st["region"]))]


async def run_simulated(alpha_id: str, *, max_sims: int = 12, ctx: JobContext | None = None) -> list[dict[str, Any]]:
    """Simulate the neighbours (≤ max_sims) and record one evidence row per neighbour."""
    from ..simulator import CandidateSpec, simulator
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None or not a.code:
        raise KeyError(alpha_id)
    plan = (await plan_simulated(alpha_id))[:max_sims]
    specs = [CandidateSpec(expression=p["expression"], settings=p["settings"], origin="robustness",
                           parent_alpha_id=alpha_id, hypothesis=f"Robustness ({p['test']}) of {alpha_id}",
                           rationale={"generator": "robustness", "params": {"test": p["test"]}}) for p in plan]
    res = await simulator.prepare(specs, initial_status="approved")
    ids = [c.id for c in res.created]
    reused = {c.id: c.alpha_id for c in res.reused}
    await simulator.enqueue(ids)
    if ctx:
        await ctx.update(0.1, f"{len(ids)} neighbour simulations queued ({len(reused)} reused)")
    if ids:
        await simulator.wait_for(ids, timeout=6 * 3600)
    all_ids = ids + list(reused)
    async with db.session() as s:
        cands = {c.id: c for c in await s.scalars(select(Candidate).where(Candidate.id.in_(all_ids or [-1])))}
        kids = {k.id: k for k in await s.scalars(select(Alpha).where(
            Alpha.id.in_([c.alpha_id for c in cands.values() if c.alpha_id] or ["-"])))}
    rows = []
    base = a.sharpe or 0.0
    for c in cands.values():
        test = (c.params or {}).get("test") or "neighbour"
        k = kids.get(c.alpha_id or "")
        if k is None or k.sharpe is None:
            status, metrics = "ERROR", {"error": c.error}
        else:
            keep = (k.sharpe / base) if base else None
            status = "PASS" if keep is not None and keep >= KEEP else "FAIL"
            metrics = {"sharpe": k.sharpe, "fitness": k.fitness, "turnover": k.turnover,
                       "keep_ratio": round(keep, 3) if keep is not None else None, "alpha_id": k.id}
        rows.append({"test": test, "split": "full", "status": status, "source": "brain_sim", "settings": c.settings,
                     "metrics": {**metrics, "expression": c.expression}, "candidate_ids": [c.id],
                     "detail": f"Neighbour must keep ≥ {KEEP:.0%} of Sharpe {base:.2f} (heuristic)."})
    await _store(alpha_id, rows, None)
    await activity("Robustness neighbours simulated", actor="you", why=f"robustness evidence for {alpha_id}",
                   outcome=f"{sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} kept ≥ {KEEP:.0%} of Sharpe",
                   refs={"alpha_id": alpha_id, "candidate_ids": ids})
    return rows


@jobs.register("v4_robustness")
async def _job(ctx: JobContext, params: dict) -> str:
    rows = await run_simulated(params["alpha_id"], max_sims=int(params.get("max_sims", 12)), ctx=ctx)
    return f"{sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} neighbours passed"


async def evidence(alpha_id: str) -> list[RobustnessEvidence]:
    """Latest row per (test, settings) for an alpha, newest first."""
    async with db.session() as s:
        rows = list(await s.scalars(select(RobustnessEvidence).where(RobustnessEvidence.alpha_id == alpha_id)
                                    .order_by(RobustnessEvidence.id.desc()).limit(300)))
    seen, out = set(), []
    for r in rows:
        key = (r.test, r.source, str(sorted((r.settings or {}).items())) if r.source == "brain_sim" else "",
               str((r.metrics or {}).get("expression", "")))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out
