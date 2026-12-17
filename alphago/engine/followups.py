"""Follow-up simulations that settle an alpha's special classifications (4.1, training material).

Some BRAIN classifications cannot be read from one simulation:
  - HTVR (USA high turnover) classes 2-4 need the alpha re-run with Max Trade ON, on TOP200 and TOP500, and with
    REVERSION_AND_MOMENTUM neutralization;
  - a region-agnostic alpha needs its children (the same expression in USA / EUR / ASI / GLB on the mapped universe
    size) and at least 2 of them must pass;
  - a D0 alpha is worth submitting only in USA / EUR / CHN, and is compared with its D1 self;
  - a Fast D1 alpha must beat its plain-D1 twin.

`plan(alpha, kinds)` builds those simulations; `run(alpha_id, kinds)` sends them through the normal simulator (so the
usual de-duplication, quota and pacing apply, and a run done before is reused), waits, and stores a summary under
`followups:<alpha id>` that the pre-test reads. Nothing is ever submitted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select

from ..brain.simulations import normalize_settings
from ..db import db
from ..db.models import Alpha, Candidate
from ..jobs.queue import JobContext, jobs
from ..knowledge import regions
from ..knowledge import rulebook as rb
from .simulator import CandidateSpec

log = logging.getLogger(__name__)

KINDS = ("htvr", "raa", "d0", "fast_d1")
KV_KEY = "followups:{}"
RAA_REGIONS = ("USA", "EUR", "ASI", "GLB")


@dataclass
class Planned:
    kind: str
    label: str
    spec: CandidateSpec


def applicable(a: Alpha) -> list[str]:
    """Follow-ups that make sense for this alpha."""
    out: list[str] = []
    region = (a.region or "").upper()
    if (a.type or "REGULAR") != "REGULAR" or not a.code:
        return out
    if region == "USA" and (a.turnover or 0) > rb.HTVR_MIN_TURNOVER:
        out.append("htvr")
    if region in RAA_REGIONS and (a.delay if a.delay is not None else 1) == 1:
        out.append("raa")
    if region in rb.D0_REGIONS:
        out.append("d0")
    if rb.fast_d1_fields(a.fields or _fields(a.code)):
        out.append("fast_d1")
    return out


def _fields(code: str | None) -> set[str]:
    from ..fastexpr import Ident, parse, walk
    try:
        return {n.name for n in walk(parse(code or "")) if isinstance(n, Ident)}
    except Exception:  # noqa: BLE001 - unreadable code has no fields to report
        return set()


def size_class(region: str | None, universe: str | None) -> str:
    """LARGE / MEDIUM / SMALL for a region's universe (region-agnostic mapping); LARGE when unknown."""
    region, universe = (region or "").upper(), (universe or "").upper()
    for size, by_region in rb.RAA_UNIVERSES.items():
        if by_region.get(region) == universe:
            return size
    return "LARGE"


def _neutralization_for(region: str, wanted: str | None) -> str:
    from ..brain import brain
    try:
        allowed = [n.upper() for n in brain.options.neutralizations(region)]
    except Exception:  # noqa: BLE001 - options not loaded: use the rulebook's order unfiltered
        allowed = []
    wanted = (wanted or "").upper()
    if wanted and (not allowed or wanted in allowed) and not (wanted == "COUNTRY" and region not in rb.MULTI_COUNTRY):
        return wanted
    order = rb.neutralization_order(None, region, allowed=allowed or None)
    return order[0] if order else (allowed[0] if allowed else "MARKET")


def _spec(a: Alpha, kind: str, label: str, expression: str | None = None, **changes: Any) -> Planned:
    st = dict(a.settings or {})
    st.update({k: v for k, v in changes.items() if v is not None})
    return Planned(kind, label, CandidateSpec(
        expression=expression or a.code or "", settings=normalize_settings(st), origin="followup",
        hypothesis=f"Follow-up ({kind}: {label}) of {a.id}", parent_alpha_id=a.id,
        rationale={"family": f"followup_{kind}", "followup": kind, "label": label}))


def plan(a: Alpha, kinds: list[str] | None = None) -> list[Planned]:
    kinds = [k for k in (kinds or applicable(a)) if k in KINDS]
    region = (a.region or "").upper()
    out: list[Planned] = []
    if "htvr" in kinds and region == "USA":
        out += [_spec(a, "htvr", "maxtrade", maxTrade="ON"),
                _spec(a, "htvr", "top200", universe="TOP200"),
                _spec(a, "htvr", "top500", universe="TOP500"),
                _spec(a, "htvr", "ram", neutralization="REVERSION_AND_MOMENTUM")]
    if "raa" in kinds:
        size = size_class(region, a.universe)
        for r in RAA_REGIONS:
            if r == region:
                continue
            uni = rb.RAA_UNIVERSES[size].get(r)
            if not uni:
                continue
            extra: dict[str, Any] = {"region": r, "universe": uni, "delay": 1,
                                     "neutralization": _neutralization_for(r, (a.settings or {}).get("neutralization"))}
            prof = regions.profile(r)
            if prof and prof.max_trade in ("required", "recommended"):
                extra["maxTrade"] = "ON"
            out.append(_spec(a, "raa", r, **extra))
    if "d0" in kinds and region in rb.D0_REGIONS:
        d = a.delay if a.delay is not None else 1
        out.append(_spec(a, "d0", "delay0" if d == 1 else "delay1", delay=0 if d == 1 else 1))
    if "fast_d1" in kinds:
        twin = rb.fast_d1_twin(a.code or "")
        if twin and twin != a.code:
            out.append(_spec(a, "fast_d1", "d1_twin", expression=twin))
    return out


# ----------------------------------------------------------------------------------------------------------- scoring
def _m(x: Alpha | None) -> dict[str, Any] | None:
    if x is None:
        return None
    return {"id": x.id, "sharpe": x.sharpe, "fitness": x.fitness, "turnover": x.turnover, "returns": x.returns,
            "margin": x.margin, "region": x.region, "universe": x.universe, "delay": x.delay}


def _after_cost_sharpe(a: Alpha) -> float | None:
    """BRAIN's after-cost / investability-constrained Sharpe when its IS summary carried one."""
    raw = a.raw if isinstance(a.raw, dict) else {}
    ins = raw.get("is") if isinstance(raw.get("is"), dict) else {}
    for key, val in ins.items():
        if "cost" in key.lower() and isinstance(val, dict) and isinstance(val.get("sharpe"), (int, float)):
            return float(val["sharpe"])
    return None


def score(a: Alpha, children: dict[str, dict[str, Alpha | None]]) -> dict[str, Any]:
    """Summaries per follow-up kind from the parent and its finished children."""
    out: dict[str, Any] = {}
    h = children.get("htvr")
    if h is not None:
        mt, t2, t5, ram = (h.get(k) for k in ("maxtrade", "top200", "top500", "ram"))
        res = rb.htvr_classes(
            region=a.region, turnover=a.turnover, after_cost_sharpe=_after_cost_sharpe(a),
            maxtrade_sharpe=mt.sharpe if mt else None, maxtrade_turnover=mt.turnover if mt else None,
            top200_sharpe=t2.sharpe if t2 else None, top500_sharpe=t5.sharpe if t5 else None,
            ram_submittable=(None if ram is None or ram.sharpe is None else
                             bool(ram.sharpe >= rb.thresholds("USA", 1).sharpe and (ram.fitness or 0) >= 1.0)))
        out["htvr"] = {"eligible": res.eligible, "classes": res.classes, "needs": res.needs, "detail": res.detail,
                       "children": {k: _m(v) for k, v in h.items()}}
    r = children.get("raa")
    if r is not None:
        kids = {k: {"sharpe": v.sharpe, "fitness": v.fitness, "ladder_2y": None} for k, v in r.items() if v}
        kids[(a.region or "").upper()] = {"sharpe": a.sharpe, "fitness": a.fitness, "ladder_2y": None}
        ok, passing = rb.raa_passes(kids)
        out["raa"] = {"passes": ok, "passing": passing, "size": size_class(a.region, a.universe),
                      "children": {k: _m(v) for k, v in r.items()}}
    d = children.get("d0")
    if d is not None:
        twin = next(iter(d.values()), None)
        d0, d1 = (twin, a) if (a.delay if a.delay is not None else 1) == 1 else (a, twin)
        lim = rb.thresholds(a.region, 0)
        out["d0"] = {"d0": _m(d0), "d1": _m(d1),
                     "d0_passes": bool(d0 and (d0.sharpe or 0) >= lim.sharpe and (d0.fitness or 0) >= lim.fitness),
                     "limit": {"sharpe": lim.sharpe, "fitness": lim.fitness}}
    f = children.get("fast_d1")
    if f is not None:
        twin = f.get("d1_twin")
        beats = None if twin is None or twin.sharpe is None or a.sharpe is None else a.sharpe > twin.sharpe
        mg = rb.bps(a.margin if a.margin is not None else rb.margin_of(a.returns, a.turnover))
        out["fast_d1"] = {"twin": _m(twin), "beats_twin": beats, "margin_bps": mg,
                          "margin_ok": None if mg is None else mg > 4}
    return out


# ---------------------------------------------------------------------------------------------------------- running
async def stored(alpha_id: str) -> dict[str, Any] | None:
    return await db.kv_get(KV_KEY.format(alpha_id))


async def run(alpha_id: str, kinds: list[str] | None = None, ctx: JobContext | None = None,
              timeout: float | None = 6 * 3600) -> dict[str, Any]:
    from .simulator import simulator
    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
    if a is None:
        raise KeyError(alpha_id)
    planned = plan(a, kinds)
    if not planned:
        result = {"alpha_id": alpha_id, "kinds": [], "note": "no follow-up applies to this alpha",
                  "at": datetime.now(timezone.utc).isoformat()}
        await db.kv_set(KV_KEY.format(alpha_id), result)
        return result
    if ctx:
        await ctx.update(0.05, f"Preparing {len(planned)} follow-up simulations for {alpha_id}")
    res = await simulator.prepare([p.spec for p in planned], initial_status="approved")
    by_expr: dict[tuple[str, str], Candidate] = {(c.expression, c.settings_hash or ""): c for c in res.all}
    from ..brain.simulations import settings_hash
    pairs: list[tuple[Planned, Candidate | None]] = [
        (p, by_expr.get((p.spec.expression.strip(), settings_hash(normalize_settings(p.spec.settings)))))
        for p in planned]
    ids = [c.id for c in res.created]
    if ids:
        await simulator.enqueue(ids)
        if ctx:
            await ctx.update(0.2, f"Simulating {len(ids)} follow-ups ({len(res.reused)} reused)")
        await simulator.wait_for(ids, timeout=timeout)
    cand_ids = [c.id for _, c in pairs if c is not None]
    async with db.session() as s:
        rows = {c.id: c for c in await s.scalars(select(Candidate).where(Candidate.id.in_(cand_ids)))} if cand_ids else {}
        alpha_ids = [c.alpha_id for c in rows.values() if c.alpha_id]
        alphas = {x.id: x for x in await s.scalars(select(Alpha).where(Alpha.id.in_(alpha_ids)))} if alpha_ids else {}
    children: dict[str, dict[str, Alpha | None]] = {}
    for p, c in pairs:
        row = rows.get(c.id) if c is not None else None
        children.setdefault(p.kind, {})[p.label] = alphas.get(row.alpha_id) if row and row.alpha_id else None
    result = {"alpha_id": alpha_id, "kinds": sorted(children), "at": datetime.now(timezone.utc).isoformat(),
              "left_out": res.left_out, **score(a, children)}
    await db.kv_set(KV_KEY.format(alpha_id), result)
    if ctx:
        await ctx.update(1.0, f"Follow-ups for {alpha_id} done")
    return result


@jobs.register("followups")
async def _job_followups(ctx: JobContext, params: dict) -> str:
    res = await run(params["alpha_id"], params.get("kinds"), ctx)
    parts = []
    if "htvr" in res:
        parts.append(f"HTVR classes: {', '.join(res['htvr']['classes']) or 'none'}")
    if "raa" in res:
        parts.append(f"region-agnostic: {'PASS' if res['raa']['passes'] else 'no'} ({', '.join(res['raa']['passing'])})")
    if "d0" in res:
        parts.append(f"D0 {'passes' if res['d0']['d0_passes'] else 'below D0 limits'}")
    if "fast_d1" in res:
        parts.append(f"Fast D1 beats twin: {res['fast_d1']['beats_twin']}")
    return "; ".join(parts) or res.get("note", "done")


# ------------------------------------------------------------------------------------------------------------ quotas
async def d0_submitted_this_month(today: datetime | None = None) -> int:
    """D0 alphas submitted in the current calendar month (CST quota: 5)."""
    now = today or datetime.now(timezone.utc)
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    async with db.session() as s:
        return int(await s.scalar(select(func.count()).select_from(Alpha).where(
            Alpha.delay == 0, Alpha.date_submitted.is_not(None), Alpha.date_submitted >= start)) or 0)
