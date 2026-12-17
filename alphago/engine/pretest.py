"""Local pre-submission test (AlphaGo 4.1): BRAIN's tests worked out from what the app already has, at no quota cost.

For one alpha it reads the IS stats, the expression, the daily PnL (when synced) and BRAIN's own check list, and reports:
the headline limits for the account tier, region and delay; the IS ladder; ATOM (single dataset) eligibility and its
2-year test; the Power Pool shape and description; pyramids; Fast D1 / D0 / region rules; margin; the high-turnover
classes; and the message BRAIN would show first.

Honesty rules (same as the rest of the app): a value BRAIN reported beats a local estimate; a test the app cannot work
out is "unknown", never a pass; the result is advice - submission still goes through BRAIN's /check.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Iterable, Mapping

from ..knowledge import regions, rulebook as rb

log = logging.getLogger(__name__)

PASS, FAIL, UNKNOWN, INFO = "pass", "fail", "unknown", "info"


@dataclass
class Line:
    test: str
    state: str                     # pass | fail | unknown | info
    value: float | str | None = None
    limit: float | str | None = None
    detail: str = ""
    source: str = "rulebook"       # rulebook | brain (value or limit read from BRAIN's own check)


@dataclass
class Pretest:
    alpha_id: str | None
    lines: list[Line] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)      # Regular-ready, ATOM, Power Pool, HTVR..., Pyramid
    message: str | None = None                            # the status message BRAIN would show first
    next_steps: list[str] = field(default_factory=list)

    @property
    def blocking(self) -> list[Line]:
        return [ln for ln in self.lines if ln.state == FAIL and not ln.test.startswith("(advice)")]

    @property
    def state(self) -> str:
        if self.blocking:
            return FAIL
        return UNKNOWN if any(ln.state == UNKNOWN for ln in self.lines) else PASS

    def as_dict(self) -> dict[str, Any]:
        return {"alpha_id": self.alpha_id, "state": self.state, "classes": self.classes, "message": self.message,
                "next_steps": self.next_steps, "lines": [asdict(ln) for ln in self.lines]}


def _f(x: Any) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _check_map(checks: Iterable[Mapping[str, Any]] | None) -> dict[str, Mapping[str, Any]]:
    return {str(c.get("name")): c for c in checks or [] if c.get("name")}


def daily_by_year(dates: list[str] | None, daily: list[float] | None) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for d, v in zip(dates or [], daily or []):
        try:
            y = date.fromisoformat(str(d)[:10]).year
        except ValueError:
            continue
        if v is not None:
            out.setdefault(y, []).append(float(v))
    return out


def _brain(cm: Mapping[str, Mapping[str, Any]], name: str) -> tuple[str | None, float | None, float | None]:
    c = cm.get(name)
    if not c:
        return None, None, None
    return str(c.get("result", "")).upper() or None, _f(c.get("value")), _f(c.get("limit"))


def pretest(*, alpha_id: str | None = None, code: str | None, region: str | None, universe: str | None,
            delay: int | None, alpha_type: str = "REGULAR", sharpe: Any = None, fitness: Any = None,
            turnover: Any = None, returns: Any = None, margin: Any = None, checks: Any = None,
            dataset_ids: Iterable[str] | None = None, dataset_categories: Mapping[str, str] | None = None,
            settings: Mapping[str, Any] | None = None, description: str | None = None,
            pnl_by_year: Mapping[int, list[float]] | None = None, tier: str = rb.CONSULTANT,
            self_corr: Any = None, prod_corr: Any = None, followups: Mapping[str, Any] | None = None,
            d0_used: int | None = None) -> Pretest:
    from .opcount import shape_of

    region_u = (region or "").upper()
    d = 0 if delay == 0 else 1
    s, fit, to, ret = _f(sharpe), _f(fitness), _f(turnover), _f(returns)
    cm = _check_map(checks)
    out = Pretest(alpha_id)
    lines = out.lines
    t = rb.thresholds(region_u, d, tier, alpha_type)

    # -------------------------------------------------------------- headline tests
    for name, value, limit, low in (("LOW_SHARPE", s, t.sharpe, True), ("LOW_FITNESS", fit, t.fitness, True),
                                    ("LOW_TURNOVER", to, t.turnover_min, True), ("HIGH_TURNOVER", to, t.turnover_max, False)):
        res, bval, blim = _brain(cm, name)
        lim = blim if blim is not None else limit
        val = bval if bval is not None else value
        if res in ("PASS", "FAIL"):
            state, src = (PASS if res == "PASS" else FAIL), "brain"
        elif val is None:
            state, src = UNKNOWN, "rulebook"
        else:
            state, src = (PASS if (val > lim if low else val < lim) else FAIL), ("brain" if blim is not None else "rulebook")
        lines.append(Line(name, state, val, lim, t.source if src == "rulebook" else "", src))
    if t.returns_min is not None:
        state = UNKNOWN if ret is None else (PASS if ret >= t.returns_min else FAIL)
        lines.append(Line("LOW_RETURNS", state, ret, t.returns_min, "CHN needs higher returns (trading costs)"))
    for name in ("CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE_SHARPE", "SELF_CORRELATION", "PROD_CORRELATION",
                 "LOW_ROBUST_UNIVERSE_SHARPE", "LOW_ROBUST_UNIVERSE_RETURNS", "LOW_ASI_JPN_SHARPE",
                 "LOW_GLB_AMER_SHARPE", "LOW_GLB_APAC_SHARPE", "LOW_GLB_EMEA_SHARPE", "IS_LADDER_SHARPE", "LOW_2Y_SHARPE"):
        res, bval, blim = _brain(cm, name)
        if res in ("PASS", "FAIL"):
            lines.append(Line(name, PASS if res == "PASS" else FAIL, bval, blim, source="brain"))

    # sub-universe estimate when BRAIN gave none
    if "LOW_SUB_UNIVERSE_SHARPE" not in cm and s is not None:
        sub = {"TOP3000": "TOP1000", "TOP2000": "TOP1000", "TOP1000": "TOP500", "TOP500": "TOP200"}.get((universe or "").upper())
        cut = rb.subuniverse_cutoff(s, universe, sub, region_u)
        if cut is not None:
            lines.append(Line("LOW_SUB_UNIVERSE_SHARPE", UNKNOWN, None, cut,
                              f"sub-universe ({sub or universe}) Sharpe must reach {cut:.2f}; BRAIN computes it"))

    # -------------------------------------------------------------- expression shape
    shape = None
    try:
        shape = shape_of(code or "")
    except Exception:  # noqa: BLE001 - unreadable code: the shape-based tests stay unknown
        lines.append(Line("expression", UNKNOWN, detail="the expression could not be read"))
    fields = sorted(shape.fields) if shape else []
    ops = sorted(shape.unique_operators) if shape else []
    datasets = rb.atom_datasets(dataset_ids, ops)
    single_dataset = len(datasets) == 1 if datasets else None

    # -------------------------------------------------------------- IS ladder / ATOM 2-year test
    recent = rb.recent_sharpes([], daily=pnl_by_year) if pnl_by_year else {}
    ladder = rb.is_ladder(recent, s, d, to)
    res, bval, blim = _brain(cm, "IS_LADDER_SHARPE")
    if tier == rb.CONSULTANT and res is None:
        lines.append(Line("IS_LADDER_SHARPE (local)", ladder.state, ladder.sharpe, ladder.limit, ladder.detail))
    if single_dataset:
        lim2 = rb.atom_2y_limit(d, to)
        s2 = recent.get(2)
        res2, b2, l2 = _brain(cm, "LOW_2Y_SHARPE")
        if res2 in ("PASS", "FAIL"):
            atom_state, s2, lim2 = (PASS if res2 == "PASS" else FAIL), b2, l2 or lim2
        else:
            atom_state = UNKNOWN if s2 is None else (PASS if s2 >= lim2 else FAIL)
        lines.append(Line("ATOM 2-year Sharpe", atom_state, s2, lim2,
                          f"single dataset {sorted(datasets)[0]}: the 2-year test replaces the IS ladder"))
    elif single_dataset is None:
        lines.append(Line("ATOM", UNKNOWN, detail="datasets of the fields unknown (sync the catalogue)"))

    # -------------------------------------------------------------- Power Pool
    if shape:
        problems = shape.power_pool_problems(rb.PP_MAX_OPERATORS, rb.PP_MAX_FIELDS)
        pp_state = FAIL if problems or (s is not None and s < rb.PP_MIN_SHARPE) else PASS
        lines.append(Line("Power Pool shape", pp_state, f"{shape.operators} ops / {len(fields)} fields",
                          f"<= {rb.PP_MAX_OPERATORS} ops / <= {rb.PP_MAX_FIELDS} fields, Sharpe >= {rb.PP_MIN_SHARPE}",
                          "; ".join(problems)))
        if pp_state == PASS:
            desc = rb.description_problems(description)
            lines.append(Line("(advice) Power Pool description", FAIL if desc else PASS,
                              detail="; ".join(desc) or "Idea / data / operators rationale present"))
            res, bval, blim = _brain(cm, "POWER_POOL_CORRELATION")
            if res in ("PASS", "FAIL"):
                lines.append(Line("POWER_POOL_CORRELATION", PASS if res == "PASS" else FAIL, bval, blim, source="brain"))

    # -------------------------------------------------------------- pyramids
    cats = sorted({(dataset_categories or {}).get(ds, "") for ds in datasets} - {""})
    if cats:
        pyr = [f"{region_u}-D{d}-{c}" for c in cats]
        state = PASS if len(pyr) <= rb.GENIUS_MAX_PYRAMIDS_PER_ALPHA else INFO
        lines.append(Line("Pyramids", state, ", ".join(pyr), f"<= {rb.GENIUS_MAX_PYRAMIDS_PER_ALPHA} per alpha",
                          "" if state == PASS else "more than 2 pyramids: it counts toward none as a Pyramid alpha"))

    # -------------------------------------------------------------- settings and region rules
    st = settings or {}
    prof = regions.profile(region_u)
    if prof and prof.max_trade == "required" and str(st.get("maxTrade", "OFF")).upper() != "ON":
        lines.append(Line("Max Trade", FAIL, st.get("maxTrade", "OFF"), "ON", f"{region_u} requires Max Trade ON"))
    elif prof and prof.max_trade == "recommended" and str(st.get("maxTrade", "OFF")).upper() != "ON":
        lines.append(Line("(advice) Max Trade", INFO, st.get("maxTrade", "OFF"), "ON",
                          f"{region_u}: Max Trade ON is recommended (or keep investability-constrained Sharpe "
                          "> 0.7x the unconstrained Sharpe)"))
    if d == 0 and region_u and region_u not in rb.D0_REGIONS and region_u != "JPN":
        lines.append(Line("Delay 0", FAIL, "D0", "USA/EUR/CHN", "D0 is documented only for USA, EUR and CHN"))
    if d == 0 and d0_used is not None:
        left = rb.D0_MONTHLY_QUOTA - d0_used
        lines.append(Line("(advice) D0 monthly quota", PASS if left > 0 else FAIL, d0_used, rb.D0_MONTHLY_QUOTA,
                          f"{max(0, left)} D0 submission(s) left this calendar month"))
    fu = followups or {}
    if fu.get("d0"):
        x = fu["d0"]
        lines.append(Line("D0 twin", PASS if x.get("d0_passes") else FAIL,
                          (x.get("d0") or {}).get("sharpe"), (x.get("limit") or {}).get("sharpe"),
                          f"D0 Sharpe vs D0 limit (D1 Sharpe {(x.get('d1') or {}).get('sharpe')})"))
    fd1 = rb.fast_d1_problems(fields, region_u, delay)
    if rb.fast_d1_fields(fields):
        lines.append(Line("Fast D1", FAIL if fd1 else PASS, detail="; ".join(fd1) or
                          ("delta of Fast D1 and D1: no twin to beat" if rb.fast_d1_is_delta(code or "", fields)
                           else "simulate the plain D1 twin and submit only if Fast D1 is better")))
        if fu.get("fast_d1") and not rb.fast_d1_is_delta(code or "", fields):
            x = fu["fast_d1"]
            beats = x.get("beats_twin")
            lines.append(Line("Fast D1 beats its D1 twin", UNKNOWN if beats is None else PASS if beats else FAIL,
                              s, (x.get("twin") or {}).get("sharpe"), "Fast D1 Sharpe vs the plain D1 twin"))
    m = _f(margin) if margin is not None else rb.margin_of(ret, to)
    target_bps = (rb.FAST_D1_MIN_MARGIN * 1e4 if rb.fast_d1_fields(fields) else
                  prof.margin_advised_bps if prof and prof.margin_advised_bps else
                  5.0 if (universe or "").upper() == "TOPCS1600" else None)
    if m is not None:
        mb = rb.bps(m)
        state = INFO if target_bps is None else (PASS if mb >= target_bps else FAIL)
        lines.append(Line("(advice) margin", state, round(mb, 2), target_bps, "bps = returns / (504 x turnover)"))

    # -------------------------------------------------------------- high turnover
    if region_u == "USA" and to is not None and to > rb.HTVR_MIN_TURNOVER:
        if fu.get("htvr"):
            hc = fu["htvr"]
            classes, needs, detail = hc.get("classes") or [], hc.get("needs") or [], hc.get("detail") or ""
        else:
            h = rb.htvr_classes(region=region_u, turnover=to)
            classes, needs, detail = h.classes, ["run the follow-up simulations"] + h.needs, h.detail
        lines.append(Line("High-turnover classes", INFO, ", ".join(classes) or "-", None,
                          "needs: " + "; ".join(needs) if needs else detail))
        if classes:
            out.classes.append("HTVR " + "/".join(c.split()[0] for c in classes))

    if fu.get("raa"):
        x = fu["raa"]
        lines.append(Line("Region-agnostic children", PASS if x.get("passes") else FAIL,
                          ", ".join(x.get("passing") or []) or "-", f">= {rb.RAA_MIN_PASSING_CHILDREN} pass",
                          f"{x.get('size')} universes; each child needs Sharpe >= {rb.RAA_CHILD['sharpe']}, "
                          f"Fitness >= {rb.RAA_CHILD['fitness']}"))
        if x.get("passes"):
            out.classes.append("Region-agnostic")

    # -------------------------------------------------------------- correlation
    sc = _f(self_corr)
    if sc is not None and "SELF_CORRELATION" not in cm:
        lines.append(Line("SELF_CORRELATION (latest)", PASS if sc < rb.SELF_CORR_MAX else FAIL, sc, rb.SELF_CORR_MAX,
                          "or Sharpe >= 10% above every correlated alpha"))

    # -------------------------------------------------------------- classes, message, next steps
    blocking = {ln.test for ln in out.blocking}
    regular_blockers = blocking - {"Power Pool shape", "ATOM 2-year Sharpe", "Region-agnostic children", "D0 twin",
                                   "Fast D1 beats its D1 twin"}
    if not regular_blockers and out.state != UNKNOWN:
        out.classes.append("Regular")
    if single_dataset and not (blocking - {"IS_LADDER_SHARPE (local)", "IS_LADDER_SHARPE", "Power Pool shape"}):
        out.classes.append("ATOM")
    if any(ln.test == "Power Pool shape" and ln.state == PASS for ln in lines):
        out.classes.append("Power Pool" + (" + Regular" if "Regular" in out.classes else
                                           " + ATOM" if "ATOM" in out.classes else " (pure: theme and quota apply)"))
    ladder_ratio = (ladder.sharpe / ladder.limit) if ladder.sharpe and ladder.limit and ladder.state == FAIL else None
    out.message = rb.status_message(
        weight_fail="CONCENTRATED_WEIGHT" in blocking,
        corr_fail=bool({"SELF_CORRELATION", "PROD_CORRELATION", "SELF_CORRELATION (latest)"} & blocking),
        ladder_ratio=ladder_ratio, turnover=to, corr=sc, fitness_fail="LOW_FITNESS" in blocking,
        subuniverse_fail="LOW_SUB_UNIVERSE_SHARPE" in blocking) or \
        ("Improve Sharpe" if "LOW_SHARPE" in blocking else None)
    out.next_steps = next_steps(blocking, region_u, d, to, fields, prof)
    return out


def next_steps(blocking: set[str], region: str, delay: int, turnover: float | None, fields: list[str],
               prof: regions.RegionProfile | None) -> list[str]:
    """One concrete move per failure, from the training material's fix playbooks."""
    tips: list[str] = []
    if "CONCENTRATED_WEIGHT" in blocking:
        tips.append("Weight: wrap in rank() / winsorize(x, std=4), back-fill sparse fields, or lower truncation.")
    if {"SELF_CORRELATION", "PROD_CORRELATION", "SELF_CORRELATION (latest)", "POWER_POOL_CORRELATION"} & blocking:
        tips.append("Correlation: a new dataset or mechanism; or STATISTICAL / CROWDING / REVERSION_AND_MOMENTUM "
                    "neutralization, or one country x industry group. Changing decay rarely helps; never add noise.")
    if "LOW_SHARPE" in blocking or "IS_LADDER_SHARPE (local)" in blocking or "IS_LADDER_SHARPE" in blocking:
        tips.append("Sharpe / recent years: sweep neutralization in the dataset's order; check recent-year PnL - a fading "
                    "edge needs a new idea, not new windows.")
    if "LOW_FITNESS" in blocking:
        tips.append("Fitness: cut turnover (decay, trade_when, hump) if it is above 12.5%, else raise returns.")
    if "HIGH_TURNOVER" in blocking or (prof and prof.turnover_advised and turnover and turnover > prof.turnover_advised):
        tips.append("Turnover: settings decay 4-10, ts_decay_linear inside, or an event gate (trade_when).")
    if "LOW_SUB_UNIVERSE_SHARPE" in blocking:
        tips.append("Sub-universe: avoid size multipliers; a liquidity tilt (0.5 + rank(adv20)) on one leg helps.")
    if {"LOW_ROBUST_UNIVERSE_SHARPE", "LOW_ROBUST_UNIVERSE_RETURNS"} & blocking:
        tips.append("Robust universe: SLOW / COUNTRY / INDUSTRY instead of STATISTICAL; inner group_zscore(.., country); "
                    "tighter truncation 0.015-0.05; avoid 1 - rank(cap) tilts; try MINVOL10M / TOP500.")
    if "LOW_ASI_JPN_SHARPE" in blocking:
        tips.append("Japan: group_rank(.., country|industry|market) instead of rank; SLOW or COUNTRY neutralization; "
                    "datasets with high Japan coverage (fundamental23, fundamental17, analyst69, model26, model77).")
    if {"LOW_GLB_AMER_SHARPE", "LOW_GLB_APAC_SHARPE", "LOW_GLB_EMEA_SHARPE"} & blocking:
        tips.append("GLB region: neutralize by country first; AMER likes earnings signals, APAC price-volume, EMEA macro.")
    if "LOW_RETURNS" in blocking:
        tips.append("CHN returns: higher-conviction signal (fewer, stronger positions); turnover costs dominate.")
    if "Max Trade" in blocking:
        tips.append(f"Set maxTrade ON for {region}.")
    if "Fast D1" in blocking:
        tips.append("Fast D1: USA, Delay 1, and the mandatory _fast_d1 price/return fields.")
    return tips


async def pretest_alpha(alpha_id: str, tier: str | None = None, fetch_pnl: bool = False) -> Pretest:
    """Pre-test a stored alpha (Alpha row + its daily PnL + dataset categories + stored follow-ups).

    fetch_pnl: download the alpha's daily PnL from BRAIN first when it is not stored yet (the IS ladder and the ATOM
    2-year test need it)."""
    from sqlalchemy import select

    from ..config import settings as app_settings
    from ..db import db
    from ..db.models import Alpha, AlphaPnL, Dataset
    from . import followups

    async with db.session() as s:
        a = await s.get(Alpha, alpha_id)
        if a is None:
            raise KeyError(alpha_id)
        pnl = await s.get(AlphaPnL, alpha_id)
    if pnl is None and fetch_pnl:
        from . import pnl as pnl_mod
        try:
            pnl = await pnl_mod.fetch(alpha_id)
        except Exception:  # noqa: BLE001 - offline / not logged in: the ladder stays unknown
            log.warning("could not fetch PnL for %s", alpha_id, exc_info=True)
    async with db.session() as s:
        ds_ids = list(a.dataset_ids or [])
        cats: dict[str, str] = {}
        if ds_ids:
            rows = (await s.execute(select(Dataset.id, Dataset.category_id, Dataset.category_name).where(Dataset.id.in_(ds_ids)))).all()
            cats = {i: (c or n or "").lower() for i, c, n in rows}
    return pretest(alpha_id=a.id, code=a.code, region=a.region, universe=a.universe, delay=a.delay, alpha_type=a.type,
                   sharpe=a.sharpe, fitness=a.fitness, turnover=a.turnover, returns=a.returns, margin=a.margin,
                   checks=a.checks, dataset_ids=ds_ids, dataset_categories=cats, settings=a.settings or {},
                   description=a.description, pnl_by_year=daily_by_year(pnl.dates, pnl.daily) if pnl else None,
                   tier=tier or app_settings.brain.account_tier,
                   self_corr=a.self_corr, prod_corr=a.prod_corr, followups=await followups.stored(a.id),
                   d0_used=await followups.d0_submitted_this_month() if a.delay == 0 else None)
