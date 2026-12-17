"""One rulebook for BRAIN's submission tests, alpha types and competitions (AlphaGo 4.1).

Every number here comes from the BRAIN training material (consultant and user documentation, the Power Pool workshops
and the region articles) and is a *fallback*: BRAIN's own check results (`limit` on each check) stay authoritative.
Values the sources disagree on are kept as named constants with a note, so they are easy to change.

Sources, by key:
- SUB   "Clear these tests before submitting an Alpha" (user thresholds, sub-universe test, test order)
- CST   "Consultant Submission Tests" / "Finding Consultant Alphas" (consultant thresholds, IS ladder, region tests)
- SDA   "Single Dataset Alphas" (ATOM)
- PPA   "Power Pool Alphas" + the Power Pool workshops (shape, quotas, description)
- HTVR  "High Turnover Alphas" + "Understanding PnL Realization Horizon"
- FD1   "Fast D1 Documentation";  D0 "D0";  RAA "Region Agnostic Alpha";  NEU "Neutralization", "Double Neutralization",
        "Risk Neutralized Alphas";  GEN "Brain Genius";  OSM "Osmosis Allocation Guide"
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------------------------------------------- tiers
USER, CONSULTANT = "user", "consultant"
TIERS = (USER, CONSULTANT)


@dataclass(frozen=True)
class Thresholds:
    """In-sample headline limits for one (tier, region, delay, alpha type)."""
    sharpe: float
    fitness: float
    turnover_min: float = 0.01
    turnover_max: float = 0.70
    weight_max: float = 0.10
    returns_min: float | None = None          # only CHN states one
    source: str = ""


# SUB (users) and CST (consultants). D1 / D0.
_BASE = {
    (USER, 1): Thresholds(1.25, 1.0, source="SUB: Sharpe > 1.25, Fitness > 1.0 (D1)"),
    (USER, 0): Thresholds(2.0, 1.3, source="SUB: Sharpe > 2.0, Fitness > 1.3 (D0)"),
    (CONSULTANT, 1): Thresholds(1.58, 1.0, source="CST: Sharpe > 1.58, Fitness > 1 (D1)"),
    (CONSULTANT, 0): Thresholds(2.69, 1.5, source="CST: Sharpe > 2.69, Fitness > 1.5 (D0)"),
}
# CST CHN table (the CHN article says 2.07 / 3.49; the consultant test page 2.08 / 3.5 - the stricter one is used).
_CHN = {
    1: Thresholds(2.08, 1.0, returns_min=0.08, source="CST CHN D1: Sharpe >= 2.08, Returns >= 8%, Fitness >= 1.0"),
    0: Thresholds(3.5, 1.5, returns_min=0.12, source="CST CHN D0: Sharpe >= 3.5, Returns >= 12%, Fitness >= 1.5"),
}
IND_TURNOVER_MAX = 0.40                       # "Max Trade is not mandatory in IND, and maximum turnover cap is 40%"
SUPER_TURNOVER = (0.02, 0.40)                 # CST: SuperAlphas 2% <= turnover < 40%


def thresholds(region: str | None = None, delay: int | None = 1, tier: str = CONSULTANT,
               alpha_type: str = "REGULAR") -> Thresholds:
    d = 0 if delay == 0 else 1
    tier = tier if tier in TIERS else CONSULTANT
    region = (region or "").upper()
    t = _CHN[d] if region == "CHN" else _BASE[(tier, d)]
    if region == "IND":
        t = Thresholds(t.sharpe, t.fitness, t.turnover_min, IND_TURNOVER_MAX, t.weight_max, t.returns_min,
                       t.source + "; IND turnover cap 40%")
    if (alpha_type or "").upper() == "SUPER":
        t = Thresholds(t.sharpe, t.fitness, SUPER_TURNOVER[0], SUPER_TURNOVER[1], t.weight_max, t.returns_min,
                       t.source + "; SuperAlpha turnover 2%-40%")
    return t


# ------------------------------------------------------------------------------------------------------------ IS ladder
# CST. FAIL_THRESHOLD D1 is printed 1.59 in the table and 1.58 in the text; the overall Sharpe test is > 1.58.
LADDER_FAIL = {1: 1.58, 0: 2.69}
LADDER_PASS = {
    1: {2: 2.38, 3: 2.38, 4: 2.38, 5: 2.38, 6: 2.22, 7: 2.06, 8: 1.90, 9: 1.74, 10: 1.59},
    0: {2: 3.96, 3: 3.96, 4: 3.96, 5: 3.96, 6: 3.64, 7: 3.33, 8: 3.17, 9: 2.85, 10: 2.69},
}
LOW_TURNOVER_RELIEF = 0.85                    # pass thresholds x0.85 when turnover < 30% (fail threshold unchanged)
LOW_TURNOVER_CUTOFF = 0.30


@dataclass
class LadderResult:
    state: str                                # pass | fail | unknown
    years: int | None = None                  # the rung that decided it
    sharpe: float | None = None
    limit: float | None = None
    detail: str = ""
    rungs: list[tuple[int, float, float]] = field(default_factory=list)   # (years, sharpe, pass limit)


def ladder_pass_limit(years: int, delay: int, turnover: float | None) -> float:
    table = LADDER_PASS[0 if delay == 0 else 1]
    limit = table[min(max(years, 2), 10)]
    if turnover is not None and turnover < LOW_TURNOVER_CUTOFF:
        limit *= LOW_TURNOVER_RELIEF
    return round(limit, 4)


def is_ladder(recent_sharpe: Mapping[int, float], overall_sharpe: float | None, delay: int = 1,
              turnover: float | None = None) -> LadderResult:
    """CST algorithm. `recent_sharpe[n]` = Sharpe over the most recent n years of IS (n = 2..10).

    1. whole-history Sharpe < FAIL -> FAIL;  2. n = 2;  3. Sharpe[n] < FAIL -> FAIL, Sharpe[n] > PASS[n] -> PASS, else n += 1.
    """
    d = 0 if delay == 0 else 1
    fail = LADDER_FAIL[d]
    if overall_sharpe is None or not recent_sharpe:
        return LadderResult("unknown", detail="needs yearly Sharpe (sync the alpha's yearly stats)")
    if overall_sharpe < fail:
        return LadderResult("fail", None, overall_sharpe, fail, f"whole-history Sharpe {overall_sharpe:.2f} < {fail}")
    out = LadderResult("unknown")
    for n in range(2, 11):
        s = recent_sharpe.get(n)
        if s is None:
            break
        limit = ladder_pass_limit(n, d, turnover)
        out.rungs.append((n, s, limit))
        if s < fail:
            return LadderResult("fail", n, s, fail, f"last {n}y Sharpe {s:.2f} < {fail}", out.rungs)
        if s > limit:
            return LadderResult("pass", n, s, limit, f"last {n}y Sharpe {s:.2f} > {limit:.2f}", out.rungs)
    if out.rungs and out.rungs[-1][0] == 10:
        n, s, limit = out.rungs[-1]
        return LadderResult("pass" if s > fail else "fail", n, s, limit, "decided at 10 years", out.rungs)
    out.detail = "between the fail and pass limits on every rung available (more history decides)"
    return out


def recent_sharpes(years: Sequence[int], yearly_pnl_mean: Sequence[float] | None = None, *,
                   daily: Mapping[int, Sequence[float]] | None = None) -> dict[int, float]:
    """Sharpe over the most recent n years from daily PnL grouped by calendar year (`daily[year] = [pnl, ...]`).
    Sharpe = sqrt(252) * mean / std (CST writes sqrt(250); the difference is < 0.5%)."""
    if not daily:
        return {}
    ys = sorted(daily)
    out: dict[int, float] = {}
    for n in range(2, min(len(ys), 10) + 1):
        vals = [v for y in ys[-n:] for v in daily[y] if v is not None and not math.isnan(v)]
        if len(vals) < 20:
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        if var > 0:
            out[n] = mean / math.sqrt(var) * math.sqrt(252)
    return out


# ----------------------------------------------------------------------------------------------- ATOM (single dataset)
ATOM_2Y = {1: 2.38, 0: 3.96}                  # SDA/CST: last-2-year Sharpe cutoff (x0.85 when turnover < 30%)
#: Not data fields for the single-dataset count (CST list; the older SDA list lacks currency/split/adjfactor).
GROUPING_FIELDS = frozenset({"currency", "country", "exchange", "sector", "industry", "subindustry", "market", "split",
                             "adjfactor"})
PV1_OPERATORS = frozenset({"inst_pnl", "convert"})   # SDA: both count as the pv1 dataset


def atom_2y_limit(delay: int, turnover: float | None) -> float:
    lim = ATOM_2Y[0 if delay == 0 else 1]
    return round(lim * LOW_TURNOVER_RELIEF, 4) if turnover is not None and turnover < LOW_TURNOVER_CUTOFF else lim


def atom_datasets(dataset_ids: Iterable[str] | None, operators: Iterable[str] = ()) -> set[str]:
    out = {d for d in (dataset_ids or []) if d}
    if PV1_OPERATORS & set(operators):
        out.add("pv1")
    return out


# --------------------------------------------------------------------------------------------------------- sub-universe
SUBUNIVERSE_RATIO = {("ASI", "MINVOL1M"): 0.295, ("USA", "ILLIQUID_MINVOL1M"): 0.41,
                     ("EUR", "ILLIQUID_MINVOL1M"): 0.355}
#: FAQ approximation of the Sharpe needed to avoid the sub-universe warning (TOP3000 parent).
SUBUNIVERSE_HINT = {"TOP2000": 1.944, "TOP1000": 1.37, "TOP500": 1.03}


def universe_size(universe: str | None) -> int | None:
    u = (universe or "").upper()
    digits = "".join(ch for ch in u if ch.isdigit())
    if u.startswith("TOP") and digits:
        return int(digits)
    return None


def subuniverse_cutoff(sharpe: float, universe: str | None, sub_universe: str | None = None,
                       region: str | None = None) -> float | None:
    """SUB/CST: TOPxxx `0.75 * sqrt(sub/size) * Sharpe`; MINVOL / ILLIQUID universes use a fixed ratio."""
    key = ((region or "").upper(), (universe or "").upper())
    if key in SUBUNIVERSE_RATIO:
        return round(SUBUNIVERSE_RATIO[key] * sharpe, 4)
    size, sub = universe_size(universe), universe_size(sub_universe)
    if size and sub and sub < size:
        return round(0.75 * math.sqrt(sub / size) * sharpe, 4)
    return None


# ------------------------------------------------------------------------------------------------------- correlation
SELF_CORR_MAX = 0.7
PROD_CORR_MAX = 0.7
CORR_SHARPE_EDGE = 1.10                       # >= 10% higher Sharpe than every correlated alpha


def corr_ok(corr: float | None, sharpe: float | None, correlated_sharpes: Iterable[float] = (),
            limit: float = SELF_CORR_MAX) -> bool | None:
    if corr is None:
        return None
    if corr < limit:
        return True
    peers = [s for s in correlated_sharpes if s is not None]
    return bool(sharpe is not None and peers and all(sharpe >= CORR_SHARPE_EDGE * p for p in peers))


# ------------------------------------------------------------------------------------------------------ status message
def status_message(*, weight_fail: bool = False, corr_fail: bool = False, ladder_ratio: float | None = None,
                   turnover: float | None = None, corr: float | None = None, fitness_fail: bool = False,
                   delay1_fail: bool = False, subuniverse_fail: bool = False, illiquid_fail: bool = False) -> str | None:
    """The first message BRAIN shows on Check Submission, in BRAIN's own order (CST "status message order").
    `ladder_ratio` = recent Sharpe / IS-ladder pass limit."""
    if weight_fail:
        return "Maximum weight on an instrument is greater than 10% OR weight too concentrated / too few instruments"
    if corr_fail:
        return "Reduce max correlation"
    if ladder_ratio is not None:
        if ladder_ratio < 0.75:
            return "Improve Sharpe"
        if ladder_ratio < 0.85 and (turnover or 0) > 0.10:
            return "Improve Sharpe or reduce turnover"
        if ladder_ratio < 1.0 and (turnover or 0) > 0.30 and (corr or 0) > 0.3:
            return "Improve Sharpe or reduce turnover or reduce correlation"
    if fitness_fail:
        return "Improve fitness"
    if delay1_fail:
        return "Alpha better suited for Delay 1"
    if subuniverse_fail:
        return "Improve Sharpe in SubUniverse"
    if illiquid_fail:
        return "Improve alpha performance in top illiquid quantile"
    return None


# ------------------------------------------------------------------------------------------------------------- margin
def margin_of(returns: float | None, turnover: float | None) -> float | None:
    """Margin (per dollar traded) = returns / (504 * turnover): annual returns over two-sided daily turnover x 252."""
    if returns is None or not turnover:
        return None
    return returns / (504.0 * turnover)


def bps(x: float | None) -> float | None:
    return None if x is None else x * 1e4


# ------------------------------------------------------------------------------------------------------ high turnover
HTVR_MIN_TURNOVER = 0.20
HTVR_HORIZON_DAYS = 20
HTVR_RETURN_SHARE = 0.75


@dataclass
class HtvrResult:
    eligible: bool | None
    classes: list[str] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)       # re-simulations that would settle a class
    detail: str = ""


def htvr_classes(*, region: str | None, turnover: float | None, horizon_days: float | None = None,
                 htvr_return_share: float | None = None, after_cost_sharpe: float | None = None,
                 maxtrade_sharpe: float | None = None, maxtrade_turnover: float | None = None,
                 maxpos_sharpe: float | None = None, maxpos_turnover: float | None = None,
                 top200_sharpe: float | None = None, top500_sharpe: float | None = None,
                 ram_submittable: bool | None = None) -> HtvrResult:
    """HTVR: USA, turnover > 20% and (return share > 0.75 or PnL horizon < 20 days); then classes 1-4."""
    if (region or "").upper() != "USA" or turnover is None or turnover <= HTVR_MIN_TURNOVER:
        return HtvrResult(False, detail="needs USA and turnover above 20%")
    fast = (horizon_days is not None and horizon_days < HTVR_HORIZON_DAYS) or \
           (htvr_return_share is not None and htvr_return_share > HTVR_RETURN_SHARE)
    unknown = horizon_days is None and htvr_return_share is None
    res = HtvrResult(None if unknown and not fast else fast)
    if res.eligible is False:
        res.detail = "returns are not realised fast enough (horizon >= 20 days, high-turnover share <= 75%)"
        return res
    if after_cost_sharpe is None:
        res.needs.append("after-cost Sharpe")
    elif after_cost_sharpe > 1.0:
        res.classes.append("1 After cost")
    inv = [(s, t) for s, t in ((maxtrade_sharpe, maxtrade_turnover), (maxpos_sharpe, maxpos_turnover)) if s is not None]
    if not inv:
        res.needs.append("re-simulate with maxTrade ON (or maxPosition ON)")
    elif any(s > 2.0 and (t or 0) > HTVR_MIN_TURNOVER for s, t in inv):
        res.classes.append("2 Investable")
    if top200_sharpe is None or top500_sharpe is None:
        res.needs.append("re-simulate on TOP200 and TOP500")
    elif top200_sharpe > 1.0 and top200_sharpe and top500_sharpe / top200_sharpe > 0.7:
        res.classes.append("3 Liquid")
    if ram_submittable is None:
        res.needs.append("re-simulate with REVERSION_AND_MOMENTUM neutralization")
    elif ram_submittable:
        res.classes.append("4 Orthogonal")
    return res


# ------------------------------------------------------------------------------------------------------------ Fast D1
FAST_D1_SUFFIX = "_fast_d1"
FAST_D1_RETURNS = "pv98_vwap_15m_delay_minus_1_returns_fast_d1"
FAST_D1_PRICE = "usa_vwap_15m_delay_minus_1_fast_d1"
FAST_D1_MIN_MARGIN = 0.0004                   # > 4 bps
FAST_D1_PRIORITY_DATASETS = ("news21", "news46", "news7", "news36", "news104", "option24", "socialmedia12", "earnings7",
                             "earnings1", "earningscall_sentiment", "shortinterest30")
_PRICE_FIELDS = frozenset({"close", "open", "high", "low", "vwap"})


def fast_d1_fields(fields: Iterable[str]) -> list[str]:
    return [f for f in fields if f.endswith(FAST_D1_SUFFIX)]


def fast_d1_twin(expr: str) -> str:
    """The plain D1 version of a Fast D1 expression (suffix stripped) - simulate it and submit only if Fast D1 wins."""
    return expr.replace(FAST_D1_SUFFIX, "")


def fast_d1_is_delta(expr: str, fields: Iterable[str]) -> bool:
    """True when the alpha uses both `x_fast_d1` and `x`: it has no comparable D1 twin (FD1 exception)."""
    fs = set(fields)
    return any(f[: -len(FAST_D1_SUFFIX)] in fs for f in fs if f.endswith(FAST_D1_SUFFIX))


def fast_d1_problems(fields: Iterable[str], region: str | None, delay: int | None) -> list[str]:
    fs = set(fields)
    if not fast_d1_fields(fs):
        return []
    out = []
    if (region or "").upper() != "USA":
        out.append("Fast D1 fields exist only in USA")
    if delay != 1:
        out.append("Fast D1 is simulated with Delay 1 (the `_fast_d1` fields carry the earlier timestamp)")
    if "returns" in fs:
        out.append(f"use {FAST_D1_RETURNS} for returns at the Fast D1 cutoff, not `returns`")
    if fs & _PRICE_FIELDS:
        out.append(f"use {FAST_D1_PRICE} for the price at the Fast D1 cutoff, not {sorted(fs & _PRICE_FIELDS)}")
    return out


# ------------------------------------------------------------------------------------------------------------------ D0
D0_REGIONS = frozenset({"USA", "EUR", "CHN"})  # D0 article ("only available for the USA, EUR, and CHN regions")
D0_MONTHLY_QUOTA = 5                           # CST: up to 5 D0 alphas per calendar month


# ------------------------------------------------------------------------------------------------------- Power Pool
PP_MIN_SHARPE = 1.0
PP_MAX_OPERATORS = 8                           # repeats counted; ts_backfill / group_backfill exempt
PP_MAX_FIELDS = 3                              # unique non-grouping fields
PP_MAX_CORR = 0.5
PP_MIN_DESCRIPTION = 100
PP_DESCRIPTION_PARTS = ("Idea", "Rationale for data used", "Rationale for operators used")


def pp_daily_quota(weeks_since_first_pp: float | None) -> tuple[int, str]:
    """Pure Power Pool alphas per day, by weeks since the first PP submission (PPA, from 22 Sep 2026). Hybrid alphas
    (Power Pool + Regular / ATOM) are not limited."""
    w = weeks_since_first_pp if weeks_since_first_pp is not None else 0
    if w < 2:
        return 4, "weeks 1-2: 4 a day"
    if w < 4:
        return 2, "weeks 3-4: 2 a day"
    if w < 6:
        return 1, "weeks 5-6: 1 a day"
    return 1, "after 6 weeks: 1 a day, 10 a calendar month per scope, and it must match an active Power Pool theme"


def description_problems(text: str | None) -> list[str]:
    t = (text or "").strip()
    out = []
    if len(t) < PP_MIN_DESCRIPTION:
        out.append(f"description is {len(t)} characters (at least {PP_MIN_DESCRIPTION})")
    low = t.lower()
    for part in PP_DESCRIPTION_PARTS:
        if part.lower() not in low:
            out.append(f"missing the '{part}' part")
    return out


# --------------------------------------------------------------------------------------------------- Region-agnostic
RAA_UNIVERSES = {
    "LARGE": {"ASI": "MINVOL1M", "EUR": "TOP2500", "GLB": "MINVOL1M", "USA": "TOP3000"},
    "MEDIUM": {"ASI": "MINVOL10M", "EUR": "TOP1200", "GLB": "MINVOL10M", "USA": "TOP2000"},
    "SMALL": {"ASI": "TOP500", "EUR": "TOP800", "GLB": "TOPDIV3000", "USA": "TOP1000"},
}
RAA_CHILD = {"sharpe": 1.58, "fitness": 1.0, "ladder_2y": 1.58}
RAA_MIN_PASSING_CHILDREN = 2


def raa_passes(children: Mapping[str, Mapping[str, float | None]]) -> tuple[bool, list[str]]:
    ok = [r for r, m in children.items()
          if (m.get("sharpe") or 0) >= RAA_CHILD["sharpe"] and (m.get("fitness") or 0) >= RAA_CHILD["fitness"]
          and (m.get("ladder_2y") is None or (m.get("ladder_2y") or 0) >= RAA_CHILD["ladder_2y"])]
    return len(ok) >= RAA_MIN_PASSING_CHILDREN, ok


# ------------------------------------------------------------------------------------------------------- Neutralization
GROUP_NEUTRALIZATIONS = ("MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY")
RISK_NEUTRALIZATIONS = ("SLOW", "FAST", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL", "CROWDING")
RISK_REGIONS = frozenset({"USA", "EUR", "ASI", "CHN", "GLB"})
MULTI_COUNTRY = frozenset({"EUR", "ASI", "GLB", "AMR"})
#: NEU "recommended neutralization by dataset category" (first try first).
CATEGORY_NEUTRALIZATION = {
    "fundamental": ("INDUSTRY", "SUBINDUSTRY", "SECTOR"),
    "analyst": ("INDUSTRY", "SUBINDUSTRY", "SECTOR"),
    "earnings": ("INDUSTRY", "SUBINDUSTRY"),
    "shortinterest": ("INDUSTRY", "SUBINDUSTRY", "SECTOR"),
    "news": ("SUBINDUSTRY", "INDUSTRY"),
    "option": ("MARKET", "SECTOR"),
    "price": ("MARKET", "SECTOR"),
    "social": ("SUBINDUSTRY", "INDUSTRY"),
    "sentiment": ("INDUSTRY", "SUBINDUSTRY"),
    "insiders": ("INDUSTRY", "SUBINDUSTRY"),
    "institutions": ("SECTOR", "INDUSTRY"),
    "macro": ("SECTOR", "MARKET", "INDUSTRY"),
    "model": ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"),
}


def neutralization_order(kind: str | None, region: str | None = None, turnover: float | None = None,
                         price_contaminated: bool = False, allowed: Iterable[str] | None = None) -> list[str]:
    """Neutralizations to try, best first: the category's group order (country first in multi-country regions), then
    the risk models chosen by turnover (SLOW for slow alphas, FAST / SLOW_AND_FAST only when turnover is high, RAM for
    price-contaminated fundamental ratios such as eps/close; STATISTICAL is tried late in ASI - robust-universe risk)."""
    region = (region or "").upper()
    groups = list(CATEGORY_NEUTRALIZATION.get((kind or "").lower(), ("INDUSTRY", "SUBINDUSTRY", "SECTOR", "MARKET")))
    order: list[str] = (["COUNTRY"] if region in MULTI_COUNTRY else []) + groups
    if region in RISK_REGIONS:
        risk = ["REVERSION_AND_MOMENTUM"] if price_contaminated else []
        risk += ["SLOW", "SLOW_AND_FAST", "FAST"] if (turnover or 0) > 0.2 else ["SLOW"]
        risk += ["CROWDING", "REVERSION_AND_MOMENTUM", "STATISTICAL"]
        if region == "ASI":
            risk.remove("STATISTICAL")
            risk.append("STATISTICAL")
        order += risk
    seen, out = set(), []
    allow = {a.upper() for a in allowed} if allowed is not None else None
    for n in order:
        if n not in seen and (allow is None or n in allow):
            seen.add(n)
            out.append(n)
    return out


def double_neutralize(expr: str, region: str | None, usa_group: str | None = None) -> str | None:
    """NEU "Double Neutralization": neutralize against country x industry in one step (never two nested
    group_neutralize calls). USA pairs sector with a grouping field when one is given."""
    region = (region or "").upper()
    if region in MULTI_COUNTRY:
        group = "densify(group_cartesian_product(industry, country))"
    elif region == "USA" and usa_group:
        group = f"group_cartesian_product(sector, {usa_group})"
    else:
        return None
    body = expr.strip().rstrip(";")
    if ";" in body:
        head, _, last = body.rpartition(";")
        return f"{head}; dn_group = {group}; group_neutralize({last.strip()}, dn_group)"
    return f"dn_group = {group}; group_neutralize({body}, dn_group)"


def partial_country_neutralize(expr: str, lam: float = 0.5) -> str:
    """Community-reported partial neutralization (lambda 0 = raw, 1 = full country neutralization)."""
    return f"subtract({expr}, multiply(group_mean({expr}, 1, country), {lam:g}))"


# ----------------------------------------------------------------------------------------------------- simple windows
#: CST Dos: "parameters from a simple set 5, 20, 60, 120, 252 (not 37, 14)" - month/quarter variants allowed too.
SIMPLE_WINDOWS = frozenset({1, 2, 3, 5, 10, 20, 21, 22, 40, 60, 63, 66, 120, 125, 126, 240, 250, 252, 500, 504})


# ------------------------------------------------------------------------------------------------------------ Osmosis
OSMOSIS = {"min_scopes": 3, "points_per_scope": 100_000, "min_alphas_per_scope": 10,
           "lock": "Sunday 23:59 EST, used for the daily combo after 7 days",
           "drop_if_investability_sharpe_loss": 0.60}

# ------------------------------------------------------------------------------------------------------------- Genius
GENIUS_PYRAMID_MIN_ALPHAS = 3
GENIUS_MAX_PYRAMIDS_PER_ALPHA = 2
GENIUS_TIE_BREAKERS = ("avg distinct operators per alpha (lower is better)", "avg distinct fields per alpha (lower)",
                       "total distinct operators (higher)", "total distinct fields (higher)", "max simulation streak",
                       "community (forum posts >= 100 chars, referrals)")
GENIUS_LEVELS = {"gold": {"data": 0.50, "operators": 0.45}, "expert": {"data": 0.61, "operators": 0.63},
                 "master": {"data": 0.78, "operators": 0.78}, "grandmaster": {"data": 1.0, "operators": 1.0}}


# ----------------------------------------------------------------------------------------------------- text for the AI
def rules_text(tier: str = CONSULTANT) -> str:
    t1, t0 = thresholds(None, 1, tier), thresholds(None, 0, tier)
    who = "Research Consultant" if tier == CONSULTANT else "BRAIN user"
    lines = [
        f"Submission tests ({who}; fallbacks - your account's reported limits win):",
        f"- Sharpe > {t1.sharpe} (D0 > {t0.sharpe}); Fitness > {t1.fitness} (D0 > {t0.fitness}). "
        "Fitness = Sharpe * sqrt(|Returns| / max(Turnover, 0.125)).",
        "- Turnover 1%-70% (SuperAlpha 2%-40%, IND <= 40%); max weight per stock < 10%.",
        "- Sub-universe: Sharpe on the smaller universe >= 0.75 * sqrt(sub_size / size) * Sharpe (avoid pure size tilts).",
        "- Self- and production correlation < 0.7, unless Sharpe is >= 10% higher than every correlated alpha.",
    ]
    if tier == CONSULTANT:
        lines += [
            "- IS ladder: most recent 2..10 years each checked; D1 needs last-2y Sharpe > 2.38 (6y 2.22, 8y 1.90, 10y 1.59),"
            " D0 3.96; x0.85 when turnover < 30%. Recent years must be strong.",
            "- Single-dataset (ATOM) alphas skip the ladder: last-2y Sharpe >= 2.38 (D1) / 3.96 (D0), x0.85 if turnover < 30%.",
            "- CHN: Sharpe >= 2.08 / Returns >= 8% (D1), 3.5 / 12% (D0); robust universe keeps >= 40%.",
            "- GLB: AMER, APAC and EMEA Sharpe >= 1 each. ASI: Japan Sharpe >= 1 and robust universe keeps >= 90%.",
            "- ASI/JPN/HKG/KOR/TWN: Max Trade ON (or investability-constrained Sharpe > 0.7 x Sharpe).",
        ]
    lines += [
        f"Power Pool: Sharpe >= {PP_MIN_SHARPE}, <= {PP_MAX_OPERATORS} operators (repeats count, ts_backfill/group_backfill"
        f" exempt, named variables still count), <= {PP_MAX_FIELDS} non-grouping fields, PP correlation < {PP_MAX_CORR},"
        " a 100+ character description: Idea / Rationale for data used / Rationale for operators used.",
        "High turnover (USA): turnover > 20% must come from the idea (changes, surprises, events), never from noise.",
        "Fast D1 (USA, Delay 1): `_fast_d1` fields; returns/price from pv98_vwap_15m_delay_minus_1_returns_fast_d1 /"
        " usa_vwap_15m_delay_minus_1_fast_d1; must beat its plain D1 twin; margin > 4 bps.",
        "Neutralization: if group_neutralize is the last operator set Neutralization NONE, Decay 0, Truncation 0. Never"
        " nest group_neutralize twice - use one group_cartesian_product(industry, country) group. Multi-country regions"
        " (EUR, ASI, GLB, AMR): neutralize by country first.",
        "Research hygiene: windows from 5, 20/21, 60/63, 120/126, 252; refine ideas, not parameters; decide the sign before"
        " testing; one change per iteration; never add noise to beat correlation; ratios of same-currency fields in"
        " multi-currency regions.",
        "Sentiment data (e.g. sentiment1): scores move fast - smooth them with decay; lookbacks beyond ~63 days let old"
        " events go stale; analyst / earnings fields are the slow part. Check long and short counts on liquid universes.",
        "SuperAlphas: research with IS component activation, then confirm every major change with OS activation (each"
        " component counts only from its own OS start); a gain that does not survive OS is overfitting.",
    ]
    return "\n".join(lines)


def as_dict() -> dict[str, Any]:
    """Everything above as plain data (Rulebook page and exports)."""
    return {
        "thresholds": {f"{tier}/D{d}": vars(thresholds(None, d, tier)) for tier in TIERS for d in (1, 0)},
        "chn": {f"D{d}": vars(v) for d, v in _CHN.items()},
        "is_ladder": {"fail": LADDER_FAIL, "pass": LADDER_PASS, "low_turnover_relief": LOW_TURNOVER_RELIEF},
        "atom_2y": ATOM_2Y, "subuniverse_ratio": {f"{r} {u}": v for (r, u), v in SUBUNIVERSE_RATIO.items()},
        "power_pool": {"min_sharpe": PP_MIN_SHARPE, "max_operators": PP_MAX_OPERATORS, "max_fields": PP_MAX_FIELDS,
                       "max_corr": PP_MAX_CORR, "description": PP_DESCRIPTION_PARTS},
        "raa_universes": RAA_UNIVERSES, "d0_regions": sorted(D0_REGIONS), "osmosis": OSMOSIS,
        "category_neutralization": CATEGORY_NEUTRALIZATION,
    }
