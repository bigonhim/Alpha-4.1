"""The one authoritative BRAIN capability and requirement service (AlphaGo 4.0, Part 5).

It centralises what the app knows about the platform and *where each fact came from*:

- **Official BRAIN requirements** — only limits BRAIN itself returned in a check result (`{name, result, value,
  limit}`) of one of your alphas. Each carries the alpha id and time it was observed. Nothing is invented: a check
  whose limit BRAIN never reported is listed under *unknown*.
- **Your research targets** — `settings.targets`, aspirational, never a BRAIN rule, never a verdict.
- **Internal heuristics** — the app's own thresholds (promising ratio, robustness ratio, ...), labelled as such.
- **Unknown / unverified** — rules the integration cannot read from BRAIN (community-reported numbers). They are
  shown with the source of the claim and need your confirmation before you rely on them.

Metadata freshness (simulation options, operators, catalogue, alphas) is reported with its retrieval time and a
stale flag, and `refresh()` queues the existing sync jobs. `validate_candidate()` validates expression and settings
against the synced catalogue and the account's allowed settings, with actionable explanations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select

from ...brain import brain
from ...config import settings
from ...db import db
from ...db.models import KV, Alpha, DataField, Operator
from ..evaluator import NON_BLOCKING, fallback_limits

LIVE, CACHED, BUILTIN, TARGET, HEURISTIC, UNKNOWN = "live", "cached", "built-in", "your target", "heuristic", "unknown"
CONFIRM_KEY = "v4_confirmed_requirements"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Fact:
    key: str
    label: str
    value: Any = None
    source: str = UNKNOWN
    retrieved_at: str | None = None        # ISO time
    stale: bool = False
    note: str = ""
    confirmed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- metadata freshness

def _aware(ts: datetime | None) -> datetime | None:
    if ts is None:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _is_stale(ts: datetime | None, days: int | None = None) -> bool:
    ts = _aware(ts)
    limit = timedelta(days=days if days is not None else settings.v4.metadata_stale_days)
    return ts is None or utcnow() - ts > limit


async def _kv_time(key: str) -> datetime | None:
    async with db.session() as s:
        row = await s.get(KV, key)
    if row is None:
        return None
    if isinstance(row.value, str):
        try:
            return _aware(datetime.fromisoformat(row.value))
        except ValueError:
            pass
    return _aware(row.updated_at)


async def metadata_status() -> list[Fact]:
    """Freshness of every metadata source the research pipeline relies on."""
    out: list[Fact] = []
    opts = brain.options
    t = await _kv_time("last_sync:options") or await _kv_time("sim_options")
    out.append(Fact("sim_options", "Allowed simulation settings (OPTIONS /simulations)",
                    f"{len(opts.regions)} regions", LIVE if opts.live and brain.client.logged_in else
                    (CACHED if opts.live else BUILTIN), t and t.isoformat(), _is_stale(t) if opts.live else True,
                    "" if opts.live else "Built-in table (community-reported) until you sign in and load your "
                                         "account's allowed settings."))
    async with db.session() as s:
        n_ops, op_time = (await s.execute(select(func.count(Operator.name), func.max(Operator.synced_at)))).one()
        n_fields, f_time = (await s.execute(select(func.count(DataField.pk), func.max(DataField.synced_at)))).one()
        n_alphas = await s.scalar(select(func.count(Alpha.id))) or 0
    op_time, f_time = _aware(op_time), _aware(f_time)
    out.append(Fact("operators", "Operators (GET /operators)", n_ops, CACHED if n_ops else UNKNOWN,
                    op_time and op_time.isoformat(), _is_stale(op_time),
                    "" if n_ops else "Not synced: expressions are validated against the built-in operator table."))
    out.append(Fact("fields", "Data fields (GET /data-fields)", n_fields, CACHED if n_fields else UNKNOWN,
                    f_time and f_time.isoformat(), _is_stale(f_time),
                    "" if n_fields else "No fields synced: field validation is not possible."))
    a_time = await _kv_time("last_sync:alphas")
    out.append(Fact("alphas", "Your alphas (GET /users/self/alphas)", n_alphas, CACHED if a_time else UNKNOWN,
                    a_time and a_time.isoformat(), _is_stale(a_time, 2)))
    return out


async def refresh(kinds: list[str] | None = None) -> list[int]:
    """Queue the existing sync jobs for stale metadata (controlled: nothing runs twice at once)."""
    from ...jobs.queue import jobs
    wanted = kinds or ["sync_options", "sync_operators"]
    ids = []
    for kind in wanted:
        if jobs.is_running(kind):
            continue
        ids.append(await jobs.submit(kind, f"Refresh {kind.removeprefix('sync_')} (capability service)"))
    return ids


# ---------------------------------------------------------------- requirements

async def observed_limits(region: str, delay: int, sample: int = 600) -> dict[str, dict[str, Any]]:
    """Check limits BRAIN reported in your alphas' check results for this market, newest observation first."""
    async with db.session() as s:
        rows = (await s.execute(select(Alpha.id, Alpha.checks, Alpha.is_checks, Alpha.updated_at).where(
            Alpha.region == region, Alpha.delay == delay, Alpha.type == "REGULAR")
            .order_by(Alpha.updated_at.desc()).limit(sample))).all()
    out: dict[str, dict[str, Any]] = {}
    for aid, checks, is_checks, ts in rows:
        for c in list(checks or []) + list(is_checks or []):
            name, limit = c.get("name"), c.get("limit")
            if not name or not isinstance(limit, (int, float)):
                continue
            rec = out.setdefault(str(name), {"limit": float(limit), "alpha_id": aid,
                                             "observed_at": _aware(ts).isoformat() if ts else None,
                                             "n": 0, "values": set()})
            rec["n"] += 1
            rec["values"].add(round(float(limit), 4))
    for rec in out.values():
        rec["values"] = sorted(rec["values"])
        rec["varies"] = len(rec["values"]) > 1
    return out


# Rules the integration cannot read from BRAIN. Each states where the number comes from.
UNVERIFIED = [
    ("outperform_rule", "A correlated alpha may still pass with Sharpe ≥ 10% above the alpha it collides with",
     1.1, "community-reported (engine/decorrelate.py OUTPERFORM)"),
    ("daily_regular_submissions", "Regular alpha submissions per day", 4, "community-reported; BRAIN enforces it"),
    ("power_pool_corr", "Power Pool correlation ceiling", 0.5, "reference app (alpha-harness platform.py)"),
    ("power_pool_shape", "Power Pool shape: ≤ 8 operators, ≤ 3 data fields", "8 / 3", "BRAIN announcement, as used "
                                                                                       "by engine/opcount.py"),
]


async def confirmed() -> dict[str, Any]:
    return dict(await db.kv_get(CONFIRM_KEY, {}) or {})


async def confirm(key: str, on: bool = True) -> None:
    data = await confirmed()
    if on:
        data[key] = utcnow().isoformat()
    else:
        data.pop(key, None)
    await db.kv_set(CONFIRM_KEY, data)


async def requirements(region: str | None = None, delay: int | None = None) -> dict[str, list[dict[str, Any]]]:
    """The four separated groups: official | targets | heuristics | unknown."""
    region = region or settings.research.region
    delay = int(settings.research.delay if delay is None else delay)
    observed = await observed_limits(region, delay)
    official: list[Fact] = []
    for name, rec in sorted(observed.items()):
        note = f"Observed in BRAIN's check of alpha {rec['alpha_id']} ({rec['n']} observations)"
        if rec["varies"]:
            note += f"; BRAIN reported different limits over time: {rec['values']}"
        official.append(Fact(f"check:{name}", name, rec["limit"], LIVE, rec["observed_at"],
                             _is_stale(datetime.fromisoformat(rec["observed_at"]) if rec["observed_at"] else None, 30),
                             note + (" (informational, never blocks)" if name in NON_BLOCKING else "")))
    t = settings.targets
    targets = [Fact("target:sharpe", "Sharpe ≥", t.sharpe_min, TARGET),
               Fact("target:fitness", "Fitness ≥", t.fitness_min, TARGET),
               Fact("target:turnover", "Turnover ≤", t.turnover_max, TARGET),
               Fact("target:self_corr", "Self-correlation ≤", t.self_corr_max, TARGET),
               Fact("target:prod_corr", "Production correlation ≤", t.prod_corr_max, TARGET)]
    if t.drawdown_max:
        targets.append(Fact("target:drawdown", "Drawdown ≤", t.drawdown_max, TARGET))
    if t.returns_min:
        targets.append(Fact("target:returns", "Returns ≥", t.returns_min, TARGET))
    for f in targets:
        f.note = "Your research target — not a BRAIN rule; never blocks submission."
    fb = fallback_limits(delay)
    heuristics = [
        Fact("heur:fallback_sharpe", "Fallback Sharpe limit when BRAIN returns none", fb[0], HEURISTIC,
             note="Used only when a check result carries no limit."),
        Fact("heur:fallback_fitness", "Fallback Fitness limit when BRAIN returns none", fb[1], HEURISTIC),
        Fact("heur:promising", "'Promising' = Sharpe ≥ share of the limit", 0.7, HEURISTIC,
             note="engine/evaluator.py"),
        Fact("heur:robust", "'Robust' = neighbouring settings keep ≥ share of the Sharpe", 0.8, HEURISTIC,
             note="engine/refine.py robustness test"),
        Fact("heur:implausible", "|Sharpe| above which a result is a straight line, not a signal", 10.0, HEURISTIC),
        Fact("heur:quota_reserve", "Simulations kept in reserve each day", settings.brain.quota_reserve, HEURISTIC),
    ]
    conf = await confirmed()
    unknown: list[Fact] = []
    for key, label, value, src in UNVERIFIED:
        unknown.append(Fact(f"unverified:{key}", label, value, UNKNOWN, conf.get(f"unverified:{key}"), False,
                            f"Not exposed by the BRAIN API. Source: {src}. Confirm it only if you verified it.",
                            confirmed=f"unverified:{key}" in conf))
    for name in ("SELF_CORRELATION", "PROD_CORRELATION", "LOW_SUB_UNIVERSE_SHARPE", "CONCENTRATED_WEIGHT"):
        if name not in observed:
            unknown.append(Fact(f"check:{name}", f"{name} limit", None, UNKNOWN, None, False,
                                "BRAIN has not reported this limit for your alphas in this market yet; run BRAIN's "
                                "check on an alpha to learn it. Nothing is assumed meanwhile."))
    return {"official": [f.as_dict() for f in official], "targets": [f.as_dict() for f in targets],
            "heuristics": [f.as_dict() for f in heuristics], "unknown": [f.as_dict() for f in unknown]}


# ---------------------------------------------------------------- validation with explanations

EXPLAIN = {
    "syntax": "The expression does not parse. Check brackets, commas and operator spelling.",
    "unknown_identifier": "A name is neither a synced data field nor a variable. Sync the dataset's fields for this "
                          "region / delay / universe, or correct the field id.",
    "unknown_operator": "BRAIN offers no operator with this name to your account (operators sync). Use one from the "
                        "operator list.",
    "type_mismatch": "An argument has the wrong kind: VECTOR fields go inside a vec_ operator, GROUP fields only as "
                     "the group argument of a group_ operator.",
    "vector_required": "This operator needs a VECTOR field.",
    "literal_required": "This argument must be a plain number or keyword, not an expression.",
    "window": "A lookback window is out of range (positive integer, at most the allowed maximum).",
    "invalid_choice": "A keyword argument has a value the operator does not accept.",
    "unknown_kwarg": "The operator has no such keyword argument.",
    "duplicate_kwarg": "A keyword argument is given twice.",
    "constant_alpha": "The expression has no data field, so every stock gets the same value.",
    "assignment_last": "The last statement must be the alpha expression, not an assignment.",
    "use_before_assignment": "A variable is used before it is assigned.",
}


@dataclass
class CheckLine:
    stage: str                      # syntax | fields | operators | settings | shape
    ok: bool
    message: str
    fix: str = ""


@dataclass
class CandidateValidation:
    ok: bool
    lines: list[CheckLine] = field(default_factory=list)
    settings_source: str = BUILTIN
    operators: int | None = None
    fields: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "settings_source": self.settings_source, "operators": self.operators,
                "fields": self.fields, "lines": [asdict(x) for x in self.lines]}


def check_settings(st: dict[str, Any]) -> list[CheckLine]:
    """Settings against the account's allowed values (live OPTIONS when loaded, else the built-in table)."""
    opts = brain.options
    out: list[CheckLine] = []
    region = str(st.get("region") or "")
    if region not in opts.regions:
        out.append(CheckLine("settings", False, f"Region {region!r} is not offered to your account.",
                             f"Use one of {', '.join(opts.regions)}."))
        return out
    for name, allowed in (("universe", opts.universes(region)), ("delay", opts.delays(region)),
                          ("neutralization", opts.neutralizations(region))):
        value = st.get(name)
        if value is None:
            continue
        if allowed and value not in allowed and str(value) not in [str(a) for a in allowed]:
            out.append(CheckLine("settings", False, f"{name} {value!r} is not allowed in {region}.",
                                 f"Allowed: {', '.join(str(a) for a in allowed)}."))
    for name in ("decay", "truncation"):
        lo, hi = opts.ranges.get(name, (None, None))
        v = st.get(name)
        if isinstance(v, (int, float)) and ((lo is not None and v < lo) or (hi is not None and v > hi)):
            out.append(CheckLine("settings", False, f"{name} {v} is outside BRAIN's range {lo}–{hi}."))
    if str(st.get("maxTrade", "OFF")) == "ON" and str(st.get("maxPosition", "OFF")) == "ON":
        out.append(CheckLine("settings", False, "maxTrade and maxPosition are both ON.", "Turn one of them off."))
    if not out:
        out.append(CheckLine("settings", True, "Settings are allowed for this account" +
                             ("" if opts.live else " (checked against the built-in table: sign in to load yours)")))
    return out


async def validate_candidate(expression: str, st: dict[str, Any]) -> CandidateValidation:
    from ...brain.simulations import normalize_settings
    from ...fastexpr import validate
    from ..catalogs import get_catalog
    from ..opcount import brain_op_count
    st = normalize_settings(st)
    catalog = await get_catalog(st["region"], st["delay"], st["universe"])
    vr = validate(expression, catalog)
    res = CandidateValidation(ok=vr.ok, settings_source=LIVE if brain.options.live else BUILTIN)
    if vr.ok and vr.program is not None:
        res.lines.append(CheckLine("syntax", True, "Parses as FASTEXPR."))
        res.operators = brain_op_count(vr.program)
        res.fields = sorted((vr.metrics.non_group_fields if vr.metrics else set()) or [])
        res.lines.append(CheckLine("fields", True, f"{len(res.fields)} data field(s), all known in this scope."))
        res.lines.append(CheckLine("operators", True, f"{res.operators} operators (counted BRAIN's way)."))
    for issue in vr.errors:
        stage = "syntax" if issue.code == "syntax" else "fields" if issue.code in ("unknown_identifier",) else \
            "operators"
        res.lines.append(CheckLine(stage, False, issue.message + (f"  [{issue.snippet}]" if issue.snippet else ""),
                                   EXPLAIN.get(issue.code, "")))
    for issue in vr.warnings:
        res.lines.append(CheckLine("shape", True, "Warning: " + issue.message, EXPLAIN.get(issue.code, "")))
    sl = check_settings(st)
    if vr.program is not None:
        sl += rule_lints(vr.program, st)
    res.lines.extend(sl)
    res.ok = res.ok and all(x.ok for x in sl)
    return res


def rule_lints(program: Any, st: dict[str, Any]) -> list[CheckLine]:
    """4.1 rulebook lints (knowledge/rulebook.py, knowledge/regions.py). Hard problems are `ok=False`; advice is a
    warning (`ok=True`) with a fix."""
    from ...fastexpr import Call, Ident, walk
    from ...knowledge import regions, rulebook

    out: list[CheckLine] = []
    region = str(st.get("region") or "").upper()
    delay = st.get("delay")
    last = program.statements[-1] if getattr(program, "statements", None) else program
    if isinstance(last, Call) and last.name == "group_neutralize":
        neut = str(st.get("neutralization") or "").upper()
        if neut not in ("NONE", "") or (st.get("decay") or 0) or (st.get("truncation") or 0):
            out.append(CheckLine("settings", True, "Warning: group_neutralize is the last operator, but the settings "
                                 "neutralize / decay / truncate again after it.",
                                 "Set Neutralization NONE, Decay 0, Truncation 0 (put decay or truncation inside the "
                                 "expression, before group_neutralize)."))
    calls = [n for n in walk(program) if isinstance(n, Call)]
    for c in calls:
        if c.name == "group_neutralize" and c.args and isinstance(c.args[0], Call) and c.args[0].name == "group_neutralize":
            out.append(CheckLine("shape", True, "Warning: group_neutralize inside group_neutralize - the second partly "
                                 "undoes the first.", "Use one combined group: densify(group_cartesian_product(industry, "
                                 "country))."))
            break
    odd = sorted({int(a.value) for c in calls if c.name.startswith("ts_") and len(c.args) >= 2
                  for a in c.args[1:2] if type(a).__name__ == "Num" and float(a.value).is_integer()
                  and int(a.value) not in rulebook.SIMPLE_WINDOWS})
    if odd:
        out.append(CheckLine("shape", True, f"Warning: unusual lookback windows {odd}.",
                             "Prefer the simple set 5, 20, 60, 120, 252 (and 21/63/126): tuned windows rarely hold out "
                             "of sample."))
    if regions.max_trade_required(region) and str(st.get("maxTrade", "OFF")).upper() != "ON":
        out.append(CheckLine("settings", False, f"{region} requires Max Trade ON.", "Set maxTrade to ON."))
    elif (regions.profile(region) and regions.profile(region).max_trade == "recommended"
          and str(st.get("maxTrade", "OFF")).upper() != "ON"):
        out.append(CheckLine("settings", True, f"Warning: in {region} Max Trade ON is recommended (or the "
                             "investability-constrained Sharpe must exceed 0.7 x Sharpe).", "Set maxTrade to ON."))
    fields = {n.name for n in walk(program) if isinstance(n, Ident)}
    for problem in rulebook.fast_d1_problems(fields, region, delay):
        out.append(CheckLine("fields", False, f"Fast D1: {problem}."))
    return out
