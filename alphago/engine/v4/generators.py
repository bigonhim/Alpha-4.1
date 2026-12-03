"""The unified generator ecosystem (AlphaGo 4.0, Part 7).

Every strategy that proposes alphas is an *arm* with one interface: ``await arm.generate(ctx) -> list[CandidateSpec]``.
The registry wraps the 3.x generators unchanged (LLM ideation, templates, mutation) and adds:

- ``crossover``  — AST-aware crossover only (uniform gene crossover for parents of one skeleton, subtree grafts
                   otherwise), from engine/evolve.py with mutation switched off;
- ``evolution``  — gene-level mutation + crossover (engine/evolve.py breed, as the Evolution Lab uses);
- ``grammar``    — rule-based generation from a small typed FASTEXPR grammar over the dataset's (screened) fields;
- ``hypothesis`` — the untested expressions of stored hypotheses (engine/v4/hypotheses.py).

Each spec is stamped with its generator, version, seed and parameters (in `rationale`, stored on the candidate by
`simulator.prepare`). No generator simulates anything or bypasses validation: the pipeline (engine/v4/pipeline.py)
sends every spec through the critic and `simulator.prepare` (validation, de-duplication, caps).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from sqlalchemy import select

from ...brain import brain
from ...brain.simulations import normalize_settings
from ...db import db
from ...db.models import Alpha, Candidate, Hypothesis
from ...fastexpr import validate
from ..catalogs import get_catalog

log = logging.getLogger(__name__)


@dataclass
class GenContext:
    scope: dict[str, Any]
    dataset_id: str | None = None
    n: int = 10
    move: str = "EXPLORE"
    goal: str = "Find alphas that pass every BRAIN submission test and are uncorrelated with existing alphas."
    seed: int | None = None
    base_settings: dict[str, Any] = field(default_factory=dict)
    hypothesis: str | None = None
    max_ops: int | None = None
    max_fields: int | None = None
    report: dict[str, Any] = field(default_factory=dict)

    def rng(self) -> random.Random:
        return random.Random(self.seed)


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    version: str
    description: str
    needs_llm: bool
    run: Callable[[GenContext], Awaitable[list]]


def _stamp(specs: list, arm: str, version: str, seed: int | None, move: str, extra: dict[str, Any] | None = None) -> list:
    for sp in specs:
        rat = dict(sp.rationale or {})
        rat.setdefault("generator", arm)
        rat.setdefault("generator_version", version)
        if seed is not None:
            rat.setdefault("seed", seed)
        rat.setdefault("move", move)
        if extra:
            rat.setdefault("params", {}).update(extra)
        sp.rationale = rat
    return specs


# ---------------------------------------------------------------- 3.x generators, wrapped

async def _llm(ctx: GenContext) -> list:
    from ..generators import llm_ideas
    return await llm_ideas(ctx.scope, dataset_id=ctx.dataset_id, n=ctx.n, goal=ctx.goal, move=ctx.move,
                           base_settings=ctx.base_settings, report=ctx.report, hypothesis=ctx.hypothesis,
                           max_ops=ctx.max_ops, max_fields=ctx.max_fields)


async def _template(ctx: GenContext) -> list:
    from ..generators import template_ideas
    return await template_ideas(ctx.scope, dataset_id=ctx.dataset_id, n=ctx.n, base_settings=ctx.base_settings,
                                rng=ctx.rng())


async def _mutation(ctx: GenContext) -> list:
    from ..generators import mutation_ideas
    out = await mutation_ideas(ctx.scope, n=ctx.n, dataset_id=ctx.dataset_id, rng=ctx.rng())
    for sp in out:   # gene-level children inside the mutation mix belong to the evolution arm
        if (sp.rationale or {}).get("mutation") == "evolve":
            sp.rationale = {**sp.rationale, "generator": "evolution"}
    return out


async def _evolution(ctx: GenContext) -> list:
    from ..generators import evolution_ideas
    return await evolution_ideas(ctx.scope, n=ctx.n, dataset_id=ctx.dataset_id, rng=ctx.rng())


# ---------------------------------------------------------------- crossover (AST-aware, no mutation)

async def library_parents(scope: dict[str, Any], dataset_id: str | None, limit: int = 30) -> list[Alpha]:
    async with db.session() as s:
        rows = list(await s.scalars(select(Alpha).where(
            Alpha.region == scope["region"], Alpha.delay == int(scope["delay"]), Alpha.type == "REGULAR",
            Alpha.code.is_not(None), Alpha.sharpe.is_not(None),
            Alpha.verdict.in_(["promising", "strong", "ready", "submitted"]))
            .order_by(Alpha.score.desc().nulls_last()).limit(limit * 2)))
    if dataset_id:
        rows = [a for a in rows if dataset_id in (a.dataset_ids or [])] or rows
    return rows[:limit]


def crossover_children(rng: random.Random, parents: list, market, n: int,  # noqa: ANN001
                       seen: set[str] | None = None) -> list[tuple[str, dict[str, Any], tuple]]:
    """Pure crossover: `evolve.breed` with a zero mutation rate (a child equal to a parent gets one forced change)."""
    from .. import evolve
    return evolve.breed(rng, parents, market, n, rate=0.0, seen=seen)


async def _crossover(ctx: GenContext) -> list:
    from .. import evolve
    from ..simulator import CandidateSpec
    rows = await library_parents(ctx.scope, ctx.dataset_id)
    parents = [p for a in rows if (p := evolve.Parent.of(a.id, a.code, a.settings or {}))]
    if len(parents) < 2:
        ctx.report["crossover"] = "needs at least two promising-or-better alphas in this market"
        return []
    catalog = await get_catalog(ctx.scope["region"], int(ctx.scope["delay"]), ctx.scope["universe"])
    market = evolve.build_market(catalog, brain.options.neutralizations(ctx.scope["region"]))
    base = normalize_settings(rows[0].settings or {})
    out = []
    for expr, st, (pa, pb) in crossover_children(ctx.rng(), parents, market, ctx.n):
        if validate(expr, catalog).ok:
            out.append(CandidateSpec(expression=expr, settings=normalize_settings({**base, **st}), origin="mutation",
                                     parent_alpha_id=pa, dataset_id=ctx.dataset_id,
                                     hypothesis=f"Crossover of {pa} and {pb}",
                                     rationale={"mutation": "crossover", "params": {"parents": [pa, pb]}}))
    return out


# ---------------------------------------------------------------- grammar-based generation

TS_OPS = ("ts_rank", "ts_zscore", "ts_delta", "ts_mean", "ts_std_dev", "ts_decay_linear")
CS_OPS = ("rank", "zscore")
GROUP_OPS = ("group_rank", "group_neutralize", "group_zscore")
GROUPS = ("industry", "subindustry", "sector")
WINDOWS = {"fast": (5, 10, 22, 66), "slow": (66, 126, 252)}


def grammar_expression(rng: random.Random, fields: list[str], *, slow: bool, depth: int = 0,
                       available: set[str] | None = None) -> str:
    """One random expression from a small typed grammar. Every leaf is a MATRIX field; windows suit the data speed.

        signal := cs(ts(field, w)) | group(ts(field, w), g) | cs(field) | signal ± signal | -signal
    """
    def ok(op: str) -> bool:
        return available is None or op in available

    ts = [o for o in TS_OPS if ok(o)] or ["ts_rank"]
    cs = [o for o in CS_OPS if ok(o)] or ["rank"]
    gr = [o for o in GROUP_OPS if ok(o)]
    w = rng.choice(WINDOWS["slow" if slow else "fast"])
    f = rng.choice(fields)
    sign = "-" if f.startswith("-") else ""
    f = f.lstrip("-")
    roll = rng.random()
    if depth == 0 and roll < 0.2 and len(fields) > 1:
        a = grammar_expression(rng, fields, slow=slow, depth=1, available=available)
        b = grammar_expression(rng, fields, slow=slow, depth=1, available=available)
        if a != b:
            return f"{a} + {b}" if rng.random() < 0.7 else f"{a} - {b}"
    inner = f"{rng.choice(ts)}({f}, {w})"
    if gr and roll < 0.5:
        expr = f"{rng.choice(gr)}({inner}, {rng.choice(GROUPS)})"
    elif roll < 0.85:
        expr = f"{rng.choice(cs)}({inner})"
    else:
        expr = f"{rng.choice(cs)}({f})"
    return f"-{expr}" if sign else expr


async def _grammar(ctx: GenContext) -> list:
    from ...knowledge.templates import settings_for_category
    from ..generators import dataset_category, dataset_fields, screened_fields
    from ..simulator import CandidateSpec
    scope = ctx.scope
    pool: list[str] = []
    if ctx.dataset_id:
        try:
            pool = [f for f, t in await screened_fields(scope, ctx.dataset_id) if t == "MATRIX"]
        except Exception:
            pool = []
        if len(pool) < 3:
            pool = [f for f, t in await dataset_fields(scope, ctx.dataset_id) if t == "MATRIX"][:40]
    if not pool:
        pool = ["close", "volume", "vwap", "returns", "cap", "adv20"]
    category = await dataset_category(ctx.dataset_id, scope)
    slow = category in ("fundamental", "analyst", "model", "earnings", "institutions", "insiders")
    catalog = await get_catalog(scope["region"], int(scope["delay"]), scope["universe"])
    available = set(getattr(catalog, "operators", {}) or {}) or None
    decay, neut, trunc, nan = settings_for_category(category)
    allowed = brain.options.neutralizations(scope["region"])
    base = normalize_settings({**ctx.base_settings, "region": scope["region"], "delay": int(scope["delay"]),
                               "universe": scope["universe"], "decay": decay, "truncation": trunc,
                               "neutralization": neut if neut in allowed else allowed[0], "nanHandling": nan})
    rng = ctx.rng()
    out, seen = [], set()
    for _ in range(ctx.n * 20):
        expr = grammar_expression(rng, pool, slow=slow, available=available)
        if expr in seen:
            continue
        seen.add(expr)
        if validate(expr, catalog).ok:
            out.append(CandidateSpec(expression=expr, settings=base, origin="template", dataset_id=ctx.dataset_id,
                                     hypothesis="Grammar: " + ("slow-data" if slow else "fast-data") + " construction",
                                     rationale={"family": "grammar", "params": {"slow": slow}}))
        if len(out) >= ctx.n:
            break
    return out


# ---------------------------------------------------------------- hypothesis-driven

async def _hypothesis(ctx: GenContext) -> list:
    from .hypotheses import specs_for
    async with db.session() as s:
        rows = list(await s.scalars(select(Hypothesis).where(
            Hypothesis.region == ctx.scope["region"], Hypothesis.status.in_(["proposed", "testing", "inconclusive"]))
            .order_by(Hypothesis.id.desc()).limit(40)))
        tested = set(await s.scalars(select(Candidate.expression).where(
            Candidate.hypothesis_id.in_([h.id for h in rows] or [-1]))))
    out = []
    for h in rows:
        if ctx.dataset_id and h.datasets and ctx.dataset_id not in h.datasets:
            continue
        exprs = [e["expression"] for e in (h.validation or {}).get("expressions") or [] if e["expression"] not in tested]
        out += specs_for(h, expressions=exprs, base_settings=ctx.base_settings)
        if len(out) >= ctx.n:
            break
    return out[: ctx.n]


ARMS: dict[str, Arm] = {a.key: a for a in (
    Arm("llm", "LLM ideation", "3.1", "AI ideas from the dataset context, feedback and the research move", True, _llm),
    Arm("template", "Templates", "3.1", "Template families over screened fields, ordered by your hit history",
        False, _template),
    Arm("mutation", "Mutation", "3.1", "Window / group / rank / decay / gate changes of your best alphas", False,
        _mutation),
    Arm("evolution", "Evolution", "3.1", "Gene-level mutation + crossover of PnL-diverse parents", False, _evolution),
    Arm("crossover", "Crossover", "4.0", "AST-aware crossover of two library alphas (no mutation)", False,
        _crossover),
    Arm("grammar", "Grammar", "4.0", "Typed-grammar constructions over screened fields, windows by data speed",
        False, _grammar),
    Arm("hypothesis", "Hypotheses", "4.0", "Untested expressions of stored economic hypotheses", False,
        _hypothesis),
)}
# arms whose outcomes are tracked but that are not generation arms of the Autopilot mix
TRACKED_ONLY = {"repair": "Repair (near misses)", "field_swap": "Field swap", "settings_sweep": "Settings sweep",
                "robustness": "Robustness tests", "manual": "Manual / matrix", "spc": "SPC", "tpe": "Parameter search"}


def label(arm: str) -> str:
    return ARMS[arm].label if arm in ARMS else TRACKED_ONLY.get(arm, arm)


async def generate(arm: str, ctx: GenContext) -> list:
    """Run one arm and stamp its identity on every spec. Errors are reported, never raised into the pipeline."""
    spec = ARMS.get(arm)
    if spec is None:
        raise KeyError(arm)
    if spec.needs_llm:
        from ...llm import llm
        if not llm.configure():
            ctx.report.setdefault("skipped", []).append(f"{arm}: no AI provider set up")
            return []
    seed = ctx.seed if ctx.seed is not None else random.randrange(1, 2**31)
    ctx.seed = seed
    try:
        out = await spec.run(ctx)
    except Exception as exc:
        log.warning("generator %s failed: %s", arm, exc)
        ctx.report.setdefault("errors", []).append(f"{arm}: {getattr(exc, 'message', exc)}")
        return []
    return _stamp(out, arm, spec.version, seed, ctx.move)
