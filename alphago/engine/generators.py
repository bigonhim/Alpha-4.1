"""Candidate generators: LLM ideation (with a validator repair round), template factory, AST mutation/crossover."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

from sqlalchemy import select

from ..brain import brain
from ..brain.simulations import normalize_settings
from ..config import settings
from ..db import db
from ..db.models import Alpha, DataField, Dataset
from ..fastexpr import inline, parse, transforms, validate
from ..knowledge import pack
from ..knowledge.taxonomy import kind_of
from ..knowledge.templates import factory, settings_for_category, third_order
from ..llm import LLMError, llm
from ..llm.prompts import render
from ..llm.schemas import AlphaIdea, IdeaBatch
from .catalogs import get_catalog
from .opcount import shape_of
from .simulator import CandidateSpec
from .truncation import truncation_for

log = logging.getLogger(__name__)

THEMES = ["momentum", "short-term reversal", "value", "quality / profitability", "growth", "analyst revisions",
          "earnings surprise", "sentiment", "volatility / risk", "liquidity", "seasonality", "event-driven"]
MOVES = {
    "EXPLORE": "new mechanism or under-used fields; maximise novelty",
    "EXPLOIT": "refine around the best working ideas for this dataset",
    "RECOMBINE": "blend two weakly-related signals (e.g. rank(a) + rank(b)) or condition one on another",
    "SIMPLIFY": "the simplest possible alphas: ≤ 4 operators, 1–2 fields (Power Pool / Genius friendly)",
    "DECORRELATE": "ideas on different fields, horizons and mechanisms than the library's crowded clusters, so the "
                   "result is unlikely to correlate with alphas you already have",
}


async def dataset_category(dataset_id: str | None, scope: dict[str, Any]) -> str | None:
    if not dataset_id:
        return None
    async with db.session() as s:
        ds = await s.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.region == scope["region"],
                                                  Dataset.delay == scope["delay"],
                                                  Dataset.universe == scope["universe"]))
    return kind_of(ds).key if ds else None      # the unified taxonomy kind, not the bare BRAIN category


def settings_from_idea(idea: AlphaIdea, base: dict[str, Any], category: str | None) -> dict[str, Any]:
    decay, neut, trunc, nan = settings_for_category(category)
    s = dict(base)
    region = s.get("region", "USA")
    allowed = brain.options.neutralizations(region)
    neut_choice = (idea.neutralization or "").upper().strip()
    s["neutralization"] = neut_choice if neut_choice in allowed else (neut if neut in allowed else allowed[0])
    s["decay"] = int(idea.decay) if 0 <= int(idea.decay or 0) <= 40 else decay
    s["truncation"] = float(idea.truncation) if 0.005 <= float(idea.truncation or 0) <= 0.2 else trunc
    if settings.research.truncation_agent:        # BRAIN fails an 10% name; the market decides how close to it to sit
        s["truncation"] = min(s["truncation"], truncation_for(region, int(s.get("delay") or 1), str(s.get("universe") or "")))
    s.setdefault("nanHandling", nan)
    return normalize_settings(s)


async def llm_ideas(scope: dict[str, Any], *, dataset_id: str | None, n: int, goal: str, move: str = "EXPLORE",
                    themes: list[str] | None = None, base_settings: dict[str, Any] | None = None,
                    origin: str = "llm", report: dict[str, Any] | None = None, hypothesis: str | None = None,
                    max_ops: int | None = None, max_fields: int | None = None) -> list[CandidateSpec]:
    """AI ideas for a scope/dataset: generate in small calls, validate (one AI repair round), then let the AI critique
    its own batch and drop the worst (settings.llm.self_check). `report` collects what was dropped and why."""
    region, delay, universe = scope["region"], int(scope["delay"]), scope["universe"]
    base = normalize_settings({**(base_settings or {}), "region": region, "delay": delay, "universe": universe})
    system = await pack.static_prefix(region, delay)
    ds_ctx = await pack.dataset_context(dataset_id, region, delay, universe) if dataset_id else \
        "No specific dataset: use price/volume (pv1) fields and any fields you are confident exist."
    if dataset_id:
        try:
            screened = await screened_fields(scope, dataset_id)
        except Exception:
            screened = []
        if screened:
            listing = ", ".join(f"{f[1:]} (works inverted: use -{f[1:]})" if f.startswith("-") else f
                                for f, _t in screened[:15])
            ds_ctx += ("\n\nFields that already showed a signal in a one-simulation screening (build on these "
                       f"first): {listing}")
    if hypothesis and llm.configure():                 # point the batch at the data that could test the hypothesis
        try:
            picked = await pick_fields(hypothesis, scope, dataset_id)
        except Exception as exc:
            log.debug("field_pick failed: %s", exc)
            picked = []
        if picked:
            ds_ctx += "\n\nFields judged most relevant to the hypothesis (test it with these first):\n" + "\n".join(
                f"- {f}: {why}" for f, why in picked)
    examples = await pack.best_examples(region)
    avoid = await pack.avoid_list(region, dataset_id)
    reviewed = await pack.review_examples(region)
    try:
        feedback = await pack.feedback_examples(region, dataset_id)
    except Exception:
        feedback = ""
    favour = ""
    if settings.research.favour_unused_operators:
        try:
            favour = ", ".join(await pack.unused_operators(region))
        except Exception:
            favour = ""
    from ..llm.base import PROMPT_VERSION
    from ..llm.prompts import current_version
    from .tournament import choose
    version = await current_version("ideation")
    version_token = PROMPT_VERSION.set(version)
    idea_model: dict[str, str] = {}
    # Several small calls with fresh themes beat one big call: less repetition, no truncated JSON.
    per_call = max(1, settings.llm.ideas_per_call)
    ideas: list[AlphaIdea] = []
    seen: set[str] = set()
    remaining = max(n, 1)
    while remaining > 0:
        k = min(per_call, remaining)
        call_themes = themes if themes and not ideas else random.sample(THEMES, 4)
        prompt = await render("ideation", n=k, goal=goal, move=move, move_hint=MOVES.get(move, ""),
                              themes=", ".join(call_themes), settings=pack.settings_text(base),
                              dataset_context=ds_ctx, examples="\n".join(examples), avoid="\n".join(avoid),
                              review_examples=reviewed, hypothesis=hypothesis or "", feedback=feedback,
                              favour_operators=favour, max_ops=max_ops or 6, max_fields=max_fields or 3)
        contestant = await choose()
        try:
            if contestant:
                batch = await llm.generate_json_with(contestant[0], contestant[1], prompt, IdeaBatch, system=system,
                                                     role="ideation", purpose="ideation")
            else:
                batch = await llm.generate_json(prompt, IdeaBatch, system=system, role="ideation", purpose="ideation")
        except LLMError:
            if not ideas:
                PROMPT_VERSION.reset(version_token)
                raise
            break  # keep what earlier chunks produced (budget hit / persistent throttling)
        label = f"{contestant[0]}:{contestant[1]}" if contestant else f"{llm.name}:{llm.pick('ideation')}"
        for idea in batch.ideas[: k * 2]:
            key = "".join(idea.expression.split())
            if key not in seen:
                seen.add(key)
                ideas.append(idea)
                idea_model[idea.expression] = label
        remaining -= k
    PROMPT_VERSION.reset(version_token)
    category = await dataset_category(dataset_id, scope)
    catalog = await get_catalog(region, delay, universe)

    good: list[AlphaIdea] = []
    bad: list[tuple[AlphaIdea, str]] = []
    for idea in ideas:
        r = validate(idea.expression, catalog)
        (good.append(idea) if r.ok else bad.append((idea, "; ".join(i.message for i in r.errors))))
    if bad:  # one repair round, fed with the validator's messages
        errors = "\n".join(f"- {i.expression}\n  errors: {msg}" for i, msg in bad[:12])
        try:
            fixed = await llm.generate_json(await render("repair", errors=errors), IdeaBatch, system=system,
                                               role="ideation", purpose="repair", thinking="low")
            for idea in fixed.ideas:
                if validate(idea.expression, catalog).ok:
                    good.append(idea)
        except Exception as exc:
            log.warning("repair round failed: %s", exc)
    if max_ops or max_fields:                      # counted the BRAIN way, so a Power Pool idea is one before it is simulated
        fit = []
        for idea in good:
            sh = shape_of(idea.expression)
            if (not max_ops or sh.operators <= max_ops) and (not max_fields or len(sh.fields) <= max_fields):
                fit.append(idea)
            elif report is not None:
                report.setdefault("dropped_shape", []).append(idea.expression)
        good = fit
    good = good[:n]
    if settings.llm.self_check and len(good) >= 3:
        good = await self_check(good, ds_ctx, system, report)
    specs = []
    for idea in good[:n]:
        specs.append(CandidateSpec(
            expression=idea.expression, settings=settings_from_idea(idea, base, category), origin=origin,
            hypothesis=idea.idea, dataset_id=dataset_id,
            rationale={"mechanism": idea.mechanism, "data": idea.data_rationale, "operators": idea.operator_rationale,
                       "move": move, "prompt_version": version,
                       "llm_model": idea_model.get(idea.expression) or f"{llm.name}:{llm.pick('ideation')}"}))
    return specs


async def pick_fields(idea: str, scope: dict[str, Any], dataset_id: str | None = None, k: int = 8,
                      shortlist: int = 60) -> list[tuple[str, str]]:
    """The fields that could measure an idea written in ordinary words, as ``(field id, why)``.

    A TF-IDF shortlist over the market's field ids and descriptions (`engine.fieldswap`) narrows thousands of fields to a few
    dozen; the AI (the `field_pick` prompt) picks among them. An id it invents is dropped, since a made-up field would only
    become a failed simulation."""
    from ..llm.schemas import FieldPicks
    from .fieldswap import FieldText, similarity_to, technical
    async with db.session() as s:
        stmt = select(DataField).where(DataField.region == scope["region"], DataField.delay == int(scope["delay"]),
                                       DataField.universe == scope["universe"],
                                       DataField.type.in_(["MATRIX", "VECTOR"]))
        if dataset_id:
            stmt = stmt.where(DataField.dataset_id == dataset_id)
        rows = [r for r in await s.scalars(stmt) if not technical(r.id)]
    if not rows:
        return []
    texts = [FieldText(r.id, r.description or "", r.coverage, r.dataset_id, r.subcategory or "", r.category or "", r.type) for r in rows]
    score = similarity_to(FieldText("__idea__", idea), texts)
    by_id = {r.id: r for r in rows}
    from . import fieldsearch                       # BM25 on the words people use, then the TF-IDF neighbours
    lexical = [h.id for h in await fieldsearch.search(idea, region=scope["region"], delay=int(scope["delay"]),
                                                      universe=scope["universe"], dataset_id=dataset_id,
                                                      limit=shortlist // 2)]
    ranked = list(dict.fromkeys([i for i in lexical if i in by_id]
                                + [r.id for r in sorted(rows, key=lambda r: -score.get(r.id, 0.0))]))
    top = [by_id[i] for i in ranked[:shortlist]]
    listing = "\n".join(f"- {r.id} ({r.type}, coverage {(r.coverage or 0) * 100:.0f}%, dataset {r.dataset_id}): "
                        f"{(r.description or '')[:110]}" for r in top)
    picks = await llm.generate_json(await render("field_pick", idea=idea, dataset_context="Fields you may use:\n" + listing),
                                    FieldPicks, system=await pack.static_prefix(scope["region"], int(scope["delay"])),
                                    role="ideation", purpose="field_pick", thinking="low")
    valid = {r.id for r in top}
    seen: set[str] = set()
    out = []
    for p in picks.picks:
        if p.field in valid and p.field not in seen:
            seen.add(p.field)
            out.append((p.field, p.why))
    return out[:k]


async def self_check(ideas: list[AlphaIdea], dataset_context: str, system: str | None,
                     report: dict[str, Any] | None = None, max_drop_share: float = 0.25) -> list[AlphaIdea]:
    """One AI call critiques the batch (overfitting, duplicate ideas, wrong field types, look-ahead); ideas it marks
    keep=false are dropped, worst first, at most `max_drop_share` of the batch. Costs no BRAIN quota; if the call
    fails, every idea is kept."""
    from ..llm.schemas import BatchCritique
    listing = "\n".join(f"[{i}] {x.expression}\n    idea: {x.idea}" for i, x in enumerate(ideas))
    try:
        critique = await llm.generate_json(await render("self_check", ideas=listing, dataset_context=dataset_context),
                                           BatchCritique, system=system, role="ideation", purpose="self_check",
                                           thinking="low")
    except Exception as exc:
        log.warning("AI self-check failed (all ideas kept): %s", exc)
        return ideas
    bad = sorted((r for r in critique.reviews if not r.keep and 0 <= r.index < len(ideas)),
                 key=lambda r: len(r.issues), reverse=True)
    cap = max(1, int(len(ideas) * max_drop_share))
    drop = {r.index: r for r in bad[:cap]}
    if report is not None and drop:
        report.setdefault("self_check", []).extend(
            {"expression": ideas[i].expression, "issues": r.issues, "reason": r.reason} for i, r in drop.items())
    return [x for i, x in enumerate(ideas) if i not in drop]


async def dataset_fields(scope: dict[str, Any], dataset_id: str, min_coverage: float = 0.3,
                         limit: int = 60) -> list[tuple[str, str]]:
    async with db.session() as s:
        rows = list(await s.scalars(select(DataField).where(
            DataField.dataset_id == dataset_id, DataField.region == scope["region"],
            DataField.delay == int(scope["delay"]), DataField.universe == scope["universe"],
            DataField.type.in_(["MATRIX", "VECTOR"]))))
    rows = [r for r in rows if (r.coverage or 0) >= min_coverage] or rows
    rows.sort(key=lambda r: ((r.alpha_count or 0), -(r.coverage or 0)))
    return [(r.id, r.type) for r in rows[:limit]]


async def screened_fields(scope: dict[str, Any], dataset_id: str, min_sharpe: float | None = None
                          ) -> list[tuple[str, str]]:
    """Fields of a dataset that showed a signal in an earlier field screening (research tasks probe every field once),
    strongest first and signed: a field that worked inverted comes back as "-field". Empty when never screened.

    The Autopilot and the template generator use this so that what a research task learned about a dataset steers
    every later idea for it."""
    from sqlalchemy import func

    from ..db.models import Candidate
    min_sharpe = settings.research.screen_min_sharpe if min_sharpe is None else min_sharpe
    fields = dict(await dataset_fields(scope, dataset_id, limit=500))
    if not fields:
        return []
    fid = func.json_extract(Candidate.rationale, "$.field")
    async with db.session() as s:
        rows = (await s.execute(select(fid, Alpha.sharpe, Alpha.fitness)
                                .join(Alpha, Alpha.id == Candidate.alpha_id)
                                .where(func.json_extract(Candidate.rationale, "$.probe").is_not(None),
                                       Candidate.region == scope["region"], Candidate.delay == int(scope["delay"]),
                                       fid.in_(list(fields))))).all()
    best: dict[str, tuple[float, float]] = {}
    for f, sh, fi in rows:
        if sh is None:
            continue
        strength = abs(sh) + 0.5 * abs(fi or 0.0)
        if f not in best or strength > best[f][0]:
            best[f] = (strength, sh)
    ranked = sorted(((st, sh, f) for f, (st, sh) in best.items() if abs(sh) >= min_sharpe), reverse=True)
    return [(("-" + f) if sh < 0 else f, fields[f]) for _st, sh, f in ranked]


async def template_ideas(scope: dict[str, Any], *, dataset_id: str | None, n: int,
                         base_settings: dict[str, Any] | None = None, rng: random.Random | None = None,
                         families: list[str] | None = None) -> list[CandidateSpec]:
    rng = rng or random.Random()
    screened = await screened_fields(scope, dataset_id) if dataset_id else []
    fields = screened if len(screened) >= 3 else (await dataset_fields(scope, dataset_id) if dataset_id else [
        ("close", "MATRIX"), ("volume", "MATRIX"), ("vwap", "MATRIX"), ("returns", "MATRIX"), ("cap", "MATRIX")])
    category = await dataset_category(dataset_id, scope)
    decay, neut, trunc, nan = settings_for_category(category)
    allowed = brain.options.neutralizations(scope["region"])
    base = normalize_settings({**(base_settings or {}), "region": scope["region"], "delay": int(scope["delay"]),
                               "universe": scope["universe"], "decay": decay,
                               "neutralization": neut if neut in allowed else allowed[0], "truncation": trunc,
                               "nanHandling": nan})
    catalog = await get_catalog(scope["region"], int(scope["delay"]), scope["universe"])
    if families is None:                  # learn from history: draw from the families that have produced hits
        from ..knowledge.templates import TEMPLATES
        from .families import family_stats, weighted_families
        try:
            stats = await family_stats(scope["region"], int(scope["delay"]))
        except Exception:
            stats = {}
        if sum(n for _, n in stats.values()) >= 30:
            families = weighted_families([t.family for t in TEMPLATES], stats, k=8, rng=rng)
    specs = []
    from ..knowledge.templates import backfill_in_use
    for expr, family in factory(fields, n=n * 2, rng=rng, families=families,
                                backfill=backfill_in_use(await dataset_category(dataset_id, scope))):
        if validate(expr, catalog).ok:
            specs.append(CandidateSpec(expression=expr, settings=base, origin="template", dataset_id=dataset_id,
                                       hypothesis=f"Template family '{family}'", rationale={"family": family}))
        if len(specs) >= n:
            break
    return specs


def _mutations(expr: str, rng: random.Random) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    try:
        out.append((transforms.scale_windows(expr, 0.5).to_source(), "windows ×0.5"))
        out.append((transforms.scale_windows(expr, 2.0).to_source(), "windows ×2"))
        group = rng.choice(["subindustry", "industry", "sector"])
        out.append((transforms.wrap(expr, "group_neutralize", group).to_source(), f"group_neutralize {group}"))
        out.append((transforms.wrap(expr, "rank").to_source(), "rank"))
        out.append((transforms.wrap(expr, "ts_decay_linear", rng.choice([3, 5, 10])).to_source(), "ts_decay_linear"))
        for alt in third_order(expr, rng, k=1):
            out.append((alt, "trade_when gate"))
    except Exception as exc:
        log.debug("mutation failed for %s: %s", expr, exc)
    return out


async def mutation_ideas(scope: dict[str, Any], *, n: int, dataset_id: str | None = None,
                         rng: random.Random | None = None) -> list[CandidateSpec]:
    """Mutate / recombine the best recent alphas in scope (warm-start GP style)."""
    rng = rng or random.Random()
    async with db.session() as s:
        stmt = select(Alpha).where(Alpha.region == scope["region"], Alpha.delay == int(scope["delay"]),
                                   Alpha.verdict.in_(["promising", "strong", "ready", "submitted"]),
                                   Alpha.code.is_not(None), Alpha.type == "REGULAR")
        parents = list(await s.scalars(stmt.order_by(Alpha.score.desc().nulls_last()).limit(30)))
    if dataset_id:
        scoped = [p for p in parents if dataset_id in (p.dataset_ids or [])]
        parents = scoped or parents
    if not parents:
        return []
    catalog = await get_catalog(scope["region"], int(scope["delay"]), scope["universe"])
    specs: list[CandidateSpec] = []
    rng.shuffle(parents)
    for p in parents:
        for expr, kind in _mutations(p.code, rng):
            if validate(expr, catalog).ok:
                specs.append(CandidateSpec(expression=expr, settings=normalize_settings(p.settings or {}),
                                           origin="mutation", parent_alpha_id=p.id, dataset_id=dataset_id,
                                           hypothesis=f"Mutation of {p.id}: {kind}", rationale={"mutation": kind}))
        if len(specs) >= n * 2:
            break
    # recombination of two parents with different skeletons
    if len(parents) >= 2:
        a, b = rng.sample(parents, 2)
        if a.skeleton_hash != b.skeleton_hash:
            try:
                expr = (f"0.5 * rank({inline(parse(a.code)).to_source()}) + "
                        f"0.5 * rank({inline(parse(b.code)).to_source()})")
            except Exception:
                expr = None
            if expr and validate(expr, catalog).ok:
                specs.append(CandidateSpec(expression=expr, settings=normalize_settings(a.settings or {}),
                                           origin="mutation", parent_alpha_id=a.id,
                                           hypothesis=f"Recombination of {a.id} and {b.id}",
                                           rationale={"mutation": "recombine"}))
    if settings.research.evolve_population != -1:      # -1 switches the gene-level children off
        try:
            specs += await evolution_ideas(scope, n=max(2, n // 3), dataset_id=dataset_id, rng=rng)
        except Exception as exc:
            log.debug("evolution failed: %s", exc)
    rng.shuffle(specs)
    return specs[:n]


async def _independent_rows(rows: list[Alpha], keep: int) -> list[Alpha]:
    """Parents kept apart by the correlation of their daily PnL (`evolve_max_corr`): best first, each one dropped when it
    moves with a better one already kept, so the population does not collapse into one idea. An alpha with no PnL on file
    counts as independent; missing PnL is fetched for the best few (it costs no simulation)."""
    from . import evolve, pnl
    limit = settings.research.evolve_max_corr
    if not limit or limit >= 1 or len(rows) < 3:
        return rows
    pool = rows[: max(keep * 2, 12)]
    ids = [a.id for a in pool]
    try:
        have = await pnl.stored(ids)
        missing = [i for i in ids[:keep] if i not in have]
        if missing:
            await asyncio.wait_for(pnl.fetch_many(missing[:20], concurrency=3), timeout=60)
            have = await pnl.stored(ids)
    except Exception as exc:                                   # PnL is an aid: without it every parent is independent
        log.debug("PnL for parent selection unavailable: %s", exc)
        have = {}
    series = {i: dict(zip(r.dates or [], r.daily or [])) for i, r in have.items() if r.dates}
    kept = evolve.independent(ids, series, keep, limit)
    by_id = {a.id: a for a in pool}
    return [by_id[i] for i in kept] + rows[len(pool):]


async def evolution_ideas(scope: dict[str, Any], *, n: int, dataset_id: str | None = None,
                          rng: random.Random | None = None, seen: set[str] | None = None) -> list[CandidateSpec]:
    """Children bred from the best alphas in scope by gene-level mutation and crossover (`engine.evolve`): fields swap
    within their dataset, operators within their category, windows and groups within BRAIN's usual ones."""
    from . import evolve
    rng = rng or random.Random()
    async with db.session() as s:
        stmt = select(Alpha).where(Alpha.region == scope["region"], Alpha.delay == int(scope["delay"]),
                                   Alpha.verdict.in_(["weak", "promising", "strong", "ready", "submitted"]),
                                   Alpha.code.is_not(None), Alpha.type == "REGULAR", Alpha.sharpe.is_not(None))
        rows = list(await s.scalars(stmt.order_by(Alpha.score.desc().nulls_last()).limit(40)))
    if dataset_id:
        rows = [a for a in rows if dataset_id in (a.dataset_ids or [])] or rows
    from .objectives import row_of, seed_score
    rows.sort(key=lambda a: -seed_score(row_of(a)))      # train years only when a test period was held out
    keep = evolve.population_for(0, settings.research.evolve_population or None)
    rows = await _independent_rows(rows, keep)
    parents = [p for a in rows[:keep] if (p := evolve.Parent.of(a.id, a.code, a.settings or {}))]
    if len(parents) < 2:
        return []
    catalog = await get_catalog(scope["region"], int(scope["delay"]), scope["universe"])
    market = evolve.build_market(catalog, brain.options.neutralizations(scope["region"]))
    base = normalize_settings(rows[0].settings or {})
    out: list[CandidateSpec] = []
    for expr, st, (pa, pb) in evolve.breed(rng, parents, market, n * 2, rate=settings.research.evolve_mutation_rate,
                                           keep_decay=settings.research.evolve_keep_decay, seen=seen):
        if not validate(expr, catalog).ok:
            continue
        out.append(CandidateSpec(expression=expr, settings=normalize_settings({**base, **st}), origin="mutation",
                                 parent_alpha_id=pa, dataset_id=dataset_id,
                                 hypothesis=f"Bred from {pa} and {pb}", rationale={"mutation": "evolve", "parents": [pa, pb]}))
        if len(out) >= n:
            break
    share = settings.research.evolve_llm_share
    if share > 0 and llm.configure() and len(out) < n * 2:
        try:
            out += await _llm_children(scope, parents_rows=rows[:8], catalog=catalog, base=base, dataset_id=dataset_id,
                                       n=max(1, round(n * share)), seen=seen, have={s.expression for s in out})
        except Exception as exc:
            log.warning("AI children failed (bred children kept): %s", exc)
    return out


async def _llm_children(scope: dict[str, Any], *, parents_rows: list[Alpha], catalog, base: dict[str, Any],
                        dataset_id: str | None, n: int, seen: set[str] | None, have: set[str]) -> list[CandidateSpec]:
    """Children written by the AI as the mutation operator (the `evolve_ideas` prompt): economically motivated changes,
    checked against the validator and the operator/field limits like any other idea."""
    region, delay = scope["region"], int(scope["delay"])
    lines = [f"- {a.code}   (Sharpe {a.sharpe:.2f}, Fitness {a.fitness or 0:.2f}, turnover {(a.turnover or 0) * 100:.0f}%)"
             for a in parents_rows if a.sharpe is not None]
    weak = await pack.avoid_list(region, dataset_id)
    ds_ctx = await pack.dataset_context(dataset_id, region, delay, scope["universe"]) if dataset_id else ""
    prompt = await render("evolve_ideas", n=n, parents="\n".join(lines), avoid="\n".join(weak[:10]),
                          dataset_context=ds_ctx, max_ops=8, max_fields=3)
    batch = await llm.generate_json(prompt, IdeaBatch, system=await pack.static_prefix(region, delay),
                                    role="ideation", purpose="evolve")
    out: list[CandidateSpec] = []
    parent_ids = [a.id for a in parents_rows]
    for idea in batch.ideas[: n * 2]:
        e = idea.expression
        if e in have or not validate(e, catalog).ok:
            continue
        sh = shape_of(e)
        if sh.operators > 8 or len(sh.fields) > 3:
            continue
        have.add(e)
        out.append(CandidateSpec(expression=e, settings=settings_from_idea(idea, base, None), origin="mutation",
                                 parent_alpha_id=parent_ids[0] if parent_ids else None, dataset_id=dataset_id,
                                 hypothesis=idea.idea, rationale={"mutation": "evolve_llm", "data": idea.data_rationale,
                                                                  "operators": idea.operator_rationale}))
        if len(out) >= n:
            break
    return out
