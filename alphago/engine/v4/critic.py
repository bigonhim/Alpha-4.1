"""Two-stage review of every candidate before simulation (AlphaGo 4.0, Part 9).

Stage A — deterministic technical validation (always on, free):
  syntax / fields / operators (FASTEXPR validator against the synced catalogue), settings against the account's
  allowed values, BRAIN-exact operator count, exact duplicates (canonical expression + settings already simulated or
  queued) and near-duplicates of your library (same skeleton, mostly the same fields and operators).

Stage B — economic and research critique by the AI (opt-in `settings.v4.critic_stage_b`; one call per batch):
  does it test its hypothesis, is the sign coherent, is it needlessly complex or redundant, is persistence plausible,
  which family does it duplicate, which failures are likely, what cleaner test exists.

Stage B can never override Stage A: it only sees candidates that passed, it cannot make a failed one pass, and it
never claims a result before simulation. Its "drop" removes a candidate; "revise" swaps in its cleaner alternative
only if that alternative passes Stage A itself. Every review is stored on the candidate (`Candidate.critique`).

"Novel" here is structural novelty only — it is never taken as evidence of low correlation, which only BRAIN's
correlation checks (or the PnL estimate) can measure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any

from sqlalchemy import select

from ...brain.simulations import normalize_settings, settings_hash
from ...config import settings
from ...db import db
from ...db.models import Alpha, Candidate
from ...fastexpr import canonical_hash, compute_metrics, skeleton_hash, validate
from ..catalogs import get_catalog
from ..opcount import brain_op_count
from ..similarity import structural_score
from .capabilities import check_settings
from .trace import ai_decision

log = logging.getLogger(__name__)

NEAR_DUPLICATE = 0.85        # structural score at or above which a candidate is a near-duplicate of a library alpha


@dataclass
class Shape:
    alpha_id: str
    skeleton: str | None
    fields: frozenset[str]
    operators: frozenset[str]


@dataclass
class StageA:
    ok: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    novelty: str = "novel"                 # novel | near_duplicate | duplicate
    nearest: str | None = None             # closest library alpha
    similarity: float = 0.0
    op_count: int | None = None
    n_fields: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"stage": "A", "ok": self.ok, "issues": self.issues, "warnings": self.warnings,
                "novelty": self.novelty, "nearest": self.nearest, "similarity": round(self.similarity, 3),
                "op_count": self.op_count, "n_fields": self.n_fields}


async def library_shapes(region: str, delay: int, limit: int = 3000) -> list[Shape]:
    """Skeleton / fields / operators of your library in a market: submitted, ready and strong alphas."""
    async with db.session() as s:
        rows = (await s.execute(select(Alpha.id, Alpha.code, Alpha.skeleton_hash, Alpha.fields).where(
            Alpha.region == region, Alpha.delay == delay, Alpha.type == "REGULAR", Alpha.code.is_not(None),
            (Alpha.status == "ACTIVE") | Alpha.verdict.in_(["strong", "ready", "submitted"]))
            .order_by(Alpha.updated_at.desc()).limit(limit))).all()
    from ...fastexpr import parse
    out = []
    for aid, code, sk, fields in rows:
        ops: frozenset[str] = frozenset()
        try:
            prog = parse(code)
            m = compute_metrics(prog)
            ops = frozenset(m.unique_operators)
            sk = sk or skeleton_hash(prog)
            fields = fields if fields is not None else sorted(m.fields)
        except Exception:
            pass
        out.append(Shape(aid, sk, frozenset(fields or []), ops))
    return out


def nearest_shape(skeleton: str | None, fields: set[str], ops: set[str], shapes: list[Shape]) -> tuple[float, str | None]:
    best: tuple[float, str | None] = (0.0, None)
    for sh in shapes:
        score = structural_score(skeleton, set(fields), set(ops), sh.skeleton, set(sh.fields), set(sh.operators))
        if score > best[0]:
            best = (score, sh.alpha_id)
    return best


async def _known_pairs(pairs: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """(canonical hash, settings hash) pairs already simulated or in flight."""
    canon = sorted({c for c, _ in pairs})
    found: set[tuple[str, str]] = set()
    if not canon:
        return found
    async with db.session() as s:
        for i in range(0, len(canon), 400):
            chunk = canon[i:i + 400]
            for ch, sh in (await s.execute(select(Alpha.canonical_hash, Alpha.settings_hash)
                                           .where(Alpha.canonical_hash.in_(chunk)))).all():
                found.add((ch, sh))
            for ch, sh in (await s.execute(select(Candidate.canonical_hash, Candidate.settings_hash).where(
                    Candidate.canonical_hash.in_(chunk),
                    Candidate.status.in_(["approved", "queued", "simulating", "done"])))).all():
                found.add((ch, sh))
    return found & set(pairs)


async def stage_a(specs: list, *, max_ops: int | None = None, max_fields: int | None = None) -> list[StageA]:
    """Deterministic review of CandidateSpecs (same order). Never calls BRAIN or the AI."""
    results: list[StageA] = []
    staged = []
    shapes_cache: dict[tuple[str, int], list[Shape]] = {}
    for spec in specs:
        st = normalize_settings(spec.settings)
        catalog = await get_catalog(st["region"], st["delay"], st["universe"])
        staged.append((spec, st, validate(spec.expression, catalog)))
    pairs = [(canonical_hash(vr.program), settings_hash(st)) for _, st, vr in staged if vr.ok and vr.program]
    known = await _known_pairs(pairs)
    seen: set[tuple[str, str]] = set()
    for _spec, st, vr in staged:
        res = StageA(ok=True)
        for line in check_settings(st):
            if not line.ok:
                res.ok = False
                res.issues.append(f"settings: {line.message} {line.fix}".strip())
        if not vr.ok or vr.program is None:
            res.ok = False
            res.issues += [f"{i.code}: {i.message}" for i in vr.errors]
            results.append(res)
            continue
        res.warnings += [i.message for i in vr.warnings]
        m = vr.metrics or compute_metrics(vr.program)
        res.op_count = brain_op_count(vr.program) or m.operator_count
        res.n_fields = len(m.non_group_fields)
        if max_ops and res.op_count > max_ops:
            res.ok = False
            res.issues.append(f"shape: {res.op_count} operators > {max_ops}")
        if max_fields and res.n_fields > max_fields:
            res.ok = False
            res.issues.append(f"shape: {res.n_fields} data fields > {max_fields}")
        key = (canonical_hash(vr.program), settings_hash(st))
        if key in known or key in seen:
            res.novelty = "duplicate"
            res.ok = False
            res.issues.append("duplicate: this exact expression and settings were already simulated or are queued")
            results.append(res)
            continue
        seen.add(key)
        mk = (st["region"], st["delay"])
        if mk not in shapes_cache:
            shapes_cache[mk] = await library_shapes(*mk)
        score, nearest = nearest_shape(skeleton_hash(vr.program), set(m.fields), set(m.unique_operators),
                                       shapes_cache[mk])
        res.similarity, res.nearest = score, nearest
        if score >= NEAR_DUPLICATE:
            res.novelty = "near_duplicate"
            res.warnings.append(f"near-duplicate of library alpha {nearest} (structural similarity {score:.2f}); "
                                "likely to fail self-correlation")
        results.append(res)
    return results


# ---------------------------------------------------------------- stage B (AI)

async def stage_b(specs: list, *, dataset_context: str = "", region: str | None = None,
                  delay: int | None = None) -> dict[int, dict[str, Any]]:
    """AI economic critique of specs that passed stage A. Returns {index: review}. Empty when no AI is set up."""
    from ...llm import LLMError, llm
    from ...llm.prompts import current_version, render
    from ...llm.schemas import CritiqueBatch
    from .hypotheses import families_text
    if not specs or not llm.configure():
        return {}
    region = region or settings.research.region
    delay = settings.research.delay if delay is None else delay
    lines = []
    for i, sp in enumerate(specs):
        st = normalize_settings(sp.settings)
        lines.append(f"[{i}] hypothesis: {sp.hypothesis or '(none stated)'}\n    expression: {sp.expression}\n"
                     f"    settings: neutralization={st.get('neutralization')} decay={st.get('decay')}")
    version = await current_version("critique")
    prompt = await render("critique", dataset_context=dataset_context, families=await families_text(region, delay),
                          candidates="\n".join(lines))
    model = f"{llm.name}:{llm.pick('refine')}"
    try:
        out = await llm.generate_json(prompt, CritiqueBatch, role="refine", purpose="critique")
    except LLMError as exc:
        await ai_decision("critique", inputs={"n": len(specs)}, ok=False, error=exc.message, prompt_name="critique",
                          prompt_version=version, model=model, action="no stage-B review; candidates kept")
        return {}
    reviews = {r.index: r.model_dump() for r in out.reviews if 0 <= r.index < len(specs)}
    await ai_decision("critique", inputs={"expressions": [sp.expression for sp in specs]},
                      output=reviews, prompt_name="critique", prompt_version=version, model=model,
                      action="stage-B verdicts attached to candidates")
    return reviews


@dataclass
class Reviewed:
    kept: list = field(default_factory=list)          # specs to send on (critique attached in rationale)
    dropped: list[tuple[Any, str]] = field(default_factory=list)


async def review(specs: list, *, use_ai: bool | None = None, max_ops: int | None = None,
                 max_fields: int | None = None, dataset_context: str = "") -> Reviewed:
    """Stage A on every spec, then (optionally) stage B on the ones that passed. Attaches the review to each kept
    spec's rationale (`critique`, `novelty`) so `simulator.prepare` stores it on the candidate."""
    out = Reviewed()
    a_results = await stage_a(specs, max_ops=max_ops, max_fields=max_fields)
    passed = []
    for spec, a in zip(specs, a_results):
        if not a.ok:
            out.dropped.append((spec, "; ".join(a.issues)[:300]))
            continue
        rat = dict(spec.rationale or {})
        rat["critique"] = {"A": a.as_dict()}
        rat["novelty"] = a.novelty
        passed.append(replace(spec, rationale=rat))
    use_ai = settings.v4.critic_stage_b if use_ai is None else use_ai
    reviews = await stage_b(passed, dataset_context=dataset_context) if use_ai and passed else {}
    for i, spec in enumerate(passed):
        rv = reviews.get(i)
        if rv:
            spec.rationale["critique"]["B"] = rv
            verdict = str(rv.get("verdict", "simulate")).lower()
            if verdict == "drop":
                out.dropped.append((spec, f"AI critique: {rv.get('reason') or 'serious economic problem'}"))
                continue
            alt = (rv.get("cleaner_alternative") or "").strip()
            if verdict == "revise" and alt and alt != spec.expression:
                alt_spec = replace(spec, expression=alt, rationale={**spec.rationale, "revised_from": spec.expression})
                alt_a = (await stage_a([alt_spec], max_ops=max_ops, max_fields=max_fields))[0]
                if alt_a.ok:                       # the AI's alternative must pass stage A on its own
                    alt_spec.rationale["critique"] = {"A": alt_a.as_dict(), "B": rv}
                    alt_spec.rationale["novelty"] = alt_a.novelty
                    out.kept.append(alt_spec)
                    continue
        out.kept.append(spec)
    return out
