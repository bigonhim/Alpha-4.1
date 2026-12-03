"""Structured economic hypotheses (AlphaGo 4.0, Part 4).

A hypothesis is the unit of research: it states a mechanism, why it may persist, which data measures it, the
direction and horizon, the risks, its overlap with existing families and what would falsify it. Candidates point
back to it (`Candidate.hypothesis_id`), so the evidence for and against it accumulates automatically and its status
(testing → supported / refuted / inconclusive) is set from simulation results, never from the AI's opinion.

Model output is validated before it enters the pipeline: malformed JSON is reported (the LLM layer retries once),
invented field ids and unknown datasets are recorded in `validation` and removed, expressions that fail the FASTEXPR
validator are dropped, and a hypothesis with no testable expression is still stored (status "proposed") so the
researcher can write the expressions by hand.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select

from ...brain.simulations import normalize_settings
from ...config import settings
from ...db import db
from ...db.models import Alpha, Candidate, Dataset, Hypothesis
from ...fastexpr import validate
from ...llm.schemas import ExpressionCandidate, HypothesisBatch, HypothesisCard
from ..catalogs import get_catalog
from ..opcount import brain_op_count
from .trace import ai_decision

log = logging.getLogger(__name__)

GENERATOR_VERSION = "4.0.0"

MODES: dict[str, str] = {
    "EXPLORE": "discover new mechanisms, fields and signal families; maximise novelty against what exists",
    "EXPLOIT": "improve promising existing hypotheses with cleaner or better-conditioned tests",
    "RECOMBINE": "combine two complementary, weakly related mechanisms (one conditions or blends the other)",
    "SIMPLIFY": "the simplest test of each mechanism: at most 4 operators and 1-2 fields",
    "DECORRELATE": "statistically distinct alternatives to crowded families: different data or mechanism, not syntax",
    "REPAIR": "hypotheses that explain and avoid the most frequent metric failures of recent candidates",
}
STATUSES = ("proposed", "testing", "supported", "refuted", "inconclusive", "retired")
MIN_TESTS = 3          # simulated candidates before a hypothesis can be called supported or refuted
GOOD = ("strong", "ready", "submitted")


class HypothesisError(RuntimeError):
    pass


@dataclass
class CardCheck:
    """Result of validating one model-produced hypothesis against the synced catalogue."""
    unknown_fields: list[str] = field(default_factory=list)
    unknown_datasets: list[str] = field(default_factory=list)
    valid: list[ExpressionCandidate] = field(default_factory=list)
    invalid: list[dict[str, str]] = field(default_factory=list)
    too_big: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"unknown_fields": self.unknown_fields, "unknown_datasets": self.unknown_datasets,
                "invalid_expressions": self.invalid, "too_big": self.too_big, "valid_expressions": len(self.valid)}


def check_card(card: HypothesisCard, catalog, known_datasets: set[str] | None, *,  # noqa: ANN001
               max_ops: int = 8, max_fields: int = 4) -> CardCheck:
    """Validate a hypothesis card. Pure: the catalogue and dataset ids are passed in."""
    out = CardCheck()
    known_fields = set(getattr(catalog, "fields", {}) or {})
    if known_fields:
        out.unknown_fields = [f for f in card.fields if f.lstrip("-") not in known_fields]
    if known_datasets:
        out.unknown_datasets = [d for d in card.datasets if d not in known_datasets]
    for ec in card.expressions:
        vr = validate(ec.expression, catalog)
        if not vr.ok or vr.program is None:
            out.invalid.append({"expression": ec.expression,
                                "errors": "; ".join(i.message for i in vr.errors)[:400]})
            continue
        n_ops = brain_op_count(vr.program)
        n_fields = len(vr.metrics.non_group_fields) if vr.metrics else 0
        if (max_ops and n_ops and n_ops > max_ops) or (max_fields and n_fields > max_fields):
            out.too_big.append(ec.expression)
            continue
        out.valid.append(ec)
    return out


async def _known_datasets(region: str, delay: int, universe: str) -> set[str]:
    async with db.session() as s:
        return set(await s.scalars(select(Dataset.id).where(Dataset.region == region, Dataset.delay == delay,
                                                            Dataset.universe == universe)))


async def families_text(region: str, delay: int, limit: int = 12) -> str:
    """The researcher's alpha families (economic idea clusters) and how crowded each is."""
    async with db.session() as s:
        rows = (await s.execute(select(Alpha.cluster, func.count()).where(
            Alpha.region == region, Alpha.delay == delay, Alpha.verdict.in_(["strong", "ready", "submitted"]))
            .group_by(Alpha.cluster).order_by(func.count().desc()).limit(limit))).all()
    return "\n".join(f"- {c or 'other'}: {n} strong/ready/submitted alphas" for c, n in rows)


async def existing_text(region: str, limit: int = 25) -> str:
    async with db.session() as s:
        rows = list(await s.scalars(select(Hypothesis).where(Hypothesis.region == region)
                                    .order_by(Hypothesis.id.desc()).limit(limit)))
    return "\n".join(f"- [{h.status}] {h.title} ({h.mechanism or '?'})" for h in rows)


async def generate(scope: dict[str, Any], *, dataset_id: str | None, n: int = 3, mode: str = "EXPLORE",
                   user_hypothesis: str | None = None, max_ops: int = 6, max_fields: int = 3) -> list[Hypothesis]:
    """Ask the active LLM for structured hypotheses, validate them and store them. Raises HypothesisError."""
    from ...knowledge import pack
    from ...llm import LLMError, llm
    from ...llm.base import PROMPT_VERSION
    from ...llm.prompts import current_version, render
    mode = mode.upper() if mode and mode.upper() in MODES else "EXPLORE"
    region, delay, universe = scope["region"], int(scope["delay"]), scope["universe"]
    if not llm.configure():
        raise HypothesisError("No AI provider is set up (LLM Integration). Write the hypothesis by hand instead.")
    base = normalize_settings({"region": region, "delay": delay, "universe": universe})
    system = await pack.static_prefix(region, delay)
    ds_ctx = await pack.dataset_context(dataset_id, region, delay, universe) if dataset_id else \
        "No specific dataset: use price/volume fields (close, open, high, low, vwap, volume, returns, cap, adv20)."
    version = await current_version("hypothesis")
    prompt = await render("hypothesis", n=n, mode=mode, mode_hint=MODES[mode], settings=pack.settings_text(base),
                          user_hypothesis=user_hypothesis or "", dataset_context=ds_ctx,
                          existing=await existing_text(region), families=await families_text(region, delay),
                          max_ops=max_ops, max_fields=max_fields)
    token = PROMPT_VERSION.set(version)
    model = f"{llm.name}:{llm.pick('ideation')}"
    try:
        batch = await llm.generate_json(prompt, HypothesisBatch, system=system, role="ideation", purpose="hypothesis")
    except LLMError as exc:
        await ai_decision("hypothesis", inputs={"mode": mode, "dataset": dataset_id, "n": n}, ok=False,
                          error=exc.message, prompt_name="hypothesis", prompt_version=version, model=model,
                          action="nothing stored")
        raise HypothesisError(f"The AI could not produce valid hypotheses: {exc.message}") from exc
    finally:
        PROMPT_VERSION.reset(token)
    return await store_cards(batch.hypotheses[: max(1, n)], scope, dataset_id=dataset_id, mode=mode, source="llm",
                             model=model, prompt_version=version, max_ops=max_ops, max_fields=max_fields)


async def store_cards(cards: list[HypothesisCard], scope: dict[str, Any], *, dataset_id: str | None, mode: str,
                      source: str, model: str | None = None, prompt_version: int | None = None,
                      max_ops: int = 6, max_fields: int = 3) -> list[Hypothesis]:
    region, delay, universe = scope["region"], int(scope["delay"]), scope["universe"]
    catalog = await get_catalog(region, delay, universe)
    known = await _known_datasets(region, delay, universe)
    rows: list[Hypothesis] = []
    for card in cards:
        chk = check_card(card, catalog, known, max_ops=max_ops + 2, max_fields=max_fields + 1)
        datasets = [d for d in card.datasets if d not in chk.unknown_datasets] or ([dataset_id] if dataset_id else [])
        val = chk.as_dict()
        val["expressions"] = [e.model_dump() for e in chk.valid]
        rows.append(Hypothesis(
            title=card.title[:256], mechanism=(card.mechanism or "other").lower()[:32], rationale=card.rationale,
            persistence=card.persistence, data_relevance=card.data_relevance, direction=card.direction[:256],
            horizon=card.horizon[:32], risks=card.risks, overlap=card.overlap, falsification=card.falsification,
            datasets=datasets, fields=[f for f in card.fields if f not in chk.unknown_fields],
            experiment_plan=card.experiment_plan, research_mode=mode, region=region, delay=delay, universe=universe,
            source=source, llm_model=model, prompt_version=prompt_version, validation=val,
            status="proposed"))
    async with db.write() as s:
        s.add_all(rows)
        await s.flush()
        ids = [r.id for r in rows]
    await ai_decision("hypothesis", inputs={"mode": mode, "dataset": dataset_id, "scope": scope},
                      output=[{"title": c.title, "mechanism": c.mechanism, "n_expr": len(c.expressions)} for c in cards],
                      action=f"stored hypotheses {ids}", prompt_name="hypothesis", prompt_version=prompt_version,
                      model=model or source, refs={"hypothesis_ids": ids})
    return rows


async def create_manual(title: str, *, scope: dict[str, Any], mechanism: str = "other", rationale: str = "",
                        direction: str = "", horizon: str = "", falsification: str = "", fields: list[str] | None = None,
                        datasets: list[str] | None = None, expressions: list[str] | None = None,
                        mode: str = "EXPLORE") -> Hypothesis:
    """A hypothesis typed by the researcher (validated like an AI one)."""
    card = HypothesisCard(title=title, mechanism=mechanism, rationale=rationale, persistence="", data_relevance="",
                          datasets=datasets or [], fields=fields or [], direction=direction, horizon=horizon,
                          falsification=falsification,
                          expressions=[ExpressionCandidate(expression=e) for e in (expressions or []) if e.strip()])
    rows = await store_cards([card], scope, dataset_id=(datasets or [None])[0], mode=mode, source="user",
                             max_ops=64, max_fields=16)
    return rows[0]


async def get(hid: int) -> Hypothesis | None:
    async with db.session() as s:
        return await s.get(Hypothesis, hid)


async def listing(*, region: str | None = None, status: str | None = None, text: str | None = None,
                  limit: int = 300) -> list[Hypothesis]:
    async with db.session() as s:
        q = select(Hypothesis).order_by(Hypothesis.id.desc()).limit(limit)
        if region:
            q = q.where(Hypothesis.region == region)
        if status:
            q = q.where(Hypothesis.status == status)
        if text:
            like = f"%{text}%"
            q = q.where(Hypothesis.title.ilike(like) | Hypothesis.rationale.ilike(like) |
                        Hypothesis.mechanism.ilike(like))
        return list(await s.scalars(q))


def specs_for(h: Hypothesis, *, expressions: list[str] | None = None,
              base_settings: dict[str, Any] | None = None) -> list:
    """CandidateSpecs that test a hypothesis; every one is tagged with it (generator 'hypothesis')."""
    from ..simulator import CandidateSpec
    stored = (h.validation or {}).get("expressions") or []
    exprs = expressions if expressions is not None else [e["expression"] for e in stored]
    by_expr = {e["expression"]: e for e in stored}
    out = []
    for i, expr in enumerate(exprs):
        meta = by_expr.get(expr, {})
        st = {**(base_settings or {}), "region": h.region or settings.research.region,
              "delay": h.delay if h.delay is not None else settings.research.delay,
              "universe": h.universe or settings.research.universe}
        if meta.get("neutralization"):
            st.setdefault("neutralization", str(meta["neutralization"]).upper())
        if isinstance(meta.get("decay"), int) and 0 <= meta["decay"] <= 40:
            st.setdefault("decay", meta["decay"])
        out.append(CandidateSpec(
            expression=expr, settings=normalize_settings(st), origin="llm" if h.source == "llm" else "manual",
            hypothesis=h.title, dataset_id=",".join(h.datasets or []) or None,
            rationale={"generator": "hypothesis", "generator_version": GENERATOR_VERSION, "hypothesis_id": h.id,
                       "move": h.research_mode, "mechanism": h.mechanism, "construction": meta.get("construction"),
                       "llm_model": h.llm_model, "prompt_version": h.prompt_version, "params": {"index": i}}))
    return out


async def evidence(hid: int) -> dict[str, Any]:
    """What the simulations of this hypothesis' candidates showed."""
    async with db.session() as s:
        rows = (await s.execute(select(Candidate.status, Alpha.verdict, Alpha.sharpe, Alpha.fitness, Alpha.turnover,
                                       Alpha.id)
                                .outerjoin(Alpha, Alpha.id == Candidate.alpha_id)
                                .where(Candidate.hypothesis_id == hid))).all()
    simulated = [r for r in rows if r[2] is not None]
    verdicts: dict[str, int] = {}
    for r in simulated:
        verdicts[r[1] or "unknown"] = verdicts.get(r[1] or "unknown", 0) + 1
    best = max(simulated, key=lambda r: abs(r[2]), default=None)
    return {"candidates": len(rows), "simulated": len(simulated),
            "invalid": sum(1 for r in rows if r[0] == "invalid"), "verdicts": verdicts,
            "good": sum(verdicts.get(v, 0) for v in GOOD), "promising": verdicts.get("promising", 0),
            "best_abs_sharpe": abs(best[2]) if best else None, "best_alpha": best[5] if best else None,
            "max_sharpe": max((r[2] for r in simulated), default=None)}


def status_from(ev: dict[str, Any], sharpe_limit: float = 1.25) -> tuple[str, str]:
    """Status from evidence alone: supported needs a strong result, refuted needs enough weak ones."""
    n = ev["simulated"]
    if n == 0:
        return ("testing" if ev["candidates"] else "proposed"), "No simulated candidate yet."
    if ev["good"]:
        return "supported", f"{ev['good']} of {n} simulated candidates reached strong or better."
    if n < MIN_TESTS:
        return "testing", f"{n} simulated candidate(s); at least {MIN_TESTS} are needed for a verdict."
    best = ev["best_abs_sharpe"] or 0.0
    if best < 0.5 * sharpe_limit and not ev["promising"]:
        return "refuted", (f"Falsified at this sample: the best |Sharpe| of {n} tests was {best:.2f} "
                           f"(< half the {sharpe_limit:.2f} limit), none promising.")
    return "inconclusive", (f"{n} tests, {ev['promising']} promising, best |Sharpe| {best:.2f}; "
                            "no strong result yet — repair or refine before deciding.")


async def update_status(hid: int) -> tuple[str, str]:
    h = await get(hid)
    if h is None or h.status == "retired":
        return (h.status if h else "missing"), ""
    ev = await evidence(hid)
    status, note = status_from(ev)
    async with db.write() as s:
        row = await s.get(Hypothesis, hid)
        if row is not None:
            row.status, row.status_note = status, note
    return status, note


async def update_all(limit: int = 500) -> int:
    async with db.session() as s:
        ids = list(await s.scalars(select(Hypothesis.id).where(Hypothesis.status.not_in(["retired"]))
                                   .order_by(Hypothesis.id.desc()).limit(limit)))
    for hid in ids:
        await update_status(hid)
    return len(ids)


async def set_status(hid: int, status: str, note: str | None = None) -> None:
    if status not in STATUSES:
        raise ValueError(status)
    async with db.write() as s:
        row = await s.get(Hypothesis, hid)
        if row is not None:
            row.status = status
            if note:
                row.status_note = note
    from .trace import user_decision
    await user_decision("hypothesis", hid, f"status:{status}", note)
