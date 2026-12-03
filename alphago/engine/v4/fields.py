"""Field intelligence (AlphaGo 4.0, Part 4): which data fields are worth a simulation.

Every score names its source:
- BRAIN metadata (synced from the data-fields endpoint, never invented): coverage, date coverage, user count,
  alpha count, pyramid multiplier, date created;
- your own research: how often the app used the field, and how those simulations ended (verdicts);
- text relevance to a hypothesis: word overlap between the hypothesis and the field's id / description (a cheap,
  transparent heuristic — not a claim that the field carries the signal).

A field whose metadata BRAIN did not return gets `None` for that part (shown as "unknown"), never a made-up value,
and the overall score uses only the parts that are known.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import select

from ...db import db
from ...db.models import Alpha, Candidate, DataField

GOOD = ("strong", "ready", "submitted")
_WORD = re.compile(r"[a-z][a-z0-9]{2,}")
_STOP = {"the", "and", "for", "with", "that", "this", "from", "are", "its", "per", "of", "stocks", "stock", "when"}


@dataclass
class FieldScore:
    id: str
    dataset_id: str
    type: str
    description: str
    coverage: float | None
    date_coverage: float | None
    user_count: int | None
    alpha_count: int | None
    pyramid_multiplier: float | None
    used: int                    # simulations of yours that used the field
    good: int                    # of those, strong / ready / submitted
    novelty: float | None        # 1 = nobody on BRAIN uses it, 0 = the most crowded field in this list (BRAIN metadata)
    quality: float | None        # coverage × date coverage (BRAIN metadata)
    success: float | None        # your smoothed success rate with it (None until used)
    relevance: float | None      # text overlap with the hypothesis (None without a hypothesis)
    score: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def words(text: str | None) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower().replace("_", " ")) if w not in _STOP}


def relevance(hypothesis: str | None, field_id: str, description: str | None) -> float | None:
    if not hypothesis:
        return None
    h = words(hypothesis)
    f = words(field_id) | words(description)
    if not h or not f:
        return 0.0
    return round(len(h & f) / min(len(h), 8), 3)


def novelty_of(alpha_count: int | None, max_count: int) -> float | None:
    if alpha_count is None or max_count <= 0:
        return None
    return round(1.0 - math.log1p(alpha_count) / math.log1p(max_count), 3)


def combine(parts: dict[str, float | None], weights: dict[str, float]) -> float:
    known = {k: v for k, v in parts.items() if v is not None}
    if not known:
        return 0.0
    total = sum(weights[k] for k in known)
    return round(sum(weights[k] * min(1.0, max(0.0, v)) for k, v in known.items()) / total, 4)


WEIGHTS = {"novelty": 0.30, "quality": 0.25, "success": 0.25, "relevance": 0.20}


async def usage(region: str, delay: int) -> tuple[Counter, Counter]:
    """How often each field appeared in your simulated candidates, and how often that ended strong or better."""
    async with db.session() as s:
        rows = (await s.execute(select(Candidate.fields, Alpha.verdict).outerjoin(Alpha, Alpha.id == Candidate.alpha_id)
                                .where(Candidate.region == region, Candidate.delay == delay,
                                       Candidate.status == "done").limit(50000))).all()
    used, good = Counter(), Counter()
    for fields, verdict in rows:
        for f in set(fields or []):
            used[f] += 1
            good[f] += verdict in GOOD
    return used, good


async def score_fields(region: str, delay: int, universe: str, *, dataset_id: str | None = None,
                       hypothesis: str | None = None, field_type: str | None = None,
                       limit: int = 300) -> list[FieldScore]:
    q = select(DataField).where(DataField.region == region, DataField.delay == delay, DataField.universe == universe)
    if dataset_id:
        q = q.where(DataField.dataset_id == dataset_id)
    if field_type:
        q = q.where(DataField.type == field_type)
    async with db.session() as s:
        rows = list(await s.scalars(q.limit(20000)))
    used, good = await usage(region, delay)
    max_count = max((r.alpha_count or 0 for r in rows), default=0)
    out = []
    for r in rows:
        quality = None
        if r.coverage is not None:
            quality = r.coverage * (r.date_coverage if r.date_coverage is not None else 1.0)
        n, k = used.get(r.id, 0), good.get(r.id, 0)
        success = round((k + 0.5) / (n + 3), 3) if n else None      # smoothed; None until you have used it
        parts = {"novelty": novelty_of(r.alpha_count, max_count), "quality": quality, "success": success,
                 "relevance": relevance(hypothesis, r.id, r.description)}
        out.append(FieldScore(id=r.id, dataset_id=r.dataset_id, type=r.type, description=(r.description or "")[:200],
                              coverage=r.coverage, date_coverage=r.date_coverage, user_count=r.user_count,
                              alpha_count=r.alpha_count, pyramid_multiplier=r.pyramid_multiplier, used=n, good=k,
                              novelty=parts["novelty"], quality=None if quality is None else round(quality, 3),
                              success=success, relevance=parts["relevance"], score=combine(parts, WEIGHTS)))
    out.sort(key=lambda f: -f.score)
    return out[:limit]


async def dataset_summary(region: str, delay: int, universe: str) -> list[dict[str, Any]]:
    """Per dataset: field count, mean coverage, crowding and your own usage — the Dataset Explorer table."""
    async with db.session() as s:
        rows = list(await s.scalars(select(DataField).where(DataField.region == region, DataField.delay == delay,
                                                            DataField.universe == universe).limit(50000)))
    used, good = await usage(region, delay)
    agg: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = agg.setdefault(r.dataset_id, {"dataset": r.dataset_id, "fields": 0, "cov": [], "alphas": 0, "used": 0,
                                          "good": 0, "types": Counter()})
        d["fields"] += 1
        if r.coverage is not None:
            d["cov"].append(r.coverage)
        d["alphas"] += r.alpha_count or 0
        d["used"] += used.get(r.id, 0)
        d["good"] += good.get(r.id, 0)
        d["types"][r.type] += 1
    out = []
    for d in agg.values():
        out.append({"dataset": d["dataset"], "fields": d["fields"],
                    "mean_coverage": round(sum(d["cov"]) / len(d["cov"]), 3) if d["cov"] else None,
                    "brain_alpha_count": d["alphas"], "your_sims_with_fields": d["used"], "your_good": d["good"],
                    "types": ", ".join(f"{t}:{n}" for t, n in d["types"].most_common())})
    out.sort(key=lambda x: -x["fields"])
    return out
