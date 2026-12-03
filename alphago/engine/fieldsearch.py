"""Finding a data field by meaning rather than by substring.

Ported from Alpha Harness (`catalog/search.py`). BRAIN's ids are compressed jargon (`anl44_eps_prevalue`, `mdl50_bk_analyst_revisn`)
but their descriptions are plain English, so a BM25 index over the id's own words AND the description (plus the dataset's and
category's words) finds a field from the words a person would use. One row per field id (the text is the same in every market);
narrowing to a market is a filter on top.

Measured on the Harness's catalogue, matching ALL the words answers nothing when one word is missing everywhere and matching ANY
answers thousands, so a search tries all words first and falls back to any. The index is rebuilt in memory when the catalogue
changes (a count and the newest sync stamp are enough to notice), and costs a second or two for a full catalogue.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import func, select

from ..db import db
from ..db.models import DataField, Dataset
from ..knowledge.taxonomy import classify

K1, B = 1.5, 0.75
NEW_DAYS = 90                                   # a field BRAIN first offered this recently is "new": uncrowded by construction
_WORDS = re.compile(r"[a-z]+|\d+")
_STOP = frozenset({"the", "of", "and", "a", "an", "in", "for", "to", "by", "on", "is", "are", "as", "at", "or", "with"})


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokens(text: str | None) -> list[str]:
    return [stem(w) for w in _WORDS.findall((text or "").lower()) if w not in _STOP]


@dataclass(frozen=True, slots=True)
class Hit:
    id: str
    score: float
    description: str
    type: str
    dataset_id: str
    category: str | None
    subcategory: str | None
    kind: str
    coverage: float | None
    alpha_count: int | None
    date_created: str | None
    new: bool


class Index:
    """BM25 over one document per field id."""

    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.length: list[int] = []
        self.avg = 1.0
        self.by_id: dict[str, int] = {}

    def add(self, doc: dict[str, Any]) -> None:
        words = tokens(doc["id"]) + tokens(doc.get("description")) * 1 + tokens(doc.get("extra"))
        i = len(self.docs)
        self.docs.append(doc)
        self.by_id[doc["id"]] = i
        self.length.append(len(words) or 1)
        for w, n in Counter(words).items():
            self.postings[w].append((i, n))

    def finish(self) -> None:
        self.avg = sum(self.length) / max(1, len(self.length))

    def _idf(self, term: str) -> float:
        n, df = len(self.docs), len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, allowed: set[str] | None = None, limit: int = 30) -> list[tuple[int, float]]:
        terms = list(dict.fromkeys(tokens(query)))
        known = [t for t in terms if t in self.postings]
        if not known:
            return []
        scores: dict[int, float] = defaultdict(float)
        hits: dict[int, int] = defaultdict(int)
        for t in known:
            idf = self._idf(t)
            for i, tf in self.postings[t]:
                if allowed is not None and self.docs[i]["id"] not in allowed:
                    continue
                norm = tf * (K1 + 1) / (tf + K1 * (1 - B + B * self.length[i] / self.avg))
                scores[i] += idf * norm
                hits[i] += 1
        every = [i for i in scores if hits[i] == len(known) and len(known) == len(terms)]
        pool = every or list(scores)                 # all the words, else any of them
        return sorted(((i, scores[i]) for i in pool), key=lambda r: -r[1])[:limit]


_cache: dict[str, Any] = {"stamp": None, "index": None}


async def _stamp() -> tuple[int, str | None]:
    async with db.session() as s:
        n = await s.scalar(select(func.count()).select_from(DataField)) or 0
        newest = await s.scalar(select(func.max(DataField.synced_at)))
    return n, str(newest) if newest else None


async def index() -> Index:
    stamp = await _stamp()
    if _cache["stamp"] == stamp and _cache["index"] is not None:
        return _cache["index"]
    idx = Index()
    async with db.session() as s:
        kinds = {(d.id): d.kind for d in await s.scalars(select(Dataset).where(Dataset.kind.is_not(None)))}
        seen: dict[str, dict[str, Any]] = {}
        for f in await s.scalars(select(DataField).where(DataField.type.in_(["MATRIX", "VECTOR", "GROUP"]))):
            cur = seen.get(f.id)
            if cur is not None and (cur.get("description") or not f.description) and cur["type"] == "MATRIX":
                if f.alpha_count is not None and (cur["alpha_count"] is None or f.alpha_count > cur["alpha_count"]):
                    cur["alpha_count"] = f.alpha_count
                continue
            seen[f.id] = dict(id=f.id, description=f.description or "", type=f.type, dataset_id=f.dataset_id,
                              category=f.category, subcategory=f.subcategory, coverage=f.coverage,
                              alpha_count=f.alpha_count, date_created=f.date_created,
                              extra=" ".join(x for x in (f.dataset_id, f.category, f.subcategory) if x),
                              kind=kinds.get(f.dataset_id) or classify(f.category, f.subcategory).key)
    for doc in seen.values():
        idx.add(doc)
    idx.finish()
    _cache.update(stamp=stamp, index=idx)
    return idx


def invalidate() -> None:
    _cache.update(stamp=None, index=None)


def is_new(created: str | None, today: date | None = None) -> bool:
    if not created:
        return False
    try:
        return date.fromisoformat(created[:10]) >= (today or date.today()) - timedelta(days=NEW_DAYS)
    except ValueError:
        return False


async def search(query: str, *, region: str | None = None, delay: int | None = None, universe: str | None = None,
                 dataset_id: str | None = None, kind: str | None = None, field_type: str | None = None,
                 new_only: bool = False, min_coverage: float = 0.0, limit: int = 30) -> list[Hit]:
    """Fields matching the words of `query`, best first. The market filters (region, delay, universe) keep only fields offered
    there; the others filter on the field's own columns."""
    idx = await index()
    allowed: set[str] | None = None
    if region or delay is not None or universe:
        async with db.session() as s:
            stmt = select(DataField.id)
            if region:
                stmt = stmt.where(DataField.region == region)
            if delay is not None:
                stmt = stmt.where(DataField.delay == int(delay))
            if universe:
                stmt = stmt.where(DataField.universe == universe)
            allowed = set(await s.scalars(stmt.distinct()))
    found = idx.search(query, allowed=allowed, limit=max(limit * 6, 200))
    out: list[Hit] = []
    for i, score in found:
        d = idx.docs[i]
        if dataset_id and d["dataset_id"] != dataset_id:
            continue
        if kind and d["kind"] != kind:
            continue
        if field_type and d["type"] != field_type:
            continue
        if (d["coverage"] or 0.0) < min_coverage:
            continue
        fresh = is_new(d["date_created"])
        if new_only and not fresh:
            continue
        out.append(Hit(d["id"], round(score, 3), d["description"], d["type"], d["dataset_id"], d["category"],
                       d["subcategory"], d["kind"], d["coverage"], d["alpha_count"], d["date_created"], fresh))
        if len(out) >= limit:
            break
    return out


async def availability(field_ids: list[str]) -> dict[str, list[tuple[str, int, str]]]:
    """Where each field is offered: id -> [(region, delay, universe)]."""
    out: dict[str, list[tuple[str, int, str]]] = {f: [] for f in field_ids}
    async with db.session() as s:
        rows = (await s.execute(select(DataField.id, DataField.region, DataField.delay, DataField.universe)
                                .where(DataField.id.in_(field_ids)))).all()
    for fid, r, d, u in rows:
        out[fid].append((r, int(d), u))
    return out
