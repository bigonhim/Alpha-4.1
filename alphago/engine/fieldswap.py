"""Field swaps by meaning: swap one data field of a working alpha for the fields that read closest to it.

Alpha-3.0's only "new information" move took the three fields of a dataset whose *id string* looked most like the crowded
one (`difflib`). Alpha Harness (`tools/fields_sampler.py`, `tools/field_buckets.py`) does it by meaning:

- each field is a TF-IDF vector of its id's words and, weighted lower, its description's words (ids are systematic within
  a dataset; descriptions are written in several styles, and a style is not a meaning);
- **similar**: the closest few fields, tier by tier: same dataset, then same subcategory, same category, the whole market;
- **diverse picks**: a bucket is ordered greedily by facility location, weighted by coverage, so the top few picks are
  different signals rather than one concept at five horizons (on the harness's vault, no field statistic predicted a pair's
  Sharpe, so spreading the picks is what a short list can do);
- **buckets**: for an alpha that adds two fields of one dataset, every other field is assigned to the seed field it is
  most like *in the way the seeds differ*, so both parts can be swapped together, each into something of its own kind.

Only what BRAIN itself implies is filtered: the field must exist in the alpha's market, be the same type (a `vec_` operator
wraps a VECTOR field, nothing a MATRIX one), and not be a date or a symbol identifier BRAIN advises against.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..fastexpr import Ident, Node, Program, as_program, transform

_TOKENS = re.compile(r"[a-z]+|\d+")
_TECHNICAL = frozenset({"date", "dates", "timestamp", "isin", "cusip", "sedol", "ticker"})
ID_WEIGHT, DESCRIPTION_WEIGHT = 0.8, 0.6
NEIGHBOURS = 15
SPREAD = 0.8                    # how much of a field's bucket its neighbours decide, against its own words
DECISIVE = 0.15                 # a field whose own contrast is this share of the seeds' own is decided by it alone
MOST_PICKS = 50
REACH_SAMPLE = 1000
TIERS = ("dataset", "subcategory", "category", "market")


@dataclass(frozen=True, slots=True)
class FieldText:
    field: str
    description: str = ""
    coverage: float | None = None
    dataset: str = ""
    subcategory: str = ""
    category: str = ""
    type: str = "MATRIX"


def technical(field_id: str) -> bool:
    """A date or a symbol identifier: not a measurement."""
    return bool(_TECHNICAL & set(re.split(r"[^0-9a-z]+", field_id.lower())))


# --- TF-IDF features ---------------------------------------------------------------------------------------------

def _tfidf(docs: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(docs)
    df = Counter(w for doc in docs for w in set(doc))
    # sorted: in first-seen order the columns followed string hashing, and so did the last bits of every similarity
    shared = sorted(w for w, k in df.items() if 1 < k <= max(1, n // 2))
    vocab = {w: i for i, w in enumerate(shared)}
    x = np.zeros((n, len(vocab)), np.float32)
    for row, doc in enumerate(docs):
        for w, k in Counter(doc).items():
            if (col := vocab.get(w)) is not None:
                x[row, col] = (1 + math.log(k)) * math.log(n / df[w])
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x, np.array([not w.isdigit() for w in vocab], dtype=bool)


def features(fields: Sequence[FieldText]) -> tuple[np.ndarray, np.ndarray]:
    ids, id_words = _tfidf([_TOKENS.findall(f.field.lower()) for f in fields])
    text, text_words = _tfidf([_TOKENS.findall(f.description.lower()) for f in fields])
    x = np.hstack([ID_WEIGHT * ids, DESCRIPTION_WEIGHT * text])
    return x, np.concatenate([id_words, text_words])


def similarity_to(target: FieldText, pool: Sequence[FieldText]) -> dict[str, float]:
    """Cosine similarity of every field in `pool` to `target` (the target is added to the vocabulary, not to the result)."""
    everyone = [target, *[f for f in pool if f.field != target.field]]
    x, _ = features(everyone)
    sims = x[1:] @ x[0]
    return {f.field: float(s) for f, s in zip(everyone[1:], sims)}


# --- picking ---------------------------------------------------------------------------------------------------------

def _picks(x: np.ndarray, members: list[int], coverage: np.ndarray) -> list[int]:
    """`members` in pick order: the first MOST_PICKS by facility location, the rest by coverage."""
    if not members:
        return []
    reach = members[:: max(1, len(members) // REACH_SAMPLE)]       # evenly spaced, so the same alpha gets the same picks
    sim = np.maximum(x[members] @ x[reach].T, 0)
    weight = coverage[members]
    best = np.zeros(len(reach), np.float32)
    order: list[int] = []
    taken = np.zeros(len(members), bool)
    for _ in range(min(MOST_PICKS, len(members))):
        gain = (np.maximum(sim, best[None, :]) - best[None, :]).sum(1) * weight
        gain[taken] = -1
        pick = int(gain.argmax())
        order.append(pick)
        taken[pick] = True
        best = np.maximum(best, sim[pick])
    rest = sorted(np.flatnonzero(~taken), key=lambda i: -weight[i])
    return [members[i] for i in [*order, *rest]]


def diverse_order(fields: Sequence[FieldText]) -> list[str]:
    """All of `fields` ordered so the first few are different signals, not one concept at five horizons."""
    if len(fields) < 3:
        return [f.field for f in fields]
    x, _ = features(fields)
    coverage = np.array([f.coverage or 0.0 for f in fields], np.float32) + 1e-3
    return [fields[i].field for i in _picks(x, list(range(len(fields))), coverage)]


def similar(target: FieldText, pool: Sequence[FieldText], k: int = 10, *, tiers: bool = True,
            min_coverage: float = 0.0) -> list[tuple[str, str]]:
    """The fields that read closest to `target`, as ``(field, tier)``, nearest tier first and at most `k` per tier.

    Candidates are filtered to what BRAIN itself implies: same type, not a date or symbol, not the target, and with at
    least `min_coverage` of the universe."""
    ok = [f for f in pool if f.field != target.field and f.type == target.type and not technical(f.field)
          and (f.coverage or 0.0) >= min_coverage]
    if not ok:
        return []
    score = similarity_to(target, ok)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for tier in TIERS if tiers else ("market",):
        def in_tier(f: FieldText, tier: str = tier) -> bool:
            if tier == "dataset":
                return bool(target.dataset) and f.dataset == target.dataset
            if tier == "subcategory":
                return bool(target.subcategory) and f.subcategory == target.subcategory
            if tier == "category":
                return bool(target.category) and f.category == target.category
            return True
        taken = 0
        for f in sorted((f for f in ok if f.field not in seen and in_tier(f)), key=lambda f: -score[f.field]):
            out.append((f.field, tier))
            seen.add(f.field)
            taken += 1
            if taken >= k:
                break
    return out


# --- buckets: swap several fields of one dataset at once ---------------------------------------------------------------

def _neighbours(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    k = min(k, n - 1)
    if k < 1:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    to = np.empty((n, k), np.int64)
    weight = np.empty((n, k), np.float32)
    for start in range(0, n, 512):
        sim = x[start:start + 512] @ x.T
        sim[np.arange(len(sim)), np.arange(start, start + len(sim))] = -1
        near = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        to[start:start + 512] = near
        weight[start:start + 512] = np.maximum(np.take_along_axis(sim, near, 1), 0)
    frm = np.repeat(np.arange(n), k)
    return (np.concatenate([frm, to.ravel()]), np.concatenate([to.ravel(), frm]),
            np.concatenate([weight.ravel(), weight.ravel()]))


def _spread(edges: tuple[np.ndarray, np.ndarray, np.ndarray], own: np.ndarray) -> np.ndarray:
    """Zhou et al. 2004, "Learning with Local and Global Consistency": the contrast spread over a k-NN graph, so a family
    of fields stays together."""
    frm, to, weight = edges
    n = len(own)
    degree = np.bincount(frm, weights=weight, minlength=n)
    degree[degree == 0] = 1
    norm = weight / np.sqrt(degree[frm] * degree[to])
    found = own.copy()
    kept = (1 - SPREAD) * own
    for _ in range(50):
        moved = np.stack([np.bincount(to, found[frm, j] * norm, minlength=n) for j in range(own.shape[1])], axis=1)
        found = SPREAD * moved + kept
    return found


def split(fields: Sequence[FieldText], seeds: Sequence[str]) -> list[list[str]]:
    """A bucket per seed, in `seeds` order, of every other field in pick order. `fields` are one dataset's, of one type,
    the seeds among them."""
    index = {f.field: i for i, f in enumerate(fields)}
    at = [index[s] for s in seeds]
    coverage = np.array([f.coverage or 0.0 for f in fields], np.float32) + 1e-3
    x, words = features(fields)
    if len(seeds) == 1:
        members = [i for i in range(len(fields)) if i != at[0]]
        return [[fields[i].field for i in _picks(x, members, coverage)]]
    seed_rows = x[at]
    contrast = (seed_rows - seed_rows.mean(0, keepdims=True)) * words
    own = x @ contrast.T
    found = _spread(_neighbours(x, NEIGHBOURS), own)
    ranked = np.sort(own, axis=1)
    margin = ranked[:, -1] - ranked[:, -2]
    seeds_margin = float(margin[at].min())
    decisive = margin > DECISIVE * seeds_margin if seeds_margin > 0 else np.zeros(len(x), bool)
    bucket = np.where(decisive[:, None], own, found).argmax(1)
    bucket[at] = np.arange(len(seeds))
    out: list[list[str]] = []
    for b in range(len(seeds)):
        members = [i for i in np.flatnonzero(bucket == b).tolist() if i not in at]
        out.append([fields[i].field for i in _picks(x, members, coverage)])
    return out


# --- rewriting an expression -----------------------------------------------------------------------------------------

def swap_field(expr: str | Program, old: str, new: str) -> str:
    """`old` read as `new` everywhere it is read, so a field used twice stays one field. A new name that is an expression
    (a Fast D1 delta, say) is parsed and substituted."""
    from ..fastexpr import parse
    program = as_program(expr)
    into: Node = Ident(new) if new.isidentifier() else parse(new).expression

    def rewrite(node: Node) -> Node:
        return into if isinstance(node, Ident) and node.name == old else node

    return transform(program, rewrite).to_source()
