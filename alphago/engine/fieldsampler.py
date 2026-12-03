"""Fields Sampler: one working alpha re-run with each of its data fields swapped for others.

Ported from Alpha Harness (`tools/fields_sampler.py`). One field changes at a time and everything else (the expression's shape and
the alpha's own settings) holds, so a search that would pair every field with every other is a line through each field instead.

- **Similar**: the fields whose id and description read closest to the one being swapped: the nearest few from its dataset, then
  its subcategory, its category, and the whole market (`engine.fieldswap`).
- **Buckets**: for an alpha that reads two or more fields of one dataset, every other field of the dataset goes in the bucket of the
  seed it is most like, and the seeds are swapped together, one from each bucket's top picks. Held one at a time, the parts would
  still add the same information.

A variant that does well becomes a seed itself and is swapped in turn, so a good swap is followed by the next one until the budget
is spent. Only what BRAIN implies is filtered: the field must exist in the alpha's market, be of the same type, and not be a date
or a symbol identifier.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from typing import Iterable, Sequence

from ..fastexpr import parse
from .fieldswap import FieldText, similar, split, swap_field, technical
from .opcount import GROUPING_FIELDS

PER_FIELD = 6               # nearest alternatives tried for each swapped field
PER_BUCKET = 4              # top picks of each bucket combined together
MIN_COVERAGE = 0.3


@dataclass(frozen=True, slots=True)
class Variant:
    expression: str
    detail: str
    swapped: tuple[tuple[str, str], ...]          # (old, new)


def fields_in(expression: str, known: Iterable[str]) -> list[str]:
    """The data fields an expression reads that exist in the market's catalogue, in reading order."""
    from ..fastexpr import Ident, walk
    have = set(known)
    out: list[str] = []
    for node in walk(parse(expression)):
        if isinstance(node, Ident) and node.name in have and node.name not in GROUPING_FIELDS and node.name not in out:
            out.append(node.name)
    return out


def variants(expression: str, pool: Sequence[FieldText], *, per_field: int = PER_FIELD, per_bucket: int = PER_BUCKET,
             buckets: bool = True, min_coverage: float = MIN_COVERAGE, exclude: Iterable[str] = ()) -> list[Variant]:
    """Every swap of the expression, nearest first, without repeats. `pool` is the market's fields."""
    by_id = {f.field: f for f in pool}
    used = fields_in(expression, by_id)
    skip = set(exclude)
    out: list[Variant] = []
    seen: set[str] = {"".join(expression.split())}

    def add(expr: str, detail: str, swapped: tuple[tuple[str, str], ...]) -> None:
        key = "".join(expr.split())
        if key not in seen:
            seen.add(key)
            out.append(Variant(expr, detail, swapped))

    for old in used:
        target = by_id[old]
        if technical(old):
            continue
        for new, tier in similar(target, pool, k=per_field, min_coverage=min_coverage):
            if new in skip or new in used:
                continue
            add(swap_field(expression, old, new), f"{old} → {new} (same {tier})", ((old, new),))
    if buckets:
        by_dataset: dict[str, list[str]] = defaultdict(list)
        for f in used:
            by_dataset[by_id[f].dataset].append(f)
        for dataset, seeds in by_dataset.items():
            if len(seeds) < 2 or not dataset:
                continue
            members = [f for f in pool if f.dataset == dataset and f.type == by_id[seeds[0]].type
                       and (f.coverage or 0.0) >= min_coverage and not technical(f.field)]
            if len({f.type for f in (by_id[s] for s in seeds)}) != 1 or len(members) <= len(seeds):
                continue
            parts = split(members, seeds)
            picks = [[x for x in part if x not in skip][:per_bucket] for part in parts]
            if any(not p for p in picks):
                continue
            for combo in product(*picks):
                if len(set(combo)) != len(combo):
                    continue
                expr = expression
                for old, new in zip(seeds, combo):
                    expr = swap_field(expr, old, new)
                add(expr, f"{', '.join(seeds)} → {', '.join(combo)} (bucketed in {dataset})", tuple(zip(seeds, combo)))
    return out
