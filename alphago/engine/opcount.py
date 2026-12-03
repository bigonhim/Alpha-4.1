"""Counting the way BRAIN counts: operators, unique data fields, and the Power Pool / Genius shape rules.

Ported from Alpha Harness (`brain.platform`, `labs.fastexpr.operator_count`), which checked its rule against the stored
``operatorCount`` of 15,000 distinct expressions BRAIN had scored:

- every operator *call* counts, every infix ``+ - * / ^``, every comparison, every ``&& || !``, every ``?:`` and every
  minus sign in front of something that is not a number; repeats count each time;
- a negative number (``-1``) is a constant, not an operator;
- ``ts_backfill`` and ``group_backfill`` are left out of the Power Pool count (BRAIN's stored ``operatorCount`` has them);
- the grouping fields (``market sector industry subindustry country exchange currency split adjfactor``) are not data
  fields; every other field is, price and volume fields included.

Alpha-3.0 counted the backfills, which made it reject Power Pool shapes BRAIN accepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from ..fastexpr import Assign, Call, Ident, Program, as_program, walk
from ..fastexpr.metrics import _operator_name  # the one place that already knows what an operator node is

UNCOUNTED_OPERATORS = frozenset({"ts_backfill", "group_backfill"})
GROUPING_FIELDS = frozenset({"market", "sector", "industry", "subindustry", "country", "exchange", "currency",
                             "split", "adjfactor"})
POWER_POOL_MAX_OPERATORS = 8
POWER_POOL_MAX_FIELDS = 3
POWER_POOL_MIN_SHARPE = 1.0
#: Words that look like identifiers but name an option or a value, never a data field.
_NOT_DATA = frozenset({"true", "false", "nan", "gaussian", "uniform", "cauchy", "long", "short", "both", "zero",
                       "dollar2share", "share2dollar"})


@dataclass(frozen=True)
class Shape:
    operators: int
    unique_operators: frozenset[str]
    fields: frozenset[str]
    counted: tuple[str, ...] = field(default=())       # every counted operator, in reading order, repeats kept

    def power_pool_problems(self, max_operators: int = POWER_POOL_MAX_OPERATORS,
                            max_fields: int = POWER_POOL_MAX_FIELDS) -> list[str]:
        out = []
        if self.operators > max_operators:
            out.append(f"{self.operators} operators (limit {max_operators})")
        if len(self.fields) > max_fields:
            out.append(f"{len(self.fields)} data fields (limit {max_fields})")
        return out


def brain_op_count(expr: "str | Program") -> int | None:
    """The operator count as BRAIN stores it (`operatorCount`), or None for code that cannot be read. This is what is kept on
    every alpha and candidate, so Genius, Power Pool, the AQP score and the UI all count the same way."""
    try:
        return shape_of(expr).operators
    except Exception:
        return None


def shape_of(expr: str | Program, known_fields: Iterable[str] | None = None) -> Shape:
    """Operator and field count of an expression, as Power Pool and the Genius tie-breakers count them.

    ``known_fields`` (the dataset's field ids) is optional: with it an identifier counts as a data field only when it is
    one; without it, every identifier that is not a variable, a grouping field or an option word counts."""
    program = as_program(expr)
    variables = {s.name for s in program.statements if isinstance(s, Assign)}
    known = set(known_fields) if known_fields is not None else None
    counted: list[str] = []
    fields: set[str] = set()
    for stmt in program.statements:
        root = stmt.value if isinstance(stmt, Assign) else stmt
        keyword_values = {id(v) for n in walk(root) if isinstance(n, Call) for _, v in n.kwargs}
        for node in walk(root):
            name = _operator_name(node)
            if name is not None and name not in UNCOUNTED_OPERATORS:
                counted.append(name)
            if isinstance(node, Ident) and id(node) not in keyword_values:
                n = node.name
                if n in variables or n in GROUPING_FIELDS or n.lower() in _NOT_DATA:
                    continue
                if known is None or n in known:
                    fields.add(n)
    return Shape(len(counted), frozenset(counted), frozenset(fields), tuple(counted))


def count_operators(expr: str | Program) -> int:
    return shape_of(expr).operators


def power_pool_ok(expr: str | Program, known_fields: Iterable[str] | None = None) -> bool:
    try:
        return not shape_of(expr, known_fields).power_pool_problems()
    except Exception:
        return False


def uses_dataset(expr: str | Program, dataset_fields: Iterable[str]) -> bool:
    """Power Pool wants at least one field from the dataset being worked."""
    return bool(shape_of(expr).fields & set(dataset_fields))


def describe(expr: str | Program) -> str:
    """One line for a critique prompt or a log: ``3 operators (rank, -, ts_delta), 1 field (close)``."""
    s = shape_of(expr)
    ops = ", ".join(dict.fromkeys(s.counted)) or "none"
    return f"{s.operators} operators ({ops}); {len(s.fields)} data field(s): {', '.join(sorted(s.fields)) or 'none'}"
