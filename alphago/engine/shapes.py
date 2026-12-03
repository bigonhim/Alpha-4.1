"""Shape Lab: first- and second-degree alphas written from the account's own operators, searched adaptively.

Ported from Alpha Harness (`labs/search.py`). Every field is cleaned with `ts_backfill` first (carried as long as its category
needs: a quarterly field 63 days, an option field 5) and a VECTOR field is reduced by a vector operator. On that base `B` the lab
writes six shapes:

    cs(B)    ts(B, d)    group(B, g)    cs(ts(B, d))    ts(ts(B, d), d)    group(ts(B, d), g)

Operators are sorted into the slots by their catalogue signature, so only what this account can actually run is used. The
space is conditional (a lookback exists only where a time-series operator does), so it is sampled one named slot at a time.
The first pass gives every field one trial; after that each slot's choices are drawn by Thompson sampling on the scores they
earned, so the search concentrates on what works while still trying the rest. (Alpha Harness uses Optuna's TPE here; this
keeps the same behaviour without the dependency.)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..fastexpr import Catalog

LOOKBACKS = (5, 21, 63, 126, 252)                       # a week, a month, a quarter, half a year, a year
GROUPS = ("market", "sector", "industry", "subindustry")
DECAYS = (0, 3, 5, 7, 10)
NEUTRALIZATIONS = ("MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY")
FAMILIES = ("cs", "ts", "group", "cs_ts", "ts_ts", "group_ts")
BACKFILL = 21
EXPLORE = 0.08                                          # share of draws that ignore what has scored
SCORE_FLOOR, SCORE_CEIL = -1.0, 4.0                    # a failed simulation must not drown a slot's estimate
# what the cleaning needs: cleaning operators and ones whose inputs do not fit a one-field shape
EXCLUDED = frozenset({"ts_backfill", "group_backfill", "ts_count_nans", "ts_step", "hump", "days_from_last_change",
                      "kth_element", "ts_corr", "ts_covariance", "ts_regression", "trade_when", "vector_neut",
                      "regression_neut", "vector_proj", "regression_proj", "vec_choose", "group_cartesian_product"})
NEEDS = {"cs": ("cs",), "ts": ("ts",), "group": ("group",), "cs_ts": ("cs", "ts"), "ts_ts": ("ts",),
         "group_ts": ("group", "ts")}


@dataclass(frozen=True, slots=True)
class Slots:
    cs: tuple[str, ...]
    ts: tuple[str, ...]
    group: tuple[str, ...]
    vector: tuple[str, ...]


def slots_of(catalog: Catalog) -> Slots:
    """Operators that fit each slot, by signature: one expression for cross-sectional, ``(x, d)`` for time-series,
    ``(x, group)`` for group, one vector for vector operators, and nothing else required."""
    out: dict[str, list[str]] = {"cs": [], "ts": [], "group": [], "vector": []}
    for name, spec in sorted(catalog.operators.items()):
        if name in EXCLUDED or not spec.available or spec.permissive or any(a.required for a in spec.keywords):
            continue
        kinds = tuple(a.kind for a in spec.positional if a.required)
        if spec.variadic or len(kinds) != len(spec.positional):
            continue
        if spec.category == "Cross Sectional" and kinds == ("expr",):
            out["cs"].append(name)
        elif spec.category == "Time Series" and kinds == ("expr", "int"):
            out["ts"].append(name)
        elif spec.category == "Group" and kinds == ("expr", "group"):
            out["group"].append(name)
        elif spec.category == "Vector" and kinds == ("vector",) and name.startswith("vec_"):
            out["vector"].append(name)
    return Slots(**{k: tuple(v) for k, v in out.items()})


def families(slots: Slots) -> tuple[str, ...]:
    has = {"cs": bool(slots.cs), "ts": bool(slots.ts), "group": bool(slots.group)}
    return tuple(f for f in FAMILIES if all(has[n] for n in NEEDS[f]))


def base(field_id: str, vector_op: str | None = None, backfill: int = BACKFILL) -> str:
    inner = f"{vector_op}({field_id})" if vector_op else field_id
    return f"ts_backfill({inner}, {backfill})"


def render(params: Mapping[str, Any], backfill: int = BACKFILL) -> str:
    """The expression for one point of the search."""
    b = base(params["field"], params.get("vector_op"), backfill)
    match params["family"]:
        case "cs":
            return f"{params['cs']}({b})"
        case "ts":
            return f"{params['ts']}({b}, {params['d']})"
        case "group":
            return f"{params['group_op']}({b}, {params['group']})"
        case "cs_ts":
            return f"{params['cs']}({params['ts']}({b}, {params['d']}))"
        case "ts_ts":
            return f"{params['ts_outer']}({params['ts']}({b}, {params['d']}), {params['d_outer']})"
        case "group_ts":
            return f"{params['group_op']}({params['ts']}({b}, {params['d']}), {params['group']})"
    raise ValueError(f"Unknown shape {params['family']!r}")


@dataclass
class Space:
    fields: dict[str, str]                               # field id -> MATRIX | VECTOR
    slots: Slots
    lookbacks: Sequence[int] = LOOKBACKS
    groups: Sequence[str] = GROUPS
    neutralizations: Sequence[str] = ("SUBINDUSTRY",)
    decays: Sequence[int] = (0,)
    backfill: Mapping[str, int] = field(default_factory=dict)      # per field; BACKFILL where absent

    @property
    def families(self) -> tuple[str, ...]:
        return families(self.slots)

    def expression(self, params: Mapping[str, Any]) -> str:
        return render(params, self.backfill.get(params["field"], BACKFILL))


class Sampler:
    """Adaptive, slot by slot. `ask` draws a point; `tell` hands back the score it earned.

    Each slot (family, field, an operator, a lookback, a group, neutralization, decay) keeps a count and a mean per choice.
    A draw samples each choice's mean from a normal centred on it (wider for a choice tried rarely) and takes the best, so a
    slot concentrates on what scored and still revisits what is under-tried."""

    def __init__(self, space: Space, rng: random.Random | None = None) -> None:
        self.space = space
        self.rng = rng or random.Random()
        self.stats: dict[str, dict[str, list[float]]] = {}       # slot -> choice -> [n, sum]
        self.pending = list(space.fields)                        # the first pass: every field once
        self.rng.shuffle(self.pending)
        self.total = [0, 0.0]

    # -- one slot
    def _pick(self, slot: str, choices: Sequence[Any]) -> Any:
        if len(choices) == 1:
            return choices[0]
        table = self.stats.get(slot, {})
        if self.total[0] < 3 or self.rng.random() < EXPLORE:
            return self.rng.choice(list(choices))
        prior = self.total[1] / max(1, self.total[0])
        best, best_draw = choices[0], -math.inf
        for c in choices:
            n, s = table.get(str(c), (0, 0.0))
            mean = (s + prior) / (n + 1)
            draw = self.rng.gauss(mean, 1.0 / math.sqrt(n + 1))
            if draw > best_draw:
                best, best_draw = c, draw
        return best

    def ask(self) -> dict[str, Any]:
        sp, sl = self.space, self.space.slots
        fid = self.pending.pop() if self.pending else self._pick("field", list(sp.fields))
        params: dict[str, Any] = {"field": fid}
        if sp.fields[fid] == "VECTOR":
            if not sl.vector:
                return self.ask() if self.pending or len(sp.fields) > 1 else {}
            params["vector_op"] = self._pick("vector_op", sl.vector)
        fam = self._pick("family", sp.families)
        params["family"] = fam
        if fam in ("cs", "cs_ts"):
            params["cs"] = self._pick("cs", sl.cs)
        if fam in ("ts", "cs_ts", "ts_ts", "group_ts"):
            params["ts"] = self._pick("ts", sl.ts)
            params["d"] = self._pick("d", sp.lookbacks)
        if fam == "ts_ts":
            params["ts_outer"] = self._pick("ts_outer", sl.ts)
            params["d_outer"] = self._pick("d_outer", sp.lookbacks)
        if fam in ("group", "group_ts"):
            params["group_op"] = self._pick("group_op", sl.group)
            params["group"] = self._pick("group", sp.groups)
        params["neutralization"] = self._pick("neutralization", sp.neutralizations)
        params["decay"] = self._pick("decay", sp.decays)
        return params

    def tell(self, params: Mapping[str, Any], score: float | None) -> None:
        if score is None or not math.isfinite(score):
            return
        score = max(SCORE_FLOOR, min(SCORE_CEIL, score))
        self.total[0] += 1
        self.total[1] += score
        for slot, choice in params.items():
            row = self.stats.setdefault(slot, {}).setdefault(str(choice), [0, 0.0])
            row[0] += 1
            row[1] += score

    def best(self, slot: str, k: int = 3) -> list[tuple[str, float, int]]:
        """What a slot has learned: ``(choice, mean score, trials)``, best first."""
        rows = [(c, s / n, int(n)) for c, (n, s) in self.stats.get(slot, {}).items() if n]
        return sorted(rows, key=lambda r: -r[1])[:k]
