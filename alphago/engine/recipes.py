"""Correlation Breaker recipes: re-shape a submittable alpha that BRAIN says is already in the pool.

Ported from Alpha Harness (`tools/correlation_breaker.py`). Alpha-3.0's decorrelation had two real moves (regress on the
colliding alpha, swap fields) plus generic rewrites that, as its own docs admit, "rarely lower a PnL correlation".

Failing ``PROD_CORRELATION`` / ``SELF_CORRELATION`` means the daily PnL is Pearson-correlated at 0.70 or more with an alpha
already in production and this one's Sharpe is not 10% above it. The signal is sound; it is the *exposure* that is shared.
So the settings are never touched and only the expression changes, by what the platform's own guidance says works:

    keep the residual the crowded drivers do not explain  → resid_returns, resid_size
    orthogonalize against them                             → neut_momentum, neut_size, neut_both
    trade the innovation rather than the level             → fast_innovation
    trade on catalysts rather than every day               → event_gate
    neutralize inside finer, less-used clusters            → cluster_country, cluster_zscore, cluster_volatility,
                                                              group_top, group_exclusive (the market's own groupings)

and never from adding noise, which BRAIN forbids outright and which decays out of sample anyway. Reshapes (`signed_power`, a
Cauchy `quantile`, a volume multiplier) are deliberately absent: they move the weights, not the directional bets a PnL
correlation is made of.

Every recipe binds the original expression to one name, ``alpha``, and wraps that. The binding is appended after the
reader's own statements, so it cannot disturb them. A re-shape adds operators and data fields, so each recipe is counted the
way Power Pool counts and says when it would cross the pool's limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from ..fastexpr import Assign, parse
from .opcount import POWER_POOL_MAX_FIELDS, POWER_POOL_MAX_OPERATORS, shape_of

ALPHA = "alpha"
MULTI_COUNTRY_REGIONS = frozenset({"GLB", "EUR", "ASI", "AMR", "ALL"})


@dataclass(frozen=True, slots=True)
class Recipe:
    id: str
    name: str
    why: str
    setup: tuple[str, ...]
    tail: str
    operators: tuple[str, ...]
    fields: tuple[str, ...] = ()
    caution: str = ""
    regions: frozenset[str] = frozenset()      # empty = every region


@dataclass(frozen=True, slots=True)
class Compressed:
    prelude: tuple[str, ...]
    binding: str

    def program(self, tail: str, extra: Iterable[str] = ()) -> str:
        lines = [*self.prelude]
        if self.binding:
            lines.append(self.binding)
        lines.extend(extra)
        lines.append(tail)
        return "; ".join(lines)


def compress(expression: str) -> Compressed:
    """Reduce an expression to its statements plus a single name holding its value.

    ``rank(close)`` becomes ``alpha = rank(close)``. A multi-statement program keeps every statement and gains one more. A
    program whose last statement already assigns a name is bound from that name, so nothing is computed twice."""
    program = parse(expression)
    statements = program.statements
    if not statements:
        raise ValueError("The expression is empty.")
    last = statements[-1]
    if isinstance(last, Assign):
        prelude = tuple(s.to_source() for s in statements)
        return Compressed(prelude, "" if last.name == ALPHA else f"{ALPHA} = {last.name}")
    prelude = tuple(s.to_source() for s in statements[:-1])
    return Compressed(prelude, f"{ALPHA} = {last.to_source()}")


RECIPES: tuple[Recipe, ...] = (
    Recipe("resid_returns", "Keep what returns do not explain",
           "Regresses the signal on each instrument's own daily returns over a quarter and keeps only the residual. What the "
           "pool shares is often the part of a signal that is just price reaction; this takes it out one instrument at a time.",
           (), f"ts_regression({ALPHA}, returns, 63, rettype=0)", ("ts_regression",), ("returns",),
           "A residual moves more day to day than the signal it came from: watch turnover."),
    Recipe("resid_size", "Keep what size does not explain",
           "Regresses the signal on the instrument's log market cap over a year and keeps the residual: how the signal drifts "
           "with each company's own size, taken out over time rather than across the market on one day.",
           (), f"ts_regression({ALPHA}, log(cap), 252, rettype=0)", ("ts_regression", "log"), ("cap",)),
    Recipe("neut_momentum", "Orthogonalize against short-term momentum",
           "Forces the daily exposure to five-day price momentum to zero. Fundamental and analyst signals often ride momentum "
           "without meaning to.",
           (), f"vector_neut({ALPHA}, ts_delta(close, 5))", ("vector_neut", "ts_delta"), ("close",)),
    Recipe("neut_size", "Orthogonalize against size",
           "Projects out market capitalisation, the single most shared exposure in the pool. What is left is the part of the "
           "signal that is not a size bet.",
           (), f"vector_neut({ALPHA}, log(cap))", ("vector_neut", "log"), ("cap",)),
    Recipe("neut_both", "Orthogonalize against size and momentum, then decay",
           "Both crowded vectors projected out in turn, then smoothed. The decay settles the turnover that orthogonalizing "
           "stirs up.",
           (f"no_size = vector_neut({ALPHA}, log(cap))", "orthogonal = vector_neut(no_size, ts_delta(close, 5))"),
           "ts_decay_linear(orthogonal, 3)", ("vector_neut", "log", "ts_delta", "ts_decay_linear"), ("cap", "close"),
           "Orthogonalizing lifts turnover; the decay is what keeps it inside the limit."),
    Recipe("fast_innovation", "Trade the innovation, not the level",
           "Subtracts the signal's own twenty-day mean, leaving the part that is new. The pool is full of models trading the "
           "level of the same quantity.",
           (), f"ts_av_diff({ALPHA}, 20)", ("ts_av_diff",)),
    Recipe("event_gate", "Trade only on volume catalysts",
           "Holds its weights between catalysts instead of re-ranking every day. A PnL that moves on event days cannot track a "
           "continuously rebalanced model.",
           ("catalyst = volume > 1.25 * adv20",), f"trade_when(catalyst, {ALPHA}, -1)", ("trade_when",),
           ("volume", "adv20"),
           "Gating cuts turnover, which must stay above the 1% floor, and a quiet day leaves few instruments carrying the "
           "book: watch the weight test."),
    Recipe("cluster_country", "Neutralize inside country and industry",
           "Across many countries, industry neutralization alone leaves each country's own market move in the book. BRAIN's "
           "documented double neutralization removes both.",
           ("cluster = densify(group_cartesian_product(industry, country))",), f"group_neutralize({ALPHA}, cluster)",
           ("densify", "group_cartesian_product", "group_neutralize"), ("industry", "country"), "", MULTI_COUNTRY_REGIONS),
    Recipe("cluster_zscore", "Normalize inside sector and size clusters",
           "Scores each instrument against peers of the same sector and size band rather than against the whole market. The "
           "pool almost always neutralizes on sector alone.",
           ('cap_bucket = bucket(rank(cap), buckets="0.33, 0.66")', "cluster = densify(group_cartesian_product(sector, cap_bucket))"),
           f"group_zscore({ALPHA}, cluster)", ("bucket", "rank", "densify", "group_cartesian_product", "group_zscore"),
           ("cap", "sector"),
           "Three coarse bands on sector, not subindustry: finer clusters leave too few instruments in a bucket and fail the "
           "weight test."),
    Recipe("cluster_volatility", "Neutralize inside sector and volatility clusters",
           "Compares each instrument only with peers of the same sector and volatility band. The pool competes in the same "
           "static sector buckets; a volatility band cuts the cross-section along a line they do not.",
           ('vol_bucket = bucket(rank(ts_std_dev(returns, 63)), buckets="0.33, 0.66")',
            "cluster = densify(group_cartesian_product(sector, vol_bucket))"),
           f"group_neutralize({ALPHA}, cluster)",
           ("bucket", "rank", "ts_std_dev", "densify", "group_cartesian_product", "group_neutralize"),
           ("returns", "sector"), "Three bands for the same reason as the size clusters: finer ones starve buckets."),
)
BY_ID = {r.id: r for r in RECIPES}


def group_recipes(top: str | None, exclusive: str | None, region: str) -> list[Recipe]:
    """Neutralization inside this market's own groupings, alone and paired with sector.

    Paired through ``group_cartesian_product``, never two ``group_neutralize`` in turn: BRAIN's double-neutralization
    article shows the second undoing part of the first."""
    out: list[Recipe] = []
    seen: set[str] = set()
    for key, field in (("group_top", top), ("group_exclusive", exclusive)):
        if not field or field in seen:
            continue
        seen.add(field)
        out.append(Recipe(key, f"Neutralize inside {field}",
                          f"Compares each instrument only with peers in {field}, a grouping most of the pool does not use. "
                          "The pool mostly neutralizes on sector and industry, so peers drawn by another rule move the book "
                          "along a line it does not share.",
                          (), f"group_neutralize({ALPHA}, densify({field}))", ("group_neutralize", "densify"), (field,)))
        out.append(Recipe(f"{key}_sector", f"Neutralize inside sector and {field}",
                          f"Neutralizes inside every pair of sector and {field} at once, the double neutralization BRAIN "
                          "suggests where country and industry are one market.",
                          (f"cluster = densify(group_cartesian_product(sector, {field}))",),
                          f"group_neutralize({ALPHA}, cluster)", ("densify", "group_cartesian_product", "group_neutralize"),
                          ("sector", field),
                          f"If {field} already sits inside sectors the pair is {field} again, and this repeats the one above."))
    return out


def applicable(recipe: Recipe, region: str, has_field: Callable[[str], bool] | None = None) -> str | None:
    """Why a recipe cannot be built in this market, or ``None``."""
    if recipe.regions and region.upper() not in recipe.regions:
        return f"only meaningful in {', '.join(sorted(recipe.regions))}"
    if has_field is not None:
        for f in recipe.fields:
            if not has_field(f):
                return f"{f} is not in this market"
    return None


def build(recipe: Recipe, expression: str) -> str:
    """The recipe applied to an expression: its statements, the binding, the recipe's setup, then its tail."""
    return compress(expression).program(recipe.tail, recipe.setup)


def power_pool_note(before: str, after: str) -> str:
    """What a re-shape costs a Power Pool alpha, said before it is run: '' when the shape still fits."""
    a, b = shape_of(before), shape_of(after)
    if a.power_pool_problems():
        return ""                                  # it was never a Power Pool shape
    problems = b.power_pool_problems(POWER_POOL_MAX_OPERATORS, POWER_POOL_MAX_FIELDS)
    return ("leaves Power Pool shape: " + "; ".join(problems)) if problems else ""


def variants(expression: str, region: str, has_field: Callable[[str], bool] | None = None,
             extra: Iterable[Recipe] = (), only: Iterable[str] | None = None) -> list[tuple[Recipe, str]]:
    """Every recipe that applies in this market, built for this expression, in the research's order."""
    want = set(only) if only is not None else None
    out: list[tuple[Recipe, str]] = []
    for r in [*RECIPES, *extra]:
        if want is not None and r.id not in want:
            continue
        if applicable(r, region, has_field) is not None:
            continue
        try:
            out.append((r, build(r, expression)))
        except Exception:
            continue
    return out
