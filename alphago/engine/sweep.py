"""Settings Sweep: run one proven expression everywhere BRAIN will accept it.

Ported from Alpha Harness (`tools/settings_sampler.py`). Alpha-3.0's simulation matrix varies settings inside one market; this
moves a working alpha across markets. The expression is held exactly as it is. What varies is the market (region, delay,
universe), the neutralization and the maxTrade / maxPosition pair, and optionally the decay. A market only counts when every
field the expression reads (grouping fields included) is synced there, so a two-field alpha is judged on the intersection.

Rules taken from BRAIN:
- Max Trade and Max Position cannot both be ON ("cannot both be set to On simultaneously"): a market offers three pairs where
  Max Position exists and two where it does not.
- NONE neutralization with neither constraint carries the market's own direction, so it is skipped unless asked for.
- Truncation: the Truncation Agent's value per market, or the source alpha's own.
- A multi-simulation carries children of one region and delay, so requests are shuffled whole batches at a time: each batch
  stays in one market, the order the batches go out is random, and short tails go last.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Iterable, Sequence

from sqlalchemy import select

from ..brain import brain
from ..brain.simulations import normalize_settings
from ..db import db
from ..db.models import DataField
from .opcount import GROUPING_FIELDS
from .simulator import CandidateSpec
from .truncation import truncation_for

BATCH = 10                      # children BRAIN accepts in one multi-simulation
NO_NEUTRALIZATION = "NONE"
MIN_COVERAGE = 0.0


def pairs_for(position_ok: bool) -> list[tuple[str, str]]:
    """The (maxTrade, maxPosition) pairs BRAIN accepts."""
    positions = ["OFF", "ON"] if position_ok else ["OFF"]
    return [(t, p) for t in ("OFF", "ON") for p in positions if not (t == "ON" and p == "ON")]


def market_neutral(neutralization: str, trade: str, position: str) -> bool:
    """Whether this combination holds the book against the market at all."""
    return neutralization != NO_NEUTRALIZATION or trade == "ON" or position == "ON"


def takes_max_position(region: str) -> bool:
    try:
        return bool(brain.options.choices("maxPosition", region))
    except Exception:
        return False


@dataclass
class Market:
    region: str
    delay: int
    universe: str
    coverage: float
    neutralizations: list[str]
    pairs: list[tuple[str, str]]
    truncation: float

    @property
    def key(self) -> tuple[str, int, str]:
        return self.region, self.delay, self.universe

    @property
    def combinations(self) -> int:
        return len(self.neutralizations) * len(self.pairs)


@dataclass
class SweepPlan:
    expression: str
    fields: list[str]
    source: dict[str, Any]
    markets: list[Market] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(m.combinations for m in self.markets)


def fields_read(expression: str) -> tuple[list[str], list[str]]:
    """(data fields, every field read including grouping ones)."""
    from ..fastexpr import Ident, parse, walk
    names: list[str] = []
    program = parse(expression)
    assigned = {getattr(s, "name", None) for s in program.statements}
    for node in walk(program):
        if isinstance(node, Ident) and node.name not in assigned and node.name not in names:
            names.append(node.name)
    placed = [n for n in names if n not in ("true", "false")]
    return [n for n in placed if n not in GROUPING_FIELDS], placed


async def plan(expression: str, source_settings: dict[str, Any] | None = None, *, min_coverage: float = MIN_COVERAGE,
               truncation_agent: bool = True) -> SweepPlan:
    """Every market where all of the expression's fields are synced, with what each can be asked."""
    source = normalize_settings(source_settings or {})
    try:
        data, placed = fields_read(expression)
    except Exception as exc:
        return SweepPlan(expression, [], source, problems=[f"The expression could not be parsed: {exc}"])
    out = SweepPlan(expression, data, source)
    if not data:
        out.problems.append("The expression reads no data field, so there is nothing to place.")
        return out
    held: dict[tuple[str, int, str], float] | None = None
    async with db.session() as s:
        for name in placed:
            rows = (await s.execute(select(DataField.region, DataField.delay, DataField.universe, DataField.coverage)
                                    .where(DataField.id == name))).all()
            here = {(r, int(d), u): float(c or 0.0) for r, d, u, c in rows}
            if not here and name in {"close", "open", "high", "low", "volume", "returns", "vwap", "cap", "adv20"}:
                continue                                    # price/volume basics are in every market
            if not here:
                out.problems.append(f"{name} is not synced in any market. Sync from BRAIN first.")
                return out
            held = here if held is None else {k: min(v, here[k]) for k, v in held.items() if k in here}
    if not held:
        out.problems.append(f"No synced market holds all of {', '.join(placed)} together.")
        return out
    opts = brain.options
    for (region, delay, universe), cov in sorted(held.items()):
        if cov < min_coverage:
            continue
        out.markets.append(Market(
            region, delay, universe, cov, list(opts.neutralizations(region)), pairs_for(takes_max_position(region)),
            truncation_for(region, delay, universe) if truncation_agent else float(source["truncation"])))
    out.markets.sort(key=lambda m: (-m.combinations, m.region, m.delay, m.universe))
    return out


def expand(sweep: SweepPlan, *, chosen: Iterable[tuple[str, int, str]] = (), neutralizations: Iterable[str] = (),
           pairs: Iterable[tuple[str, str]] = (), decays: Sequence[int] = (), market_neutral_only: bool = True,
           holdout: str | None = None, rng: random.Random | None = None, limit: int | None = None) -> list[CandidateSpec]:
    """Every simulation the selection asks for, ordered so each batch of ten stays in one market and the batches are
    shuffled. An empty selection means every offered value."""
    chosen, neutralizations, pairs = set(chosen), set(neutralizations), set(pairs)
    swept = sorted(set(decays)) or [int(sweep.source.get("decay") or 0)]
    groups: dict[tuple[str, int], list[CandidateSpec]] = {}
    for m in sweep.markets:
        if chosen and m.key not in chosen:
            continue
        legal_pairs = [p for p in m.pairs if not pairs or p in pairs]
        legal_neut = [n for n in m.neutralizations if not neutralizations or n in neutralizations]
        for neut, (trade, position), decay in product(legal_neut, legal_pairs, swept):
            if market_neutral_only and not market_neutral(neut, trade, position):
                continue
            st = {**sweep.source, "region": m.region, "delay": m.delay, "universe": m.universe, "neutralization": neut,
                  "decay": decay, "truncation": m.truncation, "maxTrade": trade}
            if position == "ON" or takes_max_position(m.region):
                st["maxPosition"] = position
            if holdout:
                st["testPeriod"] = holdout
            groups.setdefault((m.region, m.delay), []).append(CandidateSpec(
                expression=sweep.expression, settings=normalize_settings(st), origin="sweep",
                hypothesis=f"Settings sweep: {m.region} D{m.delay} {m.universe}, {neut}, trade {trade}, position {position}"
                           + (f", decay {decay}" if len(swept) > 1 else ""),
                rationale={"sweep": {"market": list(m.key), "neutralization": neut, "maxTrade": trade,
                                     "maxPosition": position, "decay": decay}}))
    full: list[list[CandidateSpec]] = []
    tails: list[list[CandidateSpec]] = []
    for members in groups.values():
        for i in range(0, len(members), BATCH):
            chunk = members[i:i + BATCH]
            (full if len(chunk) == BATCH else tails).append(chunk)
    rng = rng or random.Random()
    rng.shuffle(full)
    rng.shuffle(tails)
    ordered = [spec for chunk in (*full, *tails) for spec in chunk]
    return ordered[:limit] if limit else ordered
