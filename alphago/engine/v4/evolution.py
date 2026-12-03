"""Evolution Lab (AlphaGo 4.0, Part 8): a multi-objective (Pareto) view of the library and frontier-led breeding.

Objectives (all from BRAIN's own simulation results stored on each alpha — nothing estimated is shown as measured):
    maximise  Sharpe, Fitness
    minimise  turnover, operator count, self-correlation (BRAIN's check value when present, else the local PnL
              estimate, flagged as an estimate; unknown stays unknown and does not count for or against)

`frontier()` returns the non-dominated alphas (rank 1) and the next ranks. `breed()` asks the unified pipeline for
mutation / crossover / evolution offspring; the generators pick parents from the strong part of your library, so the
frontier is what they draw from. Offspring wait for your approval unless you ask to queue them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from ...db import db
from ...db.models import Alpha

OBJECTIVES = {"sharpe": "max", "fitness": "max", "turnover": "min", "ops": "min", "corr": "min"}


@dataclass
class Point:
    alpha_id: str
    values: dict[str, float | None]
    corr_source: str | None        # "BRAIN" | "estimate" | None
    verdict: str | None
    code: str | None
    rank: int = 0


def dominates(a: dict[str, float | None], b: dict[str, float | None], objectives: dict[str, str] = OBJECTIVES) -> bool:
    """a dominates b: at least as good on every objective both know, strictly better on one. Unknowns are skipped,
    and two points with no objective in common do not dominate each other."""
    better = False
    shared = 0
    for k, sense in objectives.items():
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            continue
        shared += 1
        if sense == "max":
            if x < y:
                return False
            better |= x > y
        else:
            if x > y:
                return False
            better |= x < y
    return shared > 0 and better


def pareto_ranks(points: list[Point], objectives: dict[str, str] = OBJECTIVES) -> list[Point]:
    """Non-dominated sorting: rank 1 is the frontier, rank 2 the frontier once rank 1 is removed, and so on."""
    remaining = list(points)
    rank = 1
    while remaining:
        front = [p for p in remaining
                 if not any(dominates(q.values, p.values, objectives) for q in remaining if q is not p)]
        if not front:                       # cannot happen for a strict partial order, but never loop forever
            front = remaining
        for p in front:
            p.rank = rank
        remaining = [p for p in remaining if p not in front]
        rank += 1
    return points


def _ops(code: str | None) -> float | None:
    if not code:
        return None
    try:
        from ..opcount import brain_op_count
        return float(brain_op_count(code))
    except Exception:  # noqa: BLE001 - unparsable code has no operator count
        return None


async def frontier(region: str, delay: int, *, limit: int = 600, objectives: list[str] | None = None,
                   include_weak: bool = False) -> list[Point]:
    q = (select(Alpha).where(Alpha.region == region, Alpha.delay == delay, Alpha.type == "REGULAR",
                             Alpha.sharpe.is_not(None)).order_by(Alpha.updated_at.desc()).limit(limit))
    if not include_weak:
        q = q.where(Alpha.verdict.in_(["promising", "strong", "ready", "submitted"]))
    async with db.session() as s:
        rows = list(await s.scalars(q))
    pts = []
    for a in rows:
        corr, src = (a.self_corr, "BRAIN") if a.self_corr is not None else (
            (a.est_self_corr, "estimate") if a.est_self_corr is not None else (None, None))
        pts.append(Point(a.id, {"sharpe": a.sharpe, "fitness": a.fitness, "turnover": a.turnover,
                                "ops": _ops(a.code), "corr": corr}, src, a.verdict, a.code))
    objs = {k: OBJECTIVES[k] for k in (objectives or OBJECTIVES) if k in OBJECTIVES}
    return sorted(pareto_ranks(pts, objs), key=lambda p: (p.rank, -(p.values.get("sharpe") or 0)))


async def breed(scope: dict[str, Any], *, n: int = 12, arms: list[str] | None = None, enqueue: bool = False,
                dataset_id: str | None = None) -> dict[str, Any]:
    from .pipeline import run_pipeline
    arms = arms or ["mutation", "crossover", "evolution"]
    return await run_pipeline(scope, n=n, move="RECOMBINE", arms=arms, dataset_id=dataset_id, enqueue=enqueue,
                              actor="user")
