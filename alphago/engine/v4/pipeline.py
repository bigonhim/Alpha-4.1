"""The one research pipeline (AlphaGo 4.0, Part 1).

    allocate (bandit over generator arms)  →  generate (each arm stamps generator / version / seed / move)
    →  critic.review (stage A always, stage B when switched on)  →  simulator.prepare (validate, de-duplicate,
    caps, lineage)  →  approval / enqueue  →  evaluator verdicts  →  diagnosis + repair  →  certification.

Autopilot, the Ideation Studio and the Generator Dashboard all go through `generate_batch` / `run_pipeline`, so
every candidate carries the same identity whichever screen made it. Nothing here submits an alpha.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ...config import settings
from ...engine.generators import MOVES
from .allocation import Allocation, allocate
from .critic import review
from .generators import ARMS, GenContext, generate
from .trace import activity

# research moves the Autopilot can choose (generation moves go to the generators; REPAIR repairs near misses)
MOVE_WEIGHTS = {"EXPLORE": 0.40, "EXPLOIT": 0.22, "RECOMBINE": 0.13, "SIMPLIFY": 0.13, "DECORRELATE": 0.07,
                "REPAIR": 0.05}
MOVE_HINTS = {**MOVES, "REPAIR": "repair near misses of the library with targeted, diagnosis-led fixes"}


def pick_move(rng: random.Random, allowed: list[str] | None = None) -> str:
    allowed = [m for m in (allowed or settings.v4.autopilot_allowed_moves) if m in MOVE_WEIGHTS] or ["EXPLORE"]
    return rng.choices(allowed, weights=[MOVE_WEIGHTS[m] for m in allowed])[0]


@dataclass
class GenerationResult:
    specs: list = field(default_factory=list)                 # reviewed, ready for simulator.prepare
    dropped: list[tuple[Any, str]] = field(default_factory=list)
    allocation: Allocation | None = None
    counts: dict[str, int] = field(default_factory=dict)      # arm -> candidates asked for
    produced: dict[str, int] = field(default_factory=dict)    # arm -> candidates the arm returned
    report: dict[str, Any] = field(default_factory=dict)      # skipped arms, errors, LLM self-check


async def generate_batch(scope: dict[str, Any], *, n: int, move: str = "EXPLORE", dataset_id: str | None = None,
                         arms: list[str] | None = None, goal: str | None = None, hypothesis: str | None = None,
                         base_settings: dict[str, Any] | None = None, max_ops: int | None = None,
                         max_fields: int | None = None, seed: int | None = None, use_ai_critic: bool | None = None,
                         power_pool: bool = False, record: bool = True) -> GenerationResult:
    """Allocate `n` candidates over the arms, generate, and review them. Arms that return fewer than asked for
    are topped up from the template arm (always available, no AI needed)."""
    rng = random.Random(seed)
    arms = [a for a in (arms or settings.v4.autopilot_allowed_generators) if a in ARMS] or ["template"]
    out = GenerationResult()
    if settings.v4.adaptive_allocation:
        alloc = await allocate(arms, region=scope["region"], delay=scope["delay"], budget=n, record=record,
                               seed=seed)
    else:
        from .allocation import bound, static_shares
        alloc = Allocation(bound(static_shares(arms), settings.v4.allocation_floor, settings.v4.allocation_cap),
                           "static", "Adaptive allocation is switched off: your static mix is used.", {})
    out.allocation = alloc
    out.counts = {a: k for a, k in alloc.counts(n).items() if k > 0}
    specs: list = []
    for arm, k in out.counts.items():
        ctx = GenContext(scope=scope, dataset_id=dataset_id, n=k, move=move if move != "REPAIR" else "EXPLOIT",
                         goal=goal or GenContext.goal, seed=rng.randrange(1, 2**31), base_settings=base_settings or {},
                         hypothesis=hypothesis, max_ops=max_ops, max_fields=max_fields, report=out.report)
        got = await generate(arm, ctx)
        out.produced[arm] = len(got)
        specs += got[:k]
    short = n - len(specs)
    if short > 0 and "template" in ARMS:
        ctx = GenContext(scope=scope, dataset_id=dataset_id, n=short, move=move, seed=rng.randrange(1, 2**31),
                         base_settings=base_settings or {}, report=out.report)
        extra = await generate("template", ctx)
        out.produced["template (top-up)"] = len(extra)
        specs += extra[:short]
    if power_pool:
        from ..programs import power_pool_shape_ok
        specs = [s for s in specs if power_pool_shape_ok(s.expression)]
    reviewed = await review(specs, use_ai=use_ai_critic, max_ops=max_ops, max_fields=max_fields)
    out.specs, out.dropped = reviewed.kept, reviewed.dropped
    return out


async def run_pipeline(scope: dict[str, Any], *, n: int, move: str = "EXPLORE", dataset_id: str | None = None,
                       arms: list[str] | None = None, approve: bool = False, enqueue: bool = False,
                       actor: str = "user", **kw: Any) -> dict[str, Any]:
    """Generate → review → store. `approve=False` leaves the candidates as 'new' (they wait for your approval on
    the Simulate page); `enqueue=True` (implies approve) queues them for simulation straight away."""
    from ..simulator import simulator
    res = await generate_batch(scope, n=n, move=move, dataset_id=dataset_id, arms=arms, **kw)
    status = "approved" if (approve or enqueue) else "new"
    prepared = await simulator.prepare(res.specs, initial_status=status, cluster_cap=False)
    ids = [c.id for c in prepared.created]
    queued = await simulator.enqueue(ids) if enqueue and ids else 0
    summary = (f"{len(prepared.created)} new, {len(prepared.reused)} cached, {len(prepared.invalid)} invalid, "
               f"{len(res.dropped)} dropped by the critic; {queued} queued")
    await activity("Pipeline batch generated", actor=actor,
                   why=f"Move {move} on {dataset_id or 'any dataset'} ({scope['region']} D{scope['delay']}); "
                       f"allocation {res.allocation.method if res.allocation else '-'}",
                   expect=f"{n} candidates over {', '.join(f'{a}:{k}' for a, k in res.counts.items())}",
                   outcome=summary,
                   next_step="Approve them on Simulate" if status == "new" and ids else "Watch the queue",
                   refs={"candidate_ids": ids[:200], "dropped": [r for _, r in res.dropped][:20]})
    return {"created": ids, "reused": [c.id for c in prepared.reused], "invalid": [c.id for c in prepared.invalid],
            "dropped": [(getattr(s, "expression", ""), r) for s, r in res.dropped], "queued": queued,
            "allocation": res.allocation, "counts": res.counts, "produced": res.produced, "report": res.report,
            "left_out": prepared.left_out}


# ---------------------------------------------------------------- approval of pipeline candidates

async def pending(limit: int = 500) -> list:
    """Candidates waiting for your approval that were made outside an Autopilot batch (Hypothesis Studio, Generator
    Dashboard, Evolution Lab). Autopilot batches keep their own approval card on the Autopilot page."""
    from sqlalchemy import select

    from ...db import db
    from ...db.models import Candidate
    async with db.session() as s:
        return list(await s.scalars(select(Candidate).where(Candidate.status == "new", Candidate.batch_id.is_(None))
                                    .order_by(Candidate.id.desc()).limit(limit)))


async def approve(ids: list[int], actor: str = "user") -> int:
    """Queue the chosen candidates for simulation (your decision, recorded). Returns how many were queued."""
    from ..simulator import simulator
    from .trace import user_decision
    queued = await simulator.enqueue(list(ids))
    for cid in ids:
        await user_decision("candidate", cid, "approved")
    await activity("Candidates approved", actor=actor, outcome=f"{queued} candidate(s) queued for simulation",
                   next_step="Watch the queue; results land on Alphas", refs={"candidate_ids": list(ids)[:200]})
    return queued


async def reject(ids: list[int], actor: str = "user") -> int:
    """Set candidates aside without simulating them (kept in research memory as rejected by you)."""
    from sqlalchemy import update

    from ...db import db
    from ...db.models import Candidate
    from .trace import user_decision
    async with db.write() as s:
        res = await s.execute(update(Candidate).where(Candidate.id.in_(list(ids)), Candidate.status == "new")
                              .values(status="rejected_by_user"))
    for cid in ids:
        await user_decision("candidate", cid, "rejected")
    await activity("Candidates rejected", actor=actor, outcome=f"{res.rowcount} candidate(s) set aside, not simulated",
                   refs={"candidate_ids": list(ids)[:200]})
    return res.rowcount or 0
