"""Alpha Autopilot: dataset choice → generation → (approval) → simulation → optimisation rounds → check → robustness.

Modes:
- assisted (default): every generated batch waits for the user to approve/edit it before any simulation is spent.
- autopilot: fully automatic loop (explicit opt-in; BRAIN's consultant guidelines discourage automated idea
  generation, so the UI warns before enabling it).
Submission is never automatic.

4.0 (Autopilot 2.0): the generator mix follows the allocation bandit (engine/v4/allocation.py) once arms have enough
history; moves are drawn from your allowed list (incl. DECORRELATE and REPAIR); pause / resume; a time limit; an
emergency stop that empties the whole simulation queue; Full mode asks for approval of batches above the approval
gate; every batch writes why / expected / outcome / next to the research activity log.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select, update

from ..brain import brain
from ..config import settings as app_settings
from ..db import db
from ..db.models import Alpha, AutopilotRun, Batch, Candidate
from ..events import bus
from ..llm import LLMError, llm
from .datasets import choose_dataset
from .evaluator import promising_or_better
from .generators import llm_ideas, mutation_ideas, template_ideas
from .refine import RefineContext, certify, check_robustness, closest_first, refine  # noqa: F401  (check_robustness re-exported)
from .simulator import CandidateSpec, simulator

log = logging.getLogger(__name__)

GOALS = {
    "general": "Find alphas that pass every BRAIN submission test and are uncorrelated with existing alphas.",
    "power_pool": "Power Pool alphas: Sharpe ≥ 1.0 with ≤ 8 operators (repeats counted) and ≤ 3 data fields; "
                  "simple, robust, low correlation.",
    "pyramid": "Light new pyramids: alphas in this dataset category that pass every test.",
    "genius": "Advance the Genius level: simple (few operators/fields), diverse, submittable alphas. Tie-breakers: few "
              "distinct operators and fields per alpha, many distinct ones across the quarter; pyramids need 3 alphas.",
    # 4.1 goals (knowledge/rulebook.py)
    "atom": "Single-dataset (ATOM) alphas: every data field from ONE dataset (grouping fields such as industry, country, "
            "sector, market, exchange, currency do not count; inst_pnl/convert count as pv1). They skip the IS ladder "
            "but need last-2-year Sharpe >= 2.38 (D1) / 3.96 (D0), x0.85 when turnover < 30%.",
    "high_turnover": "High-turnover alphas (USA): turnover above 20% that comes from the idea - deltas, surprises, "
                     "revisions, event reactions, a fast catalyst conditioned by a slow field - never from noise. Must "
                     "keep Sharpe after costs (> 1.0), under maxTrade (> 2.0), in TOP200 (> 1.0), or after "
                     "REVERSION_AND_MOMENTUM neutralization.",
    "fast_d1": "Fast D1 alphas (USA, Delay 1): fields ending in _fast_d1 (overnight news, earnings, analyst, options); "
               "returns = pv98_vwap_15m_delay_minus_1_returns_fast_d1, price = usa_vwap_15m_delay_minus_1_fast_d1; "
               "vector fields inside vec_*; winsorize outliers; margin > 4 bps; it must beat the same alpha on the "
               "plain D1 fields unless it uses the delta x_fast_d1 - x.",
    "d0": "Delay-0 alphas (USA, EUR, CHN): liquid universes (USA TOP1000 or smaller), event premiums (earnings, M&A, "
          "buybacks) gated with trade_when, Sharpe > 2.69 and Fitness > 1.5 (CHN 3.5 / Returns 12%); at most 5 D0 "
          "submissions a month; a good D0 alpha keeps some performance at D1.",
    "region_agnostic": "Region-agnostic alphas (D1; USA, EUR, ASI, GLB at once): fields present in at least two "
                       "regions, one dataset preferred, scale-free forms (rank, zscore, ratios, time-series ops); at "
                       "least two regions must pass Sharpe >= 1.58, Fitness >= 1.0 and 2-year Sharpe >= 1.58.",
    "theme": "Match the active BRAIN theme (region, delay and dataset categories from the theme rule) with alphas "
             "that pass every test; Power Pool themes also need <= 8 operators and <= 3 fields.",
}


def goal_filter(goal: str, specs: list[CandidateSpec], scope: dict[str, Any]) -> list[CandidateSpec]:
    """Drop ideas that cannot count for the goal before they cost a simulation (4.1 rulebook)."""
    from ..fastexpr import Ident, parse, walk
    from ..knowledge import rulebook

    if goal == "power_pool":
        from .programs import power_pool_shape_ok
        return [s for s in specs if power_pool_shape_ok(s.expression)]
    if goal == "fast_d1":
        kept = []
        for s in specs:
            try:
                names = {n.name for n in walk(parse(s.expression)) if isinstance(n, Ident)}
            except Exception:  # noqa: BLE001 - unreadable: the validator reports it later
                continue
            if rulebook.fast_d1_fields(names) and not rulebook.fast_d1_problems(names, scope.get("region"),
                                                                                  scope.get("delay")):
                kept.append(s)
        return kept
    return specs


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class AutopilotConfig:
    mode: str = "assisted"
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    batch_size: int = 12
    max_rounds: int = 3
    quota_share: float = 0.6
    stop_after_empty_batches: int = 6
    generator_mix: dict[str, float] = field(default_factory=lambda: {"llm": 0.5, "template": 0.3, "mutation": 0.2})
    dataset_strategy: str = "opportunity"
    pinned_datasets: list[str] = field(default_factory=list)
    goal: str = "general"
    family_cap: int = 3
    robustness_gate: bool = True
    max_batches: int = 0          # 0 = unlimited
    check_top_k: int = 15         # run /check on up to k strong alphas per batch (no simulation quota)
    neutralization: str | None = None
    hypothesis: str = ""          # the researcher's own hypothesis: every AI idea is a different test of it

    @classmethod
    def from_settings(cls) -> AutopilotConfig:
        r = app_settings.research
        return cls(mode=r.mode, region=r.region, universe=r.universe, delay=r.delay, batch_size=r.batch_size,
                   max_rounds=r.max_rounds, quota_share=r.quota_share,
                   stop_after_empty_batches=r.stop_after_empty_batches, generator_mix=dict(r.generator_mix),
                   dataset_strategy=r.dataset_strategy, pinned_datasets=list(r.pinned_datasets),
                   family_cap=r.family_cap_per_batch, robustness_gate=r.robustness_gate,
                   check_top_k=r.check_cap, hypothesis=r.hypothesis)


class Autopilot:
    def __init__(self) -> None:
        self.state = "stopped"          # stopped | running | awaiting_approval | paused | stopping
        self.config: AutopilotConfig | None = None
        self.run_id: int | None = None
        self.batch_id: int | None = None
        self._task: asyncio.Task | None = None
        self._approval: asyncio.Future | None = None
        self._stop = asyncio.Event()
        self._resume = asyncio.Event()
        self._resume.set()
        self.started_at: datetime | None = None
        self.last_allocation: dict[str, Any] | None = None
        self.rng = random.Random()
        self.status_line = "Stopped"
        self._budget = 0
        self._report: dict[str, Any] = {}

    @property
    def running(self) -> bool:
        return self.state in ("running", "awaiting_approval", "paused", "stopping")

    # ------------------------------------------------------------ control

    async def start(self, config: AutopilotConfig) -> int:
        if self.running:
            raise RuntimeError("Autopilot is already running")
        if not brain.client.logged_in:
            raise RuntimeError("Sign in to BRAIN first")
        self.config = config
        self._stop.clear()
        self._resume.set()
        self.started_at = utcnow()
        async with db.write() as s:
            run = AutopilotRun(mode=config.mode, goal=config.goal, config=asdict(config), status="running")
            s.add(run)
            await s.flush()
            self.run_id = run.id
        self.state = "running"
        self._task = asyncio.create_task(self._run(), name="autopilot")
        bus.publish("autopilot", f"Autopilot started ({config.mode} mode, {config.region} D{config.delay} "
                                 f"{config.universe}, goal: {config.goal}).", "success")
        from .v4.trace import activity
        v4 = app_settings.v4
        await activity("Autopilot started", actor="autopilot", publish=False,
                       why=f"{'Full' if config.mode == 'autopilot' else 'Assisted'} mode, goal {config.goal}",
                       expect=f"Batches of {config.batch_size} in {config.region} D{config.delay} {config.universe}; "
                              f"moves {', '.join(v4.autopilot_allowed_moves)}; generators "
                              f"{', '.join(v4.autopilot_allowed_generators) if v4.adaptive_allocation else 'static mix'}"
                              + (f"; time limit {v4.autopilot_max_minutes} min" if v4.autopilot_max_minutes else ""),
                       refs={"run_id": self.run_id})
        return self.run_id

    def pause(self) -> None:
        """Finish the step in progress, then wait (queued simulations keep running)."""
        if self.state in ("running", "awaiting_approval"):
            self._resume.clear()
            self.status_line = "Pausing after the current step…"
            bus.publish("autopilot", "Autopilot will pause after the current step.")

    def resume(self) -> None:
        if not self._resume.is_set():
            self._resume.set()
            if self.state == "paused":
                self.state = "running"
            self.status_line = "Resumed"
            bus.publish("autopilot", "Autopilot resumed.", "success")

    async def emergency_stop(self) -> int:
        """Stop the run and remove EVERY queued simulation (manual and research-task ones too). Simulations BRAIN
        is already running finish; nothing is submitted. Returns the number of queued simulations removed."""
        await self.stop("emergency stop")
        removed = await simulator.cancel_queued()
        from .v4.trace import activity
        await activity("Emergency stop", actor="user", level="warning",
                       outcome=f"Autopilot stopped; {removed} queued simulation(s) removed from the queue.",
                       next_step="Restart from the Autopilot page when ready")
        return removed

    async def _wait_resume(self) -> None:
        if self._resume.is_set():
            return
        self.state = "paused"
        self.status_line = "Paused — press Resume to continue"
        await self._resume.wait()
        if self.state == "paused":
            self.state = "running"

    async def stop(self, reason: str = "stopped by user") -> None:
        if not self.running:
            return
        self.state = "stopping"
        self._stop.set()
        self._resume.set()
        if self._approval and not self._approval.done():
            self._approval.set_result([])
        removed = 0
        halted = 0
        if self.run_id is not None:
            async with db.session() as s:
                open_batches = list(await s.scalars(select(Batch.id).where(
                    Batch.run_id == self.run_id, Batch.status.in_(["pending", "awaiting_approval", "running"]))))
            for bid in open_batches:
                removed += await simulator.cancel_queued(batch_id=bid)
                halted += 1
            async with db.write() as s:
                await s.execute(update(Batch).where(Batch.id.in_(open_batches)).values(status="halted",
                                                                                      finished_at=utcnow()))
                run = await s.get(AutopilotRun, self.run_id)
                if run:
                    run.status, run.reason, run.stopped_at = "stopped", reason, utcnow()
        bus.publish("autopilot", f"Autopilot stopped: {halted} batches halted, {removed} queued simulations removed.")
        if self._task and self._task is not asyncio.current_task():
            self._task.cancel()
        self.state = "stopped"
        self.status_line = f"Stopped — {reason}"

    def approve(self, candidate_ids: list[int]) -> None:
        if self._approval and not self._approval.done():
            self._approval.set_result(list(candidate_ids))

    async def replace_edited(self, edits: dict[int, str]) -> tuple[dict[int, int], list[str]]:
        """Expressions edited in the approval grid become new, re-validated candidates (hashes, fields and
        operator counts recomputed); the originals are set aside. Returns ({old_id: new_id}, problems)."""
        mapping: dict[int, int] = {}
        problems: list[str] = []
        async with db.session() as s:
            originals = {c.id: c for c in await s.scalars(select(Candidate).where(Candidate.id.in_(list(edits))))}
        for cid, expr in edits.items():
            c = originals.get(cid)
            if c is None or expr.strip() == (c.expression or "").strip():
                continue
            res = await simulator.prepare([CandidateSpec(expression=expr, settings=c.settings, origin=c.origin,
                                                         hypothesis=c.hypothesis, rationale=c.rationale,
                                                         dataset_id=c.dataset_id, parent_id=c.id)],
                                          batch_id=c.batch_id, initial_status="approved")
            new = (res.created or res.reused or [None])[0]
            if res.invalid or new is None:
                problems.append(f"#{cid}: {(res.invalid[0].error if res.invalid else 'duplicate')}")
                continue
            mapping[cid] = new.id
            async with db.write() as s:
                await s.execute(update(Candidate).where(Candidate.id == cid).values(
                    status="rejected_by_user", error="replaced by an edited expression", finished_at=utcnow()))
        return mapping, problems

    # ------------------------------------------------------------ main loop

    async def _run(self) -> None:
        cfg = self.config
        assert cfg is not None
        from .audit import ACTOR
        ACTOR.set("autopilot" if cfg.mode == "autopilot" else "assisted")
        start_remaining = brain.client.quota.effective_remaining
        budget = int(start_remaining * cfg.quota_share)
        self._budget = budget
        empty = 0
        n_batches = 0
        reason = "finished"
        try:
            while not self._stop.is_set():
                spent = await self._run_spent()   # counted from the database, so it survives midnight and restarts
                if spent >= budget:
                    reason = f"quota budget reached ({spent}/{budget} simulations)"
                    break
                if cfg.mode == "autopilot":
                    from .research import autopilot_sims_today
                    used, cap = await autopilot_sims_today(), app_settings.research.autopilot_daily_cap
                    if used + cfg.batch_size > cap:
                        reason = f"daily Autopilot cap reached ({used}/{cap} simulations)"
                        break
                if not brain.client.quota.can_spend(cfg.batch_size, app_settings.brain.quota_reserve):
                    reason = "daily quota reserve reached"
                    break
                if cfg.max_batches and n_batches >= cfg.max_batches:
                    reason = f"{n_batches} batches done"
                    break
                v4 = app_settings.v4
                if v4.autopilot_max_minutes and self.started_at and \
                        (utcnow() - self.started_at).total_seconds() >= v4.autopilot_max_minutes * 60:
                    reason = f"time limit reached ({v4.autopilot_max_minutes} min)"
                    break
                await self._wait_resume()
                if self._stop.is_set():
                    break
                if not brain.client.logged_in:
                    self.status_line = "Waiting for BRAIN session…"
                    await asyncio.sleep(10)
                    continue
                n_batches += 1
                found = await self._batch()
                empty = 0 if found else empty + 1
                if empty >= cfg.stop_after_empty_batches:
                    reason = f"{empty} batches in a row without a strong alpha"
                    break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            log.exception("autopilot crashed")
            reason = f"error: {exc}"
            bus.publish("autopilot", f"Autopilot error: {exc}", "error")
        if self.state != "stopped":
            await self.stop(reason)

    async def _run_spent(self) -> int:
        """Simulations this run has sent (queued, running or finished)."""
        if self.run_id is None:
            return 0
        from sqlalchemy import func
        async with db.session() as s:
            return await s.scalar(select(func.count(Candidate.id)).join(Batch, Batch.id == Candidate.batch_id).where(
                Batch.run_id == self.run_id, Candidate.status.in_(["queued", "simulating", "done", "error"]))) or 0

    async def _generate(self, scope: dict[str, Any], dataset_id: str | None, n: int, move: str) -> list[CandidateSpec]:
        cfg = self.config
        assert cfg is not None
        if app_settings.v4.adaptive_allocation:
            return await self._generate_v4(scope, dataset_id, n, move)
        mix = cfg.generator_mix or {"llm": 1.0}
        total = sum(mix.values()) or 1.0
        n_llm = round(n * mix.get("llm", 0) / total)
        n_mut = round(n * mix.get("mutation", 0) / total)
        n_tpl = max(0, n - n_llm - n_mut)
        base = {"neutralization": cfg.neutralization} if cfg.neutralization else {}
        specs: list[CandidateSpec] = []
        if n_llm:
            if llm.configure():
                try:
                    self.status_line = f"Asking {llm.label} for {n_llm} ideas ({move})…"
                    specs += await llm_ideas(scope, dataset_id=dataset_id, n=n_llm, goal=GOALS.get(cfg.goal, cfg.goal),
                                             move=move, base_settings=base, report=self._report,
                                             hypothesis=cfg.hypothesis or None,
                                             max_ops=8 if cfg.goal == "power_pool" else None,
                                             max_fields=3 if cfg.goal == "power_pool" else None)
                except LLMError as exc:
                    bus.publish("generate", f"{llm.label} unavailable ({exc.message}); using templates instead.",
                                "warning")
                    n_tpl += n_llm
            else:
                n_tpl += n_llm
        if n_mut:
            muts = await mutation_ideas(scope, n=n_mut, dataset_id=dataset_id, rng=self.rng)
            specs += muts
            n_tpl += n_mut - len(muts)
        if n_tpl > 0:
            specs += await template_ideas(scope, dataset_id=dataset_id, n=n_tpl, base_settings=base, rng=self.rng)
        return goal_filter(cfg.goal, specs, scope)

    async def _generate_v4(self, scope: dict[str, Any], dataset_id: str | None, n: int, move: str) -> list[CandidateSpec]:
        """4.0 path: bandit allocation over the allowed arms → generate → critic stage A (and B when on)."""
        from .v4.pipeline import generate_batch
        cfg = self.config
        assert cfg is not None
        base = {"neutralization": cfg.neutralization} if cfg.neutralization else {}
        arms = list(app_settings.v4.autopilot_allowed_generators)
        if cfg.generator_mix.get("llm", 0) <= 0:          # the user switched AI off in the 3.x mix: respect it
            arms = [a for a in arms if a != "llm"]
        self.status_line = f"Generating {n} ideas ({move}) over {', '.join(arms)}…"
        res = await generate_batch(scope, n=n, move=move, dataset_id=dataset_id, arms=arms,
                                   goal=GOALS.get(cfg.goal, cfg.goal), hypothesis=cfg.hypothesis or None,
                                   base_settings=base, max_ops=8 if cfg.goal == "power_pool" else None,
                                   max_fields=3 if cfg.goal == "power_pool" else None,
                                   power_pool=cfg.goal == "power_pool", seed=self.rng.randrange(1, 2**31))
        res.specs[:] = goal_filter(cfg.goal, res.specs, scope)
        alloc = res.allocation
        self.last_allocation = {"method": alloc.method, "reason": alloc.reason, "shares": alloc.shares,
                                "counts": res.counts} if alloc else None
        self._report.update(res.report)
        if res.dropped:
            self._report.setdefault("critic", []).extend(
                {"expression": getattr(sp, "expression", ""), "reason": r} for sp, r in res.dropped)
        return res.specs

    async def _repair_batch(self, bid: int, scope: dict[str, Any]) -> bool:
        """REPAIR move: diagnosis-led repair of the library's closest near misses in this market."""
        cfg = self.config
        assert cfg is not None
        async with db.session() as s:
            pool = list(await s.scalars(select(Alpha).where(
                Alpha.region == scope["region"], Alpha.delay == scope["delay"],
                Alpha.verdict.in_(["promising", "weak"]), Alpha.expanded_at.is_(None))
                .order_by(Alpha.score.desc().nulls_last()).limit(40)))
        near = closest_first(pool)[:3]
        if not near:
            return False
        ctx = RefineContext(batch_id=bid, use_llm=cfg.generator_mix.get("llm", 0) > 0, stop=self._stop,
                            allowance=self._allowance, max_depth=max(1, cfg.max_rounds - 1),
                            robustness=cfg.robustness_gate)
        self.status_line = f"Batch #{bid}: repairing {len(near)} library near miss(es)"
        await refine(near, ctx)
        return True

    async def _wait_approval(self, batch_id: int) -> list[int]:
        loop = asyncio.get_running_loop()
        self._approval = loop.create_future()
        self.state = "awaiting_approval"
        self.status_line = f"Batch #{batch_id} is waiting for your approval"
        bus.publish("autopilot", f"Batch #{batch_id} generated — review and approve it on the Autopilot page.")
        try:
            return await self._approval
        finally:
            self._approval = None
            if self.state == "awaiting_approval":
                self.state = "running"

    async def _batch(self) -> bool:
        cfg = self.config
        assert cfg is not None
        scope = {"region": cfg.region, "delay": cfg.delay, "universe": cfg.universe}
        ds = await choose_dataset(cfg.region, cfg.delay, cfg.universe, cfg.dataset_strategy, cfg.pinned_datasets,
                                  self.rng)
        dataset_id = ds.id if ds else None
        from .v4.pipeline import pick_move
        from .v4.trace import activity
        move = pick_move(self.rng)
        if cfg.goal in ("power_pool", "genius"):
            move = "SIMPLIFY"
        async with db.write() as s:
            batch = Batch(run_id=self.run_id, source="autopilot", region=cfg.region, universe=cfg.universe,
                          delay=cfg.delay, dataset_id=dataset_id, strategy=f"{move.lower()}/{cfg.goal}", status="pending")
            s.add(batch)
            await s.flush()
            bid = batch.id
        self.batch_id = bid
        if move == "REPAIR":
            repaired = await self._repair_batch(bid, scope)
            if not repaired:                                   # nothing to repair here: generate instead
                move = "EXPLOIT"
            else:
                return await self._finish_batch(bid, move, dataset_id)
        self.status_line = f"Batch #{bid}: generating ideas for {dataset_id or 'price/volume'}"
        self._report = {}
        specs = await self._generate(scope, dataset_id, cfg.batch_size, move)
        dropped = self._report.get("self_check") or []
        if dropped:
            async with db.write() as s:
                await s.execute(update(Batch).where(Batch.id == bid).values(notes={"self_check": dropped}))
            bus.publish("generate", f"AI self-check dropped {len(dropped)} idea(s) of batch #{bid} before simulating: "
                                    + "; ".join(d["reason"] or ", ".join(d["issues"]) for d in dropped[:3]))
        initial = "new" if cfg.mode == "assisted" else "approved"
        result = await simulator.prepare(specs, batch_id=bid, family_cap=cfg.family_cap, initial_status=initial,
                                         cluster_cap=True)
        bus.publish("generate", f"{len(result.created)} new alpha candidates generated for batch #{bid} "
                                f"({dataset_id or 'pv'}, {move.lower()}); {len(result.invalid)} invalid, "
                                f"{len(result.reused)} cached.")
        ids = [c.id for c in result.created]
        gate = app_settings.v4.approval_gate_sims
        needs_ok = cfg.mode == "assisted" or (gate > 0 and len(ids) > gate)
        if needs_ok and cfg.mode != "assisted" and ids:            # Full mode: keep them unapproved until you agree
            async with db.write() as s:
                await s.execute(update(Candidate).where(Candidate.id.in_(ids)).values(status="new"))
            await activity("Approval gate", actor="autopilot", level="warning",
                           why=f"Batch #{bid} has {len(ids)} simulations, above the approval gate ({gate})",
                           next_step="Approve or reject it on the Autopilot page", refs={"batch_id": bid})
        if needs_ok and ids:
            async with db.write() as s:
                await s.execute(update(Batch).where(Batch.id == bid).values(status="awaiting_approval"))
            approved = await self._wait_approval(bid)
            if self._stop.is_set():
                return False
            approved_set = set(approved)
            rejected = [i for i in ids if i not in approved_set]
            if rejected:
                async with db.write() as s:
                    await s.execute(update(Candidate).where(Candidate.id.in_(rejected)).values(
                        status="rejected_by_user", finished_at=utcnow()))
            # approved ids may include re-validated replacements of expressions the user edited
            ids = list(dict.fromkeys(approved))
        alloc = self.last_allocation if app_settings.v4.adaptive_allocation else None
        await activity(f"Batch #{bid} generated", actor="autopilot", publish=False,
                       why=f"Move {move} on {dataset_id or 'price/volume'}"
                           + (f"; allocation {alloc['method']}: {alloc['reason']}" if alloc else ""),
                       expect=f"{len(ids)} simulations" + (f" split {alloc['counts']}" if alloc else ""),
                       outcome=f"{len(result.created)} new, {len(result.reused)} cached, {len(result.invalid)} invalid, "
                               f"{len(self._report.get('critic') or [])} dropped by the critic",
                       refs={"batch_id": bid, "run_id": self.run_id})
        async with db.write() as s:
            await s.execute(update(Batch).where(Batch.id == bid).values(
                status="running", n_generated=len(specs), n_valid=len(result.created) + len(result.reused),
                n_reused=len(result.reused)))
        queued = await simulator.enqueue(ids)
        bus.publish("simulate", f"{queued} simulations queued for batch #{bid} (round 1); {len(result.reused)} reused.")
        self.status_line = f"Batch #{bid}: simulating {queued} alphas (round 1)"
        await simulator.wait_for(ids)

        # repair rounds on near misses: targeted, stacked fixes; a parent is never expanded twice
        ctx = RefineContext(batch_id=bid, use_llm=cfg.generator_mix.get("llm", 0) > 0, stop=self._stop,
                            allowance=self._allowance, max_depth=max(0, cfg.max_rounds - 1),
                            robustness=cfg.robustness_gate)
        if ctx.max_depth and not self._stop.is_set():
            pool = await self._batch_alphas(bid, verdicts=("promising", "weak"), limit=12)
            near = closest_first([a for a in pool if a.expanded_at is None])[:3]
            if near:
                self.status_line = f"Batch #{bid}: repairing {len(near)} near miss(es)"
                await refine(near, ctx)
        if self._stop.is_set():
            return False
        return await self._finish_batch(bid, move, dataset_id, ctx=ctx)

    async def _finish_batch(self, bid: int, move: str, dataset_id: str | None,
                            ctx: RefineContext | None = None) -> bool:
        """BRAIN submission checks on every strong alpha (most different first), robustness for those that pass."""
        cfg = self.config
        assert cfg is not None
        from .v4.trace import activity
        if self._stop.is_set():
            return False
        ctx = ctx or RefineContext(batch_id=bid, use_llm=cfg.generator_mix.get("llm", 0) > 0, stop=self._stop,
                                   allowance=self._allowance, max_depth=0, robustness=cfg.robustness_gate)
        strong = await self._batch_alphas(bid, verdicts=("strong",), limit=200)
        if strong:
            self.status_line = f"Batch #{bid}: BRAIN checks on {len(strong)} strong alpha(s)"
            await certify([a.id for a in strong], ctx, cap=cfg.check_top_k)
        counts = await self._batch_counts(bid)
        async with db.write() as s:
            await s.execute(update(Batch).where(Batch.id == bid).values(
                status="done", finished_at=utcnow(), n_simulated=counts["simulated"], n_promising=counts["promising"],
                n_strong=counts["strong"], n_ready=counts["ready"], n_rejected=counts["rejected"]))
        bus.publish("autopilot", f"Batch #{bid} complete: {counts['strong']} strong, {counts['ready']} ready, "
                                 f"{counts['rejected']} rejected.", "success" if counts["ready"] else "info")
        found = counts["strong"] + counts["ready"] > 0
        await activity(f"Batch #{bid} complete", actor="autopilot", publish=False,
                       why=f"Move {move} on {dataset_id or 'price/volume'}",
                       outcome=f"{counts['simulated']} simulated: {counts['ready']} ready, {counts['strong']} strong, "
                               f"{counts['promising']} promising, {counts['rejected']} rejected",
                       next_step=("Review the ready alphas (submission stays manual)" if counts["ready"] else
                                  "Next batch" if found else "Next batch; the allocation shifts toward better arms"),
                       level="success" if counts["ready"] else "info", refs={"batch_id": bid, "run_id": self.run_id})
        return found

    async def _batch_alphas(self, bid: int, verdicts: tuple[str, ...], limit: int) -> list[Alpha]:
        async with db.session() as s:
            ids = list(await s.scalars(select(Candidate.alpha_id).where(Candidate.batch_id == bid,
                                                                        Candidate.alpha_id.is_not(None))))
            if not ids:
                return []
            rows = list(await s.scalars(select(Alpha).where(Alpha.id.in_(ids), Alpha.verdict.in_(verdicts))
                                        .order_by(Alpha.score.desc().nulls_last()).limit(limit)))
        return rows

    async def _batch_counts(self, bid: int) -> dict[str, int]:
        async with db.session() as s:
            cands = list(await s.scalars(select(Candidate).where(Candidate.batch_id == bid)))
            ids = [c.alpha_id for c in cands if c.alpha_id]
            verdicts = list(await s.scalars(select(Alpha.verdict).where(Alpha.id.in_(ids)))) if ids else []
        return {
            "simulated": sum(c.status == "done" for c in cands),
            "promising": sum(promising_or_better(v) for v in verdicts),
            "strong": verdicts.count("strong"),
            "ready": verdicts.count("ready"),
            "rejected": verdicts.count("rejected") + sum(c.status in ("error", "invalid") for c in cands),
        }

    async def _allowance(self) -> int:
        """Simulations this run may still spend: its share of the day's quota and, in Full Autopilot, the daily cap."""
        left = self._budget - await self._run_spent()
        if self.config is not None and self.config.mode == "autopilot":
            from .research import autopilot_sims_today
            left = min(left, app_settings.research.autopilot_daily_cap - await autopilot_sims_today())
        return left


autopilot = Autopilot()
