"""Adaptive generator allocation (AlphaGo 4.0, Part 12).

A bounded, explainable Beta–Bernoulli Thompson-sampling bandit over the generator arms, per context (region, delay).

Reward of one simulated candidate (graded, in 0..1, so a rare "ready" is not the only signal):
    ready / submitted 1.0 · strong 0.5 · promising 0.15 · anything else 0
    × 0.5 when the critic marked it a near-duplicate of the library (a likely correlation failure)
The primary KPI the bandit serves is robust, unique, submission-ready alphas per 1,000 simulations (engine/v4/kpi.py).

Safety rails:
- an arm with fewer than `min_samples` simulations cannot be judged: it keeps at least its static share
  (settings.research.generator_mix) or the exploration floor, whichever is larger;
- while *no* arm has enough samples the static mix is used unchanged (method "fallback");
- every allowed arm keeps the floor share; no arm exceeds the cap;
- a user override (settings.v4.allocation_override) wins and is recorded as such;
- every decision is stored (AllocationDecision) with each arm's n, mean and 90% interval, and the reason.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import select

from ...config import settings
from ...db import db
from ...db.models import AllocationDecision, Alpha, Candidate

REWARD = {"ready": 1.0, "submitted": 1.0, "strong": 0.5, "promising": 0.15}
PRIOR = (1.0, 1.0)
WINDOW_DAYS = 120
STATIC_ALIASES = {"llm": "llm", "template": "template", "mutation": "mutation"}


@dataclass
class ArmStat:
    arm: str
    n: int = 0
    reward: float = 0.0
    ready: int = 0
    strong: int = 0
    duplicates: int = 0
    mean: float = 0.0
    lo: float = 0.0
    hi: float = 1.0
    enough: bool = False

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("reward", "mean", "lo", "hi"):
            d[k] = round(d[k], 4)
        return d


def reward_of(verdict: str | None, novelty: str | None) -> float:
    r = REWARD.get(verdict or "", 0.0)
    if novelty in ("near_duplicate", "duplicate"):
        r *= 0.5
    return r


def summarise(rows: list[tuple[str, str | None, str | None]], arms: list[str], min_samples: int,
              rng: np.random.Generator | None = None) -> dict[str, ArmStat]:
    """rows: (arm, verdict, novelty) per simulated candidate. Posterior mean and a 90% interval per arm."""
    rng = rng or np.random.default_rng(0)
    out = {a: ArmStat(a) for a in arms}
    for arm, verdict, novelty in rows:
        st = out.get(arm)
        if st is None:
            continue
        st.n += 1
        st.reward += reward_of(verdict, novelty)
        st.ready += verdict in ("ready", "submitted")
        st.strong += verdict == "strong"
        st.duplicates += novelty in ("near_duplicate", "duplicate")
    for st in out.values():
        a, b = PRIOR[0] + st.reward, PRIOR[1] + st.n - st.reward
        st.mean = a / (a + b)
        draws = rng.beta(a, b, 4000)
        st.lo, st.hi = float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))
        st.enough = st.n >= min_samples
    return out


def static_shares(arms: list[str]) -> dict[str, float]:
    mix = settings.research.generator_mix or {}
    raw = {a: float(mix.get(STATIC_ALIASES.get(a, a), 0.0)) for a in arms}
    if sum(raw.values()) <= 0:
        raw = {a: 1.0 for a in arms}
    total = sum(raw.values())
    return {a: v / total for a, v in raw.items()}


def bound(shares: dict[str, float], floor: float, cap: float, minimums: dict[str, float] | None = None) -> dict[str, float]:
    """Normalise, then apply per-arm minimums (≥ floor) and the cap, redistributing the remainder."""
    arms = list(shares)
    if not arms:
        return {}
    floor = min(floor, 1.0 / len(arms))
    cap = max(cap, 1.0 / len(arms))
    mins = {a: max(floor, (minimums or {}).get(a, 0.0)) for a in arms}
    if sum(mins.values()) > 1.0:
        scale = 1.0 / sum(mins.values())
        mins = {a: v * scale for a, v in mins.items()}
    w = {a: max(0.0, shares[a]) for a in arms}
    out = dict(mins)
    for _ in range(50):                                   # water-filling: spread what is left by weight, up to the cap
        free = 1.0 - sum(out.values())
        open_arms = [a for a in arms if out[a] < cap - 1e-12]
        if free <= 1e-9 or not open_arms:
            break
        wsum = sum(w[a] for a in open_arms)
        for a in open_arms:
            part = (w[a] / wsum) if wsum > 0 else 1.0 / len(open_arms)
            out[a] = min(cap, out[a] + free * part)
    s = sum(out.values()) or 1.0
    return {a: round(v / s, 4) for a, v in out.items()}


def thompson_shares(stats: dict[str, ArmStat], rng: np.random.Generator, draws: int = 4000) -> dict[str, float]:
    """Probability that each arm has the highest reward rate (Thompson sampling, vectorised)."""
    arms = list(stats)
    samples = np.stack([rng.beta(PRIOR[0] + stats[a].reward, PRIOR[1] + stats[a].n - stats[a].reward, draws)
                        for a in arms])
    best = np.argmax(samples, axis=0)
    return {a: float(np.mean(best == i)) for i, a in enumerate(arms)}


@dataclass
class Allocation:
    shares: dict[str, float]
    method: str
    reason: str
    stats: dict[str, ArmStat]

    def counts(self, total: int) -> dict[str, int]:
        """Integer split of `total` candidates (largest remainder)."""
        raw = {a: s * total for a, s in self.shares.items()}
        out = {a: int(v) for a, v in raw.items()}
        for a in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
            out[a] += 1
        return out


def decide(stats: dict[str, ArmStat], *, min_samples: int, floor: float, cap: float,
           override: dict[str, float] | None = None, seed: int | None = None) -> Allocation:
    arms = list(stats)
    if override:
        pinned = {a: float(override.get(a, 0.0)) for a in arms}
        if sum(pinned.values()) > 0:
            total = sum(pinned.values())
            return Allocation({a: round(v / total, 4) for a, v in pinned.items()}, "override",
                              "Your pinned shares (allocation override) are in force.", stats)
    base = static_shares(arms)
    if not any(st.enough for st in stats.values()):
        return Allocation(bound(base, floor, cap), "fallback",
                          f"No arm has {min_samples}+ simulations in this market yet: your static mix is used, "
                          "with the exploration floor.", stats)
    rng = np.random.default_rng(seed)
    judged = {a: st for a, st in stats.items() if st.enough}
    p_best = thompson_shares(judged, rng)
    shares = {a: p_best.get(a, 0.0) for a in arms}
    minimums = {a: base[a] for a, st in stats.items() if not st.enough}       # unproven arms keep their static share
    out = bound(shares, floor, cap, minimums)
    lead = max(judged, key=lambda a: judged[a].mean)
    unproven = [a for a, st in stats.items() if not st.enough]
    reason = (f"Thompson sampling over {len(judged)} arm(s) with {min_samples}+ simulations; '{lead}' leads "
              f"(reward {judged[lead].mean:.3f}, 90% interval {judged[lead].lo:.3f}–{judged[lead].hi:.3f}, "
              f"n={judged[lead].n}).")
    if unproven:
        reason += f" Still exploring (static share kept): {', '.join(unproven)}."
    return Allocation(out, "thompson", reason, stats)


async def outcome_rows(region: str, delay: int, arms: list[str], days: int = WINDOW_DAYS) -> list[tuple]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    async with db.session() as s:
        rows = (await s.execute(select(Candidate.generator, Alpha.verdict, Candidate.novelty)
                                .join(Alpha, Alpha.id == Candidate.alpha_id)
                                .where(Candidate.region == region, Candidate.delay == delay,
                                       Candidate.status == "done", Candidate.created_at >= since,
                                       Candidate.generator.in_(arms)))).all()
    return [tuple(r) for r in rows]


async def allocate(arms: list[str] | None = None, *, region: str | None = None, delay: int | None = None,
                   budget: int | None = None, record: bool = True, seed: int | None = None) -> Allocation:
    from .generators import ARMS
    v4 = settings.v4
    arms = [a for a in (arms or v4.autopilot_allowed_generators) if a in ARMS] or ["template"]
    region = region or settings.research.region
    delay = int(settings.research.delay if delay is None else delay)
    rows = await outcome_rows(region, delay, arms)
    stats = summarise(rows, arms, v4.allocation_min_samples, np.random.default_rng(seed or 0))
    alloc = decide(stats, min_samples=v4.allocation_min_samples, floor=v4.allocation_floor, cap=v4.allocation_cap,
                   override=v4.allocation_override, seed=seed)
    if record:
        async with db.write() as s:
            s.add(AllocationDecision(context={"region": region, "delay": delay}, method=alloc.method,
                                     arms={a: st.as_dict() for a, st in stats.items()}, shares=alloc.shares,
                                     reason=alloc.reason, budget=budget))
    return alloc


async def recent_decisions(limit: int = 50) -> list[AllocationDecision]:
    async with db.session() as s:
        return list(await s.scalars(select(AllocationDecision).order_by(AllocationDecision.id.desc()).limit(limit)))
