"""Parameter Search Lab: a dependency-free Tree-structured Parzen Estimator (AlphaGo 4.0, Part 6 / 7.7).

Adapted from the alpha-harness Search Lab (which uses Optuna) without the dependency:

- The space is a FASTEXPR template with `{placeholders}` plus optional settings, every parameter categorical
  (ordered numeric choices such as windows get kernel smoothing over neighbouring values).
- First pass: until every value of every parameter has been tried once (or the startup budget is spent) points are
  drawn to cover untried values — the harness's "every field gets one trial".
- Then TPE: trials are split into the best `gamma` share ("good") and the rest; each parameter's value is drawn from
  the smoothed good distribution l(x), and of 24 such draws the one maximising Π l(x)/g(x) is asked.
- Batches of up to 10 (one multi-simulation); points already simulated or in flight are never asked again
  (cache hits are told their known score, as in the harness).
- Objective: engine/objectives.search_score on the TRAIN block when the last 2 years are held out (default), so the
  test years are never optimised on; failures score FAILURE (-10).
- Early stopping: `settings.v4.tpe_patience` trials without a new best, or the budget.
- Restart-safe: the study is rebuilt from the task's candidate rows (`Candidate.params`).
"""

from __future__ import annotations

import itertools
import logging
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from ...brain.simulations import normalize_settings
from ...config import settings
from ...db import db
from ...db.models import Alpha, Candidate, ResearchTask
from ..objectives import FAILURE, row_of, search_score
from .trace import activity

log = logging.getLogger(__name__)

PLACEHOLDER = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
SETTING_KEYS = ("decay", "neutralization", "truncation", "universe")
N_EI_CANDIDATES = 24
PRIOR_WEIGHT = 1.0


@dataclass
class Space:
    template: str
    params: dict[str, list[Any]]                 # placeholder or setting -> ordered choices

    def validate(self) -> list[str]:
        errs = []
        names = set(PLACEHOLDER.findall(self.template))
        for n in names:
            if n not in self.params or not self.params[n]:
                errs.append(f"placeholder {{{n}}} has no values")
        for n, values in self.params.items():
            if n not in names and n not in SETTING_KEYS:
                errs.append(f"parameter '{n}' is neither a placeholder of the template nor a setting")
            if len(set(map(str, values))) != len(values):
                errs.append(f"parameter '{n}' repeats a value")
        return errs

    def size(self) -> int:
        return math.prod(len(v) for v in self.params.values()) if self.params else 0

    def render(self, point: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        expr = PLACEHOLDER.sub(lambda m: str(point[m.group(1)]), self.template)
        st = {k: point[k] for k in SETTING_KEYS if k in point}
        return expr, st

    @staticmethod
    def parse_values(text: str) -> list[Any]:
        out: list[Any] = []
        for raw in re.split(r"[,\n]", text or ""):
            v = raw.strip()
            if not v:
                continue
            try:
                out.append(int(v)) if re.fullmatch(r"-?\d+", v) else out.append(float(v)) \
                    if re.fullmatch(r"-?\d*\.\d+", v) else out.append(v)
            except ValueError:
                out.append(v)
        return out


@dataclass
class Trial:
    point: dict[str, Any]
    score: float | None = None            # None = still running


def _key(point: dict[str, Any]) -> str:
    return "|".join(f"{k}={point[k]}" for k in sorted(point))


@dataclass
class TPE:
    space: Space
    gamma: float = 0.15
    startup: int = 20
    seed: int = 0
    trials: list[Trial] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    # -- bookkeeping
    def seen(self) -> set[str]:
        return {_key(t.point) for t in self.trials}

    def tell(self, point: dict[str, Any], score: float | None) -> None:
        k = _key(point)
        for t in self.trials:
            if _key(t.point) == k:
                t.score = score
                return
        self.trials.append(Trial(dict(point), score))

    def finished(self) -> list[Trial]:
        return [t for t in self.trials if t.score is not None]

    def best(self) -> Trial | None:
        done = self.finished()
        return max(done, key=lambda t: t.score) if done else None

    # -- asking
    def _untried(self) -> dict[str, list[Any]]:
        tried: dict[str, set[str]] = {n: set() for n in self.space.params}
        for t in self.trials:
            for n, v in t.point.items():
                tried.setdefault(n, set()).add(str(v))
        return {n: [v for v in vals if str(v) not in tried[n]] for n, vals in self.space.params.items()}

    def _random_point(self, prefer_untried: bool) -> dict[str, Any]:
        untried = self._untried() if prefer_untried else {}
        return {n: self.rng.choice(untried.get(n) or vals) for n, vals in self.space.params.items()}

    def _density(self, trials: list[Trial], name: str) -> list[float]:
        values = self.space.params[name]
        idx = {str(v): i for i, v in enumerate(values)}
        numeric = all(isinstance(v, (int, float)) for v in values)
        w = [PRIOR_WEIGHT / len(values)] * len(values)
        for t in trials:
            i = idx.get(str(t.point.get(name)))
            if i is None:
                continue
            w[i] += 1.0
            if numeric:                                 # ordered choices: neighbours share a little of the weight
                for j in (i - 1, i + 1):
                    if 0 <= j < len(values):
                        w[j] += 0.35
        total = sum(w)
        return [x / total for x in w]

    def _tpe_point(self, avoid: set[str]) -> dict[str, Any] | None:
        done = sorted(self.finished(), key=lambda t: t.score, reverse=True)
        n_good = max(1, int(math.ceil(self.gamma * len(done))))
        good, bad = done[:n_good], done[n_good:] or done[n_good - 1:]
        lo = {n: self._density(good, n) for n in self.space.params}
        g = {n: self._density(bad, n) for n in self.space.params}
        best, best_ratio = None, -math.inf
        for _ in range(N_EI_CANDIDATES):
            pt, ratio = {}, 0.0
            for n, vals in self.space.params.items():
                i = self.rng.choices(range(len(vals)), weights=lo[n])[0]
                pt[n] = vals[i]
                ratio += math.log(lo[n][i]) - math.log(g[n][i])
            if _key(pt) in avoid:
                continue
            if ratio > best_ratio:
                best, best_ratio = pt, ratio
        return best

    def ask(self, k: int) -> list[dict[str, Any]]:
        """Up to k new points (never one already asked)."""
        avoid = self.seen()
        out: list[dict[str, Any]] = []
        limit = self.space.size()
        for _ in range(k * 40):
            if len(out) >= k or len(avoid) >= limit:
                break
            startup = len(self.trials) + len(out) < self.startup or any(self._untried().values()) and \
                len(self.trials) + len(out) < self.startup * 2
            pt = self._random_point(prefer_untried=True) if startup or len(self.finished()) < 2 else \
                (self._tpe_point(avoid) or self._random_point(prefer_untried=False))
            key = _key(pt)
            if key in avoid:
                continue
            avoid.add(key)
            out.append(pt)
            self.trials.append(Trial(pt))           # constant liar: in flight, counted as asked
        return out


def stalled(trials: list[Trial], patience: int) -> bool:
    best, since = -math.inf, 0
    for t in trials:
        if t.score is None:
            continue
        if t.score > best + 1e-9:
            best, since = t.score, 0
        else:
            since += 1
    return since >= patience


# ---------------------------------------------------------------- task runner

def space_from_config(cfg: dict[str, Any]) -> Space:
    return Space(template=str(cfg.get("template") or ""), params={k: list(v) for k, v in (cfg.get("params") or {}).items()})


async def create_task(*, template: str, params: dict[str, list[Any]], region: str, delay: int, universe: str,
                      budget: int, base_settings: dict[str, Any] | None = None, objective: str = "fitness",
                      holdout: bool = True, start: bool = False) -> int:
    from ..research import research
    space = Space(template, params)
    errs = space.validate()
    if errs:
        raise ValueError("; ".join(errs))
    cfg = {"template": template, "params": params, "base_settings": base_settings or {}, "objective": objective,
           "holdout": holdout}
    tid = await research.create(kind="tpe", region=region, delay=delay, universe=universe, dataset_ids=[],
                                planned_sims=budget, source="manual", status="queued" if start else "planned",
                                reason=f"Parameter search over {space.size():,} combinations: {template[:80]}",
                                config=cfg)
    if start:
        await research.start(tid)
    return tid


async def trials_of(task_id: int) -> list[dict[str, Any]]:
    async with db.session() as s:
        rows = (await s.execute(select(Candidate, Alpha).outerjoin(Alpha, Alpha.id == Candidate.alpha_id)
                                .where(Candidate.task_id == task_id).order_by(Candidate.id))).all()
    out = []
    for c, a in rows:
        point = (c.params or {}).get("point")
        if point is None:
            continue
        score = (c.params or {}).get("score")
        out.append({"candidate_id": c.id, "point": point, "status": c.status, "alpha_id": c.alpha_id,
                    "score": score, "sharpe": a.sharpe if a else None, "fitness": a.fitness if a else None,
                    "turnover": a.turnover if a else None, "verdict": a.verdict if a else None,
                    "expression": c.expression})
    return out


async def _score_candidates(ids: list[int], objective: str) -> dict[int, float]:
    async with db.session() as s:
        rows = (await s.execute(select(Candidate, Alpha).outerjoin(Alpha, Alpha.id == Candidate.alpha_id)
                                .where(Candidate.id.in_(ids or [-1])))).all()
    out: dict[int, float] = {}
    async with db.write() as s:
        for c, a in rows:
            score = search_score(row_of(a), objective) if a is not None and a.sharpe is not None else FAILURE
            out[c.id] = score
            row = await s.get(Candidate, c.id)
            if row is not None:
                row.params = {**(row.params or {}), "score": score}
    return out


async def run_task(t: ResearchTask) -> None:
    """Run a Parameter Search task (dispatched from ResearchManager._run_inner)."""
    from ..evolve import with_test_period
    from ..research import research, utcnow
    from ..simulator import CandidateSpec, simulator
    cfg = t.config or {}
    space = space_from_config(cfg)
    errs = space.validate()
    if errs:
        await research._set(t.id, status="failed", message="; ".join(errs), finished_at=utcnow())
        return
    v4 = settings.v4
    study = TPE(space, gamma=v4.tpe_gamma, startup=v4.tpe_startup_trials, seed=t.id)
    left_out: Counter = Counter(t.left_out or {})
    in_flight = []
    for tr in await trials_of(t.id):                  # rebuild after a restart
        if tr["status"] in ("approved", "queued", "simulating"):
            in_flight.append(tr["candidate_id"])
        score = tr["score"]
        if score is None and tr["status"] in ("invalid", "cancelled", "rejected_by_user"):
            score = FAILURE
        study.trials.append(Trial(tr["point"], score))
    if in_flight:                                     # trials sent before a restart: wait for them and score them
        await simulator.enqueue(in_flight)
        await simulator.wait_for(in_flight, timeout=6 * 3600)
    unscored = [tr for tr in await trials_of(t.id)
                if tr["score"] is None and tr["status"] in ("done", "error", "reused")]
    if unscored:
        scores = await _score_candidates([tr["candidate_id"] for tr in unscored], cfg.get("objective") or "fitness")
        for tr in unscored:
            study.tell(tr["point"], scores.get(tr["candidate_id"], FAILURE))
    base = normalize_settings({**(cfg.get("base_settings") or {}), "region": t.region, "delay": t.delay,
                               "universe": t.universe})
    objective = cfg.get("objective") or "fitness"
    await research._set(t.id, stage="simulating")
    generated = t.n_generated or 0
    while True:
        sent = sum(1 for x in study.trials if x.score is not None)
        remaining = t.planned_sims - sent
        if remaining <= 0:
            reason = "budget spent"
            break
        if stalled(study.trials, v4.tpe_patience):
            reason = f"stopped early: no new best in {v4.tpe_patience} trials"
            break
        points = study.ask(min(10, remaining))
        if not points:
            reason = "every combination of the space has been tried"
            break
        specs = []
        for i, pt in enumerate(points):
            expr, st = space.render(pt)
            full = normalize_settings({**base, **st})
            if cfg.get("holdout", True):
                full = with_test_period(full, "P2Y0M0D")
            specs.append(CandidateSpec(expression=expr, settings=full, origin="search", task_id=t.id,
                                       hypothesis=f"Parameter search trial: {pt}",
                                       rationale={"generator": "tpe", "generator_version": "4.0.0", "seed": t.id,
                                                  "params": {"point": pt, "trial": len(study.trials) - len(points) + i}}))
        generated += len(specs)
        res = await simulator.prepare(specs, initial_status="approved", task_id=t.id)
        for k, v in res.left_out.items():
            left_out[k] += v
        new_ids = [c.id for c in res.created]
        for c in res.invalid:
            study.tell(c.params["point"], FAILURE)
        for c in res.reused:                          # cache hit: told its known score
            async with db.session() as s:
                a = await s.get(Alpha, c.alpha_id)
            study.tell(c.params["point"], search_score(row_of(a), objective) if a and a.sharpe is not None
                       else FAILURE)
        stored = {_key(c.params["point"]) for c in res.all if c.params}
        for p in points:                              # left out by prepare (refused setting, duplicate...)
            if _key(p) not in stored:
                study.tell(p, FAILURE)
        if new_ids:
            await simulator.enqueue(new_ids)
            await research._set(t.id, n_generated=generated,
                                message=f"Trial batch of {len(new_ids)} simulating "
                                        f"({sent} done, best {study.best().score if study.best() else '—'}).")
            await simulator.wait_for(new_ids, timeout=6 * 3600)
            scores = await _score_candidates(new_ids, objective)
            for c in res.created:
                study.tell(c.params["point"], scores.get(c.id, FAILURE))
        await research._refresh(t.id, left_out, generated)
    best = study.best()
    msg = (f"Done ({reason}): {sum(1 for x in study.trials if x.score is not None)} trials; best score "
           f"{best.score:.3f} at {best.point}" if best else f"Done ({reason}); no scored trial")
    await research._set(t.id, status="complete", stage="completed", finished_at=datetime.now(timezone.utc),
                        message=msg[:500])
    await activity("Parameter search finished", actor=f"task:{t.id}", outcome=msg[:300],
                   next_step="Open the best configuration on Alphas; submission stays manual",
                   refs={"task_id": t.id, "best": best.point if best else None})


def default_space() -> dict[str, list[Any]]:
    return {"w": [5, 10, 22, 66, 126, 252], "g": ["industry", "subindustry", "sector"], "decay": [0, 2, 4, 8]}


def combinations(space: Space, limit: int = 50) -> list[dict[str, Any]]:
    names = list(space.params)
    return [dict(zip(names, vals)) for vals in itertools.islice(itertools.product(*space.params.values()), limit)]
