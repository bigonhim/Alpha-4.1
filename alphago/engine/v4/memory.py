"""Unified research memory (AlphaGo 4.0, Part 14).

One queryable view over everything the app has learned: hypotheses, candidates with their generator / prompt version
/ critique, simulation results and BRAIN checks, repair attempts and outcomes, correlation measurements, robustness
evidence, AI decisions, the activity log and your own decisions.

- search by field, dataset, hypothesis, expression text, mechanism, generator, verdict and Sharpe;
- lineage of any candidate or alpha (ancestors and descendants across repairs, mutations and crossovers);
- a compact knowledge graph (hypotheses → mechanisms → datasets → outcomes) for the Research History page;
- export to a versioned JSON archive (schema version + app version in the manifest).

Failed experiments are kept: they feed the "don't repeat" memory of the prompts and the repair engine. Nothing in this
module deletes anything, and no page offers a delete for research memory.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select

from ... import __version__ as APP_VERSION
from ...config import app_dir
from ...db import db
from ...db.migrations import LATEST
from ...db.models import (
    ActivityEntry,
    AIDecision,
    Alpha,
    Candidate,
    Certification,
    CorrelationRecord,
    Hypothesis,
    JournalEntry,
    OptimizationAttempt,
    RobustnessEvidence,
    UserDecision,
)

GOOD = ("strong", "ready", "submitted")


async def search(*, text: str | None = None, field: str | None = None, dataset: str | None = None,
                 mechanism: str | None = None, generator: str | None = None, verdict: str | None = None,
                 hypothesis_id: int | None = None, min_sharpe: float | None = None, region: str | None = None,
                 limit: int = 500) -> list[dict[str, Any]]:
    q = (select(Candidate, Alpha).outerjoin(Alpha, Alpha.id == Candidate.alpha_id)
         .order_by(Candidate.id.desc()).limit(limit))
    if text:
        like = f"%{text}%"
        q = q.where(or_(Candidate.expression.ilike(like), Candidate.hypothesis.ilike(like)))
    if field:
        q = q.where(Candidate.expression.ilike(f"%{field}%"))
    if dataset:
        q = q.where(Candidate.dataset_id.ilike(f"%{dataset}%"))
    if mechanism:
        q = q.where(Candidate.cluster == mechanism)
    if generator:
        q = q.where(Candidate.generator == generator)
    if verdict:
        q = q.where(Alpha.verdict == verdict)
    if hypothesis_id is not None:
        q = q.where(Candidate.hypothesis_id == hypothesis_id)
    if min_sharpe is not None:
        q = q.where(Alpha.sharpe >= min_sharpe)
    if region:
        q = q.where(Candidate.region == region)
    async with db.session() as s:
        rows = (await s.execute(q)).all()
    out = []
    for c, a in rows:
        if field and field not in (c.fields or []):       # ilike pre-filter, exact field match here
            continue
        out.append({"candidate_id": c.id, "alpha_id": c.alpha_id, "expression": c.expression,
                    "generator": c.generator or c.origin, "mechanism": c.cluster, "dataset": c.dataset_id,
                    "hypothesis_id": c.hypothesis_id, "hypothesis": c.hypothesis, "status": c.status,
                    "novelty": c.novelty, "root_id": c.root_id, "generation": c.generation,
                    "verdict": a.verdict if a else None, "sharpe": a.sharpe if a else None,
                    "fitness": a.fitness if a else None, "turnover": a.turnover if a else None,
                    "region": c.region, "created": c.created_at.isoformat() if c.created_at else None,
                    "error": c.error})
    return out


async def lineage(*, candidate_id: int | None = None, alpha_id: str | None = None) -> dict[str, Any]:
    """The whole lineage tree that contains this candidate or alpha: nodes with metrics, edges parent → child."""
    async with db.session() as s:
        if candidate_id is None and alpha_id:
            a = await s.get(Alpha, alpha_id)
            candidate_id = a.candidate_id if a else None
        root = None
        if candidate_id is not None:
            c = await s.get(Candidate, candidate_id)
            root = (c.root_id or c.id) if c else None
        cands: list[Candidate] = []
        if root is not None:
            cands = list(await s.scalars(select(Candidate).where(
                or_(Candidate.root_id == root, Candidate.id == root)).limit(2000)))
        # children hanging off alphas without a candidate row (synced alphas)
        alpha_ids = {c.alpha_id for c in cands if c.alpha_id} | ({alpha_id} if alpha_id else set())
        extra = list(await s.scalars(select(Candidate).where(Candidate.parent_alpha_id.in_(list(alpha_ids) or ["-"]))
                                     .limit(2000)))
        known = {c.id for c in cands}
        cands += [c for c in extra if c.id not in known]
        alphas = {a.id: a for a in await s.scalars(select(Alpha).where(
            Alpha.id.in_([c.alpha_id for c in cands if c.alpha_id] or ["-"])))}
    by_alpha_cand = {c.alpha_id: c.id for c in cands if c.alpha_id}
    nodes, edges = [], []
    for c in sorted(cands, key=lambda x: x.id):
        a = alphas.get(c.alpha_id or "")
        nodes.append({"id": c.id, "alpha_id": c.alpha_id, "expression": c.expression, "generator": c.generator or c.origin,
                      "generation": c.generation, "status": c.status, "verdict": a.verdict if a else None,
                      "sharpe": a.sharpe if a else None, "fitness": a.fitness if a else None,
                      "turnover": a.turnover if a else None, "hypothesis": c.hypothesis})
        parent = c.parent_id if c.parent_id is not None else by_alpha_cand.get(c.parent_alpha_id or "")
        if parent is not None:
            edges.append({"from": parent, "to": c.id})
        elif c.parent_alpha_id:
            edges.append({"from": f"alpha:{c.parent_alpha_id}", "to": c.id})
    return {"root": root, "nodes": nodes, "edges": edges}


async def knowledge_graph(region: str | None = None, limit: int = 4000) -> dict[str, Any]:
    """Hypotheses → mechanisms → datasets with outcome counts (what worked and what failed)."""
    q = select(Candidate.cluster, Candidate.dataset_id, Candidate.hypothesis_id, Alpha.verdict).outerjoin(
        Alpha, Alpha.id == Candidate.alpha_id).where(Candidate.status == "done").order_by(Candidate.id.desc()).limit(limit)
    if region:
        q = q.where(Candidate.region == region)
    async with db.session() as s:
        rows = (await s.execute(q)).all()
        hyps = {h.id: h for h in await s.scalars(select(Hypothesis).where(
            Hypothesis.id.in_([r[2] for r in rows if r[2]] or [-1])))}
    mech: dict[str, Counter] = defaultdict(Counter)
    mech_ds: Counter = Counter()
    mech_ds_good: Counter = Counter()
    hyp_mech: Counter = Counter()
    for cluster, ds, hid, verdict in rows:
        m = cluster or "other"
        d = str(ds or "pv").split(",")[0]
        good = verdict in GOOD
        mech[m]["sims"] += 1
        mech[m]["good"] += good
        mech_ds[(m, d)] += 1
        mech_ds_good[(m, d)] += good
        if hid:
            hyp_mech[(hid, m)] += 1
    nodes = [{"id": f"m:{m}", "label": m, "kind": "mechanism", "sims": c["sims"], "good": c["good"]}
             for m, c in mech.items()]
    datasets = {d for _, d in mech_ds}
    nodes += [{"id": f"d:{d}", "label": d, "kind": "dataset"} for d in datasets]
    nodes += [{"id": f"h:{h}", "label": hyps[h].title[:40], "kind": "hypothesis", "status": hyps[h].status}
              for h in {h for h, _ in hyp_mech} if h in hyps]
    edges = [{"from": f"m:{m}", "to": f"d:{d}", "sims": n, "good": mech_ds_good[(m, d)]} for (m, d), n in mech_ds.items()]
    edges += [{"from": f"h:{h}", "to": f"m:{m}", "sims": n} for (h, m), n in hyp_mech.items() if h in hyps]
    return {"nodes": nodes, "edges": edges}


async def lessons(region: str | None = None, limit: int = 20) -> dict[str, list[dict[str, Any]]]:
    """What worked and what keeps failing (from the idea journal and repair outcomes)."""
    q = select(JournalEntry.dataset_id, JournalEntry.verdict, JournalEntry.failing_checks)
    if region:
        q = q.where(JournalEntry.region == region)
    async with db.session() as s:
        rows = (await s.execute(q.order_by(JournalEntry.id.desc()).limit(5000))).all()
        reps = (await s.execute(select(OptimizationAttempt.fix, OptimizationAttempt.target_check,
                                       OptimizationAttempt.outcome).where(OptimizationAttempt.outcome.is_not(None))
                                .limit(20000))).all()
    by_ds: dict[str, Counter] = defaultdict(Counter)
    fails: Counter = Counter()
    for ds, verdict, failing in rows:
        d = str(ds or "pv").split(",")[0]
        by_ds[d]["n"] += 1
        by_ds[d]["good"] += verdict in GOOD
        for f in failing or []:
            fails[f] += 1
    rep: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for fix, target, outcome in reps:
        rep[(fix or "?", target or "?")][outcome] += 1
    worked = sorted(({"dataset": d, "ideas": c["n"], "strong_or_better": c["good"],
                      "rate": round(c["good"] / c["n"], 3)} for d, c in by_ds.items() if c["n"] >= 5),
                    key=lambda x: -x["rate"])[:limit]
    repairs = sorted(({"fix": f, "target": t, "success": c["success"], "failure": c["failure"],
                       "rate": round(c["success"] / max(1, c["success"] + c["failure"]), 3)}
                      for (f, t), c in rep.items() if c["success"] + c["failure"] >= 3),
                     key=lambda x: -x["rate"])[:limit]
    return {"datasets": worked, "failing_checks": [{"check": k, "count": n} for k, n in fails.most_common(limit)],
            "repairs": repairs}


def _row(obj: Any) -> dict[str, Any]:
    out = {}
    for col in obj.__table__.columns:
        v = getattr(obj, col.name)
        out[col.name] = v.isoformat() if isinstance(v, datetime) else v
    return out


EXPORT_TABLES = [Hypothesis, Candidate, Alpha, OptimizationAttempt, RobustnessEvidence, CorrelationRecord,
                 Certification, AIDecision, ActivityEntry, UserDecision, JournalEntry]


async def export(path: Path | None = None, *, include_raw: bool = False) -> Path:
    """Write the research memory to a zip of JSON files. BRAIN raw payloads are left out unless asked for."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = path or (app_dir() / "exports" / f"alphago-research-memory-{stamp}.zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    counts = {}
    async with db.session() as s:
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for model in EXPORT_TABLES:
                rows = [_row(r) for r in await s.scalars(select(model))]
                if model is Alpha and not include_raw:
                    for r in rows:
                        r.pop("raw", None)
                counts[model.__tablename__] = len(rows)
                z.writestr(f"{model.__tablename__}.json", json.dumps(rows, default=str))
            z.writestr("manifest.json", json.dumps({"app_version": APP_VERSION, "schema_version": LATEST,
                                                    "exported_at": stamp, "tables": counts,
                                                    "note": "No credentials are stored in these tables."}, indent=1))
    path.write_bytes(buf.getvalue())
    return path
