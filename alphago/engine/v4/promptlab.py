"""Prompt Lab (AlphaGo 4.0, Part 17): test cases, scored runs, A/B comparison and rollback of prompt versions.

- A test case is a fixed set of template variables plus expectations the output must meet.
- A run renders ONE specific stored version of a prompt (not necessarily the live one) with a case's variables, calls
  the configured LLM, and scores the output:
    schema      the output parsed into the prompt's structured schema (PURPOSES)            40 points
    expectations min_items / must_mention / max_ops met                                     30 points
    expressions  share of FASTEXPR expressions that pass the LOCAL validator (syntax and    30 points
                 the built-in operator list; this is not a BRAIN check)
- Each run is stored (`PromptRun`) and traced as an AI decision; A/B compares two versions over the same cases.
- Rollback restores an older version as the live template (itself a new version, so nothing is lost).

Scores measure output shape and validity only. Whether a prompt version produces better alphas is answered by the
version's simulated outcomes (Research History / Generator Dashboard), never by these scores.
"""

from __future__ import annotations

import time
from statistics import mean
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select

from ...db import db
from ...db.models import PromptRun, PromptTestCase, PromptVersion
from ...fastexpr import compute_metrics, validate
from ...llm import prompts as P
from .trace import ai_decision

# Variables a template commonly needs: used when a case leaves one out, so a run never fails on a missing name.
COMMON_VARS: dict[str, Any] = {
    "n": 3, "goal": "Sharpe >= 1.25 and Fitness >= 1.0 with low self-correlation", "move": "EXPLORE",
    "move_hint": "a new idea on this data", "themes": "momentum, reversal, value", "settings": "USA D1 TOP3000",
    "dataset_context": "Fields: close, volume, returns, cap, adv20 (pv1).", "examples": "", "avoid": "",
    "review_examples": "", "hypothesis": "", "region": "USA", "delay": 1, "universe": "TOP3000",
}

DEFAULT_CASES: dict[str, list[dict[str, Any]]] = {
    "ideation": [
        {"label": "Price-volume, 3 ideas", "variables": {"n": 3},
         "expectations": {"min_items": 3, "max_ops": 6}},
        {"label": "Hypothesis-led (volume reversal)",
         "variables": {"n": 3, "hypothesis": "Stocks with abnormal volume and a sharp price fall partly revert"},
         "expectations": {"min_items": 3, "max_ops": 6, "must_mention": ["volume"]}},
    ],
}


def schema_for(name: str) -> type[BaseModel] | None:
    from ...llm import schemas
    purpose = P.PURPOSES.get(name)
    return getattr(schemas, purpose[1], None) if purpose and purpose[1] else None


async def cases(name: str) -> list[PromptTestCase]:
    async with db.session() as s:
        return list(await s.scalars(select(PromptTestCase).where(PromptTestCase.prompt_name == name)
                                    .order_by(PromptTestCase.id)))


async def save_case(name: str, label: str, variables: dict[str, Any], expectations: dict[str, Any] | None = None,
                    case_id: int | None = None) -> int:
    async with db.write() as s:
        row = await s.get(PromptTestCase, case_id) if case_id else None
        if row is None:
            row = PromptTestCase(prompt_name=name, label=label, variables=variables, expectations=expectations)
            s.add(row)
        else:
            row.label, row.variables, row.expectations = label, variables, expectations
        await s.flush()
        return row.id


async def delete_case(case_id: int) -> None:
    """Test cases are user inputs, not research memory: they can be deleted (their past runs are kept)."""
    async with db.write() as s:
        row = await s.get(PromptTestCase, case_id)
        if row is not None:
            await s.delete(row)


async def seed_default_cases(name: str) -> int:
    """Add the built-in cases for a prompt if it has none yet. Returns how many were added."""
    if await cases(name):
        return 0
    added = 0
    for c in DEFAULT_CASES.get(name, []):
        await save_case(name, c["label"], c["variables"], c.get("expectations"))
        added += 1
    return added


def _items(obj: Any) -> list[Any]:
    """The list of items in a structured output (ideas, hypotheses, reviews, ...)."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list):
                return v
    return obj if isinstance(obj, list) else []


def _expressions(items: list[Any]) -> list[str]:
    return [i["expression"] for i in items if isinstance(i, dict) and isinstance(i.get("expression"), str)]


def score_output(output: Any, expectations: dict[str, Any] | None, *, schema_ok: bool) -> tuple[float, dict]:
    """Score 0..100 (see the module docstring). Pure: no I/O, used by tests."""
    exp = expectations or {}
    parts: dict[str, Any] = {"schema": 40.0 if schema_ok else 0.0}
    items = _items(output)
    text = str(output.model_dump() if isinstance(output, BaseModel) else output).lower()
    checks: list[bool] = []
    if "min_items" in exp:
        checks.append(len(items) >= int(exp["min_items"]))
        parts["items"] = len(items)
    for word in exp.get("must_mention") or []:
        checks.append(str(word).lower() in text)
    exprs = _expressions(items)
    valid = 0
    over = 0
    for e in exprs:
        r = validate(e)
        valid += r.ok
        if exp.get("max_ops") and r.ok:
            try:
                over += compute_metrics(e).operator_count > int(exp["max_ops"])
            except Exception:  # noqa: BLE001 - a metric failure counts as over the limit
                over += 1
    if exp.get("max_ops") and exprs:
        checks.append(over == 0)
    parts["expectations"] = round(30.0 * (sum(checks) / len(checks)), 1) if checks else (30.0 if schema_ok else 0.0)
    parts["expressions_total"], parts["expressions_valid"] = len(exprs), valid
    parts["expressions"] = round(30.0 * valid / len(exprs), 1) if exprs else (30.0 if schema_ok else 0.0)
    parts["over_op_limit"] = over
    return round(parts["schema"] + parts["expectations"] + parts["expressions"], 1), parts


async def run_case(name: str, version_id: int, case: PromptTestCase) -> PromptRun:
    """Render a stored version with the case's variables, call the LLM, score and store the run."""
    from ...llm import llm
    async with db.session() as s:
        version = await s.get(PromptVersion, version_id)
    if version is None or version.name != name:
        raise KeyError(f"version {version_id} of {name}")
    variables = {**COMMON_VARS, **(case.variables or {})}
    schema = schema_for(name)
    t0 = time.perf_counter()
    output: Any = None
    error = None
    ok = False
    try:
        prompt = P._env.from_string(version.text).render(**variables)
        if not llm.configure():
            raise RuntimeError("No LLM provider is configured (LLM Integration page)")
        if schema is not None:
            output = await llm.generate_json(prompt, schema, role="ideation", purpose=f"promptlab:{name}")
            ok = True
        else:
            output = await llm.generate_text(prompt, role="ideation", purpose=f"promptlab:{name}")
            ok = bool(str(output).strip())
    except Exception as exc:  # noqa: BLE001 - every failure is a scored (0) run, never a crash
        error = f"{type(exc).__name__}: {exc}"[:2000]
    latency = int((time.perf_counter() - t0) * 1000)
    score, parts = score_output(output, case.expectations, schema_ok=ok) if ok else (0.0, {"error": True})
    dumped = output.model_dump() if isinstance(output, BaseModel) else output
    async with db.write() as s:
        row = PromptRun(prompt_name=name, version_id=version_id, case_id=case.id, model=llm.label, ok=ok,
                        score=score, scores=parts, output=dumped, error=error, latency_ms=latency)
        s.add(row)
        await s.flush()
        run_id = row.id
    await ai_decision("prompt_lab_run", inputs={"case": case.label, "variables": case.variables},
                      output={"score": score, "parts": parts}, action="scored", prompt_name=name,
                      prompt_version=version_id, model=llm.label, refs={"prompt_run": run_id}, ok=ok, error=error)
    row.id = run_id
    return row


async def run_version(name: str, version_id: int, case_ids: list[int] | None = None) -> dict[str, Any]:
    all_cases = await cases(name)
    chosen = [c for c in all_cases if not case_ids or c.id in case_ids]
    runs = [await run_case(name, version_id, c) for c in chosen]
    return summarize(version_id, runs)


def summarize(version_id: int, runs: list[PromptRun]) -> dict[str, Any]:
    return {"version_id": version_id, "runs": len(runs), "ok": sum(r.ok for r in runs),
            "mean_score": round(mean([r.score or 0.0 for r in runs]), 1) if runs else None,
            "mean_latency_ms": int(mean([r.latency_ms or 0 for r in runs])) if runs else None,
            "run_ids": [r.id for r in runs]}


async def compare(name: str, version_a: int, version_b: int, case_ids: list[int] | None = None) -> dict[str, Any]:
    """A/B: both versions over the same cases. The winner needs a lead of at least 5 points, otherwise 'tie'."""
    a = await run_version(name, version_a, case_ids)
    b = await run_version(name, version_b, case_ids)
    winner = "tie"
    if a["mean_score"] is not None and b["mean_score"] is not None:
        if a["mean_score"] - b["mean_score"] >= 5:
            winner = "A"
        elif b["mean_score"] - a["mean_score"] >= 5:
            winner = "B"
    res = {"prompt": name, "A": a, "B": b, "winner": winner,
           "note": "Scores measure output shape and validity on these cases, not alpha quality in BRAIN."}
    await ai_decision("prompt_lab_ab", inputs={"A": version_a, "B": version_b, "cases": case_ids},
                      output=res, action=f"winner {winner}", prompt_name=name)
    return res


async def history(name: str, limit: int = 200) -> list[PromptRun]:
    async with db.session() as s:
        return list(await s.scalars(select(PromptRun).where(PromptRun.prompt_name == name)
                                    .order_by(PromptRun.id.desc()).limit(limit)))


async def version_scores(name: str) -> dict[int, dict[str, Any]]:
    """Mean Prompt Lab score per version (from stored runs)."""
    out: dict[int, list[PromptRun]] = {}
    for r in await history(name, 5000):
        if r.version_id is not None:
            out.setdefault(r.version_id, []).append(r)
    return {v: summarize(v, rs) for v, rs in out.items()}


async def rollback(version_id: int, actor: str = "user") -> int:
    """Make an older version live again (recorded as a new 'restored' version)."""
    from .trace import user_decision
    new_id = await P.restore_version(version_id)
    await user_decision("prompt_version", version_id, "rollback", note=f"restored as version #{new_id} by {actor}")
    return new_id


def export_library() -> str:
    """The prompt library as Markdown (defaults; purpose and schema of each)."""
    lines = ["# AlphaGo 4.0 prompt library", "",
             "Default text of every prompt. Your edits are stored as versions in the app database.", ""]
    for name, text in P.DEFAULTS.items():
        purpose, schema = P.PURPOSES.get(name, ("(no purpose recorded)", None))
        lines += [f"## {name}", "", f"- Purpose: {purpose}", f"- Output schema: {schema or 'free text'}", "",
                  "```jinja", text.rstrip(), "```", ""]
    return "\n".join(lines)
