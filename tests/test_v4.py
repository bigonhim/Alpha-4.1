"""AlphaGo 4.0 research platform.

All tests run offline against a throwaway database. Where an LLM or BRAIN answer is needed it is a MOCK (stubbed
function or the FakeBrain), named as such in the test; no test claims live BRAIN validation.
"""

from __future__ import annotations

import random
import types
from datetime import date, timedelta

import numpy as np
import pytest

from alphago.db import db
from alphago.db.models import Alpha, Candidate, PromptRun

# ------------------------------------------------------------------ fixtures


@pytest.fixture
async def dbenv(tmp_path):
    await db.init(tmp_path / "v4.db")
    yield tmp_path
    await db.close()


def _alpha(i: str, **kw) -> Alpha:
    base = dict(id=i, code="rank(-ts_delta(close, 5))", sharpe=1.5, fitness=1.1, turnover=0.25, verdict="strong",
                status="UNSUBMITTED", region="USA", delay=1, type="REGULAR")
    base.update(kw)
    return Alpha(**base)


# ------------------------------------------------------------------ migrations


async def test_migrations_recorded_and_data_kept_on_reopen(tmp_path):
    from sqlalchemy import select, text

    from alphago.db.migrations import LATEST, pending_on_file
    path = tmp_path / "m.db"
    await db.init(path)
    async with db.write() as s:
        s.add(_alpha("KEEP1"))
    async with db.session() as s:
        versions = [r[0] for r in (await s.execute(text("SELECT version FROM schema_migrations"))).all()]
    await db.close()
    assert LATEST in versions
    assert pending_on_file(path) == []
    await db.init(path)                       # reopening applies nothing and keeps the data
    async with db.session() as s:
        assert (await s.scalar(select(Alpha).where(Alpha.id == "KEEP1"))) is not None
    await db.close()


def test_generator_backfill_mapping():
    from alphago.db.migrations import generator_for
    assert generator_for("llm") == "llm"
    assert generator_for(None) is not None


# ------------------------------------------------------------------ allocation


def test_bound_respects_floor_and_cap():
    from alphago.engine.v4.allocation import bound
    out = bound({"a": 0.98, "b": 0.01, "c": 0.01}, floor=0.1, cap=0.6)
    assert abs(sum(out.values()) - 1.0) < 1e-3
    assert out["a"] <= 0.6 + 1e-6 and min(out.values()) >= 0.1 - 1e-6


def test_allocation_falls_back_without_samples_and_uses_thompson_with_them():
    from alphago.engine.v4.allocation import Allocation, ArmStat, decide
    few = {"llm": ArmStat("llm", n=3), "template": ArmStat("template", n=2)}
    assert decide(few, min_samples=30, floor=0.1, cap=0.6, seed=1).method == "fallback"
    many = {"llm": ArmStat("llm", n=100, reward=30, mean=0.3, enough=True),
            "template": ArmStat("template", n=100, reward=5, mean=0.05, enough=True)}
    a = decide(many, min_samples=30, floor=0.1, cap=0.6, seed=1)
    assert a.method == "thompson" and a.shares["llm"] > a.shares["template"]
    assert sum(Allocation(a.shares, "x", "", {}).counts(17).values()) == 17


def test_override_wins():
    from alphago.engine.v4.allocation import ArmStat, decide
    a = decide({"llm": ArmStat("llm"), "template": ArmStat("template")}, min_samples=30, floor=0.1, cap=0.6,
               override={"template": 1.0})
    assert a.method == "override" and a.shares["template"] == 1.0


# ------------------------------------------------------------------ KPIs


def test_wilson_interval_and_rate():
    from alphago.engine.v4.kpi import rate, wilson
    assert wilson(0, 0) == (None, None)
    lo, hi = wilson(5, 100)
    assert 0 < lo < 0.05 < hi < 0.2
    r = rate(2, 1000, 1000.0)
    assert r["value"] == 2.0 and not r["small_sample"]
    assert rate(1, 10)["small_sample"]


def test_kpi_headline_counts_unique_roots_only():
    from alphago.engine.v4.kpi import compute
    # (id, generator, status, novelty, root_id, ?, ?, ?, verdict, sharpe, fitness, turnover, robust, checks, cluster)
    def row(i, root, verdict="ready", novelty="novel", robust="robust"):
        return (i, "llm", "done", novelty, root, None, None, None, verdict, 1.5, 1.1, 0.2, robust, [], "momentum")
    rows = [row(1, 1), row(2, 1), row(3, 3), row(4, 4, novelty="near_duplicate"), row(5, 5, verdict="weak")]
    out = compute(rows)
    assert out["unique_ready"] == 2           # root 1 counted once; near-duplicate and weak excluded
    assert out["simulations"] == 5
    assert out["headline"]["value"] == pytest.approx(2 / 5 * 1000)


# ------------------------------------------------------------------ certification (missing ≠ pass)


def test_missing_checks_never_pass():
    from alphago.engine.v4.certification import official_block, overall_state, robustness_block
    a = _alpha("C1", checks=[{"name": "LOW_SHARPE", "result": "PASS", "limit": 1.25, "value": 1.5}],
               check_state=None, checked_at=None)
    off = official_block(a)
    assert off["overall"] == "PENDING"
    assert any(r["status"] == "UNAVAILABLE" for r in off["checks"])
    state, _ = overall_state(off["overall"], [], "PASS")
    assert state == "incomplete"
    assert robustness_block([])["overall"] == "UNAVAILABLE"
    assert overall_state("FAIL", [], "PASS")[0] == "blocked"
    assert overall_state("PASS", [], "UNAVAILABLE")[0] == "official_only"


# ------------------------------------------------------------------ robustness splits


def test_train_validation_test_splits_do_not_overlap():
    from alphago.engine.v4.robustness import splits
    start = date(2016, 1, 4)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(365 * 8)]
    daily = list(np.random.default_rng(0).normal(0.001, 0.01, len(dates)))
    sp = splits(dates, daily, test_years=2)
    assert set(sp) == {"train", "validation", "test"}
    assert sp["train"]["to"] < sp["validation"]["from"] <= sp["validation"]["to"] < sp["test"]["from"]
    assert splits(dates[:100], daily[:100], 2) == {}


# ------------------------------------------------------------------ decorrelation judge


def test_decorrelation_needs_measured_drop_and_kept_quality():
    from alphago.engine.v4.correlation import judge, problem_kind
    p = _alpha("P", sharpe=1.6, fitness=1.2, turnover=0.2)
    good = _alpha("G", sharpe=1.55, fitness=1.15, turnover=0.22)
    bad = _alpha("B", sharpe=0.6, fitness=0.4, turnover=0.2)
    assert judge(p, good, "self", 0.8, 0.5).success
    assert not judge(p, bad, "self", 0.8, 0.5).success
    assert not judge(p, good, "self", 0.8, 0.79).success
    unknown = judge(p, good, "self", None, 0.5)
    assert not unknown.success and "not judged" in unknown.reason
    assert problem_kind("FAIL", "PASS") == "self" and problem_kind("PASS", "FAIL") == "prod"
    assert problem_kind("PENDING", "PENDING") == "unknown"


# ------------------------------------------------------------------ TPE


def test_tpe_never_repeats_and_finds_the_best_region():
    from alphago.engine.v4.tpe import TPE, Space
    space = Space("ts_rank(close, {w})", {"w": list(range(5, 255, 5))})
    assert space.validate() == []
    t = TPE(space, startup=8, seed=3)
    seen = set()
    for _ in range(12):
        for pt in t.ask(2):
            key = pt["w"]
            assert key not in seen
            seen.add(key)
            t.tell(pt, -abs(pt["w"] - 120) / 100)
    assert abs(t.best().point["w"] - 120) <= 30
    assert Space("x({a})", {}).validate()          # a placeholder without values is an error


def test_tpe_stall_detection():
    from alphago.engine.v4.tpe import Trial, stalled
    trials = [Trial({"w": i}, 1.0 if i == 0 else 0.5) for i in range(6)]
    assert stalled(trials, 5) and not stalled(trials, 6)


# ------------------------------------------------------------------ hypotheses


def test_hypothesis_status_from_evidence():
    from alphago.engine.v4.hypotheses import status_from
    base = {"candidates": 0, "simulated": 0, "good": 0, "promising": 0, "best_abs_sharpe": None}
    assert status_from(base)[0] == "proposed"
    assert status_from({**base, "candidates": 4, "simulated": 4, "good": 1})[0] == "supported"
    assert status_from({**base, "candidates": 9, "simulated": 9, "best_abs_sharpe": 0.2})[0] == "refuted"


def test_malformed_hypothesis_card_is_flagged():
    from alphago.engine.v4.hypotheses import check_card
    from alphago.fastexpr import Catalog, FieldInfo
    from alphago.llm.schemas import ExpressionCandidate, HypothesisCard
    cat = Catalog(fields=[FieldInfo(n, "MATRIX") for n in ("close", "volume", "returns")])
    card = HypothesisCard(title="t", mechanism="reversal", rationale="r", persistence="p", data_relevance="d",
                          direction="d", horizon="days", falsification="f", fields=["made_up_field"],
                          expressions=[ExpressionCandidate(expression="rank(-ts_delta(close, 5))"),
                                       ExpressionCandidate(expression="rank(made_up_field"),
                                       ExpressionCandidate(expression="unknown_op(close)")])
    chk = check_card(card, cat, None)
    assert chk.unknown_fields == ["made_up_field"]
    assert len(chk.valid) == 1 and len(chk.invalid) == 2


# ------------------------------------------------------------------ generators


def test_grammar_expressions_validate():
    from alphago.engine.v4.generators import grammar_expression
    from alphago.fastexpr import validate
    rng = random.Random(7)
    exprs = [grammar_expression(rng, ["close", "volume", "returns"], slow=bool(i % 2)) for i in range(40)]
    assert sum(validate(e).ok for e in exprs) == len(exprs)


def test_pick_move_honours_allowed_list():
    from alphago.engine.v4.pipeline import pick_move
    rng = random.Random(1)
    assert {pick_move(rng, ["SIMPLIFY"]) for _ in range(20)} == {"SIMPLIFY"}
    assert pick_move(rng, ["NOT_A_MOVE"]) == "EXPLORE"


# ------------------------------------------------------------------ Evolution Lab (Pareto)


def test_pareto_ranks():
    from alphago.engine.v4.evolution import Point, dominates, pareto_ranks
    a = Point("A", {"sharpe": 2.0, "turnover": 0.1}, None, None, None)
    b = Point("B", {"sharpe": 1.0, "turnover": 0.3}, None, None, None)      # dominated by A
    c = Point("C", {"sharpe": 1.0, "turnover": 0.05}, None, None, None)     # trade-off with A
    d = Point("D", {"sharpe": None, "turnover": None}, None, None, None)    # nothing known: never dominated
    assert dominates(a.values, b.values) and not dominates(a.values, c.values)
    pareto_ranks([a, b, c, d], {"sharpe": "max", "turnover": "min"})
    assert (a.rank, c.rank, d.rank, b.rank) == (1, 1, 1, 2)


async def test_frontier_from_library(dbenv):
    from alphago.engine.v4.evolution import frontier
    async with db.write() as s:
        s.add(_alpha("F1", sharpe=2.0, fitness=1.5, turnover=0.1, self_corr=0.3))
        s.add(_alpha("F2", sharpe=1.3, fitness=1.0, turnover=0.4, self_corr=0.6))
        s.add(_alpha("F3", sharpe=1.4, fitness=1.0, turnover=0.2, verdict="weak"))
    pts = await frontier("USA", 1)
    assert [p.alpha_id for p in pts if p.rank == 1] == ["F1"]
    assert "F3" not in {p.alpha_id for p in pts}
    assert pts[0].corr_source == "BRAIN"


# ------------------------------------------------------------------ field intelligence


def test_field_scores_skip_unknown_parts():
    from alphago.engine.v4.fields import combine, novelty_of, relevance
    assert novelty_of(None, 100) is None
    assert novelty_of(0, 100) == 1.0 and novelty_of(100, 100) == 0.0
    assert relevance(None, "x", "y") is None
    assert relevance("analyst revisions momentum", "anl_revision", "analyst estimate revisions") > 0
    assert combine({"a": 1.0, "b": None}, {"a": 1.0, "b": 1.0}) == 1.0


async def test_field_scoring_uses_your_outcomes(dbenv):
    from alphago.db.models import DataField
    from alphago.engine.v4.fields import score_fields
    async with db.write() as s:
        s.add(DataField(id="f_used", dataset_id="ds1", region="USA", delay=1, universe="TOP3000", coverage=0.9,
                        alpha_count=10))
        s.add(DataField(id="f_new", dataset_id="ds1", region="USA", delay=1, universe="TOP3000", coverage=None,
                        alpha_count=None))
        s.add(_alpha("U1", verdict="strong"))
        s.add(Candidate(expression="rank(f_used)", settings={}, settings_hash="h", region="USA", delay=1,
                        status="done", fields=["f_used"], alpha_id="U1"))
    rows = {r.id: r for r in await score_fields("USA", 1, "TOP3000")}
    assert rows["f_used"].used == 1 and rows["f_used"].good == 1
    assert rows["f_new"].novelty is None and rows["f_new"].quality is None and rows["f_new"].success is None


# ------------------------------------------------------------------ Prompt Lab (MOCKED LLM)


def test_prompt_score_parts():
    from alphago.engine.v4.promptlab import score_output
    good, _ = score_output({"ideas": [{"expression": "rank(-ts_delta(close, 5))"}] * 3},
                           {"min_items": 3, "max_ops": 6}, schema_ok=True)
    bad, parts = score_output({"ideas": [{"expression": "rank("}]}, {"min_items": 3}, schema_ok=True)
    assert good == 100.0 and bad < good and parts["expressions_valid"] == 0
    assert score_output(None, None, schema_ok=False)[0] < 40


async def test_prompt_lab_run_compare_and_rollback_with_mocked_llm(dbenv, monkeypatch):
    from alphago.engine.v4 import promptlab as L
    from alphago.llm import llm
    from alphago.llm import prompts as P
    from alphago.llm.schemas import AlphaIdea, IdeaBatch

    async def fake_json(prompt, schema, **kw):       # MOCK: no provider is called
        idea = AlphaIdea(expression="rank(-ts_delta(close, 5))", idea="i", mechanism="reversal",
                         data_rationale="d", operator_rationale="o")
        return IdeaBatch(ideas=[idea] * (3 if "VERSION_B" not in prompt else 1))
    monkeypatch.setattr(type(llm), "configure", lambda self, api_key=None: True)
    monkeypatch.setattr(type(llm), "generate_json", lambda self, p, s, **kw: fake_json(p, s, **kw))
    v_a = await P.current_version("ideation")
    v_b = await P.set_template("ideation", P.DEFAULTS["ideation"] + "\nVERSION_B", note="test")
    assert await L.seed_default_cases("ideation") == 2
    res = await L.compare("ideation", v_a, v_b)
    assert res["A"]["mean_score"] > res["B"]["mean_score"] and res["winner"] == "A"
    async with db.session() as s:
        from sqlalchemy import func, select
        assert await s.scalar(select(func.count(PromptRun.id))) == 4
    new = await L.rollback(v_a)
    assert await P.get_template("ideation") == P.DEFAULTS["ideation"] and new
    assert "## ideation" in L.export_library()


async def test_prompt_lab_without_llm_scores_zero_not_crash(dbenv, monkeypatch):
    from alphago.engine.v4 import promptlab as L
    from alphago.llm import llm
    from alphago.llm import prompts as P
    monkeypatch.setattr(type(llm), "configure", lambda self, api_key=None: False)
    await L.seed_default_cases("ideation")
    r = await L.run_version("ideation", await P.current_version("ideation"))
    assert r["ok"] == 0 and r["mean_score"] == 0.0


# ------------------------------------------------------------------ traceability / secrets


def test_redact_drops_credentials():
    from alphago.engine.v4.trace import redact
    out = redact({"password": "x", "api_key": "y", "nested": {"Authorization": "z", "ok": 1}})
    assert out["password"] == "[redacted]" and out["api_key"] == "[redacted]"
    assert out["nested"]["Authorization"] == "[redacted]" and out["nested"]["ok"] == 1


async def test_memory_export_has_manifest_and_no_raw(dbenv):
    import json
    import zipfile

    from alphago.engine.v4 import memory
    async with db.write() as s:
        s.add(_alpha("M1", raw={"secret": "payload"}))
    path = await memory.export(dbenv / "mem.zip")
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        alphas = json.loads(z.read("alphas.json"))
    assert manifest["schema_version"] and "raw" not in alphas[0]


# ------------------------------------------------------------------ pipeline + Autopilot limits


async def test_run_pipeline_stores_new_candidates_with_identity(dbenv, monkeypatch):
    from alphago.brain.simulations import normalize_settings
    from alphago.engine.simulator import CandidateSpec
    from alphago.engine.v4 import pipeline

    async def fake_generate(arm, ctx):              # deterministic generator stand-in
        st = normalize_settings({"region": "USA", "delay": 1, "universe": "TOP3000"})
        exprs = ["rank(-ts_delta(close, 5))", "rank(ts_mean(volume, 20))", "rank(-returns)"]
        return [CandidateSpec(expression=e, settings=st, origin="template",
                              rationale={"generator": arm, "generator_version": "t", "move": ctx.move})
                for e in exprs[: ctx.n]]

    async def fake_review(specs, **kw):
        return types.SimpleNamespace(kept=specs, dropped=[])
    monkeypatch.setattr(pipeline, "generate", fake_generate)
    monkeypatch.setattr(pipeline, "review", fake_review)
    scope = {"region": "USA", "delay": 1, "universe": "TOP3000"}
    res = await pipeline.run_pipeline(scope, n=3, arms=["template"], move="EXPLORE")
    assert len(res["created"]) == 3 and res["queued"] == 0
    async with db.session() as s:
        from sqlalchemy import select
        rows = list(await s.scalars(select(Candidate)))
    assert all(c.status == "new" for c in rows)                     # waits for approval, never auto-runs
    assert all(c.generator == "template" for c in rows)


async def test_pending_candidates_are_approved_or_rejected_by_you(dbenv):
    from sqlalchemy import select

    from alphago.db.models import UserDecision
    from alphago.engine.v4 import pipeline
    async with db.write() as s:
        for i, e in enumerate(["rank(close)", "rank(volume)", "rank(returns)"]):
            s.add(Candidate(expression=e, settings={}, settings_hash=f"h{i}", region="USA", delay=1, status="new"))
        s.add(Candidate(expression="rank(open)", settings={}, settings_hash="hb", region="USA", delay=1,
                        status="new", batch_id=None))
    rows = await pipeline.pending()
    assert len(rows) == 4
    ids = sorted(c.id for c in rows)
    assert await pipeline.approve(ids[:2]) == 2
    assert await pipeline.reject(ids[2:3]) == 1
    async with db.session() as s:
        st = {c.id: c.status for c in await s.scalars(select(Candidate))}
        decisions = list(await s.scalars(select(UserDecision)))
    assert st[ids[0]] == "queued" and st[ids[2]] == "rejected_by_user" and st[ids[3]] == "new"
    assert len(decisions) == 3
    assert len(await pipeline.pending()) == 1
    from alphago.engine.simulator import simulator
    await simulator.cancel_queued()


def test_autopilot_pause_and_resume_flags():
    from alphago.engine.autopilot import Autopilot
    ap = Autopilot()
    ap.state = "running"
    ap.pause()
    assert not ap._resume.is_set()
    ap.state = "paused"
    ap.resume()
    assert ap._resume.is_set() and ap.state == "running"


def test_nothing_in_v4_submits():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "alphago" / "engine" / "v4"
    for f in root.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert ".submit_alpha(" not in text and "actions.submit(" not in text, f.name


# ------------------------------------------------------------------ UI smoke


V4_PAGES = [
    ("/command", ["Research Command Center", "Unique ready / 1,000 sims (30 d)", "Emergency stop"]),
    ("/ideation", ["Hypothesis Studio", "Generate with AI"]),
    ("/fields", ["Field Intelligence", "Score fields"]),
    ("/generators", ["Generator Dashboard", "Run the unified pipeline", "Pending approval", "Approve & queue selected"]),
    ("/evolution", ["Evolution Lab", "Breed (wait for approval)"]),
    ("/tpe", ["Parameter Search Lab", "Start search"]),
    ("/repair", ["Repair & Decorrelation", "Diagnose"]),
    ("/certify", ["Certification", "Certification queue"]),
    ("/memory", ["Research Memory", "Export archive"]),
    ("/prompts", ["Prompt Lab", "A/B compare", "Roll back to version A"]),
    ("/platform", ["BRAIN Platform", "AI decisions (traceability)"]),
    ("/autopilot", ["Pause", "Emergency stop", "Autopilot 2.0 limits"]),
]


@pytest.mark.parametrize("path,texts", V4_PAGES, ids=[p for p, _ in V4_PAGES])
async def test_v4_page_builds(dbenv, monkeypatch, path, texts):
    from nicegui.testing.user_simulation import user_simulation

    from alphago import background
    from alphago.ui.layout import root
    monkeypatch.setattr(background, "autostart_enabled", lambda: False)
    async with db.write() as s:
        s.add(_alpha("UI4", verdict="ready"))
    async with user_simulation(root=root) as user:
        await user.open(path)
        for t in texts:
            await user.should_see(t)


# ------------------------------------------------------------------ performance (local, no BRAIN)


def test_performance_pareto_and_tpe_are_fast():
    import time

    from alphago.engine.v4.evolution import Point, pareto_ranks
    from alphago.engine.v4.tpe import TPE, Space
    rng = np.random.default_rng(0)
    pts = [Point(str(i), {"sharpe": float(rng.normal(1.3, 0.3)), "fitness": float(rng.normal(1, 0.2)),
                          "turnover": float(rng.uniform(0.05, 0.6)), "ops": float(rng.integers(2, 9)),
                          "corr": float(rng.uniform(0.2, 0.8))}, None, None, None) for i in range(600)]
    t0 = time.perf_counter()
    pareto_ranks(pts)
    assert time.perf_counter() - t0 < 10.0
    t = TPE(Space("f({a},{b})", {"a": list(range(40)), "b": list(range(40))}), startup=10, seed=1)
    t0 = time.perf_counter()
    for _ in range(30):
        for p in t.ask(4):
            t.tell(p, -abs(p["a"] - 20) - abs(p["b"] - 10))
    assert time.perf_counter() - t0 < 10.0
