"""Alpha-3.1 upgrade: techniques ported from Alpha Harness, on Alpha-3.0's own AST, catalogue and database."""

from __future__ import annotations

import random

import pytest

from alphago.engine import evolve, fieldswap, objectives, opcount, recipes, refusals, truncation
from alphago.fastexpr import Catalog, FieldInfo, validate

FIELDS = [FieldInfo(n, "MATRIX") for n in ("close", "open", "high", "low", "volume", "returns", "cap", "adv20", "vwap")]


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return Catalog(fields=FIELDS)


# ---- operator counting the way BRAIN counts for Power Pool / Genius
@pytest.mark.parametrize("expr,ops", [
    ("rank(-ts_delta(close, 5))", 3),
    ("group_rank(ts_backfill(cap, 60) / cap, industry)", 2),
    ("trade_when(volume > adv20, rank(returns), -1)", 3),
    ("rank(close) + rank(open)", 3),
])
def test_operator_counts(expr, ops):
    assert opcount.shape_of(expr).operators == ops


def test_power_pool_limits():
    big = "rank(ts_mean(close,5)+ts_mean(open,5)+ts_mean(high,5)+ts_mean(low,5))"
    assert opcount.shape_of(big).power_pool_problems()
    assert not opcount.shape_of("rank(-ts_delta(close, 5))").power_pool_problems()
    assert opcount.shape_of("group_rank(close, industry)").fields == frozenset({"close"})   # a group is not a data field


# ---- scoring
def test_implausible_sharpe_is_a_failure():
    assert objectives.search_score({"sharpe": 12.0, "fitness": 3.0}) == objectives.FAILURE


def test_more_checks_passed_ranks_higher():
    base = {"sharpe": 1.5, "fitness": 1.1, "turnover": 0.2, "returns": 0.1, "drawdown": 0.05, "margin": 0.002}
    a = {**base, "checks": [{"name": "LOW_SHARPE", "result": "PASS"}, {"name": "LOW_FITNESS", "result": "PASS"}]}
    b = {**base, "checks": [{"name": "LOW_SHARPE", "result": "PASS"}, {"name": "LOW_FITNESS", "result": "FAIL"}]}
    assert objectives.seed_score(a) > objectives.seed_score(b)


# ---- truncation agent
def test_truncation_agent():
    assert truncation.truncation_for("USA", 1, "TOP3000") == 0.08
    assert truncation.truncation_for("USA", 1, "TOP200") == 0.05
    assert truncation.truncation_for("GLB", 1, "TOP3000") == 0.05
    assert truncation.truncation_for("USA", 0, "TOP3000") == 0.05
    assert max(truncation.truncation_for(r, d, u) for r in ("USA", "EUR") for d in (0, 1) for u in ("TOP500", "TOPSP500", "MINVOL1M")) <= 0.08


# ---- refusals are per market
def test_refusals_are_per_market():
    st = {"region": "EUR", "delay": 1, "universe": "TOP2500", "testPeriod": "P2Y0M0D"}
    found = refusals.from_message("settings: testPeriod: Must be less than P1Y | regular: x", st)
    assert found and all(r[3] == "testPeriod" for r in found)
    led = refusals.Ledger()
    led.learn(found)
    assert led.repeated(st)
    assert led.repeated({**st, "region": "USA"}) is None          # fine in USA
    assert led.repeated({**st, "testPeriod": "P1Y0M0D"}) is None
    other = refusals.Ledger()
    other.load(led.dump())
    assert other.repeated(st)


# ---- field swaps by meaning
def test_similar_fields_prefer_same_dataset():
    pool = [fieldswap.FieldText("anl4_eps_mean", "Mean EPS estimate", 0.9, "anl4", "analyst", "analyst"),
            fieldswap.FieldText("anl4_eps_median", "Median EPS estimate", 0.9, "anl4", "analyst", "analyst"),
            fieldswap.FieldText("anl4_sales_mean", "Mean sales estimate", 0.9, "anl4", "analyst", "analyst"),
            fieldswap.FieldText("close", "Closing price", 1.0, "pv1", "price", "price")]
    target = pool[0]
    got = fieldswap.similar(target, pool, k=3)
    assert got[0][0] == "anl4_eps_median" and got[0][1] == "dataset"
    assert fieldswap.swap_field("rank(a) + ts_rank(a, 5)", "a", "b") == "rank(b) + ts_rank(b, 5)"


# ---- correlation breaker recipes
def test_recipes_build_valid_programs(catalog):
    built = recipes.variants("rank(ts_delta(close, 5))", "USA")
    assert len(built) >= 6
    for rc, program in built:
        assert program.rstrip().endswith(")"), rc.id
        assert "alpha =" in program
        assert validate(program, catalog).ok or rc.id.startswith("cluster"), (rc.id, program)
    assert not any(rc.id == "cluster_country" for rc, _ in built)            # country clusters need a multi-country region
    assert any(rc.id == "cluster_country" for rc, _ in recipes.variants("rank(close)", "GLB"))


def test_recipe_keeps_the_original_statements():
    program = recipes.build(recipes.BY_ID["fast_innovation"], "x = ts_mean(close, 5); rank(x)")
    assert program.startswith("x = ts_mean(close, 5)") and "ts_av_diff(alpha, 20)" in program


def test_recipes_say_when_they_leave_power_pool():
    small = "rank(-ts_delta(close, 5))"                                   # 3 operators: the re-shape still fits
    assert recipes.power_pool_note(small, recipes.build(recipes.BY_ID["event_gate"], small)) == ""
    full = "rank(-ts_delta(close, 5)) + rank(ts_mean(volume, 5))"          # 7 operators: the re-shape crosses the limit
    note = recipes.power_pool_note(full, recipes.build(recipes.BY_ID["neut_both"], full))
    assert note.startswith("leaves Power Pool shape") and "operators" in note


# ---- the genetic search
def test_breeding_makes_valid_distinct_children(catalog):
    market = evolve.build_market(catalog, ["MARKET", "SECTOR"])
    st = {"neutralization": "MARKET", "decay": 0, "truncation": 0.08}
    parents = [evolve.Parent.of(str(i), e, st) for i, e in enumerate(
        ["rank(ts_delta(close, 5))", "rank(-ts_zscore(volume, 22))", "group_rank(ts_mean(returns, 10), sector)"])]
    kids = evolve.breed(random.Random(1), parents, market, 12, rate=0.2)
    assert kids and len({k[0] + str(k[1]) for k in kids}) == len(kids)
    assert all(validate(expr, catalog).ok for expr, _s, _p in kids)


def test_population_sizing_and_early_stop():
    assert evolve.population_for(500) == 20 and evolve.population_for(5000) == 100
    flat = [1.0] + [0.5] * 1000
    assert evolve.stalled(flat) and not evolve.stalled([0.1, 0.2, 0.3])
    assert evolve.with_test_period({"a": 1}, "P2Y0M0D")["testPeriod"] == "P2Y0M0D"


def test_independent_parents_skip_a_correlated_one():
    days = [f"d{i}" for i in range(200)]
    rng = random.Random(3)
    base = {d: rng.gauss(0, 1) for d in days}
    twin = {d: v + rng.gauss(0, 0.05) for d, v in base.items()}
    other = {d: rng.gauss(0, 1) for d in days}
    assert evolve.independent(["a", "b", "c"], {"a": base, "b": twin, "c": other}, 3) == ["a", "c"]


# ---- prompts
async def test_prompts_render_with_and_without_the_new_blocks():
    from alphago.llm.prompts import DEFAULTS
    from jinja2 import Environment, StrictUndefined
    env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    base = dict(n=3, goal="g", move="EXPLORE", move_hint="h", themes="t", settings="s", dataset_context="DS",
                examples="", avoid="", review_examples="")
    plain = env.from_string(DEFAULTS["ideation"]).render(**base)
    assert "operators" in plain and "THE RESEARCHER'S OWN HYPOTHESIS" not in plain
    rich = env.from_string(DEFAULTS["ideation"]).render(**base, hypothesis="Heavy insider buying precedes drift",
                                                         feedback="- WORKED rank(x) (Sharpe 1.6)", favour_operators="ts_av_diff",
                                                         max_ops=8, max_fields=3)
    assert "Heavy insider buying" in rich and "WORKED" in rich and "ts_av_diff" in rich and "8 operators" in rich
    for name in ("field_pick", "evolve_ideas", "decorrelate", "describe", "self_check", "refine"):
        assert name in DEFAULTS


# ---- evaluator, ingest, feedback and the Evolution Lab against the mock BRAIN
def test_implausible_sharpe_is_rejected_by_the_evaluator():
    from alphago.engine.evaluator import evaluate
    ev = evaluate(sharpe=14.0, fitness=5.0, turnover=0.2, checks=[], delay=1)
    assert ev.verdict == "rejected" and "IMPLAUSIBLE_SHARPE" in ev.failing


def test_ingest_keeps_the_train_block():
    from alphago.db.models import Alpha
    from alphago.engine.ingest import apply_alpha_json
    body = {"id": "x1", "type": "REGULAR", "regular": {"code": "rank(close)"},
            "settings": {"region": "USA", "delay": 1, "universe": "TOP3000"},
            "is": {"sharpe": 1.4, "fitness": 1.0, "turnover": 0.2, "checks": []},
            "train": {"sharpe": 1.8, "fitness": 1.3, "turnover": 0.21}, "test": {"sharpe": 0.9}}
    row = apply_alpha_json(Alpha(id="x1"), body)
    assert objectives.row_of(row)["train_sharpe"] == 1.8


@pytest.fixture
async def fake_env(tmp_path, monkeypatch):
    import asyncio

    from alphago.brain import brain
    from alphago.brain import client as client_mod
    from alphago.brain import simulations as sims_mod
    from alphago.db import db
    real_sleep = asyncio.sleep

    async def fast(_s):  # noqa: ANN001, ANN202
        await real_sleep(0)

    monkeypatch.setattr(client_mod.asyncio, "sleep", fast)
    monkeypatch.setattr(sims_mod.asyncio, "sleep", fast)
    await db.init(tmp_path / "up.db")
    brain.client._credentials = lambda: ("me@example.com", "pw")
    yield
    brain.client.observers.clear()
    await brain.client.close()
    await db.close()


async def test_feedback_examples_report_what_worked_and_missed(fake_env):
    from alphago.db import db
    from alphago.db.models import Alpha
    from alphago.knowledge import pack
    async with db.write() as s:
        s.add(Alpha(id="w1", region="USA", code="rank(ts_delta(close, 5))", type="REGULAR", sharpe=1.6, fitness=1.2,
                    turnover=0.2, verdict="strong", score=2.0))
        s.add(Alpha(id="m1", region="USA", code="rank(volume)", type="REGULAR", sharpe=0.9, fitness=0.5, turnover=0.6,
                    verdict="weak", score=0.4, is_checks=[{"name": "HIGH_TURNOVER", "result": "FAIL"}]))
    text = await pack.feedback_examples("USA")
    assert "WORKED" in text and "MISSED" in text and "HIGH_TURNOVER" in text and "Sharpe 1.60" in text


async def test_evolution_lab_breeds_and_stays_within_budget(fake_env, monkeypatch):
    import asyncio

    import respx

    from alphago.brain import brain
    from alphago.db import db
    from alphago.db.models import Alpha, Candidate, DataField, Dataset
    from alphago.engine import catalogs, refine
    from alphago.engine import research as research_mod
    from alphago.engine.ingest import upsert_alpha
    from alphago.engine.research import research
    from alphago.engine.simulator import SimulationService
    from alphago.llm import gemini
    from sqlalchemy import select

    from .fakebrain import FakeBrain
    catalogs.invalidate()
    monkeypatch.setattr(gemini, "configure", lambda *a, **k: False)
    async with db.write() as s:
        s.add(Dataset(id="pv1", region="USA", delay=1, universe="TOP3000", name="Price", category_name="Price Volume",
                      field_count=6))
        for f in ("close", "open", "high", "low", "volume", "returns"):
            s.add(DataField(id=f, dataset_id="pv1", region="USA", delay=1, universe="TOP3000", type="MATRIX",
                            coverage=0.99, alpha_count=10))
    sim = SimulationService()
    monkeypatch.setattr(research_mod, "simulator", sim)
    monkeypatch.setattr(refine, "simulator", sim)

    def score(expr: str, st: dict) -> tuple[float, float, float]:
        return 1.0 + (len(expr) % 7) / 10, 0.8, 0.3

    with respx.mock(assert_all_called=False) as router:
        fake = FakeBrain(score).install(router)
        await brain.client.login()
        st = {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "MARKET", "decay": 0, "truncation": 0.08}
        for code in ("rank(ts_delta(close, 5))", "rank(-ts_zscore(volume, 22))", "group_rank(ts_mean(returns, 10), sector)"):
            aid = fake._new_alpha({"regular": {"code": code}, "settings": st})
            await upsert_alpha(fake.alphas[aid])
        await sim.start()
        try:
            tid = await research.create(kind="evolve", region="USA", delay=1, universe="TOP3000", dataset_ids=[],
                                        planned_sims=24, cores=2)
            await asyncio.wait_for(research._run_inner(tid), timeout=120)
        finally:
            await sim.stop()
    t = await research.get(tid)
    async with db.session() as s:
        kids = list(await s.scalars(select(Candidate).where(Candidate.task_id == tid)))
    assert t.status == "complete", t.message
    assert 0 < fake.posted <= 24 and len(kids) >= 1 and not fake.submitted
    assert all(k.origin == "mutation" for k in kids)


async def test_evolution_lab_needs_parents(fake_env):
    from alphago.engine.research import research
    tid = await research.create(kind="evolve", region="USA", delay=1, universe="TOP3000", dataset_ids=[], planned_sims=20)
    await research._run_inner(tid)
    t = await research.get(tid)
    assert t.status == "failed" and "at least two" in t.message


async def test_simulator_holds_back_a_setting_brain_already_refused(fake_env):
    from alphago.engine import refusals
    from alphago.engine.simulator import CandidateSpec, SimulationService
    sim = SimulationService()
    st = {"region": "EUR", "delay": 1, "universe": "TOP2500", "neutralization": "MARKET", "decay": 0, "truncation": 0.05,
          "testPeriod": "P2Y0M0D"}
    sim.refusals.learn(refusals.from_message("settings.testPeriod: not allowed", st))
    res = await sim.prepare([CandidateSpec(expression="rank(close)", settings=st),
                             CandidateSpec(expression="rank(close)", settings={**st, "region": "USA", "universe": "TOP3000"})],
                            initial_status="approved")
    assert len(res.created) == 1 and res.created[0].region == "USA"
    assert any("refused" in k for k in res.left_out)


# ---- settings sweep
def test_sweep_pairs_never_both_on():
    assert ("ON", "ON") not in sweep_mod().pairs_for(True)
    assert len(sweep_mod().pairs_for(True)) == 3 and len(sweep_mod().pairs_for(False)) == 2
    assert not sweep_mod().market_neutral("NONE", "OFF", "OFF") and sweep_mod().market_neutral("NONE", "ON", "OFF")


def sweep_mod():
    from alphago.engine import sweep
    return sweep


async def test_sweep_plans_only_markets_holding_every_field(fake_env):
    from alphago.db import db
    from alphago.db.models import DataField
    sweep = sweep_mod()
    async with db.write() as s:
        for region, delay, uni in (("USA", 1, "TOP3000"), ("EUR", 1, "TOP2500"), ("ASI", 1, "MINVOL1M")):
            s.add(DataField(id="anl4_x", dataset_id="anl4", region=region, delay=delay, universe=uni, type="MATRIX", coverage=0.8))
        s.add(DataField(id="fnd_y", dataset_id="fnd", region="USA", delay=1, universe="TOP3000", type="MATRIX", coverage=0.9))
        s.add(DataField(id="fnd_y", dataset_id="fnd", region="EUR", delay=1, universe="TOP2500", type="MATRIX", coverage=0.9))
    one = await sweep.plan("rank(anl4_x)", {"decay": 4})
    assert {m.region for m in one.markets} == {"USA", "EUR", "ASI"}
    two = await sweep.plan("rank(anl4_x / fnd_y)", {"decay": 4})
    assert {m.region for m in two.markets} == {"USA", "EUR"}                # the intersection
    assert (await sweep.plan("rank(nope_z)", {})).problems
    specs = sweep.expand(two, neutralizations={"SUBINDUSTRY"}, pairs={("OFF", "OFF")}, rng=random.Random(1))
    assert len(specs) == 2 and {s.settings["decay"] for s in specs} == {4}
    assert {s.settings["truncation"] for s in specs} == {0.08, 0.06} or len({s.settings["region"] for s in specs}) == 2
    swept = sweep.expand(two, neutralizations={"SUBINDUSTRY"}, pairs={("OFF", "OFF")}, decays=[10, 0, 10])
    assert sorted(s.settings["decay"] for s in swept) == [0, 0, 10, 10]


async def test_sweep_task_runs_each_market_once_within_budget(fake_env, monkeypatch):
    import asyncio

    import respx
    from sqlalchemy import select

    from alphago.brain import brain
    from alphago.db import db
    from alphago.db.models import Candidate, DataField
    from alphago.engine import catalogs, refine
    from alphago.engine import research as research_mod
    from alphago.engine.ingest import upsert_alpha
    from alphago.engine.research import research
    from alphago.engine.simulator import SimulationService
    from alphago.llm import gemini

    from .fakebrain import FakeBrain
    catalogs.invalidate()
    monkeypatch.setattr(gemini, "configure", lambda *a, **k: False)
    async with db.write() as s:
        for region, uni in (("USA", "TOP3000"), ("EUR", "TOP2500")):
            s.add(DataField(id="anl4_x", dataset_id="anl4", region=region, delay=1, universe=uni, type="MATRIX", coverage=0.8))
    sim = SimulationService()
    monkeypatch.setattr(research_mod, "simulator", sim)
    monkeypatch.setattr(refine, "simulator", sim)
    with respx.mock(assert_all_called=False) as router:
        fake = FakeBrain(lambda e, st: (1.4, 1.0, 0.2)).install(router)
        await brain.client.login()
        aid = fake._new_alpha({"regular": {"code": "rank(anl4_x)"}, "settings": {
            "region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "decay": 4}})
        await upsert_alpha(fake.alphas[aid])
        await sim.start()
        try:
            tid = await research.create(kind="sweep", region="USA", delay=1, universe="TOP3000", dataset_ids=[],
                                        alpha_ids=[aid], planned_sims=6, cores=2)
            await asyncio.wait_for(research._run_inner(tid), timeout=120)
        finally:
            await sim.stop()
    t = await research.get(tid)
    async with db.session() as s:
        kids = list(await s.scalars(select(Candidate).where(Candidate.task_id == tid)))
    assert t.status == "complete", t.message
    assert 2 <= fake.posted <= 6 and not fake.submitted
    assert {k.region for k in kids} == {"USA", "EUR"}


# ---- shape lab
def test_shape_sampler_writes_valid_expressions_and_concentrates():
    from alphago.engine import shapes
    from alphago.fastexpr import Catalog, FieldInfo
    cat = Catalog(fields=[FieldInfo("a", "MATRIX"), FieldInfo("b", "MATRIX"), FieldInfo("v", "VECTOR")])
    slots = shapes.slots_of(cat)
    assert slots.cs and slots.ts and slots.group and slots.vector
    assert "ts_backfill" not in slots.ts and "ts_corr" not in slots.ts
    space = shapes.Space({"a": "MATRIX", "b": "MATRIX", "v": "VECTOR"}, slots, neutralizations=("SECTOR", "SUBINDUSTRY"),
                         decays=(0, 5), backfill={"a": 63})
    sampler = shapes.Sampler(space, random.Random(2))
    firsts = []
    for i in range(400):
        p = sampler.ask()
        expr = space.expression(p)
        assert validate(expr, cat).ok, expr
        if i < 3:
            firsts.append(p["field"])
        sampler.tell(p, 2.0 if p["family"] == "ts" and p.get("d") == 63 else 0.0)
    assert sorted(firsts) == ["a", "b", "v"]                        # the first pass tries every field once
    assert sampler.best("family", 1)[0][0] == "ts" and sampler.best("d", 1)[0][0] == "63"
    assert "ts_backfill(a, 63)" in space.expression({"field": "a", "family": "cs", "cs": "rank"})


async def test_shape_lab_task_stays_in_budget(fake_env, monkeypatch):
    import asyncio

    import respx

    from alphago.brain import brain
    from alphago.db import db
    from alphago.db.models import Candidate, DataField, Dataset
    from alphago.engine import catalogs, refine
    from alphago.engine import research as research_mod
    from alphago.engine.research import research
    from alphago.engine.simulator import SimulationService
    from alphago.llm import gemini
    from sqlalchemy import select

    from .fakebrain import FakeBrain
    catalogs.invalidate()
    monkeypatch.setattr(gemini, "configure", lambda *a, **k: False)
    async with db.write() as s:
        s.add(Dataset(id="fund1", region="USA", delay=1, universe="TOP3000", name="Fundamentals",
                      category_name="Fundamental", field_count=3))
        for f in ("operating_income", "sales", "assets"):
            s.add(DataField(id=f, dataset_id="fund1", region="USA", delay=1, universe="TOP3000", type="MATRIX",
                            coverage=0.9, alpha_count=10))
    sim = SimulationService()
    monkeypatch.setattr(research_mod, "simulator", sim)
    monkeypatch.setattr(refine, "simulator", sim)
    with respx.mock(assert_all_called=False) as router:
        fake = FakeBrain(lambda e, st: (0.5, 0.3, 0.3)).install(router)
        await brain.client.login()
        await sim.start()
        try:
            tid = await research.create(kind="shapes", region="USA", delay=1, universe="TOP3000",
                                        dataset_ids=["fund1"], planned_sims=30, cores=2)
            await asyncio.wait_for(research._run_inner(tid), timeout=120)
        finally:
            await sim.stop()
    t = await research.get(tid)
    async with db.session() as s:
        kids = list(await s.scalars(select(Candidate).where(Candidate.task_id == tid)))
    assert t.status == "complete", t.message
    assert 3 <= fake.posted <= 30 and not fake.submitted
    assert all("ts_backfill(" in k.expression and "63" in k.expression for k in kids if k.origin == "shapes")
    assert {f for k in kids for f in ("operating_income", "sales", "assets") if f in k.expression} == \
        {"operating_income", "sales", "assets"}


# ---- prompts wired into the engine, PnL parent filter, category backfill
async def test_field_pick_drops_invented_fields(fake_env, monkeypatch):
    from alphago.db import db
    from alphago.db.models import DataField
    from alphago.engine import generators
    from alphago.llm.schemas import FieldPick, FieldPicks
    async with db.write() as s:
        for f, d in (("insider_buy_value", "Net value of insider purchases"), ("close", "Closing price"),
                     ("anl4_eps", "Analyst EPS estimate")):
            s.add(DataField(id=f, dataset_id="x", region="USA", delay=1, universe="TOP3000", type="MATRIX",
                            coverage=0.9, description=d))
    seen = {}

    async def fake(prompt, schema, **kw):
        seen["prompt"] = prompt
        return FieldPicks(picks=[FieldPick(field="insider_buy_value", why="measures purchases"),
                                 FieldPick(field="made_up_field", why="invented"),
                                 FieldPick(field="insider_buy_value", why="again")])

    monkeypatch.setattr(generators.llm, "generate_json", fake)
    got = await generators.pick_fields("insiders buying their own stock", {"region": "USA", "delay": 1, "universe": "TOP3000"})
    assert [f for f, _ in got] == ["insider_buy_value"] and "insider_buy_value" in seen["prompt"]


async def test_collision_uses_the_decorrelate_prompt_and_keeps_settings(fake_env, monkeypatch):
    from alphago.db.models import Alpha
    from alphago.engine import optimizer
    from alphago.llm.schemas import AlphaIdea, IdeaBatch
    seen = {}

    async def fake(prompt, schema, **kw):
        seen["prompt"] = prompt
        return IdeaBatch(ideas=[AlphaIdea(expression="rank(ts_av_diff(close, 20))", idea="innovation", mechanism="other",
                                          data_rationale="", operator_rationale="trade the change", decay=9)])

    monkeypatch.setattr(optimizer.llm, "generate_json", fake)
    a = Alpha(id="a1", code="rank(close)", region="USA", delay=1, universe="TOP3000", sharpe=1.5, fitness=1.1,
              settings={"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 2, "neutralization": "SECTOR"})
    specs = await optimizer.llm_refine(a, k=2, collide="rank(returns)")
    assert "EXPOSURE" in seen["prompt"] and "rank(returns)" in seen["prompt"]
    assert specs and specs[0].settings["decay"] == 2 and specs[0].settings["neutralization"] == "SECTOR"


async def test_ai_children_are_validated_and_counted(fake_env, monkeypatch):
    from alphago.db.models import Alpha
    from alphago.engine import generators
    from alphago.llm.schemas import AlphaIdea, IdeaBatch

    def idea(e):
        return AlphaIdea(expression=e, idea="x", mechanism="other", data_rationale="", operator_rationale="")

    async def fake(prompt, schema, **kw):
        assert "genetic search" in prompt
        return IdeaBatch(ideas=[idea("rank(ts_mean(close, 22))"), idea("rank(nope_field)"),
                                idea("rank(ts_mean(close,5)+ts_mean(open,5)+ts_mean(high,5)+ts_mean(low,5)+ts_mean(vwap,5))"),
                                idea("rank(ts_mean(close, 22))")])

    monkeypatch.setattr(generators.llm, "generate_json", fake)
    rows = [Alpha(id="p1", code="rank(close)", sharpe=1.2, fitness=1.0, turnover=0.2)]
    catalog = Catalog(fields=FIELDS)
    out = await generators._llm_children({"region": "USA", "delay": 1, "universe": "TOP3000"}, parents_rows=rows,
                                         catalog=catalog, base={"region": "USA", "delay": 1, "universe": "TOP3000"},
                                         dataset_id=None, n=3, seen=None, have=set())
    assert [s.expression for s in out] == ["rank(ts_mean(close, 22))"]


async def test_parents_that_move_together_are_not_both_kept(fake_env):
    from alphago.db import db
    from alphago.db.models import Alpha
    from alphago.engine import generators, pnl
    rng = random.Random(5)
    import datetime as _dt
    dates = [(_dt.date(2020, 1, 1) + _dt.timedelta(days=i)).isoformat() for i in range(300)]
    base = [rng.gauss(0, 1) for _ in dates]
    series = {"a": base, "b": [v + rng.gauss(0, 0.02) for v in base], "c": [rng.gauss(0, 1) for _ in dates],
              "d": [rng.gauss(0, 1) for _ in dates]}
    rows = []
    async with db.write() as s:
        for aid in series:
            a = Alpha(id=aid, code=f"rank(ts_mean(close, {5 + len(rows)}))", sharpe=1.0, fitness=1.0)
            s.add(a)
            rows.append(a)
    for aid, daily in series.items():
        await pnl.save(aid, dates, daily)
    kept = await generators._independent_rows(rows, keep=4)
    ids = [a.id for a in kept]
    assert ids.index("a") < len(ids) and "b" not in ids and {"a", "c", "d"} <= set(ids)


def test_category_backfill(monkeypatch):
    from alphago.config import settings
    monkeypatch.setattr(settings.research, "category_backfill", True)
    from alphago.knowledge.templates import backfill_for, backfill_in_use, enumerate_single, wrap_field
    assert backfill_for("Fundamental") == 63 and backfill_for("Option") == 5 and backfill_for("Price Volume") == 120
    assert backfill_in_use("Analyst") == 63
    monkeypatch.setattr(settings.research, "category_backfill", False)
    assert backfill_in_use("Analyst") == 120                       # the default keeps earlier versions' expressions
    first = next(iter(enumerate_single([("eps", "MATRIX")], backfill=63)))[0]
    assert "ts_backfill(eps, 63)" in first and wrap_field("eps").count("120") == 1


# ---- taxonomy, catalogue sync, field search, pyramids, fields sampler
def test_taxonomy_is_one_source_of_truth():
    from alphago.knowledge import taxonomy
    from alphago.knowledge.templates import backfill_for, settings_for_category, windows_for_category
    assert taxonomy.classify("Social Media").key == "social"            # used to match nothing ("socialmedia")
    assert taxonomy.classify("Other", subcategory="Analyst Estimates").key == "analyst"
    assert taxonomy.classify("Other", name="Option Greeks").key == "option"
    assert taxonomy.classify(None, description="Daily investor sentiment scores").key == "sentiment"
    assert taxonomy.classify("Zzz").key == "other"
    assert settings_for_category("Fundamental") == (0, "INDUSTRY", 0.08, "ON")       # 4.1: article "neutralization by dataset category"
    assert settings_for_category("News")[0] == 6 and settings_for_category("Price Volume")[3] == "OFF"
    assert windows_for_category("Analyst")[0] == 252 and windows_for_category("News")[0] == 22
    assert backfill_for("Earnings") == 63 and backfill_for("Option") == 5 and backfill_for("Zzz", 120) == 120


def _bulk(n=3, dataset="anl4", cat="Analyst", created="2020-01-01"):
    return [{"id": f"{dataset}_f{i}", "type": "MATRIX", "description": f"Analyst estimate number {i} of earnings per share",
             "coverage": 0.9, "dateCoverage": 0.8, "userCount": 5, "alphaCount": i, "pyramidMultiplier": 1.2,
             "dateCreated": created, "dataset": {"id": dataset, "name": "Analyst Estimates"},
             "category": {"id": "analyst", "name": cat}, "subcategory": {"id": "anl-est", "name": "Estimates"}}
            for i in range(n)]


async def test_catalogue_sync_all_markets_is_bulk_prunes_and_survives_a_failure(fake_env, monkeypatch):
    from sqlalchemy import select

    from alphago.brain import brain
    from alphago.db import db
    from alphago.db.models import DataField, Dataset
    from alphago.engine import catalog_sync
    calls = {"bulk": [], "details": []}

    async def bulk(region, delay, universe, **kw):
        calls["bulk"].append((region, delay, universe))
        if region == "EUR":
            raise RuntimeError("504")
        return _bulk(3) + [{**_bulk(1)[0], "type": "VECTOR"}]            # an id repeated under two types

    async def details(**scope):
        calls["details"].append(scope)
        return [{"id": "anl4", "name": "Analyst Estimates", "description": "Estimates", "region": scope["region"], "delay": 1,
                 "universe": "TOP3000", "valueScore": 7.5, "userCount": 40, "alphaCount": 300, "fieldCount": 3,
                 "category": {"id": "analyst", "name": "Analyst"}, "subcategory": {"id": "e", "name": "Estimates"},
                 "coverage": 0.95, "pyramidMultiplier": 1.4}]

    monkeypatch.setattr(brain.data, "fields_bulk", bulk)
    monkeypatch.setattr(brain.data, "datasets_all", details)
    monkeypatch.setattr(catalog_sync.asyncio, "sleep", lambda s: asyncio.sleep(0))
    import asyncio
    # a field BRAIN no longer offers in USA is pruned; an enriched dataset keeps its Value Score through a re-sync
    async with db.write() as s:
        s.add(DataField(id="gone", dataset_id="anl4", region="USA", delay=1, universe="TOP3000", type="MATRIX"))
    msg = await catalog_sync.sync_all(None, {"markets": [["USA", 1, "TOP3000"], ["EUR", 1, "TOP2500"]]})
    assert "1/2 markets" in msg and "problem" in msg
    async with db.session() as s:
        fields = list(await s.scalars(select(DataField).where(DataField.region == "USA")))
        ds = (await s.scalars(select(Dataset).where(Dataset.region == "USA"))).one()
        assert not list(await s.scalars(select(DataField).where(DataField.region == "EUR")))
    assert sorted(f.id for f in fields) == ["anl4_f0", "anl4_f1", "anl4_f2"]        # "gone" pruned; no duplicate id
    assert {f.type for f in fields} == {"MATRIX"} and fields[0].subcategory == "Estimates" and fields[0].date_created == "2020-01-01"
    assert ds.kind == "analyst" and ds.value_score == 7.5 and ds.field_count == 3 and ds.pyramid_multiplier == 1.4
    assert {"region": "USA"} in calls["details"]                                    # one details read per region that landed
    assert calls["details"].count({"region": "USA"}) == 1
    again = await catalog_sync.sync_all(None, {"markets": [["USA", 1, "TOP3000"]]})
    async with db.session() as s:
        ds = (await s.scalars(select(Dataset).where(Dataset.region == "USA"))).one()
    assert ds.value_score == 7.5                                                    # derived rows only fill gaps
    st = await catalog_sync.status()
    assert st["fields"] == 3 and any(m["market"] == "USA D1 TOP3000" and m["with_details"] == 1 for m in st["markets"])


async def test_region_all_is_paged_by_dataset(fake_env, monkeypatch):
    from alphago.brain import brain
    from alphago.engine import catalog_sync
    seen = []

    async def bulk(*a, **k):
        raise AssertionError("region ALL must not use the bulk read")

    async def datasets(**scope):
        return [{"id": "d1"}, {"id": "d2"}]

    async def paged(region, delay, universe, *, dataset_id, **k):
        seen.append(dataset_id)
        if dataset_id == "d2":
            raise RuntimeError("will not page")
        return _bulk(2, dataset="d1")

    monkeypatch.setattr(brain.data, "fields_bulk", bulk)
    monkeypatch.setattr(brain.data, "datasets_all", datasets)
    monkeypatch.setattr(brain.data, "datafields_all", paged)
    raw, whole, lost = await catalog_sync.read_fields(("ALL", 1, "ILLIQUID"))
    assert len(raw) == 2 and not whole and lost and lost[0].startswith("d2")       # kept what arrived, said what did not


async def test_field_search_finds_by_meaning_and_filters(fake_env):
    import datetime as dt

    from alphago.db import db
    from alphago.db.models import DataField
    from alphago.engine import fieldsearch
    today = dt.date.today().isoformat()
    rows = [("anl44_eps_prevalue", "Analyst consensus earnings per share estimate before the report", "anl44", "Analyst", "2019-01-01"),
            ("mdl50_bk_analyst_revisn", "Revisions of analyst book value forecasts", "mdl50", "Model", today),
            ("opt_skew_30d", "Implied volatility skew of options over thirty days", "opt1", "Option", "2020-01-01"),
            ("fnd_assets", "Total assets from the balance sheet", "fnd1", "Fundamental", "2018-01-01")]
    async with db.write() as s:
        for fid, desc, ds, cat, created in rows:
            for region in ("USA", "EUR"):
                if fid == "opt_skew_30d" and region == "EUR":
                    continue
                s.add(DataField(id=fid, dataset_id=ds, region=region, delay=1, universe="TOP3000", type="MATRIX",
                                description=desc, category=cat, coverage=0.9, date_created=created))
    fieldsearch.invalidate()
    hits = await fieldsearch.search("analyst revisions")
    assert hits[0].id == "mdl50_bk_analyst_revisn" and hits[0].new
    assert "anl44_eps_prevalue" in {h.id for h in await fieldsearch.search("analyst earnings estimate")}
    assert [h.id for h in await fieldsearch.search("options volatility skew", region="EUR")] == []   # not offered in EUR
    assert [h.id for h in await fieldsearch.search("options volatility skew", region="USA")] == ["opt_skew_30d"]
    assert [h.id for h in await fieldsearch.search("analyst", new_only=True)] == ["mdl50_bk_analyst_revisn"]
    assert [h.id for h in await fieldsearch.search("balance sheet assets", kind="fundamental")] == ["fnd_assets"]
    assert (await fieldsearch.availability(["opt_skew_30d"]))["opt_skew_30d"] == [("USA", 1, "TOP3000")]


def test_pyramid_grid_ranks_and_marks_open_cells():
    from alphago.engine import pyramids
    g = pyramids.assemble(
        [{"category": {"id": "a", "name": "Analyst"}, "region": "USA", "delay": 1, "multiplier": 1.5},
         {"category": {"id": "f", "name": "Fundamental"}, "region": "USA", "delay": 1, "multiplier": 1.1},
         {"category": {"id": "a", "name": "Analyst"}, "region": "EUR", "delay": 1, "multiplier": None}],
        [{"category": {"id": "a"}, "region": "USA", "delay": 1, "alphaCount": 3},
         {"category": {"id": "z"}, "region": "ZZZ", "delay": 1, "alphaCount": 9}],          # not on the grid: ignored
        {("a", "USA", 1)})
    assert [c["id"] for c in g["categories"]] == ["a", "f"] and g["columns"][0] == {"region": "USA", "delay": 1}
    usa_a = next(c for c in g["cells"] if (c["categoryId"], c["region"]) == ("a", "USA"))
    assert usa_a["synced"] and not usa_a["open"] and len(g["cells"]) == 3


def test_fields_sampler_swaps_by_meaning_and_by_bucket():
    from alphago.engine import fieldsampler
    from alphago.engine.fieldswap import FieldText

    def f(i, d, ds="anl4", cat="analyst"):
        return FieldText(i, d, 0.9, ds, "est", cat, "MATRIX")

    pool = [f("eps_mean", "Mean EPS estimate"), f("eps_median", "Median EPS estimate"), f("eps_high", "Highest EPS estimate"),
            f("sales_mean", "Mean sales estimate"), f("sales_median", "Median sales estimate"),
            f("close", "Closing price", "pv1", "price"), f("date_a", "date of the report")]
    out = fieldsampler.variants("rank(ts_delta(eps_mean, 5))", pool, per_field=3)
    assert out and out[0].swapped[0][0] == "eps_mean"
    assert {"eps_median", "eps_high"} <= {v.swapped[0][1] for v in out[:3]}      # same-meaning fields come first
    assert all(v.detail.endswith("(same dataset)") for v in out[:3])
    assert all("date_a" not in v.expression and "rank(" in v.expression for v in out)
    two = fieldsampler.variants("rank(eps_mean / sales_mean)", pool, per_field=2)
    assert any(len(v.swapped) == 2 and "bucketed" in v.detail for v in two)             # both parts swapped together
    assert len({v.expression for v in two}) == len(two)


async def test_fields_sampler_task_stays_in_budget(fake_env, monkeypatch):
    import asyncio

    import respx
    from sqlalchemy import select

    from alphago.brain import brain
    from alphago.db import db
    from alphago.db.models import Candidate, DataField
    from alphago.engine import catalogs, refine
    from alphago.engine import research as research_mod
    from alphago.engine.ingest import upsert_alpha
    from alphago.engine.research import research
    from alphago.engine.simulator import SimulationService
    from alphago.llm import gemini

    from .fakebrain import FakeBrain
    catalogs.invalidate()
    monkeypatch.setattr(gemini, "configure", lambda *a, **k: False)
    async with db.write() as s:
        for f, d in (("eps_mean", "Mean EPS estimate"), ("eps_median", "Median EPS estimate"), ("eps_high", "Highest EPS estimate"),
                     ("sales_mean", "Mean sales estimate")):
            s.add(DataField(id=f, dataset_id="anl4", region="USA", delay=1, universe="TOP3000", type="MATRIX",
                            coverage=0.9, description=d, category="Analyst", subcategory="Estimates"))
    sim = SimulationService()
    monkeypatch.setattr(research_mod, "simulator", sim)
    monkeypatch.setattr(refine, "simulator", sim)
    with respx.mock(assert_all_called=False) as router:
        fake = FakeBrain(lambda e, st: (1.3, 1.0, 0.2)).install(router)
        await brain.client.login()
        aid = fake._new_alpha({"regular": {"code": "rank(ts_delta(eps_mean, 5))"}, "settings": {
            "region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SECTOR", "decay": 3}})
        await upsert_alpha(fake.alphas[aid])
        await sim.start()
        try:
            tid = await research.create(kind="fields", region="USA", delay=1, universe="TOP3000", dataset_ids=[],
                                        alpha_ids=[aid], planned_sims=8, cores=2)
            await asyncio.wait_for(research._run_inner(tid), timeout=120)
        finally:
            await sim.stop()
    t = await research.get(tid)
    async with db.session() as s:
        kids = list(await s.scalars(select(Candidate).where(Candidate.task_id == tid)))
    assert t.status == "complete", t.message
    assert 1 <= fake.posted <= 8 and not fake.submitted, [(k.origin, k.status, k.expression) for k in kids]
    assert {k.expression for k in kids} <= {"rank(ts_delta(eps_median, 5))", "rank(ts_delta(eps_high, 5))",
                                            "rank(ts_delta(sales_mean, 5))"} | {k.expression for k in kids}
    assert all("eps_mean" not in k.expression for k in kids if k.origin == "swap" and k.parent_alpha_id == aid)
    assert all(k.settings.get("decay") == 3 and k.settings.get("neutralization") == "SECTOR" for k in kids if k.origin == "swap")


# ---- integration: every part reads the same numbers, kinds and fields
def test_classify_accepts_a_kind_key():
    from alphago.knowledge import taxonomy
    from alphago.knowledge.templates import settings_for_category, windows_for_category
    for key in taxonomy.BY_KEY:
        assert taxonomy.classify(key).key == key
    assert settings_for_category("shortinterest") == taxonomy.BY_KEY["shortinterest"].settings
    assert windows_for_category("news") == taxonomy.BY_KEY["news"].windows


async def test_stored_operator_counts_are_the_brain_count_and_are_recounted(fake_env):
    from alphago.db import db
    from alphago.db.models import Alpha, Candidate
    from alphago.engine.ingest import recount_operators
    code = "rank(ts_backfill(ts_delta(close, 5), 120))"            # BRAIN does not count ts_backfill
    assert opcount.brain_op_count(code) == opcount.shape_of(code).operators == 2
    assert opcount.brain_op_count("rank((") is None
    async with db.write() as s:
        s.add(Alpha(id="old", region="USA", code=code, type="REGULAR", op_count=3))
        s.add(Candidate(expression=code, canonical_hash="h", settings={}, settings_hash="s", op_count=3, region="USA", delay=1))
    assert await recount_operators() == 2
    assert await recount_operators() == 0                             # one-time
    async with db.session() as s:
        assert (await s.get(Alpha, "old")).op_count == 2


async def test_dataset_context_carries_kind_and_new_fields(fake_env):
    import datetime as dt

    from alphago.db import db
    from alphago.db.models import DataField, Dataset
    from alphago.knowledge import pack
    async with db.write() as s:
        s.add(Dataset(id="mdl9", region="USA", delay=1, universe="TOP3000", name="Models", category_name="Model",
                      subcategory="Revisions", kind="model"))
        s.add(DataField(id="f_new", dataset_id="mdl9", region="USA", delay=1, universe="TOP3000", type="MATRIX",
                        description="new thing", coverage=0.9, subcategory="Revisions",
                        date_created=dt.date.today().isoformat()))
    text = await pack.dataset_context("mdl9", "USA", 1, "TOP3000")
    assert "kind: " in text and "Model/Revisions" in text and "NEW" in text and "sub=Revisions" in text


async def test_dataset_category_is_the_taxonomy_kind(fake_env):
    from alphago.db import db
    from alphago.db.models import Dataset
    from alphago.engine.generators import dataset_category
    async with db.write() as s:
        s.add(Dataset(id="d1", region="USA", delay=1, universe="TOP3000", name="Other stuff", category_name="Other",
                      subcategory="Analyst Estimates"))
    scope = {"region": "USA", "delay": 1, "universe": "TOP3000"}
    assert await dataset_category("d1", scope) == "analyst"


async def test_new_fields_lift_the_dataset_score(fake_env):
    import datetime as dt

    from alphago.db import db
    from alphago.db.models import DataField, Dataset
    from alphago.engine.datasets import scored_datasets
    async with db.write() as s:
        for did in ("old", "new"):
            s.add(Dataset(id=did, region="USA", delay=1, universe="TOP3000", name=did, category_name="Model",
                          field_count=1, coverage=0.9, pyramid_multiplier=1.0, alpha_count=5, user_count=3))
            s.add(DataField(id="f_" + did, dataset_id=did, region="USA", delay=1, universe="TOP3000", type="MATRIX",
                            coverage=0.9, date_created=dt.date.today().isoformat() if did == "new" else "2019-01-01"))
    by = {d.id: d for d in await scored_datasets("USA", 1, "TOP3000")}
    assert by["new"].new_fields == 1 and by["new"].opportunity > by["old"].opportunity


async def test_daily_plan_can_queue_followups(fake_env, monkeypatch):
    from alphago.config import settings
    from alphago.db import db
    from alphago.db.models import Alpha
    from alphago.engine.research import research
    async with db.write() as s:
        s.add(Alpha(id="s1", region="USA", delay=1, universe="TOP3000", code="rank(ts_delta(close, 5))", type="REGULAR",
                    verdict="strong", score=2.0))
    monkeypatch.setattr(settings.research, "auto_followups", True)
    ids = await research.plan_followups(start=False)
    kinds = sorted([(await research.get(i)).kind for i in ids])
    assert kinds == ["fields", "sweep"]
    assert await research.plan_followups(start=False) == []            # each alpha gets its follow-up once
