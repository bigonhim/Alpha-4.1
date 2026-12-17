"""AlphaGo 4.1: the rulebook, region profiles, template library, pre-test, evaluator, lints, goals and API pacing
built from the BRAIN training material (see UPGRADE_4_1.md)."""

from __future__ import annotations

import time

import pytest

from alphago.knowledge import regions
from alphago.knowledge import rulebook as rb


# ----------------------------------------------------------------------------------------------------------- rulebook
def test_thresholds_by_tier_region_delay_and_type() -> None:
    assert (rb.thresholds("USA", 1, rb.USER).sharpe, rb.thresholds("USA", 1, rb.USER).fitness) == (1.25, 1.0)
    assert (rb.thresholds("USA", 0, rb.USER).sharpe, rb.thresholds("USA", 0, rb.USER).fitness) == (2.0, 1.3)
    assert (rb.thresholds("USA", 1).sharpe, rb.thresholds("USA", 1).fitness) == (1.58, 1.0)        # consultant
    assert (rb.thresholds("USA", 0).sharpe, rb.thresholds("USA", 0).fitness) == (2.69, 1.5)
    chn1, chn0 = rb.thresholds("CHN", 1), rb.thresholds("CHN", 0)
    assert (chn1.sharpe, chn1.returns_min, chn0.sharpe, chn0.returns_min) == (2.08, 0.08, 3.5, 0.12)
    assert rb.thresholds("IND", 1).turnover_max == 0.40
    sup = rb.thresholds("USA", 1, alpha_type="SUPER")
    assert (sup.turnover_min, sup.turnover_max) == (0.02, 0.40)


def test_is_ladder_follows_the_cst_algorithm() -> None:
    assert rb.ladder_pass_limit(2, 1, 0.5) == 2.38
    assert rb.ladder_pass_limit(10, 1, 0.5) == 1.59
    assert rb.ladder_pass_limit(2, 0, 0.5) == 3.96
    assert rb.ladder_pass_limit(2, 1, 0.2) == pytest.approx(2.38 * 0.85)          # low-turnover relief
    assert rb.is_ladder({2: 2.5}, 1.9).state == "pass"
    assert rb.is_ladder({2: 1.2}, 1.9).state == "fail"                             # recent rung below 1.58
    assert rb.is_ladder({2: 2.5}, 1.5).state == "fail"                             # whole history below 1.58
    mid = rb.is_ladder({2: 2.0, 3: 2.0}, 1.9, turnover=0.5)                         # between limits: undecided
    assert mid.state == "unknown" and len(mid.rungs) == 2
    assert rb.is_ladder({}, 1.9).state == "unknown"


def test_atom_subuniverse_correlation_and_margin() -> None:
    assert rb.atom_2y_limit(1, 0.5) == 2.38 and rb.atom_2y_limit(0, 0.1) == pytest.approx(3.96 * 0.85)
    assert rb.subuniverse_cutoff(2.0, "MINVOL1M", region="ASI") == pytest.approx(0.59)
    assert rb.subuniverse_cutoff(2.0, "TOP3000", "TOP1000") == pytest.approx(0.75 * (1000 / 3000) ** 0.5 * 2.0, abs=1e-3)
    assert rb.corr_ok(0.5, 1.6) is True
    assert rb.corr_ok(0.8, 2.0, [1.7]) is True                                      # >= 10% better than the peer
    assert rb.corr_ok(0.8, 1.8, [1.7]) is False
    assert rb.corr_ok(None, 2.0) is None
    assert rb.margin_of(0.10, 0.10) == pytest.approx(0.10 / (504 * 0.10))


def test_status_message_order() -> None:
    assert rb.status_message(weight_fail=True, corr_fail=True).startswith("Maximum weight")
    assert rb.status_message(corr_fail=True, fitness_fail=True) == "Reduce max correlation"
    assert rb.status_message(ladder_ratio=0.7) == "Improve Sharpe"
    assert rb.status_message(ladder_ratio=0.8, turnover=0.2) == "Improve Sharpe or reduce turnover"
    assert rb.status_message(fitness_fail=True, subuniverse_fail=True) == "Improve fitness"
    assert rb.status_message() is None


def test_htvr_fast_d1_power_pool_and_region_agnostic() -> None:
    assert rb.htvr_classes(region="EUR", turnover=0.5).eligible is False
    h = rb.htvr_classes(region="USA", turnover=0.4, horizon_days=5, after_cost_sharpe=1.2, top200_sharpe=1.5,
                        top500_sharpe=1.2)
    assert h.eligible and "1 After cost" in h.classes and "3 Liquid" in h.classes and h.needs
    assert rb.fast_d1_problems({"close", "x_fast_d1"}, "EUR", 0)                   # region, delay and price field
    assert rb.fast_d1_problems({rb.FAST_D1_PRICE}, "USA", 1) == []
    assert rb.fast_d1_problems({"close"}, "EUR", 0) == []                          # not a Fast D1 alpha at all
    assert rb.pp_daily_quota(0)[0] == 4 and rb.pp_daily_quota(3)[0] == 2 and rb.pp_daily_quota(9)[0] == 1
    good = ("Idea: analysts revise slowly. Rationale for data used: revisions lead price. Rationale for operators "
            "used: ts_rank removes scale and group_rank compares peers.")
    assert rb.description_problems(good) == []
    assert len(rb.description_problems("too short")) == 4
    ok, passing = rb.raa_passes({"USA": {"sharpe": 1.7, "fitness": 1.1}, "EUR": {"sharpe": 1.6, "fitness": 1.0},
                                 "ASI": {"sharpe": 1.0, "fitness": 0.5}})
    assert ok and passing == ["USA", "EUR"]


def test_neutralization_order_and_double_neutralization() -> None:
    asi = rb.neutralization_order("fundamental", "ASI")
    assert asi[0] == "COUNTRY" and asi[1] == "INDUSTRY" and asi[-1] == "STATISTICAL"
    usa = rb.neutralization_order("news", "USA", allowed=["MARKET", "SUBINDUSTRY", "INDUSTRY"])
    assert usa[0] == "SUBINDUSTRY" and "COUNTRY" not in usa and "SLOW" not in usa
    ram = rb.neutralization_order("fundamental", "USA", price_contaminated=True)
    assert ram.index("REVERSION_AND_MOMENTUM") < ram.index("SLOW")                # eps/close: RAM before SLOW
    dn = rb.double_neutralize("rank(x)", "GLB")
    assert dn and "group_cartesian_product(industry, country)" in dn and dn.count("group_neutralize") == 1
    assert rb.double_neutralize("rank(x)", "USA") is None
    assert "country" in rb.partial_country_neutralize("rank(x)", 0.3)
    assert "IS ladder" in rb.rules_text() or "ladder" in rb.rules_text().lower()


# ------------------------------------------------------------------------------------------------------------ regions
def test_region_profiles() -> None:
    for code in ("USA", "EUR", "ASI", "GLB", "CHN", "JPN", "HKG", "KOR", "TWN", "IND"):
        assert regions.profile(code) is not None, code
    assert regions.sign_mirror("USA") and not regions.sign_mirror("CHN") and not regions.sign_mirror("KOR")
    assert regions.max_trade_required("HKG") and not regions.max_trade_required("USA")
    assert regions.profile("ASI").max_trade == "recommended"
    assert "ASI" in regions.region_text("ASI", 1)


# ------------------------------------------------------------------------------------------------- template library
def test_library_joins_the_factory_after_the_core_sweep() -> None:
    from alphago.knowledge import library, templates
    assert len(library.LIBRARY) == 24 and len(library.REFERENCES) >= 15
    fams = {t.family for t in templates.TEMPLATES}
    assert all(t.family in fams for t in library.LIBRARY)
    assert "lib_" not in templates.template_catalog_text()
    exprs = list(templates.enumerate_single([("sales", "MATRIX")], windows=(252, 126, 66)))
    first_lib = next(i for i, (_, fam) in enumerate(exprs) if fam.startswith("lib_"))
    assert all(not fam.startswith("lib_") for _, fam in exprs[:first_lib])
    assert any(", 66)" in e for e, _ in exprs[:first_lib])                        # core windows come first
    assert library.fast_d1_delta(rb.FAST_D1_PRICE)


def test_category_neutralization_matches_the_article() -> None:
    from alphago.knowledge.templates import settings_for_category
    assert settings_for_category("Fundamental")[1] == "INDUSTRY"
    assert settings_for_category("News")[1] == "SUBINDUSTRY"


# ----------------------------------------------------------------------------------------------------------- pretest
def test_pretest_reads_region_rules() -> None:
    from alphago.engine.pretest import pretest
    p = pretest(code="rank(ts_delta(close, 5))", region="ASI", universe="MINVOL1M", delay=1, sharpe=1.8,
                fitness=1.2, turnover=0.25, returns=0.1, checks=[], settings={"maxTrade": "OFF"})
    names = {ln.test: ln for ln in p.lines}
    assert names["LOW_SHARPE"].state == "pass" and names["LOW_SHARPE"].limit == 1.58
    assert names["LOW_SUB_UNIVERSE_SHARPE"].limit == pytest.approx(0.295 * 1.8, abs=1e-3)
    assert "(advice) Max Trade" in names and not p.blocking
    chn = pretest(code="rank(close)", region="CHN", universe="TOP2000", delay=1, sharpe=2.2, fitness=1.1,
                  turnover=0.2, returns=0.05, checks=[])
    assert any(ln.test == "LOW_RETURNS" for ln in chn.blocking) and chn.state == "fail"
    hkg = pretest(code="rank(close)", region="HKG", universe="TOP500", delay=1, sharpe=2.0, fitness=1.2,
                  turnover=0.2, checks=[], settings={"maxTrade": "OFF"})
    assert any(ln.test == "Max Trade" for ln in hkg.blocking)


def test_pretest_prefers_brain_limits() -> None:
    from alphago.engine.pretest import pretest
    checks = [{"name": "LOW_SHARPE", "result": "PASS", "limit": 1.25, "value": 1.4}]
    p = pretest(code="rank(close)", region="USA", universe="TOP3000", delay=1, sharpe=1.4, fitness=1.1,
                turnover=0.2, checks=checks)
    line = next(ln for ln in p.lines if ln.test == "LOW_SHARPE")
    assert line.state == "pass" and line.limit == 1.25 and line.source == "brain"


# --------------------------------------------------------------------------------------------------------- evaluator
def test_evaluator_fallbacks_sign_flip_and_chn_returns(monkeypatch) -> None:
    from alphago.config import settings
    from alphago.engine import evaluator
    monkeypatch.setattr(settings.brain, "account_tier", "user")
    assert evaluator.fallback_limits(1, "USA") == (1.25, 1.0)
    monkeypatch.setattr(settings.brain, "account_tier", "consultant")
    assert evaluator.fallback_limits(1, "USA") == (1.58, 1.0)
    assert evaluator.limits_for([{"name": "LOW_SHARPE", "limit": 1.25}], 1, "USA")[0] == 1.25   # BRAIN wins
    assert evaluator.returns_failure("CHN", 1, 0.05, None) == ["LOW_RETURNS"]
    assert evaluator.returns_failure("CHN", 1, 0.09, None) == []
    assert evaluator.returns_failure("USA", 1, 0.01, None) == []


# ---------------------------------------------------------------------------------------------------- lints, goals
def test_rule_lints() -> None:
    from alphago.engine.v4.capabilities import rule_lints
    from alphago.fastexpr import parse
    lints = rule_lints(parse("group_neutralize(group_neutralize(ts_rank(close, 37), industry), sector)"),
                       {"region": "HKG", "delay": 1, "neutralization": "INDUSTRY", "decay": 4, "truncation": 0.08})
    text = " ".join(x.message for x in lints)
    assert "last operator" in text and "inside group_neutralize" in text and "37" in text
    assert any(not x.ok and "Max Trade" in x.message for x in lints)
    fd1 = rule_lints(parse("rank(ts_delta(close, 5))"), {"region": "USA", "delay": 1})
    assert all(x.ok for x in fd1)
    bad = rule_lints(parse(f"rank({rb.FAST_D1_PRICE} - close)"), {"region": "USA", "delay": 1})
    assert any(not x.ok and x.message.startswith("Fast D1") for x in bad)


def test_goal_filter() -> None:
    from alphago.engine.autopilot import GOALS, goal_filter
    from alphago.engine.generators import CandidateSpec
    for key in ("atom", "high_turnover", "fast_d1", "d0", "region_agnostic", "theme"):
        assert key in GOALS
    specs = [CandidateSpec(expression=e, settings={}) for e in
             (f"rank(ts_delta({rb.FAST_D1_PRICE}, 5))", "rank(ts_delta(close, 5))",
              f"rank({rb.FAST_D1_PRICE} - close)")]
    kept = goal_filter("fast_d1", specs, {"region": "USA", "delay": 1})
    assert [s.expression for s in kept] == [specs[0].expression]
    assert goal_filter("regular", specs, {}) == specs


# ------------------------------------------------------------------------------------------------------- API pacing
def test_rate_gate_paces_from_brain_headers() -> None:
    from alphago.brain.ratelimit import RateGate
    g = RateGate()
    assert g.observe_headers("default", {}) == 0.0
    assert g.observe_headers("default", {"x-ratelimit-remaining-second": "5", "x-ratelimit-remaining-minute": "50"}) == 0
    assert g.observe_headers("default", {"x-ratelimit-remaining-second": "0"}) == 1.0
    assert 0 < g.cooldown_left("default") <= 1.0
    assert g.observe_headers("catalog", {"x-ratelimit-remaining-minute": "1"}) == 60.0
    assert g.cooldown_left("catalog") > 59 - (time.monotonic() * 0)
    assert g.observe_headers("default", {"x-ratelimit-remaining-second": "junk"}) == 0.0


# ------------------------------------------------------------------------------------------------------------ themes
def test_known_theme_and_rule_parser(monkeypatch) -> None:
    from alphago.config import KNOWN_THEMES, settings
    from alphago.engine import themes
    assert any(t.region == "ASI" and t.universe == "MINVOL1M" for t in KNOWN_THEMES)
    monkeypatch.setattr(settings.themes, "items", [])
    added = themes.ensure_known_themes()
    assert added and themes.ensure_known_themes() == []
    r = themes.parse_rule("region in (ASI), delay in (1), category in (model, macro)")
    assert r == {"region": ["ASI"], "delay": ["1"], "category": ["model", "macro"]}
    assert themes.rule_matches("region in (ASI), delay in (1)", region="asi", delay=1)
    assert not themes.rule_matches("region in (ASI), delay in (1)", region="USA", delay=1)


# -------------------------------------------------------------------------------------------------------------- pack
def test_knowledge_pack_carries_the_rulebook() -> None:
    from alphago.knowledge import library
    text = rb.rules_text(rb.CONSULTANT) + library.library_text() + library.references_text("ASI")
    assert "1.58" in text and "Power Pool" in text


@pytest.fixture
async def local_db(tmp_path):
    from alphago.db import db
    await db.init(tmp_path / "up41.db")
    yield
    await db.close()


async def test_pretest_alpha_reads_the_database(local_db) -> None:
    from alphago.db import db
    from alphago.db.models import Alpha
    from alphago.engine.pretest import pretest_alpha
    async with db.write() as s:
        s.add(Alpha(id="pt1", region="ASI", universe="MINVOL1M", delay=1, code="rank(ts_delta(close, 5))",
                    type="REGULAR", sharpe=1.9, fitness=1.2, turnover=0.2, returns=0.1,
                    settings={"region": "ASI", "delay": 1, "universe": "MINVOL1M", "maxTrade": "ON"}))
    p = await pretest_alpha("pt1", tier="consultant")
    d = p.as_dict()
    assert d["alpha_id"] == "pt1" and d["state"] in ("pass", "unknown", "fail")
    assert any(ln["test"] == "LOW_SHARPE" and ln["state"] == "pass" for ln in d["lines"])
    assert not any(ln["test"].endswith("Max Trade") for ln in d["lines"])          # maxTrade ON: no advice


# ------------------------------------------------------------------------------------------- follow-up simulations
def _alpha(**kw):  # noqa: ANN003, ANN202
    from alphago.db.models import Alpha
    base = dict(id="f1", region="USA", universe="TOP3000", delay=1, code="rank(ts_delta(close, 5))", type="REGULAR",
                sharpe=1.9, fitness=1.2, turnover=0.35, returns=0.12,
                settings={"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY"})
    base.update(kw)
    return Alpha(**base)


def test_followup_plans() -> None:
    from alphago.engine import followups
    a = _alpha()
    assert set(followups.applicable(a)) == {"htvr", "raa", "d0"}
    p = followups.plan(a)
    labels = {(x.kind, x.label) for x in p}
    assert {("htvr", "maxtrade"), ("htvr", "top200"), ("htvr", "top500"), ("htvr", "ram")} <= labels
    assert {("raa", "EUR"), ("raa", "ASI"), ("raa", "GLB"), ("d0", "delay0")} <= labels
    by = {(x.kind, x.label): x.spec for x in p}
    assert by[("htvr", "top200")].settings["universe"] == "TOP200"
    assert by[("htvr", "ram")].settings["neutralization"] == "REVERSION_AND_MOMENTUM"
    assert by[("raa", "EUR")].settings["universe"] == "TOP2500" and by[("raa", "ASI")].settings["universe"] == "MINVOL1M"
    assert by[("raa", "ASI")].settings.get("maxTrade") == "ON"
    assert by[("d0", "delay0")].settings["delay"] == 0
    assert all(x.spec.parent_alpha_id == "f1" and x.spec.origin == "followup" for x in p)
    assert followups.size_class("USA", "TOP1000") == "SMALL"
    fd = _alpha(id="f2", code=f"rank({rb.FAST_D1_PRICE} - ts_mean({rb.FAST_D1_PRICE}, 5))", turnover=0.1)
    assert "fast_d1" in followups.applicable(fd)
    twin = next(x for x in followups.plan(fd, ["fast_d1"]))
    assert "_fast_d1" not in twin.spec.expression


def test_followup_scoring() -> None:
    from alphago.engine import followups
    a = _alpha()
    kids = {"htvr": {"maxtrade": _alpha(id="m", sharpe=2.2, turnover=0.3), "top200": _alpha(id="t2", sharpe=1.5),
                     "top500": _alpha(id="t5", sharpe=1.3), "ram": _alpha(id="r", sharpe=1.7, fitness=1.1)},
            "raa": {"EUR": _alpha(id="e", sharpe=1.7, fitness=1.1), "ASI": _alpha(id="s", sharpe=1.0, fitness=0.6),
                    "GLB": None},
            "d0": {"delay0": _alpha(id="z", delay=0, sharpe=2.8, fitness=1.6)}}
    sc = followups.score(a, kids)
    assert {"2 Investable", "3 Liquid", "4 Orthogonal"} <= set(sc["htvr"]["classes"])
    assert sc["raa"]["passes"] and set(sc["raa"]["passing"]) == {"USA", "EUR"}
    assert sc["d0"]["d0_passes"] is True


async def test_followup_run_and_pretest(local_db, monkeypatch) -> None:
    from alphago.db import db
    from alphago.db.models import Alpha, Candidate
    from alphago.engine import followups
    from alphago.engine import simulator as sim_mod
    from alphago.engine.pretest import pretest_alpha
    from alphago.engine.simulator import PrepareResult

    async with db.write() as s:
        s.add(_alpha())

    class FakeSim:
        async def prepare(self, specs, **kw):  # noqa: ANN001, ANN003, ANN202
            from alphago.brain.simulations import normalize_settings, settings_hash
            res = PrepareResult()
            async with db.write() as s:
                for i, sp in enumerate(specs):
                    st = normalize_settings(sp.settings)
                    c = Candidate(expression=sp.expression.strip(), settings=st, settings_hash=settings_hash(st),
                                  region=st["region"], delay=st["delay"], origin=sp.origin, status="approved")
                    s.add(c)
                    await s.flush()
                    good = st["region"] in ("USA", "EUR") or st.get("universe") == "TOP200"
                    s.add(Alpha(id=f"k{i}", region=st["region"], universe=st["universe"], delay=st["delay"],
                                code=sp.expression, sharpe=2.8 if good else 0.9, fitness=1.6 if good else 0.4,
                                turnover=0.3, settings=st))
                    c.alpha_id = f"k{i}"
                    res.created.append(c)
            return res

        async def enqueue(self, ids):  # noqa: ANN001, ANN202
            return len(ids)

        async def wait_for(self, ids, timeout=None):  # noqa: ANN001, ANN202
            return None

    monkeypatch.setattr(sim_mod, "simulator", FakeSim())
    res = await followups.run("f1")
    assert res["raa"]["passes"] and "EUR" in res["raa"]["passing"]
    assert "2 Investable" in res["htvr"]["classes"] and res["d0"]["d0_passes"]
    p = await pretest_alpha("f1")
    tests = {ln.test: ln for ln in p.lines}
    assert tests["Region-agnostic children"].state == "pass" and "Region-agnostic" in p.classes
    assert any(c.startswith("HTVR") for c in p.classes)
    assert tests["D0 twin"].state == "pass"


async def test_d0_quota_and_reverdict_all(local_db) -> None:
    from datetime import datetime, timezone

    from alphago.db import db
    from alphago.db.models import Alpha
    from alphago.engine import actions, followups
    from alphago.engine.pretest import pretest_alpha
    now = datetime.now(timezone.utc)
    async with db.write() as s:
        for i in range(5):
            s.add(Alpha(id=f"d{i}", region="USA", delay=0, status="ACTIVE", date_submitted=now, code="rank(close)"))
        s.add(Alpha(id="dz", region="USA", universe="TOP3000", delay=0, status="UNSUBMITTED", code="rank(close)",
                    sharpe=3.0, fitness=1.6, turnover=0.3, type="REGULAR"))
    assert await followups.d0_submitted_this_month() == 5
    p = await pretest_alpha("dz")
    q = next(ln for ln in p.lines if ln.test == "(advice) D0 monthly quota")
    assert q.state == "fail" and q.value == 5
    assert await actions.reverdict_all() >= 1


# ---------------------------------------------------------------------------------------- themes, osmosis, genius
def test_theme_from_announcement() -> None:
    from datetime import date

    from alphago.engine.themes import theme_from_announcement
    t = theme_from_announcement("ASI/D1 Power Pool Dec'26\nRuns 23 Nov to 20 Dec 2026, 1.5x multiplier.\n"
                                "Rule: region in (ASI), delay in (1), category in (model, sentiment)\n"
                                "MINVOL1M, SLOW neutralization, decay 4, truncation 0.08", date(2026, 12, 17))
    assert (t.region, t.delay, t.universe, t.neutralization, t.decay) == ("ASI", 1, "MINVOL1M", "SLOW", 4)
    assert (t.start, t.end, t.multiplier) == ("2026-11-23", "2026-12-20", 1.5)
    assert "category in (model, sentiment)" in t.rule
    g = theme_from_announcement("GLB\nNovember 3, 2026 - January 31, 2027 COUNTRY D1", date(2026, 12, 17))
    assert (g.start, g.end, g.neutralization) == ("2026-11-03", "2027-01-31", "COUNTRY")


async def test_theme_rule_filters_datasets(local_db) -> None:
    from datetime import datetime, timezone

    from alphago.config import ThemeDef
    from alphago.db import db
    from alphago.db.models import Dataset
    from alphago.engine import themes
    now = datetime.now(timezone.utc)
    async with db.write() as s:
        s.add(Dataset(id="model26", region="ASI", delay=1, universe="MINVOL1M", name="m", category_name="Model",
                      field_count=3, fields_synced_at=now))
        s.add(Dataset(id="pv1", region="ASI", delay=1, universe="MINVOL1M", name="p", category_name="Price Volume",
                      field_count=3, fields_synced_at=now))
    t = ThemeDef(name="x", region="ASI", delay=1, universe="MINVOL1M", rule="region in (ASI), category in (model)")

    async def no_ids(_t):  # noqa: ANN001, ANN202
        return []
    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(themes, "theme_dataset_ids", no_ids)
    try:
        ranked = await themes.ranked_datasets(t)
    finally:
        mp.undo()
    assert [d["id"] for d in ranked] == ["model26"]


def test_osmosis_rule_notes_and_genius_tiebreak() -> None:
    from alphago.engine import portfolio, programs
    held = [_alpha(id=f"o{i}", region="ASI", turnover=0.3, settings={"maxTrade": "OFF"},
                   raw={"is": {"investabilityConstrained": {"sharpe": 0.5}}}) for i in range(3)]
    notes = " ".join(portfolio.osmosis_rule_notes("ASI", held))
    assert "20% turnover" in notes and "Max Trade OFF" in notes and "investability" in notes
    sr = portfolio.ScopeReview("USA", 1, 12, 100_000, None, None, None, None, [], [])
    assert "at least 3" in " ".join(portfolio.portfolio_notes([sr]))
    tb = programs.local_tiebreak(["rank(ts_backfill(sales, 20))", "group_rank(ts_rank(assets, 20), industry)"])
    assert tb["alphas"] == 2 and tb["operatorCount"] == 3 and tb["fieldCount"] == 2
    assert tb["operatorAvg"] == 1.5


# ------------------------------------------------------------------------- further docs: Python alphas, SA, sentiment
def test_python_alpha_contract_check() -> None:
    from alphago.engine.python_alpha import check_code, lookback_for
    from alphago.knowledge import python_spec
    assert check_code(python_spec.EXAMPLE).ok
    bad = '''
from brain import Brain
from brain.alphas import alpha
import numpy as np

@alpha(data=["returns", "universe"], store=[{"name": "s", "dims": "i", "extend": np.nan}])
def f(data, store, extra):
    data.returns[-1][0] = 0
    return -np.nanmean(data.returns, axis=0)
'''
    chk = check_code(bad)
    text = " ".join(chk.errors)
    assert not chk.ok
    for needle in ("brain.alphas", "universe", "two parameters", "np.nan", "read-only"):
        assert needle in text, needle
    assert any("float32" in w for w in chk.warnings)
    assert not check_code("import numpy as np\ndef f(x):\n    return x\n").ok        # no @alpha entry point
    assert lookback_for("ts = x[-252:]") == 252 and lookback_for("a = 1") == python_spec.DEFAULT_LOOKBACK


def test_python_alpha_reference_and_glb(monkeypatch) -> None:
    from alphago.engine import python_alpha as pa
    assert "@alpha" in pa._reference_block() and "float32" in pa._reference_block()
    monkeypatch.setattr(pa, "support", lambda: {"supported": True, "language": "PYTHON", "why": ""})
    with pytest.raises(RuntimeError, match="GLB"):
        pa.sim_settings({"region": "GLB"})
    assert pa.sim_settings({"region": "USA"})["language"] == "PYTHON"


def test_sentiment_and_superalpha_guidance() -> None:
    from alphago.knowledge import library
    ids = {r.id for r in library.REFERENCES}
    assert {"snt1_score_extremes", "snt1_earnings_surprise", "snt1_buy_consensus"} <= ids
    assert "snt1_d1_earningssurprise" in library.references_text("USA")
    text = rb.rules_text()
    assert "Sentiment" in text and "OS activation" in text
