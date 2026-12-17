"""4.1 UI: every page in the menu builds without an error, and the 4.1 controls are there and work (NiceGUI's
browserless user simulation, an empty test database, no BRAIN connection)."""

from __future__ import annotations

import logging

import pytest
from nicegui.testing.user_simulation import user_simulation

from alphago.db import db
from alphago.db.models import Alpha


def _routes() -> list[str]:
    from alphago.ui.layout import _nav
    return [n.path for n in _nav()]


@pytest.fixture
async def dbenv(tmp_path, monkeypatch):
    from alphago import background
    from alphago.config import settings
    monkeypatch.setattr(background, "autostart_enabled", lambda: False)
    monkeypatch.setattr(type(settings), "save", lambda *a, **k: None)        # tests run in a temp ALPHAGO_HOME anyway
    await db.init(tmp_path / "ui41.db")
    async with db.write() as s:
        s.add(Alpha(id="UI41", code="rank(-ts_delta(close, 5))", sharpe=1.9, fitness=1.2, turnover=0.35, returns=0.1,
                    verdict="promising", status="UNSUBMITTED", region="USA", delay=1, universe="TOP3000",
                    type="REGULAR", settings={"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 4,
                                              "neutralization": "SUBINDUSTRY"}))
    yield
    await db.close()


class _Errors(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize("path", _routes())
async def test_every_page_builds_without_errors(dbenv, path: str) -> None:
    from alphago.ui.layout import root
    errors = _Errors()
    logging.getLogger().addHandler(errors)
    try:
        async with user_simulation(root=root) as user:
            await user.open(path)
            await user.should_see("AlphaGo")
    finally:
        logging.getLogger().removeHandler(errors)
    assert not errors.records, [f"{r.name}: {r.getMessage()}" for r in errors.records]


NEW_TEXTS = [
    ("/platform", ["Account type (4.1 rulebook)", "Research Consultant", "BRAIN user"]),
    ("/themes", ["Paste announcement…", "ASI/D1 Power Pool Dec'26"]),
    ("/genius", ["Level access (training material)"]),
    ("/super", ["Component activation", "OS reality check"]),
    ("/python", ["@alpha", "Or translate a FASTEXPR alpha: its id or expression (optional)"]),
]


@pytest.mark.parametrize("path,texts", NEW_TEXTS, ids=[p for p, _ in NEW_TEXTS])
async def test_41_controls_are_on_their_pages(dbenv, path: str, texts: list[str]) -> None:
    from alphago.engine.themes import ensure_known_themes
    from alphago.ui.layout import root
    ensure_known_themes()
    async with user_simulation(root=root) as user:
        await user.open(path)
        for text in texts:
            await user.should_see(text)


async def test_alpha_dialog_shows_the_pretest_and_follow_ups(dbenv) -> None:
    from alphago.ui.alpha_detail import open_alpha
    from alphago.ui.layout import root
    async with user_simulation(root=root) as user:
        await user.open("/alphas")
        with user.client:
            await open_alpha("UI41")
        await user.should_see("Submission pre-test")
        await user.should_see("LOW_SHARPE")
        await user.should_see("High-turnover classes")
        await user.should_see("Run follow-up simulations (htvr, raa, d0)")
        await user.should_see("Load PnL & re-test")


async def test_follow_up_button_queues_the_job(dbenv, monkeypatch) -> None:
    from alphago.jobs.queue import jobs
    from alphago.ui.alpha_detail import open_alpha
    from alphago.ui.layout import root
    queued: list[tuple] = []

    async def submit(kind, title, params=None, priority=5):  # noqa: ANN001, ANN202
        queued.append((kind, params))
        return 1
    monkeypatch.setattr(jobs, "submit", submit)
    async with user_simulation(root=root) as user:
        await user.open("/alphas")
        with user.client:
            await open_alpha("UI41")
        await user.should_see("Run follow-up simulations (htvr, raa, d0)")
        user.find("Run follow-up simulations (htvr, raa, d0)").click()
        await user.should_see("follow-up simulation(s)")
    assert queued and queued[0][0] == "followups" and queued[0][1]["alpha_id"] == "UI41"


async def test_theme_announcement_dialog_adds_a_theme(dbenv, monkeypatch) -> None:
    from alphago.config import settings
    from alphago.ui.layout import root
    monkeypatch.setattr(settings.themes, "items", list(settings.themes.items))
    before = len(settings.themes.items)
    async with user_simulation(root=root) as user:
        await user.open("/themes")
        await user.should_see("Paste announcement…")
        user.find("Paste announcement…").click()
        await user.should_see("New theme from the announcement")
        user.find(marker="theme-announcement").elements.pop().value = (
            "EUR/D1 Value Theme\nRuns 1 Dec to 31 Dec 2026\nRule: region in (EUR), delay in (1), category in (fundamental)"
            "\nTOP2500, COUNTRY neutralization")
        user.find(marker="theme-read").click()
        await user.should_see("region EUR")
        user.find(marker="theme-add").click()
        await user.should_not_see("New theme from the announcement")         # the dialog closed after adding
        await user.should_see("EUR/D1 Value Theme")
    added = settings.themes.items[before:]
    assert added and added[0].region == "EUR" and added[0].universe == "TOP2500" and "fundamental" in added[0].rule


async def test_account_type_toggle_rewrites_verdicts(dbenv, monkeypatch) -> None:
    from alphago.config import settings
    from alphago.ui.layout import root
    monkeypatch.setattr(settings.brain, "account_tier", "consultant")
    async with user_simulation(root=root) as user:
        await user.open("/platform")
        await user.should_see("D1 Sharpe > 1.58")
        from nicegui import ui
        toggle = next(iter(user.find(ui.toggle).elements))
        toggle.value = "user"                          # what a click on "BRAIN user" does
        await user.should_see("D1 Sharpe > 1.25")
        await user.should_see("verdict(s) re-worked")
    assert settings.brain.account_tier == "user"
