"""AlphaGo 4.0 research-platform pages.

    /command     Research Command Center   headline KPI, generators, Autopilot state, freshness, activity log
    /ideation    Hypothesis Studio         economic hypotheses (AI or yours) and their evidence
    /fields      Field Intelligence        field scores (BRAIN metadata + your outcomes + relevance)
    /evolution   Evolution Lab             Pareto frontier of the library and frontier-led breeding
    /tpe         Parameter Search Lab      TPE search over a template's parameters, with a held-out split
    /repair      Repair & Decorrelation    diagnosis, ranked repairs, self vs production correlation
    /certify     Certification             official checks, targets and robustness kept apart; missing ≠ pass
    /generators  Generator Dashboard       per-arm KPIs, allocation decisions, run the unified pipeline
    /memory      Research Memory           search, lineage, lessons, versioned export
    /prompts     Prompt Lab                test cases, scored runs, A/B comparison, rollback
    /platform    BRAIN Platform            capability facts, metadata freshness, AI decisions

Nothing on these pages submits an alpha. Every number shown comes from BRAIN or from your own stored results; a value
that is not known is shown as "unknown", never filled in.
"""

from __future__ import annotations

import json
from typing import Any

from nicegui import ui

from ...brain import brain
from ...config import settings
from ...jobs.queue import jobs
from ..alpha_detail import open_alpha
from ..components import card, empty_state, grid_options, info_box, notify_error, page_header, stat_tile

# ------------------------------------------------------------------ helpers


def _cols(rows: list[dict[str, Any]], wide: tuple[str, ...] = ("expression", "title", "description", "why",
                                                               "outcome", "note", "reason")) -> list[dict[str, Any]]:
    keys: list[str] = []
    for r in rows[:50]:
        for k in r:
            if k not in keys:
                keys.append(k)
    out = []
    for k in keys:
        c: dict[str, Any] = {"field": k, "headerName": k.replace("_", " ").capitalize()}
        if k in wide:
            c.update({"flex": 2, "minWidth": 280})
        else:
            c["width"] = 130
        out.append(c)
    return out


def _flat(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (dict, list)):
        return json.dumps(v, default=str)[:400]
    return v


class Table:
    """An AG Grid whose columns follow its rows: the grid is rebuilt when the columns change (a mounted AG Grid
    does not pick up new column definitions), and event handlers are re-attached."""

    def __init__(self, rows: list[dict[str, Any]], height: str, on_alpha: bool) -> None:
        self.height = height
        self.handlers: list[tuple[str, Any]] = []
        self.box = ui.column().classes("w-full gap-0")
        self.grid: ui.aggrid | None = None
        self._cols: list[dict[str, Any]] | None = None
        if on_alpha:
            async def _open(e) -> None:  # noqa: ANN001
                aid = (e.args.get("data") or {}).get("alpha_id")
                if aid:
                    await open_alpha(aid)
            self.handlers.append(("cellDoubleClicked", _open))
        self.set(rows)

    def on(self, event: str, handler: Any) -> Table:
        self.handlers.append((event, handler))
        if self.grid is not None:
            self.grid.on(event, handler)
        return self

    def set(self, rows: list[dict[str, Any]]) -> None:
        rows = [{k: _flat(v) for k, v in r.items()} for r in rows]
        cols = _cols(rows)
        if self.grid is not None and cols == self._cols:
            self.grid.options["rowData"] = rows
            self.grid.update()
            return
        self._cols = cols
        self.box.clear()
        with self.box:
            self.grid = ui.aggrid(grid_options(cols, rows), theme="quartz").classes(f"w-full {self.height}")
            for event, handler in self.handlers:
                self.grid.on(event, handler)


def table(rows: list[dict[str, Any]], height: str = "h-[420px]", on_alpha: bool = True) -> Table:
    return Table(rows, height, on_alpha)


def set_rows(t: Table, rows: list[dict[str, Any]]) -> None:
    t.set(rows)


class Scope:
    """Region / delay / universe selects, defaulting to the research settings."""

    def __init__(self) -> None:
        r = settings.research
        regions = list(brain.options.regions) or [r.region]
        self.region = ui.select(regions, value=r.region if r.region in regions else regions[0],
                                label="Region").classes("w-28")
        self.delay = ui.select(brain.options.delays(self.region.value), value=r.delay, label="Delay").classes("w-24")
        unis = brain.options.universes(self.region.value)
        self.universe = ui.select(unis, value=r.universe if r.universe in unis else unis[0],
                                  label="Universe").classes("w-36")

        def _region_changed(_: Any) -> None:
            self.delay.set_options(brain.options.delays(self.region.value))
            self.universe.set_options(brain.options.universes(self.region.value))
        self.region.on_value_change(_region_changed)

    def value(self) -> dict[str, Any]:
        return {"region": self.region.value, "delay": int(self.delay.value or 1), "universe": self.universe.value}


def _rate(r: dict[str, Any] | None, per: str = "") -> str:
    if not r or r.get("value") is None:
        return "unknown"
    s = f"{r['value']:.3g}{per}"
    if r.get("lo") is not None:
        s += f"  (90% {r['lo']:.3g}–{r['hi']:.3g})"
    return s + ("  · small sample" if r.get("small_sample") else "")


PENDING_COLUMNS = [
    {"field": "id", "headerName": "Id", "width": 90}, {"field": "generator", "headerName": "Generator", "width": 120},
    {"field": "move", "headerName": "Move", "width": 110}, {"field": "region", "headerName": "Market", "width": 100},
    {"field": "neutralization", "headerName": "Neut.", "width": 120}, {"field": "decay", "headerName": "Decay", "width": 80},
    {"field": "ops", "headerName": "Ops", "width": 70}, {"field": "novelty", "headerName": "Novelty", "width": 120},
    {"field": "expression", "headerName": "Expression", "flex": 2, "minWidth": 320, "cellClass": "ag-num"},
    {"field": "hypothesis", "headerName": "Hypothesis", "flex": 1, "minWidth": 220},
]


async def pending_panel() -> None:
    """Candidates made by the 4.0 pages wait here for your approval (Autopilot batches use the Autopilot page)."""
    from ...engine.v4 import pipeline
    with card("w-full"):
        with ui.row().classes("items-center w-full gap-3"):
            ui.label("Pending approval").classes("ag-section-title")
            count = ui.label().classes("ag-muted text-sm")
            ui.space()
            approve_btn = ui.button("Approve & queue selected", icon="play_arrow").props("color=positive")
            reject_btn = ui.button("Reject selected", icon="block").props("outline color=negative")
            ui.button("Refresh", icon="refresh", on_click=lambda: load()).props("flat")
        ui.label("Candidates from Hypothesis Studio, Generator Dashboard and Evolution Lab. Nothing is simulated until "
                 "you approve it; rejected ideas are kept in Research Memory, not deleted.").classes("ag-muted text-sm")
        grid = ui.aggrid(grid_options(PENDING_COLUMNS, [], multi=True), theme="quartz").classes("w-full h-[380px]")

    async def load() -> None:
        rows = await pipeline.pending()
        grid.options["rowData"] = [{
            "id": c.id, "generator": c.generator or c.origin, "move": c.research_mode, "region":
            f"{c.region} D{c.delay}", "neutralization": (c.settings or {}).get("neutralization"),
            "decay": (c.settings or {}).get("decay"), "ops": c.op_count, "novelty": c.novelty,
            "expression": c.expression, "hypothesis": c.hypothesis or ""} for c in rows]
        grid.update()
        count.set_text(f"{len(rows)} waiting")

    async def selected() -> list[int]:
        return [int(r["id"]) for r in await grid.get_selected_rows()]

    async def do_approve() -> None:
        ids = await selected()
        if not ids:
            ui.notify("Tick the candidates to approve first.", type="warning")
            return
        if not brain.client.logged_in:
            ui.notify("Sign in to BRAIN first (Sync with BRAIN): queued candidates run once you are signed in.",
                      type="warning")
        n = await pipeline.approve(ids)
        ui.notify(f"{n} candidate(s) queued for simulation.", type="positive")
        await load()

    async def do_reject() -> None:
        ids = await selected()
        if ids:
            n = await pipeline.reject(ids)
            ui.notify(f"{n} candidate(s) set aside.")
            await load()
    approve_btn.on_click(do_approve)
    reject_btn.on_click(do_reject)
    await load()


# ------------------------------------------------------------------ /command


async def command() -> None:
    from ...engine.autopilot import autopilot
    from ...engine.v4 import capabilities, kpi
    from ...engine.v4.trace import recent_activity
    page_header("Research Command Center", "The one number that matters — unique submission-ready alphas per 1,000 "
                                           "simulations — and everything that moves it.")
    rep = await kpi.report(30)
    with ui.row().classes("w-full gap-3"):
        v, s = stat_tile("Unique ready / 1,000 sims (30 d)", "ag-teal", "flag")
        v.set_text(_rate(rep["headline"]))
        s.set_text(f"{rep['unique_ready']} unique ready from {rep['simulations']:,} simulations")
        v, s = stat_tile("Pass rate (strong or better)", "ag-cyan", "check_circle")
        v.set_text(_rate(rep["pass_rate"]))
        v, s = stat_tile("Self-correlation pass", "ag-amber", "hub")
        v.set_text(_rate(rep["self_corr_pass"]))
        s.set_text("Production correlation pass: " + _rate(rep["prod_corr_pass"]))
        v, s = stat_tile("Duplicate rate", "ag-muted", "content_copy")
        v.set_text(_rate(rep["duplicate_rate"]))
        s.set_text(f"Sims per success: {rep['sims_per_success']:.0f}" if rep["sims_per_success"] else
                   "Sims per success: unknown")
    with ui.row().classes("w-full gap-3"):
        with card("grow"):
            ui.label("Autopilot").classes("ag-section-title")
            st = ui.label().classes("text-lg")
            line = ui.label().classes("ag-muted text-sm")
            with ui.row().classes("gap-2"):
                ui.button("Pause", icon="pause", on_click=autopilot.pause).props("outline dense")
                ui.button("Resume", icon="play_circle", on_click=autopilot.resume).props("outline dense")

                async def estop() -> None:
                    n = await autopilot.emergency_stop()
                    ui.notify(f"Emergency stop: {n} queued simulation(s) removed.", type="warning")
                ui.button("Emergency stop", icon="dangerous", on_click=estop).props("color=negative dense")

            def tick() -> None:
                st.set_text(f"● {autopilot.state}")
                line.set_text(autopilot.status_line)
            tick()
            ui.timer(2.0, tick)
        with card("grow"):
            ui.label("Metadata freshness").classes("ag-section-title")
            table([f.as_dict() for f in await capabilities.metadata_status()], "h-[200px]", on_alpha=False)
    with card("w-full"):
        ui.label("Generators (30 days)").classes("ag-section-title")
        if rep["generators"]:
            table(rep["generators"], "h-[260px]", on_alpha=False)
        else:
            empty_state("science", "No simulations in the last 30 days", "Start the Autopilot or a pipeline batch.")
    with card("w-full"):
        ui.label("Research activity log").classes("ag-section-title")
        rows = [{"ts": f"{a.ts:%m-%d %H:%M}" if getattr(a, "ts", None) else "", "actor": a.actor, "action": a.action,
                 "why": a.why, "outcome": a.outcome, "next": a.next_step} for a in await recent_activity(200)]
        table(rows, "h-[360px]", on_alpha=False)


# ------------------------------------------------------------------ /ideation


async def ideation() -> None:
    from ...engine.v4 import hypotheses as H
    from ...engine.v4.pipeline import run_pipeline
    page_header("Hypothesis Studio", "Start from an economic idea, not an expression: each hypothesis states its "
                                     "mechanism, direction, horizon and what would falsify it.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            sc = Scope()
            mode = ui.select(list(H.MODES), value="EXPLORE", label="Mode").classes("w-36")
            ds = ui.input("Dataset id (optional)").classes("w-44")
            n = ui.number("How many", value=3, min=1, max=8).classes("w-24")
            own = ui.input("Your idea to develop (optional)").classes("grow")

        async def gen() -> None:
            try:
                rows = await H.generate(sc.value(), dataset_id=ds.value or None, n=int(n.value or 3),
                                        mode=mode.value, user_hypothesis=own.value or None)
                ui.notify(f"{len(rows)} hypothesis(es) stored.", type="positive")
                await reload()
            except Exception as exc:
                notify_error(exc)

        async def manual() -> None:
            if not (own.value or "").strip():
                ui.notify("Type the hypothesis first.", type="warning")
                return
            await H.create_manual(own.value.strip(), scope=sc.value(), datasets=[ds.value] if ds.value else None,
                                  mode=mode.value)
            await reload()
        with ui.row().classes("gap-2"):
            ui.button("Generate with AI", icon="auto_awesome", on_click=gen)
            ui.button("Save my hypothesis", icon="edit_note", on_click=manual).props("outline")

            async def status_job() -> None:
                await jobs.submit("v4_hypothesis_status", "Update hypothesis status from evidence")
                ui.notify("Re-evaluating hypotheses in the background (Tasks).")
            ui.button("Update status from evidence", icon="rule", on_click=status_job).props("outline")
    with card("w-full"):
        ui.label("Hypotheses (double-click to test one)").classes("ag-section-title")
        grid = table([], "h-[480px]", on_alpha=False)
        detail = ui.column().classes("w-full")

    async def reload() -> None:
        rows = await H.listing(region=sc.region.value)
        set_rows(grid, [{"id": h.id, "status": h.status, "title": h.title, "mechanism": h.mechanism,
                         "horizon": h.horizon, "direction": h.direction, "mode": h.research_mode,
                         "source": h.source, "datasets": ", ".join(h.datasets or []),
                         "expressions": len((h.validation or {}).get("expressions") or [])} for h in rows])

    async def pick(e) -> None:  # noqa: ANN001
        hid = (e.args.get("data") or {}).get("id")
        h = await H.get(int(hid)) if hid else None
        if h is None:
            return
        ev = await H.evidence(h.id)
        detail.clear()
        with detail:
            ui.label(f"#{h.id} {h.title}").classes("ag-section-title")
            for k in ("rationale", "persistence", "data_relevance", "falsification", "experiment_plan", "status_note"):
                if getattr(h, k):
                    ui.label(f"{k.replace('_', ' ').capitalize()}: {getattr(h, k)}").classes("text-sm")
            ui.label(f"Evidence: {ev}").classes("ag-mono text-xs ag-muted")

            async def test(enqueue: bool) -> None:
                from ...engine.simulator import simulator
                specs = H.specs_for(h)
                if not specs:
                    res = await run_pipeline({"region": h.region, "delay": h.delay, "universe": h.universe}, n=6,
                                             arms=["hypothesis"], hypothesis=h.title, enqueue=enqueue)
                    ui.notify(f"{len(res['created'])} candidate(s) generated for this hypothesis"
                              + (" and queued." if enqueue else " — approve them on Generator Dashboard → "
                                 "Pending approval."))
                    return
                prepared = await simulator.prepare(specs, initial_status="approved" if enqueue else "new",
                                                   cluster_cap=False)
                ids = [c.id for c in prepared.created]
                if enqueue and ids:
                    await simulator.enqueue(ids)
                ui.notify(f"{len(ids)} candidate(s) stored" + (
                    " and queued." if enqueue else " — approve them on Generator Dashboard → Pending approval."))
            with ui.row().classes("gap-2"):
                ui.button("Create candidates (wait for approval)", on_click=lambda: test(False)).props("outline")
                ui.button("Create and queue simulations", on_click=lambda: test(True))
    grid.on("cellDoubleClicked", pick)
    await reload()


# ------------------------------------------------------------------ /fields


async def fields() -> None:
    from ...engine.v4.fields import dataset_summary, score_fields
    page_header("Field Intelligence", "Which fields deserve a simulation. Novelty and quality come from BRAIN's own "
                                      "field metadata; success from your simulations; relevance is a word-overlap "
                                      "heuristic. Unknown parts are left out of the score, never guessed.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            sc = Scope()
            ds = ui.input("Dataset id").classes("w-44")
            ftype = ui.select(["any", "MATRIX", "VECTOR", "GROUP"], value="any", label="Type").classes("w-32")
            hyp = ui.input("Hypothesis (for relevance)").classes("grow")
            btn = ui.button("Score fields", icon="insights")
        grid = table([], "h-[480px]", on_alpha=False)
    with card("w-full"):
        ui.label("Datasets in this scope").classes("ag-section-title")
        dgrid = table([], "h-[320px]", on_alpha=False)

    async def run() -> None:
        s = sc.value()
        rows = await score_fields(s["region"], s["delay"], s["universe"], dataset_id=ds.value or None,
                                  hypothesis=hyp.value or None, field_type=None if ftype.value == "any" else ftype.value)
        set_rows(grid, [r.as_dict() for r in rows])
        set_rows(dgrid, await dataset_summary(s["region"], s["delay"], s["universe"]))
        if not rows:
            ui.notify("No fields synced for this scope — sync it on Dataset Intelligence first.", type="warning")
    btn.on_click(run)
    await run()


# ------------------------------------------------------------------ /evolution


async def evolution() -> None:
    from ...engine.v4.evolution import OBJECTIVES, breed, frontier
    page_header("Evolution Lab", "Your library as a multi-objective frontier: high Sharpe and Fitness, low turnover, "
                                 "few operators, low self-correlation. Breed from it with mutation and crossover.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            sc = Scope()
            objs = ui.select(list(OBJECTIVES), value=list(OBJECTIVES), multiple=True, label="Objectives") \
                .classes("w-96")
            weak = ui.switch("Include weak alphas")
            n = ui.number("Offspring", value=12, min=2, max=60).classes("w-28")
            arms = ui.select(["mutation", "crossover", "evolution", "grammar"], value=["mutation", "crossover",
                                                                                     "evolution"],
                             multiple=True, label="Operators").classes("w-72")
        info_box("Correlation column", "'corr' is BRAIN's self-correlation when the check ran; otherwise the local "
                                       "PnL estimate (corr source = estimate); blank when neither exists.")
        grid = table([], "h-[480px]")

    async def reload() -> None:
        s = sc.value()
        pts = await frontier(s["region"], s["delay"], objectives=list(objs.value or OBJECTIVES),
                             include_weak=bool(weak.value))
        set_rows(grid, [{"rank": p.rank, "alpha_id": p.alpha_id, "verdict": p.verdict, **p.values,
                         "corr source": p.corr_source, "expression": p.code} for p in pts])

    async def do_breed(enqueue: bool) -> None:
        try:
            res = await breed(sc.value(), n=int(n.value or 12), arms=list(arms.value or []), enqueue=enqueue)
            ui.notify(f"{len(res['created'])} offspring stored, {len(res['dropped'])} dropped by the critic, "
                      f"{res['queued']} queued." + (" Approve them on Generator Dashboard → Pending approval."
                                                     if res["created"] and not enqueue else ""), type="positive")
        except Exception as exc:
            notify_error(exc)
    with ui.row().classes("gap-2"):
        ui.button("Refresh frontier", icon="refresh", on_click=reload).props("outline")
        ui.button("Breed (wait for approval)", icon="science", on_click=lambda: do_breed(False))
        ui.button("Breed and queue", icon="play_arrow", on_click=lambda: do_breed(True)).props("outline")
    await reload()


# ------------------------------------------------------------------ /tpe


async def tpe_page() -> None:
    from sqlalchemy import select

    from ...db import db
    from ...db.models import ResearchTask
    from ...engine.research import task_label
    from ...engine.v4 import tpe
    page_header("Parameter Search Lab", "Tree-structured Parzen search over the parameters of one template. The last "
                                        "years of PnL are held out and never optimised on; the search stops when it "
                                        "stalls.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            sc = Scope()
            budget = ui.number("Simulation budget", value=40, min=5, max=500).classes("w-40")
            objective = ui.select(["fitness", "sharpe"], value="fitness", label="Objective").classes("w-32")
        template = ui.input("Template ({name} placeholders)",
                            value="group_rank(ts_rank({field}, {window}), {group})").classes("w-full ag-mono")
        params = ui.textarea("Parameter values (JSON: name → list of values)",
                             value=json.dumps(tpe.default_space(), indent=1)).classes("w-full ag-mono")

        async def create(start: bool) -> None:
            try:
                p = json.loads(params.value or "{}")
                s = sc.value()
                tid = await tpe.create_task(template=template.value, params=p, region=s["region"], delay=s["delay"],
                                            universe=s["universe"], budget=int(budget.value or 40),
                                            objective=objective.value, start=start)
                ui.notify(f"Parameter search task #{tid} {'started' if start else 'planned'}.", type="positive")
                await reload()
            except Exception as exc:
                notify_error(exc)
        with ui.row().classes("gap-2"):
            ui.button("Plan task", on_click=lambda: create(False)).props("outline")
            ui.button("Start search", icon="play_arrow", on_click=lambda: create(True))
    with card("w-full"):
        ui.label("Parameter searches (double-click for trials)").classes("ag-section-title")
        tgrid = table([], "h-[220px]", on_alpha=False)
        trials = table([], "h-[420px]")

    async def reload() -> None:
        async with db.session() as s:
            rows = list(await s.scalars(select(ResearchTask).where(ResearchTask.kind == "tpe")
                                        .order_by(ResearchTask.id.desc()).limit(100)))
        set_rows(tgrid, [{"id": t.id, "label": task_label(t),
                          "status": t.status, "planned": t.planned_sims, "reason": t.reason} for t in rows])

    async def pick(e) -> None:  # noqa: ANN001
        tid = (e.args.get("data") or {}).get("id")
        if tid:
            rows = await tpe.trials_of(int(tid))
            set_rows(trials, [{"candidate_id": r["candidate_id"], **{f"p:{k}": v for k, v in r["point"].items()},
                               **{k: r[k] for k in ("status", "score", "sharpe", "fitness", "turnover", "verdict",
                                                    "alpha_id", "expression")}} for r in rows])
    tgrid.on("cellDoubleClicked", pick)
    await reload()


# ------------------------------------------------------------------ /repair


async def repair() -> None:
    from ...engine.v4 import correlation, diagnosis
    page_header("Repair & Decorrelation", "Diagnosis first: which check fails, by how much, and why (measured, modelled "
                                          "or assumed). Repairs are ranked by your own success record; self and "
                                          "production correlation are treated as different problems.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            aid = ui.input("Alpha id").classes("w-48")
            fetch = ui.switch("Fetch PnL / correlation lists from BRAIN", value=False)
            budget = ui.number("Budget (sims)", value=settings.research.repair_task_sims, min=1).classes("w-32")
        out = ui.column().classes("w-full")

    async def diagnose() -> None:
        out.clear()
        try:
            rep = await diagnosis.report(aid.value.strip(), fetch_pnl=bool(fetch.value))
        except KeyError:
            ui.notify("Alpha not found in your library (sync first).", type="warning")
            return
        except Exception as exc:
            notify_error(exc)
            return
        with out:
            ui.label(f"{rep['alpha_id']} · {rep['verdict']} · distance {rep['distance']}").classes("ag-section-title")
            ui.label(rep["expression"] or "").classes("ag-mono text-sm")
            if rep["out_of_reach"]:
                badge_text = "Out of reach of small repairs — consider a new idea instead."
                ui.label(badge_text).classes("ag-amber text-sm")
            ui.label("Failing checks").classes("ag-section-title mt-2")
            table(rep["official_failures"], "h-[200px]", on_alpha=False)
            ui.label("Ranked repairs").classes("ag-section-title mt-2")
            table(rep["repairs"], "h-[300px]", on_alpha=False)
            ui.label("Repair history of this lineage").classes("ag-section-title mt-2")
            table(rep["history"], "h-[260px]", on_alpha=False)

    async def start() -> None:
        try:
            tid = await diagnosis.start_repair([aid.value.strip()], int(budget.value or 10))
            ui.notify(f"Repair task #{tid} started (Tasks page).", type="positive")
        except Exception as exc:
            notify_error(exc)

    async def corr() -> None:
        out.clear()
        try:
            p = await correlation.profile(aid.value.strip(), fetch=bool(fetch.value))
        except KeyError:
            ui.notify("Alpha not found.", type="warning")
            return
        with out:
            ui.label(f"Correlation problem: {p['problem']}").classes("ag-section-title")
            ui.label(f"Self: {p['self']} · Production: {p['prod']}").classes("ag-mono text-xs")
            ui.label(f"Local estimate: {p['local_estimate']}").classes("ag-mono text-xs ag-muted")
            for n_ in p["notes"]:
                ui.label(n_).classes("ag-amber text-sm")
            ui.label("Strategies").classes("ag-section-title mt-2")
            table(p["strategies"], "h-[200px]", on_alpha=False)
            if p["overlaps"]:
                ui.label("Overlap with correlated alphas").classes("ag-section-title mt-2")
                table(p["overlaps"], "h-[200px]")
            if p["alternatives"]:
                ui.label("Less crowded alternatives").classes("ag-section-title mt-2")
                table(p["alternatives"], "h-[200px]", on_alpha=False)

    async def decorrelate() -> None:
        await jobs.submit("v4_decorrelate", f"Decorrelate {aid.value}", {"alpha_id": aid.value.strip(),
                                                                         "budget": int(budget.value or 20)})
        ui.notify("Decorrelation started in the background (Tasks).")
    with ui.row().classes("gap-2"):
        ui.button("Diagnose", icon="medical_services", on_click=diagnose)
        ui.button("Start repair task", icon="build", on_click=start).props("outline")
        ui.button("Correlation profile", icon="hub", on_click=corr).props("outline")
        ui.button("Decorrelate", icon="call_split", on_click=decorrelate).props("outline")


# ------------------------------------------------------------------ /certify


async def certify() -> None:
    from ...engine.v4 import certification, robustness
    page_header("Certification", "Official BRAIN checks, your targets and robustness evidence, kept apart. A check "
                                 "that is missing, pending or errored is never counted as a pass. Submitting stays "
                                 "your decision, on BRAIN.")
    with card("w-full"):
        ui.label("Certification queue (strong / ready, unsubmitted) — double-click for the report") \
            .classes("ag-section-title")
        grid = table(await certification.queue(), "h-[360px]", on_alpha=False)
        out = ui.column().classes("w-full")

    async def show(alpha_id: str) -> None:
        out.clear()
        rep = await certification.report(alpha_id)
        with out:
            ui.label(f"{alpha_id}: {rep['state']}").classes("ag-section-title")
            for r in rep["reasons"]:
                ui.label("• " + r).classes("text-sm")
            if rep["unknowns"]:
                ui.label("Unknown (not passes): " + ", ".join(rep["unknowns"])).classes("ag-amber text-sm")
            ui.label("Official checks").classes("ag-section-title mt-2")
            table(rep["official"]["checks"], "h-[220px]", on_alpha=False)
            ui.label("Targets").classes("ag-section-title mt-2")
            table(rep["targets"], "h-[180px]", on_alpha=False)
            ui.label("Robustness evidence").classes("ag-section-title mt-2")
            table(rep["robustness"]["items"], "h-[220px]", on_alpha=False)
            with ui.row().classes("gap-2"):
                async def free() -> None:
                    await jobs.submit("v4_robustness_free", f"Free robustness {alpha_id}", {"alpha_ids": [alpha_id]})
                    ui.notify("Free robustness evidence running (Tasks).")

                async def simulated() -> None:
                    plan = await robustness.plan_simulated(alpha_id)
                    await jobs.submit("v4_robustness", f"Robustness neighbours {alpha_id}",
                                      {"alpha_id": alpha_id, "max_sims": min(12, len(plan))})
                    ui.notify(f"{min(12, len(plan))} neighbour simulations queued (Tasks).")

                async def snap() -> None:
                    cid = await certification.snapshot(alpha_id)
                    ui.notify(f"Certification #{cid} stored.", type="positive")
                ui.button("Free evidence (PnL splits)", on_click=free).props("outline")
                ui.button("Simulated neighbours", on_click=simulated).props("outline")
                ui.button("Store snapshot", on_click=snap)
                ui.button("Open alpha", on_click=lambda: open_alpha(alpha_id)).props("flat")

    async def pick(e) -> None:  # noqa: ANN001
        a = (e.args.get("data") or {}).get("alpha_id")
        if a:
            await show(a)
    grid.on("cellDoubleClicked", pick)


# ------------------------------------------------------------------ /generators


async def generators() -> None:
    from ...engine.v4 import kpi
    from ...engine.v4.allocation import recent_decisions
    from ...engine.v4.generators import ARMS
    from ...engine.v4.pipeline import MOVE_WEIGHTS, run_pipeline
    page_header("Generator Dashboard", "Every generator arm on the same scoreboard (unique ready per 1,000 sims, "
                                       "with 90% intervals) and the allocation decisions made from it.")
    rep = await kpi.report(60)
    with card("w-full"):
        ui.label("Arms (60 days)").classes("ag-section-title")
        table(rep["generators"], "h-[260px]", on_alpha=False)
    with card("w-full"):
        ui.label("Allocation decisions").classes("ag-section-title")
        rows = [{"ts": f"{d.ts:%m-%d %H:%M}" if getattr(d, "ts", None) else "", "method": d.method,
                 "shares": d.shares, "reason": d.reason} for d in await recent_decisions(50)]
        table(rows, "h-[240px]", on_alpha=False)
    with card("w-full"):
        ui.label("Run the unified pipeline").classes("ag-section-title")
        with ui.row().classes("items-end gap-3 w-full"):
            sc = Scope()
            move = ui.select(list(MOVE_WEIGHTS), value="EXPLORE", label="Move").classes("w-36")
            arms = ui.select({k: a.label for k, a in ARMS.items()}, value=list(settings.v4.autopilot_allowed_generators),
                             multiple=True, label="Generators").classes("w-96")
            ds = ui.input("Dataset id (optional)").classes("w-44")
            n = ui.number("Candidates", value=12, min=1, max=100).classes("w-28")
        res_lbl = ui.label().classes("ag-mono text-sm")

        async def go(enqueue: bool) -> None:
            try:
                r = await run_pipeline(sc.value(), n=int(n.value or 12), move=move.value, dataset_id=ds.value or None,
                                       arms=list(arms.value or []), enqueue=enqueue)
                res_lbl.set_text(f"{len(r['created'])} new · {len(r['reused'])} cached · {len(r['invalid'])} invalid"
                                 f" · {len(r['dropped'])} dropped by critic · {r['queued']} queued · allocation "
                                 f"{r['counts']} ({r['allocation'].method if r['allocation'] else '-'})"
                                 + (" — approve them under Pending approval (Refresh)." if r["created"] and not enqueue
                                    else ""))
            except Exception as exc:
                notify_error(exc)
        with ui.row().classes("gap-2"):
            ui.button("Generate (wait for approval)", on_click=lambda: go(False))
            ui.button("Generate and queue", on_click=lambda: go(True)).props("outline")
    await pending_panel()


# ------------------------------------------------------------------ /memory


async def memory_page() -> None:
    from ...engine.v4 import memory
    page_header("Research Memory", "Everything learned — including failures, which are kept on purpose. Search, "
                                   "follow lineages, read the lessons, export a versioned archive.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            text = ui.input("Text").classes("w-56")
            fld = ui.input("Field").classes("w-40")
            ds = ui.input("Dataset").classes("w-40")
            gen = ui.input("Generator").classes("w-36")
            verdict = ui.select(["", "ready", "strong", "promising", "weak", "rejected"], value="",
                                label="Verdict").classes("w-32")
            ms = ui.number("Min Sharpe").classes("w-28")
        grid = table([], "h-[440px]")
        lin = ui.column().classes("w-full")

    async def search() -> None:
        rows = await memory.search(text=text.value or None, field=fld.value or None, dataset=ds.value or None,
                                   generator=gen.value or None, verdict=verdict.value or None,
                                   min_sharpe=float(ms.value) if ms.value not in (None, "") else None)
        set_rows(grid, rows)

    async def show_lineage(e) -> None:  # noqa: ANN001
        cid = (e.args.get("data") or {}).get("candidate_id")
        if not cid:
            return
        tree = await memory.lineage(candidate_id=int(cid))
        lin.clear()
        with lin:
            ui.label(f"Lineage of root #{tree['root']}: {len(tree['nodes'])} nodes").classes("ag-section-title")
            table(tree["nodes"], "h-[260px]")
            ui.label("Edges: " + ", ".join(f"{e['from']}→{e['to']}" for e in tree["edges"][:80])) \
                .classes("ag-mono text-xs ag-muted")
    grid.on("cellClicked", show_lineage)

    async def export() -> None:
        path = await memory.export()
        ui.notify(f"Exported to {path}", type="positive")
    with ui.row().classes("gap-2"):
        ui.button("Search", icon="search", on_click=search)
        ui.button("Export archive", icon="archive", on_click=export).props("outline")
    les = await memory.lessons()
    with ui.row().classes("w-full gap-3"):
        for key, title in (("datasets", "Datasets that worked"), ("failing_checks", "Checks that keep failing"),
                           ("repairs", "Repairs that worked")):
            with card("grow"):
                ui.label(title).classes("ag-section-title")
                table(les[key], "h-[240px]", on_alpha=False)
    await search()


# ------------------------------------------------------------------ /prompts


async def prompts_page() -> None:
    from ...engine.v4 import promptlab as L
    from ...llm import prompts as P
    page_header("Prompt Lab", "Version, test, compare and roll back prompts. Scores measure output shape and validity "
                              "on fixed cases — whether a version finds better alphas is judged by its simulated "
                              "outcomes, not here.")
    with card("w-full"):
        with ui.row().classes("items-end gap-3 w-full"):
            name = ui.select(sorted(P.DEFAULTS), value="ideation", label="Prompt").classes("w-56")
            purpose = ui.label().classes("ag-muted text-sm")
        vgrid = table([], "h-[240px]", on_alpha=False)
        cgrid = table([], "h-[200px]", on_alpha=False)
        with ui.row().classes("items-end gap-3 w-full"):
            label = ui.input("Case label").classes("w-56")
            variables = ui.input("Variables (JSON)", value='{"n": 3}').classes("w-72 ag-mono")
            expectations = ui.input("Expectations (JSON)", value='{"min_items": 3, "max_ops": 6}') \
                .classes("w-80 ag-mono")
        with ui.row().classes("items-end gap-3 w-full"):
            va = ui.number("Version A").classes("w-28")
            vb = ui.number("Version B").classes("w-28")
            out = ui.label().classes("ag-mono text-sm")
        rgrid = table([], "h-[300px]", on_alpha=False)

    async def reload() -> None:
        nm = name.value
        p = P.PURPOSES.get(nm)
        purpose.set_text(f"{p[0]} · schema {p[1] or 'free text'}" if p else "")
        await P.current_version(nm)
        scores = await L.version_scores(nm)
        set_rows(vgrid, [{"id": v.id, "created": f"{v.created_at:%Y-%m-%d %H:%M}", "source": v.source,
                          "note": v.note, "lab score": (scores.get(v.id) or {}).get("mean_score"),
                          "runs": (scores.get(v.id) or {}).get("runs", 0)} for v in await P.versions(nm)])
        set_rows(cgrid, [{"id": c.id, "label": c.label, "variables": c.variables, "expectations": c.expectations}
                         for c in await L.cases(nm)])
        set_rows(rgrid, [{"id": r.id, "version": r.version_id, "case": r.case_id, "ok": r.ok, "score": r.score,
                          "latency_ms": r.latency_ms, "model": r.model, "error": r.error, "scores": r.scores}
                         for r in await L.history(nm)])

    async def add_case() -> None:
        try:
            await L.save_case(name.value, label.value or "case", json.loads(variables.value or "{}"),
                              json.loads(expectations.value or "{}"))
            await reload()
        except Exception as exc:
            notify_error(exc)

    async def seed() -> None:
        n = await L.seed_default_cases(name.value)
        ui.notify(f"{n} built-in case(s) added." if n else "This prompt already has cases (or no built-ins).")
        await reload()

    async def run_a() -> None:
        try:
            r = await L.run_version(name.value, int(va.value))
            out.set_text(f"Version {r['version_id']}: mean {r['mean_score']} over {r['runs']} run(s)")
            await reload()
        except Exception as exc:
            notify_error(exc)

    async def ab() -> None:
        try:
            r = await L.compare(name.value, int(va.value), int(vb.value))
            out.set_text(f"A {r['A']['mean_score']} vs B {r['B']['mean_score']} → {r['winner']}. {r['note']}")
            await reload()
        except Exception as exc:
            notify_error(exc)

    async def rollback() -> None:
        try:
            nid = await L.rollback(int(va.value))
            ui.notify(f"Version {int(va.value)} is live again (as version #{nid}).", type="positive")
            await reload()
        except Exception as exc:
            notify_error(exc)
    with ui.row().classes("gap-2"):
        ui.button("Add test case", on_click=add_case).props("outline")
        ui.button("Add built-in cases", on_click=seed).props("outline")
        ui.button("Run version A", icon="play_arrow", on_click=run_a)
        ui.button("A/B compare", icon="compare", on_click=ab)
        ui.button("Roll back to version A", icon="undo", on_click=rollback).props("color=warning outline")

        def download() -> None:
            ui.download(L.export_library().encode("utf-8"), "alphago-prompt-library.md")
        ui.button("Export prompt library", icon="download", on_click=download).props("flat")
    name.on_value_change(lambda _: reload())
    await reload()


# ------------------------------------------------------------------ /platform


async def platform() -> None:
    from ...engine.v4 import capabilities
    from ...engine.v4.trace import recent_decisions
    page_header("BRAIN Platform", "What the app knows about BRAIN, where each fact came from and how fresh it is. "
                                  "Official limits are those BRAIN reported in your own check results.")
    with card("w-full"):
        from ...config import settings as app_settings
        from ...knowledge import rulebook as rb
        ui.label("Account type (4.1 rulebook)").classes("ag-section-title")
        ui.label("Used only when BRAIN's check gives no limit: the fallback Sharpe / Fitness, the IS ladder and the "
                 "rules the AI is told. BRAIN's own limits always win.").classes("ag-muted text-sm")

        def tier_text(tier: str) -> str:
            t1, t0 = rb.thresholds("USA", 1, tier), rb.thresholds("USA", 0, tier)
            return (f"D1 Sharpe > {t1.sharpe}, Fitness > {t1.fitness} · D0 Sharpe > {t0.sharpe}, Fitness > {t0.fitness}"
                    " · CHN D1 Sharpe > 2.08, Returns > 8%")

        tier_info = ui.label(tier_text(app_settings.brain.account_tier)).classes("ag-mono text-xs")

        async def set_tier(e) -> None:  # noqa: ANN001
            from ...engine.actions import reverdict_all
            app_settings.brain.account_tier = e.value
            app_settings.save()
            tier_info.set_text(tier_text(e.value))
            n = await reverdict_all()
            ui.notify(f"Account type: {e.value}. {n} unsubmitted alpha verdict(s) re-worked.")

        ui.toggle({rb.CONSULTANT: "Research Consultant", rb.USER: "BRAIN user"}, value=app_settings.brain.account_tier,
                  on_change=set_tier)
    with card("w-full"):
        ui.label("Metadata").classes("ag-section-title")
        table([f.as_dict() for f in await capabilities.metadata_status()], "h-[220px]", on_alpha=False)

        async def refresh() -> None:
            if not brain.client.logged_in:
                ui.notify("Sign in to BRAIN first.", type="warning")
                return
            ids = await capabilities.refresh()
            ui.notify(f"{len(ids)} refresh job(s) queued.")
        ui.button("Refresh stale metadata", icon="sync", on_click=refresh).props("outline")
    with card("w-full"):
        with ui.row().classes("items-end gap-3"):
            sc = Scope()
        req_box = ui.column().classes("w-full")

        async def load_req() -> None:
            s = sc.value()
            req = await capabilities.requirements(s["region"], s["delay"])
            req_box.clear()
            with req_box:
                for group, rows in req.items():
                    ui.label(group.capitalize()).classes("ag-section-title mt-2")
                    if rows:
                        table(rows, "h-[200px]", on_alpha=False)
                    else:
                        ui.label("Nothing observed yet.").classes("ag-muted text-sm")
        ui.button("Load requirements", on_click=load_req).props("outline")
        await load_req()
    with card("w-full"):
        ui.label("AI decisions (traceability)").classes("ag-section-title")
        rows = [{"id": d.id, "ts": f"{d.ts:%m-%d %H:%M}" if getattr(d, "ts", None) else "", "purpose": d.purpose,
                 "action": d.action, "prompt": d.prompt_name, "version": d.prompt_version, "model": d.model,
                 "ok": d.ok, "error": d.error, "output": d.output} for d in await recent_decisions(300)]
        table(rows, "h-[400px]", on_alpha=False)
