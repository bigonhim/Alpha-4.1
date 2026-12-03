"""Background job kinds of the 4.0 research platform (registered at start-up by alphago/services.py).

Long actions started from the 4.0 pages run as jobs so the page stays responsive and the Jobs page shows progress.
None of these jobs submits anything.
"""

from __future__ import annotations

from ...jobs.queue import JobContext, jobs
from . import robustness  # noqa: F401  (registers "v4_robustness")


@jobs.register("v4_decorrelate")
async def _decorrelate(ctx: JobContext, params: dict) -> str:
    from .correlation import run_decorrelation
    await ctx.update(0.05, f"Decorrelating {params['alpha_id']}")
    res = await run_decorrelation(params["alpha_id"], int(params.get("budget", 20)))
    return (f"{len(res['passed'])} of {len(res['children'])} children passed BRAIN's check "
            f"({res['spent']} simulations, task #{res['task_id']})")


@jobs.register("v4_correlation_profile")
async def _profile(ctx: JobContext, params: dict) -> str:
    from .correlation import profile
    ids = list(params.get("alpha_ids") or [])
    done = 0
    for i, aid in enumerate(ids):
        await ctx.update(i / max(1, len(ids)), f"Correlation profile of {aid}")
        try:
            await profile(aid, fetch=bool(params.get("fetch", True)))
            done += 1
        except KeyError:
            continue
    return f"{done}/{len(ids)} correlation profile(s) measured"


@jobs.register("v4_robustness_free")
async def _robustness_free(ctx: JobContext, params: dict) -> str:
    """Robustness evidence that needs no simulation (PnL splits, yearly stability, drawdown)."""
    ids = list(params.get("alpha_ids") or [])
    n_pass = n_rows = 0
    for i, aid in enumerate(ids):
        await ctx.update(i / max(1, len(ids)), f"Free robustness evidence for {aid}")
        try:
            rows = await robustness.run_free(aid, fetch=bool(params.get("fetch", True)))
        except KeyError:
            continue
        n_rows += len(rows)
        n_pass += sum(r["status"] == "PASS" for r in rows)
    return f"{n_pass}/{n_rows} tests passed across {len(ids)} alpha(s)"


@jobs.register("v4_hypothesis_status")
async def _hypothesis_status(ctx: JobContext, params: dict) -> str:
    from .hypotheses import update_all
    await ctx.update(0.1, "Updating hypothesis status from evidence")
    n = await update_all()
    return f"{n} hypothesis status(es) re-evaluated from their evidence"
