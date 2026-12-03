"""Pyramids: a dataset category in one region and delay.

Ported from Alpha Harness (`catalog/pyramids.py`). BRAIN pays a multiplier per pyramid and counts one as formulated once three
alphas are submitted in it in a quarter. The multipliers decide which pyramids exist (they are the ones BRAIN pays for); the
submitted counts only fill in pyramids already on the grid (that list also carries regions the account cannot use); whether a
pyramid can be researched here comes from the synced fields.
"""

from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select

from ..db import db
from ..db.models import DataField, Pyramid
from .sync import current_quarter

PYRAMID_MIN_ALPHAS = 3


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else -math.inf      # nothing offered ranks last, not as zero


def assemble(multipliers: list[dict[str, Any]], counts: list[dict[str, Any]],
             synced: set[tuple[str, str, int]]) -> dict[str, Any]:
    """Merge the multiplier and count lists and the download state into one grid, richest first on both axes."""
    cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    names: dict[str, str] = {}

    def cell(item: dict[str, Any], create: bool) -> dict[str, Any] | None:
        cat = item.get("category") or {}
        cid, region, delay = cat.get("id"), item.get("region"), item.get("delay")
        if not cid or not region or delay is None:
            return None
        key = (str(cid), region, int(delay))
        if not create:
            return cells.get(key)
        names.setdefault(str(cid), cat.get("name") or str(cid))
        return cells.setdefault(key, {"categoryId": str(cid), "region": region, "delay": int(delay),
                                      "multiplier": None, "alphaCount": 0})

    for item in multipliers:
        if (c := cell(item, True)) is not None:
            c["multiplier"] = item.get("multiplier")
    for item in counts:
        if (c := cell(item, False)) is not None:
            c["alphaCount"] = int(item.get("alphaCount") or 0)
    by_cat: dict[str, list[float]] = {}
    by_col: dict[tuple[str, int], list[float]] = {}
    for key, c in cells.items():
        c["synced"] = key in synced
        c["open"] = c["alphaCount"] < PYRAMID_MIN_ALPHAS                 # still short of the three that formulate it
        if c["multiplier"] is not None:
            by_cat.setdefault(c["categoryId"], []).append(c["multiplier"])
            by_col.setdefault((c["region"], c["delay"]), []).append(c["multiplier"])
    columns = sorted({(c["region"], c["delay"]) for c in cells.values()},
                     key=lambda k: (-_mean(by_col.get(k, [])), k[0], k[1]))
    cats = sorted(names.items(), key=lambda kv: (-_mean(by_cat.get(kv[0], [])), kv[1]))
    return {"columns": [{"region": r, "delay": d} for r, d in columns],
            "categories": [{"id": i, "name": n} for i, n in cats], "cells": list(cells.values()),
            "alphasPerPyramid": PYRAMID_MIN_ALPHAS}


async def grid(quarter: str | None = None) -> dict[str, Any]:
    """The grid from what is stored: multipliers and counts of the quarter, and which pyramids have synced fields."""
    quarter = quarter or current_quarter()
    async with db.session() as s:
        rows = list(await s.scalars(select(Pyramid).where(Pyramid.quarter == quarter)))
        synced = {(str(c), r, int(d)) for c, r, d in (await s.execute(
            select(DataField.category_id, DataField.region, DataField.delay).where(DataField.category_id.is_not(None))
            .distinct())).all()}
    mult = [{"category": {"id": p.category_id, "name": p.category_name}, "region": p.region, "delay": p.delay,
             "multiplier": p.multiplier} for p in rows if p.multiplier is not None]
    cnt = [{"category": {"id": p.category_id}, "region": p.region, "delay": p.delay, "alphaCount": p.alpha_count}
           for p in rows]
    return assemble(mult, cnt, synced) | {"quarter": quarter}


async def open_pyramids(limit: int = 10) -> list[dict[str, Any]]:
    """Pyramids worth researching now: synced here, not yet formulated, richest multiplier first."""
    g = await grid()
    open_ = [c for c in g["cells"] if c["synced"] and c["open"] and c["multiplier"] is not None]
    return sorted(open_, key=lambda c: -c["multiplier"])[:limit]
