"""Catalogue sync, all markets at once.

Ported from Alpha Harness (`catalog/sync.py`). Alpha-3.0 synced one scope per job and, inside it, one dataset at a time
(hundreds of 50-row pages per market). BRAIN scopes a field by market, so what is needed is every market the account can
simulate. Here:

- the markets are read off BRAIN's own settings (`brain.options`): a new region or universe needs no code change;
- a market's fields arrive in ONE request (`GET /data-fields` at version 3.0 with all four scope parameters), each row naming its
  dataset, category and subcategory, so the market is browsable at once: dataset rows are derived from the fields and only fill
  gaps, so a re-sync never blanks the Value Score, coverage and counts an earlier details step stored;
- then BRAIN's full dataset records, read once per region and split across its markets;
- markets run side by side behind a small gate, each retried, and one failing never ends the sync (it is named in the report);
- region ALL (region-agnostic) is paged one dataset at a time because the bulk read answers it with nothing;
- a market that was read whole is pruned of fields BRAIN no longer offers there;
- every dataset is given a kind (`knowledge.taxonomy`) and every field keeps its subcategory, date coverage, pyramid multiplier,
  and the date BRAIN first offered it (a new field is uncrowded by construction).

Progress is kept in the KV store (`catalog_sync_matrix`) for the Sync screen.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from ..brain import brain
from ..config import settings
from ..db import db
from ..db.models import DataField, Dataset
from ..events import bus
from ..jobs.queue import JobContext, jobs
from ..knowledge.taxonomy import classify
from . import catalogs
from .sync import _cat, _mark, now

log = logging.getLogger(__name__)

ALL_REGION = "ALL"
SCOPE_ATTEMPTS = 3
CHUNK = 4000
MATRIX_KEY = "catalog_sync_matrix"
_TYPE_RANK = {"MATRIX": 0, "VECTOR": 1, "GROUP": 2}
Market = tuple[str, int, str]
STARTER: Market = ("USA", 1, "TOP3000")


def offered_markets(only_regions: Iterable[str] | None = None) -> list[Market]:
    """Every (region, delay, universe) the account can simulate, from BRAIN's own settings."""
    opts = brain.options
    want = {r.upper() for r in only_regions} if only_regions else None
    out: list[Market] = []
    for region in opts.regions:
        if want and region.upper() not in want:
            continue
        for delay in opts.delays(region):
            for universe in opts.universes(region):
                out.append((region, int(delay), universe))
    return out


# ---------------------------------------------------------------- rows

def _ref(value: Any) -> tuple[str | None, str | None]:
    if isinstance(value, dict):
        return (str(value["id"]) if value.get("id") is not None else None), value.get("name")
    return _cat(value)


def field_rows(raw: list[dict[str, Any]], market: Market, stamp: datetime) -> list[dict[str, Any]]:
    """One row per field id. BRAIN repeats an id under two types in a few markets; the usable one (MATRIX, then VECTOR, then
    GROUP) is kept."""
    region, delay, universe = market
    by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    for f in raw:
        fid = str(f["id"])
        rank = _TYPE_RANK.get(str(f.get("type") or ""), len(_TYPE_RANK))
        if fid in by_id and by_id[fid][0] <= rank:
            continue
        ds = f.get("dataset")
        cat_id, cat_name = _ref(f.get("category"))
        sub_id, sub_name = _ref(f.get("subcategory"))
        created = f.get("dateCreated")
        by_id[fid] = (rank, dict(
            id=fid, dataset_id=str((ds.get("id") if isinstance(ds, dict) else ds) or ""), region=region, delay=delay,
            universe=universe, type=str(f.get("type") or "MATRIX"), description=f.get("description"),
            category=cat_name, category_id=cat_id, subcategory=sub_name, subcategory_id=sub_id,
            coverage=f.get("coverage"), date_coverage=f.get("dateCoverage"), user_count=f.get("userCount"),
            alpha_count=f.get("alphaCount"), pyramid_multiplier=f.get("pyramidMultiplier"),
            date_created=str(created)[:10] if created else None, region_coverage=f.get("regionCoverage"),
            themes=f.get("themes"), synced_at=stamp))
    return [row for _rank, row in by_id.values()]


def derived_datasets(raw: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Dataset rows built from the fields alone (every field names its dataset, category and subcategory)."""
    out: dict[str, dict[str, Any]] = {}
    for f in raw:
        ds = f.get("dataset")
        did, name = _ref(ds) if isinstance(ds, dict) else (str(ds) if ds else None, None)
        if not did:
            continue
        e = out.get(did)
        if e is None:
            cid, cname = _ref(f.get("category"))
            sid, sname = _ref(f.get("subcategory"))
            e = out[did] = dict(name=name, category_id=cid, category_name=cname, subcategory_id=sid, subcategory=sname, n=0)
        e["n"] += 1
    return out


# ---------------------------------------------------------------- storing

async def store_fields(rows: list[dict[str, Any]], market: Market, started: datetime, *, prune: bool) -> int:
    key = ["id", "region", "delay", "universe"]
    for i in range(0, len(rows), CHUNK):
        chunk = rows[i:i + CHUNK]
        async with db.write() as s:
            stmt = sqlite_insert(DataField.__table__)
            await s.execute(stmt.on_conflict_do_update(
                index_elements=key, set_={k: getattr(stmt.excluded, k) for k in chunk[0] if k not in key}), chunk)
    if prune and rows:                      # read whole: what this read did not touch is no longer offered here
        region, delay, universe = market
        async with db.write() as s:
            await s.execute(delete(DataField).where(DataField.region == region, DataField.delay == delay,
                                                    DataField.universe == universe, DataField.synced_at < started))
    return len(rows)


async def store_datasets(derived: dict[str, dict[str, Any]], market: Market, stamp: datetime) -> int:
    """Placeholders only fill gaps; field counts and the field-sync stamp are always set."""
    region, delay, universe = market
    async with db.write() as s:
        have = {d.id: d for d in await s.scalars(select(Dataset).where(
            Dataset.region == region, Dataset.delay == delay, Dataset.universe == universe))}
        for did, e in derived.items():
            row = have.get(did)
            if row is None:
                row = Dataset(id=did, region=region, delay=delay, universe=universe)
                s.add(row)
            row.name = row.name or e["name"]
            row.category_id = row.category_id or e["category_id"]
            row.category_name = row.category_name or e["category_name"]
            row.subcategory = row.subcategory or e["subcategory"]
            row.subcategory_id = row.subcategory_id or e["subcategory_id"]
            row.field_count = e["n"]
            row.fields_synced_at = stamp
            row.kind = classify(row.category_name, row.subcategory, row.name, row.description).key
            row.synced_at = stamp
    return len(derived)


async def store_details(details: list[dict[str, Any]], market: Market) -> int:
    """BRAIN's full dataset records for a market, over the derived rows."""
    region, delay, universe = market
    stamp = now()
    async with db.write() as s:
        have = {d.id: d for d in await s.scalars(select(Dataset).where(
            Dataset.region == region, Dataset.delay == delay, Dataset.universe == universe))}
        for d in details:
            did = str(d["id"])
            row = have.get(did)
            if row is None:
                row = Dataset(id=did, region=region, delay=delay, universe=universe)
                s.add(row)
            cid, cname = _ref(d.get("category"))
            sid, sname = _ref(d.get("subcategory"))
            row.name, row.description = d.get("name") or row.name, d.get("description") or row.description
            row.category_id, row.category_name = cid or row.category_id, cname or row.category_name
            row.subcategory_id, row.subcategory = sid or row.subcategory_id, sname or row.subcategory
            row.coverage, row.value_score = d.get("coverage"), d.get("valueScore")
            row.user_count, row.alpha_count = d.get("userCount"), d.get("alphaCount")
            if d.get("fieldCount") is not None:
                row.field_count = d.get("fieldCount")
            row.pyramid_multiplier, row.themes = d.get("pyramidMultiplier"), d.get("themes")
            row.kind = classify(row.category_name, row.subcategory, row.name, row.description).key
            row.synced_at = stamp
    return len(details)


# ---------------------------------------------------------------- reading

async def read_fields(market: Market, on_count=None) -> tuple[list[dict[str, Any]], bool, list[str]]:  # noqa: ANN001
    """(fields, read whole, datasets that could not be read). Bulk first; dataset by dataset when BRAIN will not answer whole."""
    region, delay, universe = market
    if region != ALL_REGION:
        try:
            raw = await brain.data.fields_bulk(region, delay, universe)
        except Exception as exc:
            log.info("bulk field read failed for %s (%s); paging by dataset", market, getattr(exc, "message", exc))
            raw = []
        if raw:
            return raw, True, []
    datasets = await brain.data.datasets_all(region=region, delay=delay, universe=universe)
    gate = asyncio.Semaphore(max(1, int(settings.brain.catalog_concurrency)))
    out: list[dict[str, Any]] = []
    lost: list[str] = []

    async def one(did: str) -> None:
        try:
            out.extend(await brain.data.datafields_all(region, delay, universe, dataset_id=did, limiter=gate))
        except Exception as exc:                 # one dataset BRAIN will not page must not discard the rest
            lost.append(f"{did}: {getattr(exc, 'message', exc)}")
        if on_count:
            on_count(len(out))

    await asyncio.gather(*(one(str(d["id"])) for d in datasets))
    return out, not lost, lost


async def _retry(work, label: str):  # noqa: ANN001, ANN202
    for attempt in range(1, SCOPE_ATTEMPTS + 1):
        try:
            return await work()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt == SCOPE_ATTEMPTS:
                raise
            log.warning("catalogue sync of %s failed (try %d): %s", label, attempt, getattr(exc, "message", exc))
            await asyncio.sleep(2 * attempt)


def label_of(m: Market) -> str:
    return f"{m[0]} D{m[1]} {m[2]}"


async def sync_market(market: Market, *, prune: bool = True, on_count=None) -> dict[str, Any]:  # noqa: ANN001
    """One market's fields and the datasets derived from them."""
    started = now()
    raw, whole, lost = await read_fields(market, on_count)
    if not raw:
        raise RuntimeError("BRAIN returned no data fields")
    rows = await asyncio.to_thread(field_rows, raw, market, started)
    derived = await asyncio.to_thread(derived_datasets, raw)
    del raw
    n = await store_fields(rows, market, started, prune=prune and whole)
    d = await store_datasets(derived, market, started)
    catalogs.invalidate(market)
    return {"fields": n, "datasets": d, "whole": whole, "lost": lost}


async def sync_all(ctx: JobContext | None, params: dict | None = None) -> str:
    """Every offered market (or `params["regions"]`): fields, then BRAIN's full dataset records."""
    params = params or {}
    markets = [tuple(m) for m in params.get("markets") or []] or offered_markets(params.get("regions"))
    markets = [(r, int(d), u) for r, d, u in markets]
    markets.sort(key=lambda m: m != STARTER)          # the dashboard's market first, so a first task can start early
    if not markets:
        raise RuntimeError("BRAIN's settings list no markets yet. Sign in and load options first.")
    width = max(1, int(getattr(settings.brain, "catalog_markets", 3) or 3))
    gate = asyncio.Semaphore(width)
    state: dict[str, dict[str, Any]] = {label_of(m): {"region": m[0], "delay": m[1], "universe": m[2], "state": "waiting",
                                                       "fields": None} for m in markets}
    failed: list[str] = []
    totals = {"fields": 0, "datasets": 0, "done": 0}
    details_by_region: dict[str, asyncio.Task] = {}

    async def publish() -> None:
        await db.kv_set(MATRIX_KEY, {"updated": now().isoformat(), "markets": list(state.values()), "failed": failed})
        if ctx:
            done = totals["done"]
            await ctx.update(done / len(markets), f"{done}/{len(markets)} markets · {totals['fields']:,} fields"
                             + (f" · {len(failed)} failed" if failed else ""))

    def region_details(region: str) -> asyncio.Task:
        if region not in details_by_region:        # one read per region, shared by its markets
            details_by_region[region] = asyncio.ensure_future(brain.data.datasets_all(region=region))
        return details_by_region[region]

    async def one(m: Market) -> None:
        lab = label_of(m)
        async with gate:
            state[lab]["state"] = "fetching"
            await publish()
            try:
                res = await _retry(lambda: sync_market(m), lab)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state[lab]["state"] = "failed"
                failed.append(f"{lab}: {getattr(exc, 'message', exc)}")
                totals["done"] += 1
                await publish()
                return
            totals["fields"] += res["fields"]
            totals["datasets"] += res["datasets"]
            state[lab].update(state="details", fields=res["fields"])
            if res["lost"]:
                failed.append(f"{lab}: {len(res['lost'])} dataset(s) could not be read ({'; '.join(res['lost'][:2])})")
            await publish()
            try:                                    # the market stays browsable on its derived rows if this fails
                everything = await region_details(m[0])
                mine = [d for d in everything if (d.get("region"), d.get("delay"), d.get("universe")) == m
                        or d.get("region") is None]
                await store_details(mine, m)
                state[lab]["state"] = "done"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state[lab]["state"] = "fields"
                failed.append(f"{lab} details: {getattr(exc, 'message', exc)}")
            totals["done"] += 1
            await publish()

    try:
        await asyncio.gather(*(one(m) for m in markets))
    finally:
        for t in details_by_region.values():
            if not t.done():
                t.cancel()
    catalogs.invalidate()
    await _mark("catalog_all")
    msg = f"{totals['fields']:,} fields, {totals['datasets']:,} dataset rows across {len(markets) - sum(1 for s in state.values() if s['state'] == 'failed')}/{len(markets)} markets"
    bus.publish("sync", f"Catalogue synced: {msg}." + (f" {len(failed)} problem(s): {failed[0]}" if failed else ""),
                "warning" if failed else "success")
    if totals["fields"] == 0:
        raise RuntimeError(f"Catalogue sync read no fields. {failed[0] if failed else ''}")
    return msg + (f"; {len(failed)} problem(s)" if failed else "")


# ---------------------------------------------------------------- status

async def status() -> dict[str, Any]:
    """What is stored against what BRAIN offers: per market field and dataset counts, the markets never synced, and the
    datasets whose kind or details are still missing."""
    from sqlalchemy import func
    async with db.session() as s:
        fields = {(r, d, u): n for r, d, u, n in (await s.execute(
            select(DataField.region, DataField.delay, DataField.universe, func.count()).group_by(
                DataField.region, DataField.delay, DataField.universe))).all()}
        sets = {(r, d, u): (n, w) for r, d, u, n, w in (await s.execute(
            select(Dataset.region, Dataset.delay, Dataset.universe, func.count(), func.count(Dataset.value_score))
            .group_by(Dataset.region, Dataset.delay, Dataset.universe))).all()}
    offered = offered_markets()
    stored = set(fields)
    return {
        "offered": len(offered), "synced": len([m for m in offered if m in stored]),
        "missing": [label_of(m) for m in offered if m not in stored],
        "extra": [label_of(m) for m in stored if m not in set(offered)],
        "markets": [{"market": label_of(m), "fields": fields.get(m, 0), "datasets": sets.get(m, (0, 0))[0],
                     "with_details": sets.get(m, (0, 0))[1]} for m in sorted(offered)],
        "fields": sum(fields.values()), "datasets": sum(n for n, _ in sets.values()),
    }


async def first_sync_wanted() -> bool:
    """Whether the first download should start by itself: nothing is stored."""
    async with db.session() as s:
        return await s.scalar(select(DataField.pk).limit(1)) is None


jobs.register("sync_all_markets")(sync_all)
