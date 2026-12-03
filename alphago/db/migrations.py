"""Versioned, forward-only database migrations (AlphaGo 4.0).

AlphaGo 3.x evolved its schema with `create_all` plus "add the columns that are missing" (db/engine.py). That keeps
working and still runs first; on top of it, every structural or data change from 4.0 on is a numbered migration
recorded in `schema_migrations`:

- Before any pending migration runs on a database file that already holds data, the whole file is copied to
  `<app dir>/backups/alphago-pre-v<N>-<timestamp>.db` with SQLite's online backup API (consistent even in WAL mode).
  The path is stored with the migration row. Nothing is ever dropped or rewritten destructively.
- Each migration runs inside the startup transaction and is recorded in the same transaction, so a failure rolls
  back both the change and its record; the next start retries it.
- Migrations are idempotent (CREATE INDEX IF NOT EXISTS, UPDATE ... WHERE x IS NULL), so a half-finished manual
  restore cannot break them.

Restore: close the app, copy the backup file over `alphago.db` (delete `alphago.db-wal` / `-shm` next to it).
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    apply: Callable[[object], None]          # receives the SQLAlchemy sync connection


# ---------------------------------------------------------------- origin -> generator arm

ORIGIN_TO_GENERATOR = {
    "llm": "llm", "genius": "llm",
    "template": "template", "search": "template", "pair": "template", "interaction": "template",
    "shapes": "template", "probe": "template",
    "mutation": "mutation",
    "optimize": "repair", "robustness": "robustness", "swap": "field_swap", "sweep": "settings_sweep",
    "matrix": "manual", "manual": "manual", "seed": "manual", "spc": "spc",
}


def generator_for(origin: str | None, rationale: dict | None = None) -> str:
    """The generator arm a candidate belongs to (used for allocation and KPIs)."""
    rat = rationale or {}
    if rat.get("generator"):
        return str(rat["generator"])
    if origin == "mutation" and rat.get("mutation") == "evolve":
        return "evolution"
    return ORIGIN_TO_GENERATOR.get(origin or "manual", origin or "manual")


# ---------------------------------------------------------------- migrations

def _m1_baseline(conn) -> None:  # noqa: ANN001
    """Marks the AlphaGo 3.1 schema (created by create_all / add-missing-columns) as the baseline."""


def _m2_lineage_backfill(conn) -> None:  # noqa: ANN001
    """4.0 candidate identity: generator arm, lineage root and generation for every existing candidate."""
    import json

    rows = conn.exec_driver_sql(
        "SELECT id, origin, parent_id, parent_alpha_id, rationale, generator, root_id FROM candidates").fetchall()
    if not rows:
        return
    alpha_cand = dict(conn.exec_driver_sql(
        "SELECT id, candidate_id FROM alphas WHERE candidate_id IS NOT NULL").fetchall())
    parent: dict[int, int | None] = {}
    info: dict[int, tuple] = {}
    for cid, origin, pid, palpha, rationale, gen, root in rows:
        p = pid
        if p is None and palpha:
            p = alpha_cand.get(palpha)
        parent[cid] = p if p != cid else None
        if isinstance(rationale, str):
            try:
                rationale = json.loads(rationale)
            except ValueError:
                rationale = None
        info[cid] = (origin, rationale if isinstance(rationale, dict) else None, gen, root)

    cache: dict[int, tuple[int, int]] = {}

    def root_of(cid: int) -> tuple[int, int]:
        chain = []
        cur: int | None = cid
        seen: set[int] = set()
        while cur is not None and cur not in cache and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            nxt = parent.get(cur)
            cur = nxt if nxt in parent else None
        base_root, base_gen = cache.get(cur, (chain[-1], -1)) if cur is not None and cur in cache else (chain[-1], -1)
        for i, c in enumerate(reversed(chain)):
            cache[c] = (base_root, base_gen + 1 + i)
        return cache[cid]

    updates = []
    for cid, (origin, rationale, gen, root) in info.items():
        r, g = root_of(cid)
        updates.append((gen or generator_for(origin, rationale), root or r, g, cid))
    for chunk_start in range(0, len(updates), 2000):
        conn.exec_driver_sql(
            "UPDATE candidates SET generator = ?, root_id = ?, generation = COALESCE(generation, ?) WHERE id = ?",
            updates[chunk_start:chunk_start + 2000])


def _m3_research_indexes(conn) -> None:  # noqa: ANN001
    """Indexes for the 4.0 research queries (KPIs per generator, lineage, memory search)."""
    for name, table, cols in (
        ("ix_cand_generator_status", "candidates", "generator, status"),
        ("ix_cand_root", "candidates", "root_id"),
        ("ix_cand_parent", "candidates", "parent_id"),
        ("ix_cand_parent_alpha", "candidates", "parent_alpha_id"),
        ("ix_cand_created", "candidates", "created_at"),
        ("ix_cand_hypothesis", "candidates", "hypothesis_id"),
        ("ix_alpha_scope_verdict", "alphas", "region, delay, verdict"),
        ("ix_alpha_cluster", "alphas", "cluster"),
        ("ix_journal_dataset", "journal", "dataset_id"),
        ("ix_opt_child", "optimization_attempts", "child_alpha_id"),
        ("ix_evidence_alpha_test", "robustness_evidence", "alpha_id, test"),
        ("ix_corr_alpha_kind", "correlation_records", "alpha_id, kind"),
    ):
        conn.exec_driver_sql(f'CREATE INDEX IF NOT EXISTS "{name}" ON "{table}" ({cols})')


MIGRATIONS: list[Migration] = [
    Migration(1, "baseline AlphaGo 3.1 schema", _m1_baseline),
    Migration(2, "4.0 candidate identity and lineage backfill", _m2_lineage_backfill),
    Migration(3, "4.0 research query indexes", _m3_research_indexes),
]
LATEST = MIGRATIONS[-1].version


# ---------------------------------------------------------------- runner

def applied_versions(conn) -> set[int]:  # noqa: ANN001
    try:
        return {r[0] for r in conn.exec_driver_sql("SELECT version FROM schema_migrations").fetchall()}
    except Exception:
        return set()


def has_user_data(path: Path) -> bool:
    """True when the file is an existing AlphaGo database with at least one table holding rows."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for t in tables:
                if con.execute(f'SELECT 1 FROM "{t}" LIMIT 1').fetchone():
                    return True
        finally:
            con.close()
    except sqlite3.Error:
        return True          # unreadable as a plain query: be safe and back it up
    return False


def pending_on_file(path: Path) -> list[int]:
    """Migration versions not yet applied to the database file (all of them for a 3.x database)."""
    if not path.exists():
        return [m.version for m in MIGRATIONS]
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            done = {r[0] for r in con.execute("SELECT version FROM schema_migrations")}
        except sqlite3.Error:
            done = set()
        finally:
            con.close()
    except sqlite3.Error:
        done = set()
    return [m.version for m in MIGRATIONS if m.version not in done]


def backup_database(path: Path, backup_dir: Path, label: str) -> Path:
    """Consistent copy of a live SQLite database (online backup API; includes the WAL)."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = backup_dir / f"alphago-{label}-{stamp}.db"
    n = 1
    while target.exists():
        target = backup_dir / f"alphago-{label}-{stamp}-{n}.db"
        n += 1
    src = sqlite3.connect(str(path))
    try:
        dst = sqlite3.connect(str(target))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    return target


def run_migrations(conn, backup: str | None = None) -> list[int]:  # noqa: ANN001
    """Apply pending migrations on the given (transactional) sync connection. Returns the versions applied."""
    done = applied_versions(conn)
    applied = []
    for m in MIGRATIONS:
        if m.version in done:
            continue
        m.apply(conn)
        conn.exec_driver_sql("INSERT INTO schema_migrations (version, name, applied_at, backup) VALUES (?, ?, ?, ?)",
                             (m.version, m.name, datetime.now(timezone.utc).replace(tzinfo=None), backup))
        log.info("migration %s applied: %s", m.version, m.name)
        applied.append(m.version)
    return applied
