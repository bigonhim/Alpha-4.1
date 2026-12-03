# Database migrations (AlphaGo 4.0)

Migrations are versioned, recorded in `schema_migrations`, and **non-destructive**: they only add tables, columns and indexes and back-fill values. Nothing is dropped or deleted.

## Versions

| Version | Name | What it does |
|---|---|---|
| 1 | baseline AlphaGo 3.1 schema | Marks the 3.1 schema as the starting point. New 4.0 tables are created by `create_all`; missing columns on existing tables are added. |
| 2 | 4.0 candidate identity and lineage backfill | Fills `generator` from the 3.x `origin` (see `ORIGIN_TO_GENERATOR`), then `root_id` / `generation` from parent links, in chunks. |
| 3 | 4.0 research query indexes | Adds indexes used by the KPI, memory and allocation queries. |

## Safety

- Before any pending migration touches an **existing database that holds data**, the app makes a full online backup to `%APPDATA%\AlphaGo\backups\alphago-pre-v<N>-<timestamp>.db` (SQLite backup API, WAL included).
- The backup path is recorded in `schema_migrations.backup`.
- A new, empty database is not backed up.
- Reopening an up-to-date database applies nothing. This is covered by `tests/test_v4.py::test_migrations_recorded_and_data_kept_on_reopen`.

## Rolling back

To go back to 3.1, close the app and copy the backup file over `alphago.db`. Version 3.1 ignores the extra 4.0 tables and columns, so a 4.0 database is also readable by 3.1 code.
