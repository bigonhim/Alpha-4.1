"""Traceability: AI decisions, the research activity log and user decisions (AlphaGo 4.0, Part 1.13 / 16).

Secrets never reach these tables: `redact` drops keys that look like credentials before anything is stored."""

from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy import select

from ...db import db
from ...db.models import ActivityEntry, AIDecision, UserDecision
from ...events import bus

log = logging.getLogger(__name__)

_SECRET_KEY = re.compile(r"pass(word)?|secret|token|api[_-]?key|authorization|cookie|credential", re.I)
_MAX_TEXT = 4000


def redact(value: Any, depth: int = 0) -> Any:
    """A JSON-safe copy without credential-like keys; long strings are cut."""
    if depth > 6:
        return "…"
    if isinstance(value, dict):
        return {str(k): ("[redacted]" if _SECRET_KEY.search(str(k)) else redact(v, depth + 1)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [redact(v, depth + 1) for v in list(value)[:200]]
    if isinstance(value, str):
        return value if len(value) <= _MAX_TEXT else value[:_MAX_TEXT] + "…"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:_MAX_TEXT]


async def ai_decision(purpose: str, *, inputs: Any = None, output: Any = None, action: str | None = None,
                      prompt_name: str | None = None, prompt_version: int | None = None, model: str | None = None,
                      refs: dict[str, Any] | None = None, ok: bool = True, error: str | None = None) -> int:
    """Record one significant AI (or deterministic) decision. Never raises: tracing must not break research."""
    try:
        async with db.write() as s:
            row = AIDecision(purpose=purpose, inputs=redact(inputs), output=redact(output), action=action,
                             prompt_name=prompt_name, prompt_version=prompt_version, model=model,
                             refs=redact(refs), ok=ok, error=(error or None) and error[:2000])
            s.add(row)
            await s.flush()
            return row.id
    except Exception:
        log.exception("could not record AI decision %s", purpose)
        return 0


async def activity(action: str, *, why: str | None = None, expect: str | None = None, outcome: str | None = None,
                   next_step: str | None = None, actor: str = "system", level: str = "info",
                   refs: dict[str, Any] | None = None, publish: bool = True) -> int:
    """Append to the research activity log (and the live feed)."""
    try:
        async with db.write() as s:
            row = ActivityEntry(action=action[:64], why=why, expect=expect, outcome=outcome, next_step=next_step,
                                actor=actor[:32], level=level, refs=redact(refs))
            s.add(row)
            await s.flush()
            rid = row.id
    except Exception:
        log.exception("could not record activity %s", action)
        rid = 0
    if publish:
        text = action + (f" — {outcome}" if outcome else (f" — {why}" if why else ""))
        bus.publish("research", text, level if level in ("info", "success", "warning", "error") else "info")
    return rid


async def recent_activity(limit: int = 200, actor: str | None = None) -> list[ActivityEntry]:
    async with db.session() as s:
        q = select(ActivityEntry).order_by(ActivityEntry.id.desc()).limit(limit)
        if actor:
            q = q.where(ActivityEntry.actor == actor)
        return list(await s.scalars(q))


async def recent_decisions(limit: int = 200, purpose: str | None = None) -> list[AIDecision]:
    async with db.session() as s:
        q = select(AIDecision).order_by(AIDecision.id.desc()).limit(limit)
        if purpose:
            q = q.where(AIDecision.purpose == purpose)
        return list(await s.scalars(q))


async def user_decision(subject: str, subject_id: Any, decision: str, note: str | None = None) -> int:
    async with db.write() as s:
        row = UserDecision(subject=subject, subject_id=str(subject_id), decision=decision, note=note)
        s.add(row)
        await s.flush()
        return row.id
