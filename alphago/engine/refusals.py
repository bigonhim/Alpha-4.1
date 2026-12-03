"""Settings BRAIN refused, learned from its refusals and kept per market.

Ported from Alpha Harness (`labs/refusals.py`). BRAIN's 400 names the setting it refused
(``{"settings": {"testPeriod": ["..."]}}``) but not the market it refused it in, and many settings are fine in one
market and refused in another. So a refusal is kept as ``(region, delay, universe, setting, value)``, read from the
refused simulation's own settings, and only a simulation of that market carrying that value is held back: a setting
refused in EUR stays available in USA.

Alpha-3.0 sent every candidate and paid for the same refusal again; here the simulator learns from the first refused batch
and holds the rest of the task's matching candidates back.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping

REFUSED = "BRAIN rejected these settings"
Refusal = tuple[str, int, str, str, str]
_NAMED = re.compile(r"\bsettings(?:\.|:\s*)(\w+)\s*(?::|\b)")
_BODY_KEY = re.compile(r"""["']settings["']\s*:\s*\{(.*?)\}""", re.S)
_BODY_NAME = re.compile(r"""["'](\w+)["']\s*:""")


def _market(settings: Mapping[str, Any]) -> tuple[str, int, str]:
    return str(settings.get("region") or ""), int(settings.get("delay") or 0), str(settings.get("universe") or "")


def _value(settings: Mapping[str, Any], name: str) -> str:
    return json.dumps(settings.get(name), sort_keys=True)


def _keys(names: Iterable[str], settings: Mapping[str, Any]) -> set[Refusal]:
    market = _market(settings)
    return {(*market, name, _value(settings, name)) for name in names if name in settings}


def from_fields(fields: Any, settings: Mapping[str, Any]) -> set[Refusal]:
    """Refusals a 400 body (or one child's entry) makes of a simulation's settings. Only the ``settings`` entries count:
    an expression BRAIN cannot read is that expression's fault, not its market's."""
    named = fields.get("settings") if isinstance(fields, dict) else None
    return _keys(named, settings) if isinstance(named, dict) else set()


def from_message(message: str | None, settings: Mapping[str, Any] | None) -> set[Refusal]:
    """Refusals read from an error message. Understands the engine's own phrasing (``settings.testPeriod: ...``) and a
    raw body string such as ``{'settings': {'testPeriod': [...]}}``."""
    if not message or not settings:
        return set()
    found = set(_NAMED.findall(message))
    if not found:
        body = _BODY_KEY.search(message)
        if body:
            found = set(_BODY_NAME.findall(body.group(1)))
    return _keys(found, settings)


class Ledger:
    """Refusals learned so far; shared by the simulator. Persisted by the caller if it wants them across restarts."""

    def __init__(self) -> None:
        self.known: set[Refusal] = set()

    def learn(self, refusals: set[Refusal]) -> int:
        new = refusals - self.known
        self.known |= new
        return len(new)

    def repeated(self, settings: Mapping[str, Any]) -> Refusal | None:
        if not self.known:
            return None
        market = _market(settings)
        for r in self.known:
            if r[:3] == market and _value(settings, r[3]) == r[4]:
                return r
        return None

    def dump(self) -> list[list[Any]]:
        return [list(r) for r in sorted(self.known)]

    def load(self, rows: Iterable[Iterable[Any]]) -> None:
        for r in rows or []:
            r = list(r)
            if len(r) == 5:
                self.known.add((str(r[0]), int(r[1]), str(r[2]), str(r[3]), str(r[4])))


def describe(refusal: Refusal) -> str:
    region, delay, universe, name, value = refusal
    return f"{name} {value} in {region} D{delay} {universe}"


def held_back(refusal: Refusal) -> str:
    return f"Not sent: BRAIN refused {describe(refusal)} earlier."
