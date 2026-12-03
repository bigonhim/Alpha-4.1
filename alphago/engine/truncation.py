"""Truncation Agent: a truncation for each market, from fixed rules on its region, delay and universe.

Ported from Alpha Harness (`labs/truncation.py`). Alpha-3.0 used 0.08 for almost everything (0.06 for news and sentiment).

BRAIN recommends 0.05 to 0.1 and fails an alpha whose largest weight in one stock reaches 10% (8% in USA for consultants),
so nothing here goes above 0.08. Within that, a broad universe gets room for conviction, while a narrow one, a
multi-country region or Delay 0 is held tighter so a few names cannot carry the book (CONCENTRATED_WEIGHT).
"""

from __future__ import annotations

import re

CEILING = 0.08
BROAD, MID, NARROW = 0.08, 0.06, 0.05
TIGHT = 0.05
MULTI_COUNTRY = frozenset({"GLB", "EUR", "ASI", "AMR", "ALL"})


def breadth(universe: str) -> int | None:
    """How many names a ``TOP…`` universe holds (500 for TOPSP500); ``None`` for liquidity-filtered ones (MINVOL1M)."""
    found = re.fullmatch(r"TOP[A-Z]*(\d+)[A-Z]*", (universe or "").upper())
    return int(found.group(1)) if found else None


def truncation_for(region: str, delay: int, universe: str) -> float:
    names = breadth(universe)
    if names is None or names >= 2000:
        value = BROAD
    elif names >= 1000:
        value = MID
    else:
        value = NARROW
    if (region or "").upper() in MULTI_COUNTRY or int(delay) == 0:
        value = min(value, TIGHT)
    return min(value, CEILING)
