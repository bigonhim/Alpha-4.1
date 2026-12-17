"""One taxonomy for what a dataset is: its kind, how fast it moves, and the starting settings that follow from that.

Alpha-3.0 kept this in four places (starting settings, windows, back-fill and the themes), each matching the category name by
its own substrings, and a category such as "Social Media" missed all of them because one key was spelt "socialmedia". Here a
category (and, when BRAIN files a dataset under "Other", its subcategory, name and description) is classified once into a
`Kind`; everything else reads the kind.

A Kind carries what the research learned about that kind of data:
- speed: slow data (fundamentals, estimates, models) works on long windows with little decay; fast data (price, volume, news,
  sentiment, options) on short ones with more;
- back-fill: quarterly data holds for about a quarter, options refresh daily;
- starting decay / neutralization / truncation / NaN handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SLOW_WINDOWS = (252, 126, 66, 22)
FAST_WINDOWS = (22, 66, 5, 126)
MIXED_WINDOWS = (66, 126, 252, 22)
DEFAULT_BACKFILL = 120


@dataclass(frozen=True, slots=True)
class Kind:
    key: str
    label: str
    speed: str                              # slow | fast | mixed
    decay: int
    neutralization: str
    truncation: float
    nan: str
    backfill: int
    keywords: tuple[str, ...]               # matched against the squashed category (then subcategory, name, description)
    hint: str = ""

    @property
    def windows(self) -> tuple[int, ...]:
        return SLOW_WINDOWS if self.speed == "slow" else FAST_WINDOWS if self.speed == "fast" else MIXED_WINDOWS

    @property
    def settings(self) -> tuple[int, str, float, str]:
        return self.decay, self.neutralization, self.truncation, self.nan


# 4.1: starting neutralizations follow BRAIN's "Neutralization" article (recommended neutralization by dataset category):
# fundamental / analyst / earnings / short interest -> Industry; news -> Subindustry; option and price-volume -> Market or
# Sector ("Industry or Subindustry could reduce the performance"); social media -> Subindustry / Industry; institutions ->
# Sector / Industry; macro -> Market / Sector. The full try-order per category is knowledge.rulebook.neutralization_order.
# order matters: the first kind with a matching keyword wins, and the specific ones come before the broad ones
KINDS: tuple[Kind, ...] = (
    Kind("fundamental", "Fundamental", "slow", 0, "INDUSTRY", 0.08, "ON", 63, ("fundamental",),
         "Reported quarterly: rank against peers and its own history on long windows; back-fill a quarter."),
    Kind("analyst", "Analyst estimates", "slow", 2, "INDUSTRY", 0.08, "ON", 63, ("analyst", "estimate"),
         "Revisions and surprises over estimate levels; back-fill a quarter."),
    Kind("earnings", "Earnings", "slow", 2, "INDUSTRY", 0.08, "ON", 63, ("earnings",),
         "Event data: trade the days after a report, not every day."),
    Kind("model", "Model", "slow", 2, "SUBINDUSTRY", 0.08, "ON", DEFAULT_BACKFILL, ("model",),
         "Vendor scores: already ranked, so normalise within a group."),
    Kind("institutions", "Institutions", "slow", 2, "INDUSTRY", 0.08, "ON", 63, ("institution", "ownership", "holding"),
         "Quarterly filings: slow, sparse; back-fill a quarter."),
    Kind("insiders", "Insiders", "fast", 4, "INDUSTRY", 0.08, "ON", 63, ("insider",),
         "Sparse events: back-fill, then decay the signal."),
    Kind("shortinterest", "Short interest", "fast", 4, "INDUSTRY", 0.08, "ON", DEFAULT_BACKFILL, ("shortinterest", "short"),
         "Reported twice a month: smooth before ranking."),
    Kind("news", "News", "fast", 6, "SUBINDUSTRY", 0.06, "ON", DEFAULT_BACKFILL, ("news",),
         "Event driven and noisy: gate with trade_when and decay."),
    Kind("sentiment", "Sentiment", "fast", 6, "INDUSTRY", 0.06, "ON", DEFAULT_BACKFILL, ("sentiment",),
         "Noisy and fast: smooth, then rank."),
    Kind("social", "Social media", "fast", 6, "SUBINDUSTRY", 0.06, "ON", DEFAULT_BACKFILL, ("socialmedia", "social"),
         "Noisy and fast: smooth, then rank."),
    Kind("option", "Options", "fast", 4, "SECTOR", 0.08, "ON", 5, ("option", "volatilitysurface", "impliedvol"),
         "Refreshes daily: a short back-fill; implied against realised volatility."),
    Kind("price", "Price / volume", "fast", 10, "SECTOR", 0.08, "OFF", DEFAULT_BACKFILL, ("pricevolume", "pv", "price"),
         "Dense and fast: needs decay to keep turnover in range."),
    Kind("risk", "Risk", "slow", 2, "SUBINDUSTRY", 0.08, "ON", DEFAULT_BACKFILL, ("risk", "beta", "factor"),
         "Slow-moving exposures: good for neutralising against, thin as a signal."),
    Kind("macro", "Macro", "slow", 0, "MARKET", 0.08, "ON", DEFAULT_BACKFILL, ("macro", "economic"),
         "Market-wide: the same value for every stock, so combine with a stock-level field."),
)
OTHER = Kind("other", "Other", "mixed", 4, "SUBINDUSTRY", 0.08, "ON", DEFAULT_BACKFILL, ())
BY_KEY = {k.key: k for k in (*KINDS, OTHER)}
_SQUASH = re.compile(r"[^a-z0-9]+")


def _squash(text: Any) -> str:
    return _SQUASH.sub("", str(text or "").lower())


def _match(text: str) -> Kind | None:
    if not text:
        return None
    for kind in KINDS:
        if any(k in text for k in kind.keywords):
            return kind
    return None


def classify(category: str | None, subcategory: str | None = None, name: str | None = None,
             description: str | None = None) -> Kind:
    """The kind of a dataset: by its category, and only when that says nothing (BRAIN's "Other", or none) by its subcategory,
    then its name, then its description."""
    if category in BY_KEY:                      # already a kind key (callers pass `kind_of(dataset).key`)
        return BY_KEY[category]
    for text in (category, subcategory, name):
        kind = _match(_squash(text))
        if kind is not None:
            return kind
    kind = _match(_squash((description or "")[:200]))
    return kind or OTHER


def kind_of(row: Any) -> Kind:
    """The kind of a Dataset row (its stored kind when it has one, else classified from its category fields)."""
    stored = getattr(row, "kind", None)
    if stored in BY_KEY:
        return BY_KEY[stored]
    return classify(getattr(row, "category_name", None), getattr(row, "subcategory", None), getattr(row, "name", None),
                    getattr(row, "description", None))
