"""Region profiles from the BRAIN region articles (AlphaGo 4.1).

What BRAIN accepts in a market (universes, delays, neutralizations) is read live from `OPTIONS /simulations`
(`brain/options.py`); this module holds what the *documentation* says about trading there: mandatory settings,
turnover and margin targets, extra checks, whether the opposite alpha is a mirror, recommended datasets and where good
alphas port to. "advised" values are tips from the articles, not enforced tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RegionProfile:
    code: str
    name: str
    delays: tuple[int, ...] = (1,)                  # as documented; the live options decide
    max_trade: str = "optional"                     # required | recommended | optional
    turnover_cap: float | None = None               # hard (a test)
    turnover_advised: float | None = None           # soft target from the articles
    margin_advised_bps: float | None = None
    sign_mirror: bool = True                        # False: -1 * alpha is NOT the opposite alpha (re-simulate it)
    multi_country: bool = False                     # neutralize by country first / double neutralization
    extra_checks: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    ports_to: tuple[str, ...] = ()                  # "REGION UNIVERSE" scopes worth re-simulating good alphas on
    tips: tuple[str, ...] = ()
    access: str = ""                                # tag on the article (unconfirmed meaning)


PROFILES: dict[str, RegionProfile] = {p.code: p for p in (
    RegionProfile("USA", "United States", (1, 0),
                  extra_checks=("High-turnover classes (turnover > 20%)", "Fast D1 must beat its D1 twin"),
                  datasets=("option", "analyst", "fundamental"),
                  ports_to=("USA TOPSP500", "USA TOP2000", "GLB TOPDIV3000"),
                  tips=("Crowded: production correlation is the hard test - prefer new datasets and mechanisms.",
                        "TOPSP500 / TOP2000 are liquid: higher turnover is tolerable there.",
                        "D0: use TOP1000 or more liquid universes and event (trade_when) ideas.")),
    RegionProfile("EUR", "Europe", (1, 0), multi_country=True,
                  extra_checks=("Sub-universe; check TOP800 for liquid-name performance",),
                  datasets=("pv", "analyst", "fundamental", "option", "shortinterest"),
                  ports_to=("EUR TOP2500", "EUR TOPCS1600", "GBR", "DEU", "GLB TOPDIV3000"),
                  tips=("Double neutralization: group_cartesian_product(country, industry).",
                        "TOPCS1600: performance from the top 40% by cap, investability-constrained Sharpe > 0.8, "
                        "margin > 5 bps, Sharpe still positive after rank().")),
    RegionProfile("ASI", "Asia (JPN, KOR, TWN, HKG, SGP, AUS; not CHN/IND)", (1,), max_trade="recommended",
                  multi_country=True,
                  extra_checks=("Japan robustness Sharpe >= 1 (LOW_ASI_JPN_SHARPE)",
                                "Robust universe keeps >= 90% of Sharpe and Returns (LOW_ROBUST_UNIVERSE_SHARPE)",
                                "Max Trade ON or investability-constrained Sharpe > 0.7 x Sharpe"),
                  turnover_advised=0.30,
                  datasets=("fundamental23", "fundamental17", "analyst69", "model26", "model138", "shortinterest3",
                            "imbalance5", "model38", "model77", "model25"),
                  ports_to=("IND", "HKG", "KOR", "TWN", "ASI MINVOL10M", "ASI TOP500"),
                  tips=("Start MINVOL1M, SLOW or COUNTRY neutralization, decay 4, truncation 0.08, Max Trade ON.",
                        "Target Sharpe 1.4-2.3 and turnover 8-20%: the robust cutoff scales at 90% of your own Sharpe.",
                        "Robust fails: SLOW/COUNTRY/INDUSTRY instead of STATISTICAL, an inner group_zscore(.., country), "
                        "convex shaping, tighter truncation (0.015-0.05); avoid 1 - rank(cap) tilts and decay 60.",
                        "Japan fails: group_rank(.., country|industry|market) instead of rank; high-Japan-coverage data.",
                        "Coverage traps: analyst15 (0.39) and earnings6 (0.46) are thin in ASI; fnd28 ~0.5 in Japan.")),
    RegionProfile("GLB", "Global", (1,), multi_country=True,
                  extra_checks=("AMER, APAC and EMEA Sharpe >= 1 each (LOW_GLB_AMER/APAC/EMEA_SHARPE)",),
                  datasets=("pv", "fundamental", "earnings", "macro"),
                  ports_to=("GLB TOPDIV3000", "GLB MINVOL10M", "EUR TOP2500"),
                  tips=("Neutralize by country first; SLOW/FAST/SLOW_AND_FAST default the group to market - also test "
                        "group_neutralize(alpha, country).",
                        "Use ratios, not raw prices (multi-currency).",
                        "Turn on visualization at simulation time to get the per-country PnL.",
                        "Screen in USA, but read AMER Sharpe from the GLB result; don't port USA alphas below Sharpe 1.2.")),
    RegionProfile("CHN", "China", (1, 0), sign_mirror=False, turnover_advised=0.30,
                  extra_checks=("Sharpe >= 2.08 / Returns >= 8% (D1), 3.5 / 12% (D0)",
                                "Robust universe keeps >= 40% of returns and Sharpe"),
                  datasets=("model14", "model25", "model26", "model31", "model53", "model122", "fundamental5",
                            "fundamental17", "fundamental27", "analyst14", "analyst17"),
                  ports_to=("CHN TOP2000U",),
                  tips=("High trading cost: needs high returns. Daily price limits 5-10%: don't change a position at the "
                        "limit (D0).", "Short selling is restricted: the opposite alpha does not flip performance.",
                        "Use risk-model neutralization to judge uniqueness.")),
    RegionProfile("JPN", "Japan", (1, 0), max_trade="recommended",
                  datasets=("model77",), ports_to=("ASI",),
                  tips=("Weak momentum, more seasonality; value (model77) and price-volume work.",
                        "Weigh post-Covid years; D0: prefer liquid names within TOP1200."), access="Master"),
    RegionProfile("HKG", "Hong Kong", (1,), max_trade="required", turnover_advised=0.30,
                  datasets=("model25", "other85"), access="Grand Master"),
    RegionProfile("KOR", "Korea", (1,), max_trade="required", turnover_advised=0.30, sign_mirror=False,
                  datasets=("analyst25",), access="Grand Master"),
    RegionProfile("TWN", "Taiwan", (1,), max_trade="required", sign_mirror=False, margin_advised_bps=10,
                  access="Grand Master"),
    RegionProfile("IND", "India", (1,), turnover_cap=0.40, turnover_advised=0.20,
                  extra_checks=("Robust universe Sharpe >= 1 on BRAIN's liquid stocks", "Turnover <= 40%"),
                  tips=("IND is not in ASI: retry ASI alphas here.", "High margin with turnover under 20%.")),
    RegionProfile("AMR", "Americas ex-USA", (1,), multi_country=True,
                  datasets=("fundamental", "pv", "analyst", "option"),
                  tips=("Higher costs: the higher the margin the better; watch sector-skewed PnL (Materials, Energy, "
                        "Financials)."), access="Master"),
    RegionProfile("GBR", "United Kingdom", (1,),
                  datasets=("analyst83", "analyst56", "pv109", "other384", "event_sentiment_signals", "institutions25",
                            "option_chart_model", "sentiment33"),
                  tips=("Transfer EUR alphas first.",)),
    RegionProfile("DEU", "Germany", (1,),
                  datasets=("trend_momentum_model", "analyst56", "analyst_pred_cons", "pv109", "analyst_factor_signals",
                            "fundamental89", "fundamental93", "stock_vol_index", "institutions25", "option_chart_model"),
                  tips=("Optimize Sharpe on the research universe and the sub-universe.",)),
)}

#: Ordered scope pairs: a good alpha in the first is worth re-simulating in the second (region articles).
PORTING_PATHS: tuple[tuple[str, str], ...] = (
    ("EUR TOP1200", "EUR TOP2500"), ("EUR TOP1200", "EUR TOPCS1600"), ("EUR", "GBR"), ("EUR", "DEU"),
    ("ASI", "IND"), ("ASI", "HKG"), ("ASI", "KOR"), ("ASI", "TWN"), ("JPN", "ASI"),
    ("USA TOP3000", "GLB TOPDIV3000"), ("EUR", "GLB TOPDIV3000"), ("ASI", "GLB TOPDIV3000"), ("GLB", "EUR TOP2500"),
    ("CHN TOP2000", "CHN TOP2000U"), ("CHN TOP3000", "CHN TOP2000U"),
    ("USA TOP3000", "USA TOPSP500"), ("USA TOP1000", "USA TOPSP500"), ("USA TOP500", "USA TOPSP500"),
)


def profile(region: str | None) -> RegionProfile | None:
    return PROFILES.get((region or "").upper())


def sign_mirror(region: str | None) -> bool:
    p = profile(region)
    return True if p is None else p.sign_mirror


def max_trade_required(region: str | None) -> bool:
    p = profile(region)
    return bool(p and p.max_trade == "required")


def ports_from(region: str | None, universe: str | None = None) -> list[str]:
    r, u = (region or "").upper(), (universe or "").upper()
    out = []
    for src, dst in PORTING_PATHS:
        parts = src.split()
        if parts[0] == r and (len(parts) == 1 or parts[1] == u) and dst not in out and dst != f"{r} {u}".strip():
            out.append(dst)
    return out


def region_text(region: str | None, delay: int | None = None) -> str:
    """A short brief for the AI and the UI."""
    p = profile(region)
    if p is None:
        return ""
    bits = [f"{p.code} ({p.name}):"]
    if p.max_trade == "required":
        bits.append("Max Trade must be ON.")
    elif p.max_trade == "recommended":
        bits.append("Max Trade ON recommended.")
    if p.turnover_cap:
        bits.append(f"Turnover cap {p.turnover_cap:.0%}.")
    if p.turnover_advised:
        bits.append(f"Aim for turnover under {p.turnover_advised:.0%}.")
    if p.margin_advised_bps:
        bits.append(f"Margin at least {p.margin_advised_bps:g} bps.")
    if not p.sign_mirror:
        bits.append("The opposite alpha (-1 * alpha) is NOT a mirror here: write the intended direction.")
    if p.multi_country:
        bits.append("Multi-country: neutralize by country first or use group_cartesian_product(industry, country).")
    bits += [f"Extra check: {c}." for c in p.extra_checks]
    if p.datasets:
        bits.append("Datasets the articles recommend: " + ", ".join(p.datasets) + ".")
    bits += list(p.tips)
    if delay == 0 and p.code not in ("USA", "EUR", "CHN", "JPN"):
        bits.append("Delay 0 is not documented for this region.")
    return " ".join(bits)
