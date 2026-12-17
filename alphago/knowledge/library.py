"""Template and idea library from the BRAIN training material (AlphaGo 4.1).

Two kinds of entry:

- ``LibraryTemplate``: a *runnable* template in the app's placeholder syntax ({f} field, {f2} second field, {d} window,
  {g} group). These join the template factory (`knowledge.templates.TEMPLATES`) under families named ``lib_<id>`` and
  are tried after the families that already have a hit record.
- ``Reference``: an expression exactly as an article printed it (real field ids, fixed settings), or an idea whose
  expression needs fields the app cannot guess. These go to the AI as worked examples, never straight to simulation.

Sources: n3 "[Alpha Template]" articles, n4 "[Alpha Inspiration]" posts, n2 Power Pool workshops (ASI/D1, GLB/D1,
"From Power Pool to Sustainable Regular Alpha Research"), cons "Finding Consultant Alphas", adv "Double Neutralization",
"Fast D1". Hypotheses are paraphrased; expressions are kept to the published operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LibraryTemplate:
    id: str
    name: str
    text: str
    hypothesis: str
    source: str
    needs_f2: bool = False
    shape: str = "ts_cs"            # cs | ts | ts_cs | event | pair  (Cross-Sectional vs Time-Series article)
    categories: tuple[str, ...] = ()  # dataset kinds (knowledge.taxonomy keys) it suits; () = any
    note: str = ""

    @property
    def family(self) -> str:
        return f"lib_{self.id}"


@dataclass(frozen=True)
class Reference:
    id: str
    name: str
    expression: str
    hypothesis: str
    source: str
    settings: dict = field(default_factory=dict)
    region: str = ""
    note: str = ""


LIBRARY: tuple[LibraryTemplate, ...] = (
    # ---------------------------------------------------------------- n3 Alpha Template articles
    LibraryTemplate("capm_residual", "CAPM residual vs group",
                    "data = winsorize({f}, std=4.0); data_gpm = group_mean(data, log(ts_mean(cap, 21)), {g}); "
                    "ts_regression(data, data_gpm, {d}, rettype=0)",
                    "The part of a field its peer group (log-cap-weighted mean) does not explain is idiosyncratic and "
                    "tends to revert.", "n3 How can you adopt CAPM to other data", shape="ts_cs"),
    LibraryTemplate("capm_beta", "CAPM beta to group",
                    "data = winsorize({f}, std=4.0); data_gpm = group_mean(data, log(ts_mean(cap, 21)), {g}); "
                    "ts_regression(data, data_gpm, {d}, rettype=2)",
                    "The slope of a stock's data on its group's cap-weighted mean measures co-movement with peers.",
                    "n3 Potential Steps to Further Leverage CAPM Beta", shape="ts_cs"),
    LibraryTemplate("actual_vs_estimate", "Actual vs estimate surprise",
                    "group_zscore(subtract(group_zscore({f}, {g}), group_zscore({f2}, {g})), {g})",
                    "Companies whose reported figure beats the analysts' estimate more than peers' do are underpriced "
                    "({f} actual, {f2} the matching estimate).",
                    "n3 How can you use estimate and actual earnings data", needs_f2=True, shape="cs",
                    categories=("analyst", "earnings", "fundamental")),
    LibraryTemplate("dupont", "DuPont: ROE vs margin",
                    "group_zscore(subtract(ts_zscore({f}, {d}), ts_zscore({f2}, {d})), {g})",
                    "ROE rising faster than profit margin means efficiency or leverage is driving returns ({f} ROE, "
                    "{f2} margin).", "n3 How can you utilize DuPont Analysis", needs_f2=True, shape="ts_cs",
                    categories=("fundamental", "analyst")),
    LibraryTemplate("peg", "PEG relative to industry",
                    "-group_zscore({f} / {f2} - 1, {g})",
                    "A low price/earnings relative to growth ({f} P/E, {f2} growth) is cheap growth.",
                    "n3 How can you utilize the PEG", needs_f2=True, shape="cs",
                    categories=("fundamental", "analyst", "model")),
    LibraryTemplate("term_structure", "Estimate term structure",
                    "group_zscore(subtract(group_zscore({f}, {g}), group_zscore({f2}, {g})), {g})",
                    "Analysts' near-period estimate vs the far-period one ({f} vs {f2}, e.g. fp1 vs fy2) shows expected "
                    "acceleration.", "n3 How do you utilize different periods of estimation", needs_f2=True,
                    shape="cs", categories=("analyst",)),
    LibraryTemplate("profit_to_size", "Profit to size, group-ranked",
                    "ts_rank(group_rank({f}, {g}) / (group_rank({f2}, {g}) + 1), {d})",
                    "Profit high relative to size and to its own history ({f} profit, {f2} size such as assets).",
                    "n3 Understanding Time-Series Profit to Size Comparison", needs_f2=True, shape="ts_cs",
                    categories=("fundamental",)),
    LibraryTemplate("greeks_spread", "Option Greeks put-call spread",
                    "group_rank({f} - {f2}, {g})",
                    "A net Greek (put minus call) that stands out against peers signals the option market's view "
                    "({f} put Greek, {f2} call Greek).", "n3 How can you leverage option Greeks", needs_f2=True,
                    shape="cs", categories=("option",)),
    # ---------------------------------------------------------------- n2 Power Pool workshops (<= 8 ops, <= 3 fields)
    LibraryTemplate("efficiency_trend", "Profitability efficiency trend",
                    "group_rank(ts_delta(ts_zscore({f} / {f2}, 252), 252), {g})",
                    "A same-currency efficiency ratio (e.g. ebit / assets) improving against its own year is a quality "
                    "signal; 252-day windows fit quarterly fundamentals.", "n2 ASI/D1 workshop, template 1",
                    needs_f2=True, shape="ts_cs", categories=("fundamental",)),
    LibraryTemplate("robust_country_z", "Robust double group z-score",
                    "winsorize(group_zscore(ts_rank(group_zscore({f}, {g}), 20), {g}), std=4)",
                    "An inner group z-score keeps the distribution stable between the full and the robust universe "
                    "(ASI robust-universe and Japan tests). In ASI / GLB / EUR use g = country (see the reference "
                    "'double country z-score').", "n2 ASI/D1 workshop, template 2", shape="ts_cs"),
    LibraryTemplate("revision_momentum", "Estimate revision momentum",
                    "group_rank(ts_rank(ts_delta({f}, 20), 120), {g})",
                    "A monthly change in a forecast, ranked against its half-year history, captures revision momentum.",
                    "n2 ASI/D1 workshop, template 3", shape="ts_cs", categories=("analyst", "model")),
    LibraryTemplate("variance_reversal", "Variance, convex shaped",
                    "reverse(group_zscore(ts_covariance({f}, {f}, 22), {g}))",
                    "Low variance of a slow field (e.g. loan rate) is favoured; the convex variance pushes illiquid "
                    "spikes into the truncation cap.", "n2 ASI/D1 workshop, extension 4", shape="ts_cs",
                    categories=("shortinterest",)),
    LibraryTemplate("gap_vs_benchmark", "Gap vs benchmark",
                    "group_rank(ts_rank({f} - {f2}, {d}), {g})",
                    "A gap between a field and its benchmark (estimate vs actual, peer vs own) that is wide for this "
                    "stock's history.", "n2 GLB/D1 workshop, T2", needs_f2=True, shape="ts_cs"),
    LibraryTemplate("recent_improvement", "Recent improvement",
                    "group_rank(ts_rank(ts_delta({f}, 22), {d}), {g})",
                    "The latest change of a field, judged against its own history, then against peers.",
                    "n2 GLB/D1 workshop, T4", shape="ts_cs"),
    LibraryTemplate("dynamic_relationship", "Breaking relationship",
                    "group_rank(-ts_corr({f}, {f2}, 22), {g})",
                    "Two fields that usually move together but have decoupled.", "n2 GLB/D1 workshop, T5 / WS01 T6",
                    needs_f2=True, shape="ts_cs"),
    LibraryTemplate("stability", "Stability",
                    "group_rank(-ts_std_dev({f}, {d}), {g})",
                    "Stable fundamentals or forecasts are rewarded; volatile ones penalised.", "n2 GLB/D1 workshop, T6",
                    shape="ts_cs", categories=("analyst", "model", "sentiment", "news")),
    LibraryTemplate("trend_slope", "Trend slope",
                    "slope = ts_regression({f}, ts_step(1), {d}, rettype=2); group_rank(ts_rank(slope, 126), {g})",
                    "The slope of a field over time (rettype=2) ranked against its history, then peers.",
                    "n2 GLB/D1 workshop, T7", shape="ts_cs", categories=("fundamental", "analyst", "model")),
    LibraryTemplate("valuation_deviation", "Valuation vs its own history",
                    "group_rank(-ts_zscore({f} / {f2}, {d}), {g})",
                    "A ratio (lower is better, e.g. price to cash flow) that is low against its own history and peers.",
                    "n2 From Power Pool to Regular, T1", needs_f2=True, shape="ts_cs", categories=("fundamental",)),
    LibraryTemplate("smoothed_pair", "Smoothed scaled pair",
                    "ts_decay_linear(ts_scale({f}, {d}), 10) - ts_decay_linear(ts_scale({f2}, {d}), 10)",
                    "Cash flow vs investment (or profitability vs resource use), each scaled to its own range and "
                    "smoothed.", "n2 From Power Pool to Regular, T2", needs_f2=True, shape="ts",
                    categories=("fundamental",)),
    LibraryTemplate("bull_trap", "Bull trap",
                    "slope = ts_regression({f}, ts_step(1), {d}, rettype=2); winsorize(-{f2} * abs(slope), std=4)",
                    "A strong trend in an event field makes the latest shock less trustworthy.",
                    "n2 From Power Pool to Regular, T7", needs_f2=True, shape="ts", categories=("news", "sentiment",
                                                                                               "earnings")),
    # ---------------------------------------------------------------- events (cons "Finding Consultant Alphas")
    LibraryTemplate("event_beat", "Fresh beat, event gated",
                    "event = days_from_last_change({f}) <= 5 && ts_delay({f2}, 10) < {f}; "
                    "trade_when(event, rank({f} / {f2}), -1)",
                    "Trade only in the days after a new report beats the prior estimate ({f} actual, {f2} estimate); "
                    "hold otherwise.", "cons Finding Consultant Alphas, iteration 1", needs_f2=True, shape="event",
                    categories=("earnings", "analyst", "fundamental")),
    LibraryTemplate("event_broaden", "Fresh beat, broadened",
                    "event = days_from_last_change({f}) <= 5 && ts_delay({f2}, 10) < {f}; "
                    "if_else(event, 0.5 + rank({f} / {f2}), rank({f} / {f2}))",
                    "The same beat, but trading everyone and tilting toward fresh beats (more breadth, less turnover "
                    "spikes).", "cons Finding Consultant Alphas, iteration 2", needs_f2=True, shape="event",
                    categories=("earnings", "analyst", "fundamental")),
    # ---------------------------------------------------------------- n4 inspirations (published expressions only)
    LibraryTemplate("trend_r2", "Trend strength (R-squared)",
                    "ts_regression({f}, ts_mean({f}, 20), {d}, lag=0, rettype=6)",
                    "How well a field follows its moving average: trending stocks continue.",
                    "n4 Is the stock in trending?", shape="ts"),
    LibraryTemplate("rank_of_ts_rank", "Time series then cross section",
                    "rank(ts_rank({f}, {d}))",
                    "Time-series position, made comparable across stocks (keep the un-ranked version too: ranking can "
                    "destroy an absolute signal).", "n4 Cross-Sectional vs Time-Series Thinking", shape="ts_cs"),
)

REFERENCES: tuple[Reference, ...] = (
    # "Sentiment1 dataset" (further docs): USA, ~2000 names covered in TOP3000; sentiment is fast (decay it), analyst /
    # earnings fields are slow; lookbacks beyond ~63 days let old events go stale; try TOP1000 / TOPSP500 with enough
    # long and short names.
    Reference("snt1_score_extremes", "sentiment1: bullish vs bearish score",
              "ts_decay_linear(if_else(snt1_cored1_score > 5, 1, if_else(snt1_cored1_score < -5, -1, 0)), 10)",
              "Long clearly bullish sentiment (score > 5), short clearly bearish (< -5); smoothed because sentiment "
              "turns over fast.", "further docs: Sentiment1 dataset", {"decay": 4}, region="USA"),
    Reference("snt1_earnings_surprise", "sentiment1: earnings surprise",
              "rank(ts_backfill(snt1_d1_earningssurprise, 63))",
              "Positive earnings surprises tend to be followed by upward drift.", "further docs: Sentiment1 dataset",
              region="USA"),
    Reference("snt1_buy_consensus", "sentiment1: buy consensus with coverage filter",
              "if_else(snt1_d1_analystcoverage > 3, rank(snt1_d1_buyrecpercent), nan)",
              "A strong buy consensus backed by enough analysts reflects confidence; thinly covered names are left "
              "out (the coverage cut-off of 3 is a starting point, not from the article).",
              "further docs: Sentiment1 dataset", region="USA"),
    Reference("asi_efficiency", "ASI profitability efficiency",
              "group_rank(ts_delta(ts_zscore(ebit / assets, 252), 252), country)",
              "Same-currency efficiency ratio, country-ranked (fundamental23, coverage 1.00).",
              "n2 ASI/D1 workshop", {"region": "ASI", "universe": "MINVOL1M", "delay": 1, "neutralization": "SLOW",
                                     "decay": 4, "truncation": 0.08, "maxTrade": "ON"}, "ASI"),
    Reference("asi_robust_model", "ASI robust model score",
              "winsorize(group_zscore(ts_rank(group_zscore(ts_backfill(star_arm_score, 252), country), 20), country), std=4)",
              "Double country z-score of a model score (model26).", "n2 ASI/D1 workshop",
              {"region": "ASI", "universe": "MINVOL1M", "neutralization": "SLOW", "decay": 4, "maxTrade": "ON"}, "ASI"),
    Reference("asi_revisions", "ASI analyst revisions",
              "group_rank(ts_rank(ts_delta(anl69_aeps_best_eeps_cur_yr, 20), 120), country)",
              "Current-year EPS estimate revisions (analyst69, ASI multiplier 1.5x).", "n2 ASI/D1 workshop",
              region="ASI"),
    Reference("asi_vector_model", "ASI vector model",
              "group_rank(ts_rank(vec_avg(mdl138_3idpqc), 120), country)",
              "Vector field reduced with vec_avg (model138, coverage 0.87).", "n2 ASI/D1 workshop", region="ASI"),
    Reference("asi_loan_rate", "ASI loan-rate variance",
              "reverse(group_zscore(ts_covariance(mean_loan_rate_main, mean_loan_rate_main, 22), exchange))",
              "Short-interest cost variance, grouped by exchange (shortinterest3).", "n2 ASI/D1 workshop", region="ASI"),
    Reference("asi_ci_neutral", "Country x industry neutralization",
              "ci_group = densify(group_cartesian_product(industry, country)); group_neutralize(alpha, ci_group)",
              "Neutralize against country and industry at once; never chain two group_neutralize calls.",
              "n2 ASI/D1 workshop / adv Double Neutralization"),
    Reference("usa_double_neutral", "USA sector x grouping-field neutralization",
              "group = group_cartesian_product(sector, sta1_top1000c50); alpha = group_rank(ts_rank(eps, 252), group); "
              "group_neutralize(alpha, group)",
              "Every group operator uses the combined group.", "adv Double Neutralization",
              {"region": "USA", "universe": "TOP1000", "neutralization": "SECTOR"}, "USA"),
    Reference("eps_beat", "Earnings beat (consultant guide)",
              "event = days_from_last_change(eps) <= 5 && ts_delay(est_eps, 10) < eps; trade_when(event, rank(eps / est_eps), -1)",
              "Trade the days after a fresh beat.", "cons Finding Consultant Alphas",
              {"region": "USA", "universe": "TOP3000", "decay": 3, "neutralization": "INDUSTRY", "truncation": 0.05}, "USA"),
    Reference("dupont_concrete", "DuPont", "group_zscore(subtract(ts_zscore(return_equity, 252), "
              "ts_zscore(<profit_margin_field>, 252)), industry)", "ROE vs margin.", "n3 DuPont"),
    Reference("gordon_growth", "Gordon growth intrinsic value vs price",
              "group_zscore(<next_dividend> / (<required_return> - <growth>) - ts_mean(close, 63), industry)",
              "Intrinsic value above the 3-month average price is undervalued (a longer price average cuts turnover); "
              "a dividend proxy: eps x payout ratio.", "n3 Gordon Growth Model"),
    Reference("analyst14_terms", "Analyst14 term structure",
              "group_zscore(subtract(group_zscore(anl14_mean_eps_fp1, industry), group_zscore(anl14_mean_eps_fy2, "
              "industry)), industry)", "Periods: fp1, fp2, fy1, fy2 (analyst14 / analyst15).", "n3 periods of estimation"),
    Reference("trend_r2_close", "Trend R-squared", "ts_regression(close, ts_mean(close,20), 280, lag = 0, rettype = 6)",
              "Exact published form.", "n4 Is the stock in trending?"),
    Reference("pre_earnings_reversal", "Reversal around earnings", "-(returns)",
              "Reversal earns most in the days around announcements (1.45% over 3 days vs 0.22% at random); gating on "
              "ern3_expected_time mainly lowers production correlation.", "n4 Reversal During Earnings-Announcements"),
    Reference("hedge_by_ir", "Hedge a weak alpha by its own IR",
              "rank(ts_ir(inst_pnl(scale(alpha)), n_days)) < 0.5 ? alpha : -1",
              "Keep only stocks where the alpha has been working (community comment).", "n4 collections thread"),
    Reference("credit_quality", "Credit quality improvement",
              "<credit_score_change>, group-neutralized on P/E or FY1 revenue growth",
              "Submitted in USA TOP3000: neutralizing on P/E lifted Sharpe 11%; on FY1 revenue growth Sharpe 1.77 / "
              "Fitness 1.19; coverage ~20% - use group_backfill.", "n4 Credit Quality Improvement",
              {"region": "USA", "universe": "TOP3000"}, "USA"),
    Reference("rd_sector", "R&D intensity is a sector effect",
              "rank(<rd_expense> / cap)  vs  group_neutralize(rank(<rd_expense> / cap), sector)",
              "R&D/market cap earned 6.13%/yr (Sharpe 0.56) but < 4% within sectors: test raw and neutralized.",
              "n4 QuantPedia R&D risk premium"),
    Reference("partial_country", "Partial country neutralization",
              "subtract(X, multiply(group_mean(X, 1, country), lambda))",
              "lambda 0 = raw, 1 = full country neutralization; margin moves with what the signal is neutral to.",
              "n2 GLB/D1 workshop (community)"),
    Reference("fast_d1_delta", "Fast D1 minus D1", "rank(ts_backfill(<x>_fast_d1, 5) - ts_backfill(<x>, 5))",
              "The overnight update of a field; has no D1 twin to beat and lowers production correlation.",
              "adv Fast D1", {"region": "USA", "delay": 1}, "USA"),
)

LIBRARY_BY_ID = {t.id: t for t in LIBRARY}


def for_category(kind: str | None) -> list[LibraryTemplate]:
    k = (kind or "").lower()
    return [t for t in LIBRARY if not t.categories or k in t.categories]


def references_text(region: str | None = None, limit: int = 20) -> str:
    r = (region or "").upper()
    picks = [x for x in REFERENCES if not x.region or x.region == r][:limit]
    return "\n".join(f"- {x.name}: {x.expression}  ({x.hypothesis})" for x in picks)


def library_text(kind: str | None = None, limit: int = 18) -> str:
    rows = for_category(kind)[:limit]
    return "\n".join(f"- [{t.family}] {t.text}  - {t.hypothesis}" for t in rows)


def fast_d1_delta(field_id: str, backfill: int = 5) -> str:
    base = field_id[: -len("_fast_d1")] if field_id.endswith("_fast_d1") else field_id
    return f"rank(ts_backfill({base}_fast_d1, {backfill}) - ts_backfill({base}, {backfill}))"
