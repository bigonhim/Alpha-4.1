"""Prompt templates (Jinja2). Defaults live here; edits from the LLM Integration page are stored in the database.

Every saved or reset version is kept (`PromptVersion`), and AI ideas record the version their prompt came from, so a
change to a template can be judged by what its ideas went on to do in BRAIN."""

from __future__ import annotations

from jinja2 import Environment, StrictUndefined

from ..db import db

_env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)

DEFAULTS: dict[str, str] = {
    "ideation": """\
TASK: Propose {{ n }} NEW, diverse WorldQuant BRAIN alphas.
Goal: {{ goal }}
Research move: {{ move }} — {{ move_hint }}
Strategy themes to rotate through: {{ themes }}
Target settings: {{ settings }}
{% if hypothesis is defined and hypothesis %}
THE RESEARCHER'S OWN HYPOTHESIS — every idea must be a different way to TEST this one hypothesis (different fields,
operators, horizons, conditioning), not a different topic:
"{{ hypothesis }}"
{% endif %}

{{ dataset_context }}
{% if screened is defined and screened %}
Fields that already showed a signal in a one-simulation screening (build on these first; "-x" means x works inverted):
{{ screened }}
{% endif %}
{% if favour_operators is defined and favour_operators %}
Operators none of your submitted alphas used this quarter — use them where they genuinely fit the idea (more distinct
operators lifts the Genius tie-breakers), never forced:
{{ favour_operators }}
{% endif %}
{% if feedback is defined and feedback %}
WHAT YOUR EARLIER ALPHAS ON THIS DATA DID (Sharpe, Fitness, turnover, and the check each failed). Lean toward what worked,
move away from what did not, and never write one of them again:
{{ feedback }}
{% else %}{% if examples %}Your best existing alphas (do NOT copy; new ideas must be economically different to stay uncorrelated):
{{ examples }}
{% endif %}
{% if avoid %}Ideas that already FAILED (avoid these shapes):
{{ avoid }}
{% endif %}{% endif %}
{% if review_examples %}{{ review_examples }}
{% endif %}
HARD RULES (an idea that breaks one is thrown away before it is simulated):
- Use ONLY the fields listed above (plus pv1 basics: close, open, high, low, vwap, volume, returns, cap, adv20) and ONLY
  operators from the operator list, spelled exactly. No comments, no '^' (use power / signed_power).
- At most {{ max_ops if max_ops is defined else 6 }} operators and {{ max_fields if max_fields is defined else 3 }} data
  fields. Count EVERY operator call, + - * /, comparison, && || !, ?: and every minus sign in front of something (a number
  like -1 is not an operator); repeats count each time; ts_backfill and group_backfill are not counted. Grouping fields
  (market sector industry subindustry country exchange currency) are not data fields.
      rank(-ts_delta(close, 5))                          counts 3
      group_rank(ts_backfill(x, 60) / cap, industry)     counts 2
      trade_when(volume > adv20, rank(vec_avg(z)), -1)   counts 4
- MATRIX fields go straight into operators; VECTOR fields go inside a vec_ operator (vec_avg(x)); GROUP fields only as the
  group argument of a group_ operator. Low-coverage fields get ts_backfill(x, d) first (fundamental/analyst/earnings 60–120+,
  option 5).
- Vary the IDEA, not only the numbers: a level or its change; against its own history (ts_rank, ts_zscore, ts_delta);
  against peers (group_rank, group_neutralize); one field against another (ratio, difference, ts_corr); a condition that
  switches a signal (trade_when, ?:); smoothing. No two ideas may share a skeleton.
- Suggest neutralization / decay / truncation per idea following the settings heuristics.

Aim every idea at BRAIN's submission bar, not just at a positive Sharpe:
- Sharpe ≥ 1.25 and Fitness ≥ 1.0 (Delay 1). Fitness = Sharpe × sqrt(|returns| / max(turnover, 0.125)), so a signal that
  trades too often fails even with a good Sharpe: keep turnover roughly 5–40%.
- Slow data (fundamentals, analyst estimates, models): long windows (126–252), cross-sectional or peer-relative forms such
  as group_rank(ts_rank(x, 252), subindustry), group_neutralize(rank(x), industry), x / cap ranked.
- Fast data (price/volume, news, sentiment, options): smooth before ranking (ts_mean, ts_decay_linear) or gate with
  trade_when on an event, and suggest decay 4–10.
- Bound the weights (rank / ts_rank / group_rank / zscore) so no stock dominates (CONCENTRATED_WEIGHT) and the signal holds in
  the smaller sub-universe (LOW_SUB_UNIVERSE_SHARPE). Truncation never above 0.08.
- Prefer economically different mechanisms to your existing alphas so self-correlation stays below 0.7. For each idea also
  say which stocks it ranks HIGH (long) and which LOW (short): if you cannot, the sign is probably wrong.
Return JSON matching the schema.""",

    "refine": """\
TASK: Improve this WorldQuant BRAIN alpha. Produce {{ k }} variants, each fixing the failing tests below while keeping
the core economic idea. Prefer small, principled changes (normalisation, grouping, windows, turnover control,
conditioning with trade_when, combining with a complementary field). Avoid overfitting: no exotic constants, and never add
noise (BRAIN forbids it and it decays out of sample).

Alpha: {{ expression }}
Settings: {{ settings }}
In-sample: Sharpe {{ sharpe }}, Fitness {{ fitness }}, Turnover {{ turnover }}, Returns {{ returns }},
Drawdown {{ drawdown }}, Margin {{ margin }}
Failing / warning checks (value vs BRAIN's limit):
{{ failing }}
{% if prescription %}Measured diagnosis — fix these causes and hit these numbers, do not make general improvements:
{{ prescription }}
{% endif %}
{% if tried %}Fixes already tried on this alpha or its parents, with what happened (do NOT repeat these):
{{ tried }}
{% endif %}
{% if collide %}It is too correlated with this submitted alpha. The signal is sound; the EXPOSURE is shared. Keep the idea but
change the exposure: keep the residual the crowded drivers (returns, size, momentum) do not explain, trade the innovation
rather than the level, trade on catalysts rather than every day, or neutralize inside a finer or less-used grouping — not a
reworded copy, and never by changing the settings:
{{ collide }}
{% endif %}
{% if yearly %}Yearly stats:
{{ yearly }}
{% endif %}
{% if dataset_context %}{{ dataset_context }}
{% endif %}
Keep every variant inside the operator and field limits of the original (count operators as BRAIN does: every call, infix,
comparison, logic, ?: and minus sign; backfills excluded). Return JSON matching the schema (each idea = one variant with its
suggested settings).""",

    "repair": """\
These FASTEXPR expressions were rejected by the validator or the shape rules. Fix each one (keep its idea) so it uses only
the listed operators/fields with correct arguments, and stays within the operator/field limits where one is named. Return the
corrected ideas as JSON matching the schema.
{{ errors }}""",

    "dataset_brief": """\
TASK: Analyse this BRAIN dataset for alpha research. Explain what the data measures, which fields matter and how to
use them, and propose 5–8 distinct idea families as FASTEXPR templates (use {window} and {group} placeholders).
Mention pitfalls (sparsity, units, update frequency, look-ahead illusions) and suggested settings.

{{ dataset_context }}
Return JSON matching the schema.""",

    "describe": """\
Write the description BRAIN asks for, in its "Idea and Rationale" format. Plain sentences: no Markdown, no lists, no headings
inside the text. Each of the three parts at least 100 characters.
- Idea: the market behaviour the alpha bets on, and which stocks it ranks high (long) and which low (short). 2–4 sentences.
- Rationale for data used: EACH data field by name — what it measures and why it carries that behaviour. Name each grouping
  field too, and say what it compares stocks within.
- Rationale for operators used: EACH operator by name, in the order the expression applies them from the inside out — what
  it does to the signal here and why that is needed.
Use only the fields and operators in the expression, spelled exactly. Claim nothing about results: no Sharpe, no returns, no
promise that it works.
Alpha expression: {{ expression }}
Settings: {{ settings }}
Fields used: {{ fields }}
{% if field_notes is defined and field_notes %}BRAIN's own description of each field and operator:
{{ field_notes }}
{% endif %}{% if hypothesis %}Original hypothesis: {{ hypothesis }}{% endif %}
Return JSON matching the schema.""",

    "genius": """\
You coach a WorldQuant BRAIN consultant toward the next Genius level this quarter.
Current level: {{ level }}. Target level: {{ target }}.
Gaps: {{ gaps }}
Tie-breaker metrics (lower operator/field averages are better; more distinct operators/fields is better): {{ tiebreak }}
Pyramids this quarter (region/delay/category: alphas, multiplier): {{ pyramids }}
Days left in the quarter: {{ days_left }}.
Produce 5–10 concrete, prioritised "Genius signals" (actionable research goals), e.g. lighting specific pyramids with
3 alphas, raising submissions, keeping alphas simple. Return JSON matching the schema.""",

    "super_describe": """\
Write the two descriptions BRAIN requires for a SuperAlpha (each at least 120 characters, plain English).
Selection expression: {{ selection }}
Combo expression: {{ combo }}
Components: {{ components }}
Explain why this selection picks good, diverse alphas and how the combo weights them. Return JSON.""",

    "dataset_rating": """\
TASK: Rate each BRAIN dataset below for alpha research in {{ scope }}. For each dataset give:
- ai_score: overall promise for NEW, uncorrelated, submittable alphas (crowded datasets with many alphas score lower;
  useful coverage, clear economics and pyramid multipliers above 1 score higher);
- single / double / interaction: how well it suits single-field alphas, pairing with another dataset, and
  field × field interactions inside the dataset;
- recommended: the best of single | double | interaction;
- theme: one of {{ themes }};
- reason: one short sentence.
Rate every dataset listed, using its dataset_id exactly.

{{ datasets }}
Return JSON matching the schema.""",

    "osmosis_predict": """\
You are a quant finance expert reviewing a WorldQuant BRAIN consultant's Osmosis allocation (100,000 points per
region/delay scope spread over submitted alphas). The real Osmosis result is out of sample; the numbers below come from
in-sample daily PnL, so be honest about uncertainty.
Osmosis score the consultant sees now: {{ score_now }}
Per-scope numbers:
{{ numbers }}
Predict the next Osmosis score as a range, say whether it moves up, flat or down, and give the main drivers.
Answer in {{ language }}{% if language == "Hinglish" %} (Hindi written in Latin script mixed with English finance
terms){% endif %}. Return JSON matching the schema.""",

    "osmosis_explain": """\
You are a quant finance expert. Explain the main mistakes in this WorldQuant BRAIN consultant's Osmosis allocation
and what to do before the next weekly lock. Use only these numbers (in-sample estimates, not a certainty):
{{ numbers }}
Rules of thumb: 100,000 points per scope; at least {{ min_alphas }} alphas; leave out alphas whose last-2-year Sharpe is
below {{ min_sharpe2y }} or turnover above {{ max_turnover }}; avoid concentrating points on correlated alphas.
Answer in {{ language }}{% if language == "Hinglish" %} (Hindi written in Latin script mixed with English finance
terms){% endif %}. Return JSON matching the schema.""",

    "self_check": """\
TASK: Critique this batch of WorldQuant BRAIN alpha ideas BEFORE any simulation is spent on them. For each idea (by its
index) list the problems you find:
- overfit: exotic constants, data-mined thresholds, many operators or fields for a simple idea;
- duplicate: the same economic idea as another idea in this batch (say which index) or as one of the examples;
- field_type: a VECTOR field used without vec_avg/vec_sum, a GROUP field outside a group_* argument, or a field that is not
  in the dataset below;
- lookahead: anything that could use future information;
- sign: the idea says it buys what the expression actually sells (check which stocks rank high);
- shape: more than {{ max_ops if max_ops is defined else 6 }} operators or {{ max_fields if max_fields is defined else 3 }}
  data fields counted the BRAIN way (every call, infix, comparison, logic, ?: and minus sign; backfills excluded);
- coverage: sparse data (fundamental, analyst, event) with no ts_backfill, or a signal that is NaN for most stocks.
Set keep=false only for ideas with a serious problem; most ideas should be kept.

{{ dataset_context }}

Ideas:
{{ ideas }}
Return JSON matching the schema.""",

    "research_plan": """\
You plan today's WorldQuant BRAIN research for {{ scope }}.
Research focus requested: {{ focus }}.
Strong alphas so far by dataset theme: {{ strong_by_theme }}
Candidate datasets (id · theme · AI score · single/double/interaction · alphas by others · my simulations · pyramid ×):
{{ datasets }}
Choose ONE research task: kind single (one dataset, single fields), pair (two datasets combined) or interaction (field
interactions inside one dataset). Prefer under-explored datasets and themes where uncorrelated alphas are likely.
Return JSON matching the schema.""",

    "field_pick": """\
You are the research assistant inside a WorldQuant BRAIN workstation. The person describes an idea in ordinary words; you find
the data that could measure it. Use ONLY the field ids listed below — never invent one (a made-up field becomes a failed
simulation from a limited daily quota).
Idea: {{ idea }}
{{ dataset_context }}
Pick between three and ten fields (fewer is better than padding): each with one plain sentence on why it measures the idea.
If nothing fits, say so, return no picks, and name the nearest thing that does exist. Return JSON matching the schema.""",

    "evolve_ideas": """\
TASK: You are the mutation operator of a genetic search over WorldQuant BRAIN alphas. Below are the current best alphas (with
Sharpe, Fitness and turnover). Propose {{ n }} children that are EACH economically motivated — not random edits: change what
the signal conditions on, swap a field for one that measures the same thing differently, change the horizon or the peer group,
add a trade_when catalyst, or combine the strong parts of two parents. A child must not equal a parent, must stay within
{{ max_ops }} operators and {{ max_fields }} data fields (BRAIN's count: every call, infix, comparison, logic, ?: and minus
sign; backfills excluded), and use only listed fields and operators.
Parents:
{{ parents }}
{% if avoid %}Already tried and weak (do not repeat):
{{ avoid }}
{% endif %}
{{ dataset_context }}
Return JSON matching the schema.""",

    "decorrelate": """\
TASK: This alpha passes every BRAIN test except correlation: its daily PnL moves with an alpha that is already in the pool.
The signal is sound; the EXPOSURE is shared. Propose {{ k }} re-expressions of the SAME idea that change the exposure without
touching the settings:
- keep the residual that returns / size / momentum do not explain (ts_regression, vector_neut),
- trade the innovation (ts_av_diff of the signal) rather than the level,
- trade on catalysts (trade_when on volume or volatility events) rather than every day,
- neutralize inside a finer or less-used grouping (group_cartesian_product + densify),
- or read the same economics from a neighbouring field.
Never add noise. Alpha: {{ expression }}
Settings (do not change): {{ settings }}
It collides with: {{ collide }}
Already tried: {{ tried }}
{{ dataset_context }}
Return JSON matching the schema.""",
}

def _load_library() -> dict[str, str]:
    """AlphaGo 4.0 prompts live as files in llm/prompts/*.j2 (the modular prompt library); same versioning."""
    from pathlib import Path
    out = {}
    folder = Path(__file__).with_name("prompts")
    if folder.is_dir():
        for path in sorted(folder.glob("*.j2")):
            out[path.stem] = path.read_text(encoding="utf-8")
    return out


for _name, _text in _load_library().items():
    DEFAULTS.setdefault(_name, _text)

# What each prompt is for and which structured schema validates its output (Prompt Lab, prompt library export).
PURPOSES: dict[str, tuple[str, str | None]] = {
    "ideation": ("Alpha ideation / expression generation", "IdeaBatch"),
    "refine": ("AI refinement of a near miss", "IdeaBatch"),
    "repair": ("Fix expressions that failed validation", "IdeaBatch"),
    "dataset_brief": ("Dataset brief", "DatasetBrief"),
    "describe": ("Alpha description (3 parts)", "AlphaDescription"),
    "genius": ("Genius plan", "GeniusPlan"),
    "super_describe": ("Super Alpha descriptions", "SuperAlphaDescriptions"),
    "dataset_rating": ("Dataset rating", "DatasetRatingBatch"),
    "osmosis_predict": ("Osmosis prediction", "OsmosisPrediction"),
    "osmosis_explain": ("Osmosis mistakes", "OsmosisExplanation"),
    "self_check": ("Batch self-check", "BatchCritique"),
    "research_plan": ("Research task plan", "ResearchPlan"),
    "field_pick": ("Field selection for a hypothesis", "FieldPicks"),
    "evolve_ideas": ("Evolutionary offspring", "IdeaBatch"),
    "decorrelate": ("Decorrelation of a correlation failure", "IdeaBatch"),
    "hypothesis": ("Economic hypothesis generation (4.0)", "HypothesisBatch"),
    "critique": ("Stage-B economic critique (4.0)", "CritiqueBatch"),
    "validation_explain": ("Validation failure explanation (4.0)", None),
    "robustness_interpret": ("Robustness interpretation (4.0)", "ResearchSummary"),
    "research_summary": ("Research summary (4.0)", "ResearchSummary"),
}

NAMES = list(DEFAULTS)


async def get_template(name: str) -> str:
    override = await db.kv_get(f"prompt:{name}")
    return override or DEFAULTS[name]


async def set_template(name: str, text: str | None, *, note: str | None = None, source: str | None = None) -> int:
    """Save (text) or reset (None) a template; every change becomes a new version. Returns the version id."""
    await db.kv_set(f"prompt:{name}", text or None)
    effective = text or DEFAULTS[name]
    return await _record(name, effective, source or ("user" if text else "default"), note)


async def _record(name: str, text: str, source: str, note: str | None = None) -> int:
    from sqlalchemy import select

    from ..db.models import PromptVersion
    async with db.write() as s:
        last = await s.scalar(select(PromptVersion).where(PromptVersion.name == name)
                              .order_by(PromptVersion.id.desc()).limit(1))
        if last is not None and last.text == text:
            return last.id
        row = PromptVersion(name=name, text=text, source=source, note=note)
        s.add(row)
        await s.flush()
        return row.id


async def current_version(name: str) -> int:
    """Id of the version in use (the text is recorded as a version the first time it is used)."""
    text = await get_template(name)
    return await _record(name, text, "default" if text == DEFAULTS[name] else "user")


async def versions(name: str) -> list:
    from sqlalchemy import select

    from ..db.models import PromptVersion
    async with db.session() as s:
        return list(await s.scalars(select(PromptVersion).where(PromptVersion.name == name)
                                    .order_by(PromptVersion.id.desc())))


async def restore_version(version_id: int) -> int:
    from ..db.models import PromptVersion
    async with db.session() as s:
        row = await s.get(PromptVersion, version_id)
    if row is None:
        raise KeyError(version_id)
    text = None if row.text == DEFAULTS.get(row.name) else row.text
    return await set_template(row.name, text, note=f"restored from version #{version_id}", source="restored")


def diff(old: str, new: str) -> str:
    import difflib
    return "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), "before", "after", lineterm=""))


async def render(name: str, **variables: object) -> str:
    template = _env.from_string(await get_template(name))
    return template.render(**variables)
