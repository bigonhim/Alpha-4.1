# AlphaGo 4.0 prompt library

Default text of every prompt. Your edits are stored as versions in the app database.

## ideation

- Purpose: Alpha ideation / expression generation
- Output schema: IdeaBatch

```jinja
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
Return JSON matching the schema.
```

## refine

- Purpose: AI refinement of a near miss
- Output schema: IdeaBatch

```jinja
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
suggested settings).
```

## repair

- Purpose: Fix expressions that failed validation
- Output schema: IdeaBatch

```jinja
These FASTEXPR expressions were rejected by the validator or the shape rules. Fix each one (keep its idea) so it uses only
the listed operators/fields with correct arguments, and stays within the operator/field limits where one is named. Return the
corrected ideas as JSON matching the schema.
{{ errors }}
```

## dataset_brief

- Purpose: Dataset brief
- Output schema: DatasetBrief

```jinja
TASK: Analyse this BRAIN dataset for alpha research. Explain what the data measures, which fields matter and how to
use them, and propose 5–8 distinct idea families as FASTEXPR templates (use {window} and {group} placeholders).
Mention pitfalls (sparsity, units, update frequency, look-ahead illusions) and suggested settings.

{{ dataset_context }}
Return JSON matching the schema.
```

## describe

- Purpose: Alpha description (3 parts)
- Output schema: AlphaDescription

```jinja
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
Return JSON matching the schema.
```

## genius

- Purpose: Genius plan
- Output schema: GeniusPlan

```jinja
You coach a WorldQuant BRAIN consultant toward the next Genius level this quarter.
Current level: {{ level }}. Target level: {{ target }}.
Gaps: {{ gaps }}
Tie-breaker metrics (lower operator/field averages are better; more distinct operators/fields is better): {{ tiebreak }}
Pyramids this quarter (region/delay/category: alphas, multiplier): {{ pyramids }}
Days left in the quarter: {{ days_left }}.
Produce 5–10 concrete, prioritised "Genius signals" (actionable research goals), e.g. lighting specific pyramids with
3 alphas, raising submissions, keeping alphas simple. Return JSON matching the schema.
```

## super_describe

- Purpose: Super Alpha descriptions
- Output schema: SuperAlphaDescriptions

```jinja
Write the two descriptions BRAIN requires for a SuperAlpha (each at least 120 characters, plain English).
Selection expression: {{ selection }}
Combo expression: {{ combo }}
Components: {{ components }}
Explain why this selection picks good, diverse alphas and how the combo weights them. Return JSON.
```

## dataset_rating

- Purpose: Dataset rating
- Output schema: DatasetRatingBatch

```jinja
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
Return JSON matching the schema.
```

## osmosis_predict

- Purpose: Osmosis prediction
- Output schema: OsmosisPrediction

```jinja
You are a quant finance expert reviewing a WorldQuant BRAIN consultant's Osmosis allocation (100,000 points per
region/delay scope spread over submitted alphas). The real Osmosis result is out of sample; the numbers below come from
in-sample daily PnL, so be honest about uncertainty.
Osmosis score the consultant sees now: {{ score_now }}
Per-scope numbers:
{{ numbers }}
Predict the next Osmosis score as a range, say whether it moves up, flat or down, and give the main drivers.
Answer in {{ language }}{% if language == "Hinglish" %} (Hindi written in Latin script mixed with English finance
terms){% endif %}. Return JSON matching the schema.
```

## osmosis_explain

- Purpose: Osmosis mistakes
- Output schema: OsmosisExplanation

```jinja
You are a quant finance expert. Explain the main mistakes in this WorldQuant BRAIN consultant's Osmosis allocation
and what to do before the next weekly lock. Use only these numbers (in-sample estimates, not a certainty):
{{ numbers }}
Rules of thumb: 100,000 points per scope; at least {{ min_alphas }} alphas; leave out alphas whose last-2-year Sharpe is
below {{ min_sharpe2y }} or turnover above {{ max_turnover }}; avoid concentrating points on correlated alphas.
Answer in {{ language }}{% if language == "Hinglish" %} (Hindi written in Latin script mixed with English finance
terms){% endif %}. Return JSON matching the schema.
```

## self_check

- Purpose: Batch self-check
- Output schema: BatchCritique

```jinja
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
Return JSON matching the schema.
```

## research_plan

- Purpose: Research task plan
- Output schema: ResearchPlan

```jinja
You plan today's WorldQuant BRAIN research for {{ scope }}.
Research focus requested: {{ focus }}.
Strong alphas so far by dataset theme: {{ strong_by_theme }}
Candidate datasets (id · theme · AI score · single/double/interaction · alphas by others · my simulations · pyramid ×):
{{ datasets }}
Choose ONE research task: kind single (one dataset, single fields), pair (two datasets combined) or interaction (field
interactions inside one dataset). Prefer under-explored datasets and themes where uncorrelated alphas are likely.
Return JSON matching the schema.
```

## field_pick

- Purpose: Field selection for a hypothesis
- Output schema: FieldPicks

```jinja
You are the research assistant inside a WorldQuant BRAIN workstation. The person describes an idea in ordinary words; you find
the data that could measure it. Use ONLY the field ids listed below — never invent one (a made-up field becomes a failed
simulation from a limited daily quota).
Idea: {{ idea }}
{{ dataset_context }}
Pick between three and ten fields (fewer is better than padding): each with one plain sentence on why it measures the idea.
If nothing fits, say so, return no picks, and name the nearest thing that does exist. Return JSON matching the schema.
```

## evolve_ideas

- Purpose: Evolutionary offspring
- Output schema: IdeaBatch

```jinja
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
Return JSON matching the schema.
```

## decorrelate

- Purpose: Decorrelation of a correlation failure
- Output schema: IdeaBatch

```jinja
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
Return JSON matching the schema.
```

## critique

- Purpose: Stage-B economic critique (4.0)
- Output schema: CritiqueBatch

```jinja
{# purpose: stage-B economic critique of validated candidates | schema: CritiqueBatch | AlphaGo 4.0 #}
TASK: Review these WorldQuant BRAIN alpha candidates as a sceptical senior quantitative researcher. They already
passed deterministic validation (syntax, fields, operators, settings, duplicates): do NOT re-check syntax, and never
predict Sharpe or claim a candidate will succeed — nothing is known before simulation.

{{ dataset_context }}
{% if families %}
Existing alpha families of the researcher:
{{ families }}
{% endif %}

Candidates (index, hypothesis, expression, settings):
{{ candidates }}

For each candidate answer:
- Does the expression actually represent its stated hypothesis?
- Is the direction (sign) economically coherent with the stated long/short side?
- Is it unnecessarily complex? Does it combine signals that measure the same thing?
- Is there a plausible mechanism for persistence?
- Is it likely to duplicate one of the existing families (name it)?
- What metric failures are likely (from: LOW_SHARPE, LOW_FITNESS, HIGH_TURNOVER, SELF_CORRELATION,
  CONCENTRATED_WEIGHT, LOW_SUB_UNIVERSE_SHARPE)?
- What cleaner expression would test the same mechanism (use only fields and operators already present)?
Verdict: "simulate" (worth one simulation), "revise" (test the cleaner alternative instead) or "drop" (a serious
economic problem). Be sparing with "drop".
Return JSON matching the schema.
```

## hypothesis

- Purpose: Economic hypothesis generation (4.0)
- Output schema: HypothesisBatch

```jinja
{# purpose: structured economic hypotheses with expressions that test them | schema: HypothesisBatch | AlphaGo 4.0 #}
TASK: Propose {{ n }} testable economic hypotheses for WorldQuant BRAIN alphas, each with 2–4 FASTEXPR expressions that
test it in genuinely different ways.
Research mode: {{ mode }} — {{ mode_hint }}
Target settings: {{ settings }}
{% if user_hypothesis %}
Start from the researcher's own idea and sharpen it (every hypothesis must stay a test of it):
"{{ user_hypothesis }}"
{% endif %}

{{ dataset_context }}
{% if existing %}
Hypotheses already on record (do NOT repeat them; a new hypothesis must differ in mechanism or data):
{{ existing }}
{% endif %}
{% if families %}
Your existing alpha families and how crowded they are (avoid the crowded ones unless the mode is EXPLOIT):
{{ families }}
{% endif %}

For EVERY hypothesis state, in plain language:
- the economic or behavioural mechanism, and why the effect may persist (limits to arbitrage, risk premium, behaviour);
- why the chosen datasets / fields measure it (copy field ids EXACTLY from the list above — never invent one);
- the direction (which stocks are long, which short) and the holding horizon;
- the main risks and likely failure modes (e.g. HIGH_TURNOVER for fast data, SELF_CORRELATION for crowded ideas);
- likely overlap with the existing families above;
- what simulation evidence would FALSIFY it (e.g. "Sharpe < 0.5 in both signs across windows 66–252").

Expressions: only listed fields and only operators from the operator list, at most {{ max_ops }} operators and
{{ max_fields }} data fields each (count every call, + - * /, comparison and unary minus). The expressions of one
hypothesis must differ in construction (level vs change, own history vs peers, conditioning), not only in numbers.
Do not claim any expected Sharpe: nothing is known before simulation.
Return JSON matching the schema.
```

## research_summary

- Purpose: Research summary (4.0)
- Output schema: ResearchSummary

```jinja
{# purpose: summarise a research period from recorded outcomes | schema: ResearchSummary | AlphaGo 4.0 #}
TASK: Summarise this alpha research period for the researcher. Use ONLY the counts and figures given; state sample
sizes next to every rate; do not claim an improvement that rests on fewer than 30 simulations.

Period: {{ period }}
Key figures:
{{ kpis }}
Per generator (simulations, robust unique ready per 1,000, sample size):
{{ generators }}
Hypotheses (status and evidence):
{{ hypotheses }}
Most frequent failing checks:
{{ failures }}
Return JSON matching the schema.
```

## robustness_interpret

- Purpose: Robustness interpretation (4.0)
- Output schema: ResearchSummary

```jinja
{# purpose: interpret robustness evidence without overstating it | schema: ResearchSummary | AlphaGo 4.0 #}
TASK: Interpret this robustness evidence for one WorldQuant BRAIN alpha. Use ONLY the numbers given. Keep train,
validation and test evidence separate and say which split each statement rests on. Mark any test listed as
UNAVAILABLE as not evidence either way. Never call the alpha "safe" or predict its out-of-sample Sharpe.

Alpha: {{ expression }}
Settings: {{ settings }}
In-sample metrics: {{ metrics }}
Evidence (test, split, status, period, numbers):
{{ evidence }}
Return JSON matching the schema.
```

## validation_explain

- Purpose: Validation failure explanation (4.0)
- Output schema: free text

```jinja
{# purpose: explain validation failures in actionable language | plain text | AlphaGo 4.0 #}
Explain to a quantitative researcher, in at most 5 short bullet points, why this WorldQuant BRAIN expression was
rejected before simulation and exactly how to fix it. Use only the validator messages below; do not invent rules.

Expression: {{ expression }}
Settings: {{ settings }}
Validator messages:
{{ messages }}
```
