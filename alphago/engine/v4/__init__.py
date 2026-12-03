"""AlphaGo 4.0 research platform: one integrated pipeline on top of the 3.x engine.

RESEARCH INTELLIGENCE → HYPOTHESIS (hypotheses) → FIELD DISCOVERY (fields) → GENERATION (generators) →
STATIC VALIDATION + CRITIQUE (critic) → SIMULATION (engine.simulator, unchanged) → DIAGNOSIS (diagnosis) →
REPAIR / DECORRELATION (engine.refine, correlation) → ROBUSTNESS (robustness) → CERTIFICATION (certification) →
USER REVIEW → MANUAL SUBMISSION (engine.actions, unchanged) → LEARNING (allocation, memory, kpi).

Every stage reads and writes the same Candidate / Alpha rows, so identity and lineage are shared end to end.
Nothing in this package can submit an alpha.
"""
