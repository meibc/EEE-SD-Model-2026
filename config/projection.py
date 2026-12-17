"""Projection and scenario-run settings (pipeline/scenarios.py, scripts/3_model/05, the results scripts)."""

N_SAMPLES = 500                     # paired dynamic-model / HIV incidence model draws per run
SEED = 123                          # the same seed for the baseline and every scenario, so contrasts are paired
TARGET_END_YEAR = 2036
INTERVENTION_DURATION_STEPS = 1     # two-year steps over which interventions ramp to full strength (2026 -> 2028)
CUMULATIVE_START_YEAR = 2025        # cumulative infections are counted from this year
REPORT_YEARS = (2026, 2028, 2030, 2032, 2034, 2036)  # every two-year step (Fig. 3); --report-year overrides
