"""Locations of the model outputs read by the results scripts."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# Paper outputs: main-text and supplement figures and tables, and the CSVs behind them.
PAPER = RESULTS / "paper"
MAIN = PAPER / "main"
SUPPLEMENT = PAPER / "supplement"
SOURCE_DATA = PAPER / "source_data"

INPUT_DRAWS = RESULTS / "02_inputs/state_inputs.npz"
# AHS not adjusted for the 2022 item change
INPUT_DRAWS_UNADJUSTED = RESULTS / "02_inputs/state_inputs_ahs_unadjusted.npz"
PRIMARY_STATES = RESULTS / "02_inputs/state_screen/primary_states.csv"
# Kish effective n by state, period and measure (scripts/1_data/04)
CELL_PRECISION = RESULTS / "02_inputs/state_bootstrap/cell_precision.csv"
AHS_PREP_EVIDENCE = RESULTS / "02_inputs/ahs_prep_evidence.csv"
WORDING = RESULTS / "02_inputs/wording"
# Fixed state MSM population (also read by scripts/1_data/02 and 03)
MSM_POPULATION = ROOT / "inputs/msm_state_population.csv"

PRIMARY_FITS = RESULTS / "03_fits/primary"                                    # fits/, bundles/ <primary_fb_*>
PRIMARY_SCENARIOS = RESULTS / "04_scenarios/primary"                          # <primary_fb_*>/
SENSITIVITY = RESULTS / "05_sensitivity/specifications"                       # fits/, bundles/, scenarios/<spec>/
FEEDBACK_PROFILE = RESULTS / "05_sensitivity/feedback_profile"                # scripts/3_model/06

# Scenario runs (scripts/3_model/05, every two-year step 2026-2036) by PrEP -> AHS feedback value b. Main set in
# the paper's order: Feedback (-0.15), No feedback (0, the reference), Feedback (+0.075, the median best-fitting value).
FEEDBACK = {"neg15": PRIMARY_SCENARIOS / "primary_fb_neg15", "0": PRIMARY_SCENARIOS / "primary_fb_0",
            "pos075": PRIMARY_SCENARIOS / "primary_fb_pos075"}
FEEDBACK_VALUES = {"neg15": -0.15, "0": 0.0, "pos075": 0.075}
REFERENCE = FEEDBACK["0"]
REFERENCE_BUNDLE = PRIMARY_FITS / "bundles/primary_fb_0.npz"
# Sensitivity analyses: feedback +0.15 (the upper end of the best-fitting range), and unadjusted AHS
FEEDBACK_UPPER = PRIMARY_SCENARIOS / "primary_fb_pos15"
UNADJUSTED_WORDING = SENSITIVITY / "scenarios/unadjusted_fb_pos375"
UNADJUSTED_NO_FEEDBACK = SENSITIVITY / "scenarios/unadjusted_fb_0"   # unadjusted inputs, otherwise the reference
