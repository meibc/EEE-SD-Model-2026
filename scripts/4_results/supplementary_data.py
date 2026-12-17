#!/usr/bin/env python3
"""Supplementary Data workbook: the large tables that accompany the Supplementary Methods.

Sheets: README; state results of halving AHS by feedback value (from tableS_state_effects.csv); the state
precision screen for all states with AMIS data (the "Supplementary Data" cited in the precision-screen table); and
the paired sensitivity table at full precision (tableS12_sensitivity_paired.csv). Run after
table1_fig4_ahs_reduction.py and tableS_sensitivity.py. Aggregates only; no respondent-level AMIS data.

Output: results/paper/supplement/Supplementary_Data.xlsx
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources  # noqa: E402

SUPPLEMENT = sources.SUPPLEMENT
SCREEN = ROOT / "results/02_inputs/state_screen/state_effective_n_screen.csv"
FEEDBACK_LABEL = {-0.075: "Feedback (−0.075)", 0.0: "No feedback (0)", 0.15: "Feedback (+0.15)"}

STATE_COLUMNS = {
    "feedback": "Feedback setting", "state": "State",
    "infections_averted_median": "Infections averted 2025–2036, median",
    "infections_averted_low": "Infections averted, 2.5th percentile",
    "infections_averted_high": "Infections averted, 97.5th percentile",
    "infections_averted_pct_median": "Infections averted, % of baseline, median",
    "infections_averted_pct_low": "% of baseline, 2.5th percentile",
    "infections_averted_pct_high": "% of baseline, 97.5th percentile",
    "averted_per_100k_msm_year_median": "Averted per 100,000 MSM per year, median",
    "averted_per_100k_msm_year_low": "Per 100,000 MSM per year, 2.5th percentile",
    "averted_per_100k_msm_year_high": "Per 100,000 MSM per year, 97.5th percentile",
    "incidence_change_2036_pct_median": "Change in 2036 incidence (%), median",
    "incidence_change_2036_pct_low": "Change in 2036 incidence, 2.5th percentile",
    "incidence_change_2036_pct_high": "Change in 2036 incidence, 97.5th percentile",
    "ahs_2024_observed": "AHS 2023–2024, wording-adjusted (%)",
    "ahs_2036_median": "Baseline AHS 2036 (%), median",
    "ahs_2036_low": "Baseline AHS 2036, 2.5th percentile",
    "ahs_2036_high": "Baseline AHS 2036, 97.5th percentile",
}
SCREEN_COLUMNS = {
    "state": "State", "n_complete_cells": "Complete cells (of 32)", "min_cell_neff": "Minimum n_eff",
    "q25_cell_neff": "25th percentile n_eff", "median_cell_neff": "Median n_eff", "q75_cell_neff": "75th percentile n_eff",
    "max_cell_neff": "Maximum n_eff", "primary_precision_screen": "Primary set (24 states)",
    "median55_precision_screen": "Less restrictive set (25 states)", "strict_precision_screen": "Stricter set (22 states)",
}
PAIRED_COLUMNS = {
    "specification": "Specification", "feedback": "Feedback b",
    "halve_median": "Halve AHS: infections averted, median", "halve_low": "Halve AHS: 2.5th percentile",
    "halve_high": "Halve AHS: 97.5th percentile", "services_median": "Services: infections averted, median",
    "services_low": "Services: 2.5th percentile", "services_high": "Services: 97.5th percentile",
    "difference_median": "Halving minus services, median", "difference_low": "Difference: 2.5th percentile",
    "difference_high": "Difference: 97.5th percentile", "share_halving_higher": "Share of draws halving averts more",
}
README = [
    ("Supplementary Data", "Tables accompanying the Supplementary Methods (aggregates only)."),
    ("State results", "Halving anticipated healthcare stigma (AHS), by state and feedback setting: infections averted "
     "2025–2036, as a percentage of baseline and per 100,000 MSM per year; change in 2036 incidence; AHS in 2023–2024 "
     "and baseline AHS in 2036. Medians and 95% intervals across 500 linked draws (Supplementary Methods S4–S5)."),
    ("State screen", "Survey precision for every state with AMIS data: complete state-period-measure cells and the "
     "distribution of cell-specific Kish effective sample sizes (n_eff), with membership of the primary, less "
     "restrictive and stricter sets (Supplementary Methods S1.7; Supplementary Table S3)."),
    ("Sensitivity (Table S12)", "Supplementary Table S12 at full precision: infections averted by halving AHS and by "
     "stigma-resilient services, and their paired difference, for each specification (Supplementary Methods S6)."),
]


def main() -> None:
    state = pd.read_csv(SUPPLEMENT / "tableS_state_effects.csv")
    state["feedback"] = state["feedback"].map(FEEDBACK_LABEL)
    for c in ("ahs_2024_observed", "ahs_2036_median", "ahs_2036_low", "ahs_2036_high"):
        if state[c].max() <= 1:
            state[c] = 100 * state[c]
    state = state[list(STATE_COLUMNS)].rename(columns=STATE_COLUMNS)
    screen = pd.read_csv(SCREEN)[list(SCREEN_COLUMNS)].rename(columns=SCREEN_COLUMNS)
    paired = pd.read_csv(SUPPLEMENT / "tableS12_sensitivity_paired.csv")[list(PAIRED_COLUMNS)].rename(columns=PAIRED_COLUMNS)
    out = SUPPLEMENT / "Supplementary_Data.xlsx"
    with pd.ExcelWriter(out) as xl:
        pd.DataFrame(README, columns=["Sheet", "Contents"]).to_excel(xl, sheet_name="README", index=False)
        state.round(3).to_excel(xl, sheet_name="State results", index=False)
        screen.round(1).to_excel(xl, sheet_name="State screen", index=False)
        paired.round(3).to_excel(xl, sheet_name="Sensitivity (Table S12)", index=False)
    print(f"wrote {out}: {len(state)} state rows, {len(screen)} screened states, {len(paired)} specifications")


if __name__ == "__main__":
    main()
