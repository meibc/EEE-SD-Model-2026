#!/usr/bin/env python3
"""Results, section 4: sensitivity of the effect of halving anticipated healthcare stigma (AHS) (Tables S11, S12).

One row per analysis, pooled over the primary states: infections averted 2025-2036 and the change in 2036
incidence (median and 95% interval), with the assumption changed, why it was tested and how to read it.
Analyses: the reference (no PrEP -> AHS feedback) and the two other main feedback values (as in Table 1); the
supplement feedback values (+0.15, the upper end of the range consistent with the wording-adjusted trends, and
+0.375 with AHS not adjusted for the 2022 item change, fitted on the unadjusted inputs); and, each on the
reference, AHS not adjusted for the 2022 item change (unadjusted inputs only), the prevalence ratio from all AMIS cycles, the prevalence ratio attenuated 25% and 50% toward the null
(log scale), no geographic shrinkage, tighter and looser drift regularization (config/specifications.py), and a
wider prior on the risk-behavior elasticity alpha and full protection from reported PrEP use (effectiveness 1
instead of 0.75) in the HIV incidence model.

Also the paired sensitivity table (Table S12, tableS12_sensitivity_paired.csv): for every specification, infections averted
by halving AHS and by stigma-resilient services and their paired difference within each draw.

Outputs: results/paper/supplement/tableS11_sensitivity.csv, tableS12_sensitivity_paired.csv
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources  # noqa: E402
from reporting.summaries import averted_by_draw, interval, pooled_effect  # noqa: E402

SUPPLEMENT = sources.SUPPLEMENT
SENS = sources.SENSITIVITY / "scenarios"
ANALYSES = [
    ("Reference: no PrEP→AHS feedback", "Feedback b = 0", "Reference", sources.FEEDBACK["0"],
     "Reference estimate."),
    ("Feedback −0.15 (affirming care)", "PrEP contact lowers AHS (b = −0.15)",
     "Lower edge of the feedback values consistent with the wording-adjusted trends", sources.FEEDBACK["neg15"],
     "Effect if PrEP care is affirming; AHS falls without intervention, so halving removes fewer points."),
    ("Feedback +0.075 (best fit)", "PrEP use raises AHS (b = +0.075)",
     "Best fit to the wording-adjusted trends", sources.FEEDBACK["pos075"],
     "Effect if AHS keeps rising with PrEP use; halving removes more points."),
    ("Feedback +0.15", "b = +0.15", "Upper end of the feedback values consistent with the wording-adjusted trends",
     sources.FEEDBACK_UPPER, "Strong feedback: AHS rises steeply without intervention."),
    ("AHS not adjusted for the 2022 item change", "Measured AHS used throughout, its best-fitting feedback "
     "(b = +0.375) and the prevalence ratio from all AMIS cycles",
     "Unchanged items suggest part of the 2022 rise was real", sources.UNADJUSTED_WORDING,
     "Effect if the 2022 rise in AHS is real rather than a wording artifact."),
    ("AHS not adjusted, no feedback", "Measured AHS used throughout; no feedback and the 2017-2021 prevalence ratio, "
     "as in the reference", "Separates the wording adjustment from the feedback and prevalence-ratio changes above",
     sources.UNADJUSTED_NO_FEEDBACK, "Effect of the wording adjustment alone."),
    ("Prevalence ratio from all AMIS cycles", "AHS-PrEP prevalence ratio from 2017-2024 (both AHS wordings) "
     "instead of 2017-2021; no feedback", "The 2022 item change weakened the AHS-PrEP association",
     SENS / "evidence_all_years", "Effect if the association measured under both wordings applies."),
    ("Prevalence ratio attenuated 25%", "Log AHS-PrEP prevalence ratio moved 25% toward the null; no feedback",
     "The ratio is a cross-sectional association treated as causal", SENS / "ratio_attenuated_25",
     "Effect if a quarter of the association is confounding."),
    ("Prevalence ratio attenuated 50%", "Log AHS-PrEP prevalence ratio moved 50% toward the null; no feedback",
     "The ratio is a cross-sectional association treated as causal", SENS / "ratio_attenuated_50",
     "Effect if half of the association is confounding."),
    ("No geographic shrinkage", "States fitted without shrinkage toward their division; no feedback",
     "Each state has three transitions; shrinkage borrows strength from its division", SENS / "no_hierarchy",
     "Effect from each state's own data alone."),
    ("Tighter drift regularization", "Drift scale 0.35 logit of long-run shift instead of 0.70; no feedback",
     "Drift absorbs change not explained by the pathways; its scale is a regularization choice",
     SENS / "drift_tight", "Less room for change outside the pathways."),
    ("Looser drift regularization", "Drift scale 1.4 logit of long-run shift instead of 0.70; no feedback",
     "Drift absorbs change not explained by the pathways; its scale is a regularization choice",
     SENS / "drift_loose", "More room for change outside the pathways."),
    ("Wider prior on alpha", "HIV incidence model: alpha bounded in (0, 1) instead of (0, 0.30), prior SD 1 instead "
     "of 0.35 on logit(alpha / bound); no feedback", "The posterior of alpha stays close to its prior",
     SENS / "alpha_wide", "Effect if risk behavior moves incidence more (or less) than the prior allows."),
    ("Full PrEP protection", "HIV incidence model: reported PrEP use fully protective (effectiveness 1 instead of "
     "0.75); no feedback", "The primary analysis assumes 75% average effectiveness of reported PrEP use",
     SENS / "prep_full_protection", "Effect if every reported PrEP user is protected."),
]

# Paired sensitivity table: (specification, feedback label, scenario directory)
PAIRED = [
    ("Main", "−0.15", sources.FEEDBACK["neg15"]),
    ("Main", "0", sources.FEEDBACK["0"]),
    ("Main", "+0.075", sources.FEEDBACK["pos075"]),
    ("Stronger feedback", "+0.15", sources.FEEDBACK_UPPER),
    ("Unadjusted AHS", "+0.375", sources.UNADJUSTED_WORDING),
    ("Unadjusted AHS, no feedback", "0", sources.UNADJUSTED_NO_FEEDBACK),
    ("All-cycle prevalence ratio", "0", SENS / "evidence_all_years"),
    ("Prevalence ratio attenuated 25%", "0", SENS / "ratio_attenuated_25"),
    ("Prevalence ratio attenuated 50%", "0", SENS / "ratio_attenuated_50"),
    ("No geographic shrinkage", "0", SENS / "no_hierarchy"),
    ("Tighter drift regularization", "0", SENS / "drift_tight"),
    ("Looser drift regularization", "0", SENS / "drift_loose"),
    ("Wider prior on alpha", "0", SENS / "alpha_wide"),
    ("Full PrEP protection", "0", SENS / "prep_full_protection"),
]


def paired_table() -> pd.DataFrame:
    rows = []
    for name, feedback, path in PAIRED:
        a = averted_by_draw(path).unstack("scenario")     # draw x scenario
        row = {"specification": name, "feedback": feedback}
        for key, values in {"halve": a["halve_ahs"], "services": a["resilient_services"],
                            "difference": a["halve_ahs"] - a["resilient_services"]}.items():
            q = interval(values)
            row.update({f"{key}_median": q["median"], f"{key}_low": q["low"], f"{key}_high": q["high"]})
        row["share_halving_higher"] = float((a["halve_ahs"] > a["resilient_services"]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, changed, why, path, reading in ANALYSES:
        e = pooled_effect(path, "halve_ahs")
        rows.append({"analysis": name, "assumption_changed": changed, "why_tested": why,
                     "averted": e["averted_median"], "averted_low": e["averted_low"], "averted_high": e["averted_high"],
                     "averted_pct": e["averted_pct_median"], "incidence_pct": e["incidence_pct_median"],
                     "incidence_pct_low": e["incidence_pct_low"], "incidence_pct_high": e["incidence_pct_high"],
                     "interpretation": reading})
    table = pd.DataFrame(rows)
    table.to_csv(SUPPLEMENT / "tableS11_sensitivity.csv", index=False)
    print(table[["analysis", "averted", "averted_low", "averted_high", "averted_pct", "incidence_pct",
                 "incidence_pct_low", "incidence_pct_high"]].round(1).to_string(index=False))
    paired = paired_table()
    paired.to_csv(SUPPLEMENT / "tableS12_sensitivity_paired.csv", index=False)
    print(paired.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
