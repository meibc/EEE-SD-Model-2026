#!/usr/bin/env python3
"""Results, section 4: sensitivity of the effect of halving anticipated healthcare stigma (AHS).

One row per analysis, pooled over the primary states: infections averted 2025-2036 and the change in 2036
incidence (median and 95% interval), with the assumption changed, why it was tested and how to read it.
Analyses: the reference (no PrEP -> AHS feedback) and the two other main feedback values (as in Table 1); the
supplement feedback values (+0.30, the upper end of the range consistent with the wording-adjusted trends, and
+0.45 with AHS not adjusted for the 2022 item change, fitted on the unadjusted inputs); and, each on the
reference, the prevalence ratio from all AMIS cycles, lower and higher persistence priors, no geographic
shrinkage, tighter and looser drift regularization and drift for AHS and condomless sex only
(config/specifications.py).

Also the paired sensitivity table (tableS12_sensitivity_paired.csv): for every specification, including the
repeats at feedback -0.075, infections averted by halving AHS and by stigma-resilient services and their paired
difference within each draw.

Outputs: results/paper/supplement/tableS_sensitivity.csv, tableS12_sensitivity_paired.csv
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources  # noqa: E402
from reporting.summaries import END_YEAR, epi_draws, interval, pooled_effect, primary_states  # noqa: E402

SUPPLEMENT = sources.SUPPLEMENT
SENS = sources.SENSITIVITY / "scenarios"
ANALYSES = [
    ("Reference: no PrEP→AHS feedback", "Feedback b = 0", "Reference", sources.FEEDBACK["0"],
     "Reference estimate."),
    ("Feedback −0.075 (affirming care)", "PrEP contact lowers AHS (b = −0.075)",
     "Lower edge of the feedback values consistent with the wording-adjusted trends", sources.FEEDBACK["neg075"],
     "Effect if PrEP care is affirming; AHS falls without intervention, so halving removes fewer points."),
    ("Feedback +0.15 (best fit)", "PrEP use raises AHS (b = +0.15)",
     "Best fit to the wording-adjusted trends", sources.FEEDBACK["pos15"],
     "Effect if AHS keeps rising with PrEP use; halving removes more points."),
    ("Feedback +0.30", "b = +0.30", "Upper end of the feedback values consistent with the wording-adjusted trends",
     sources.FEEDBACK_POS30, "Strong feedback: AHS rises steeply without intervention."),
    ("AHS not adjusted for the 2022 item change", "Measured AHS used throughout, its best-fitting feedback "
     "(b = +0.45) and the prevalence ratio from all AMIS cycles",
     "Unchanged items suggest part of the 2022 rise was real", sources.UNADJUSTED_WORDING,
     "Effect if the 2022 rise in AHS is real rather than a wording artifact."),
    ("Prevalence ratio from all AMIS cycles", "AHS-PrEP prevalence ratio from 2017-2024 (both AHS wordings) "
     "instead of 2017-2021; no feedback", "The 2022 item change weakened the AHS-PrEP association",
     SENS / "evidence_all_years", "Effect if the association measured under both wordings applies."),
    ("Lower persistence", "Persistence priors 0.10 lower; no feedback",
     "Persistence of AHS, testing, risk and disclosure is set by its prior", SENS / "persistence_low",
     "Faster return toward each state's usual levels."),
    ("Higher persistence", "Persistence priors 0.10 higher; no feedback",
     "Persistence of AHS, testing, risk and disclosure is set by its prior", SENS / "persistence_high",
     "Slower return toward each state's usual levels."),
    ("No geographic shrinkage", "States fitted without shrinkage toward their division; no feedback",
     "Each state has three transitions; shrinkage borrows strength from its division", SENS / "no_hierarchy",
     "Effect from each state's own data alone."),
    ("Tighter drift regularization", "Drift scale 0.35 logit of long-run shift instead of 0.70; no feedback",
     "Drift absorbs change not explained by the pathways; its scale is a regularization choice",
     SENS / "drift_tight", "Less room for change outside the pathways."),
    ("Looser drift regularization", "Drift scale 1.4 logit of long-run shift instead of 0.70; no feedback",
     "Drift absorbs change not explained by the pathways; its scale is a regularization choice",
     SENS / "drift_loose", "More room for change outside the pathways."),
    ("Drift for AHS and condomless sex only", "Earlier specification: drift only for AHS and condomless sex "
     "(scale 0.35 each); no feedback", "Which measures may change outside the pathways is a structural choice",
     SENS / "drift_selective", "Other measures change only through the pathways and persistence."),
]

# Paired sensitivity table: (specification, feedback label, scenario directory)
PAIRED = [
    ("Main", "−0.075", sources.FEEDBACK["neg075"]),
    ("Main", "0", sources.FEEDBACK["0"]),
    ("Main", "+0.15", sources.FEEDBACK["pos15"]),
    ("Stronger feedback", "+0.30", sources.FEEDBACK_POS30),
    ("Unadjusted AHS", "+0.45", sources.UNADJUSTED_WORDING),
    ("All-cycle prevalence ratio", "0", SENS / "evidence_all_years"),
    ("All-cycle prevalence ratio", "−0.075", SENS / "evidence_all_years_fb_neg075"),
    ("Lower persistence", "0", SENS / "persistence_low"),
    ("Lower persistence", "−0.075", SENS / "persistence_low_fb_neg075"),
    ("Higher persistence", "0", SENS / "persistence_high"),
    ("Higher persistence", "−0.075", SENS / "persistence_high_fb_neg075"),
    ("No geographic shrinkage", "0", SENS / "no_hierarchy"),
    ("No geographic shrinkage", "−0.075", SENS / "no_hierarchy_fb_neg075"),
    ("Tighter drift regularization", "0", SENS / "drift_tight"),
    ("Tighter drift regularization", "−0.075", SENS / "drift_tight_fb_neg075"),
    ("Looser drift regularization", "0", SENS / "drift_loose"),
    ("Looser drift regularization", "−0.075", SENS / "drift_loose_fb_neg075"),
    ("Drift for AHS and condomless sex only", "0", SENS / "drift_selective"),
    ("Drift for AHS and condomless sex only", "−0.075", SENS / "drift_selective_fb_neg075"),
]


def averted_by_draw(scenario_dir: Path) -> pd.DataFrame:
    """Infections averted 2025-2036 summed over the primary states, per draw (rows) and scenario (columns)."""
    d = epi_draws(scenario_dir)
    d = d[d["variable"].eq("incidence_cumulative") & d["unit_id"].isin(primary_states())]
    d = d[d["year"].eq(END_YEAR)]
    t = d.groupby(["scenario", "draw"])[["baseline", "scenario_value"]].sum()
    return (t["baseline"] - t["scenario_value"]).unstack("scenario")


def paired_table() -> pd.DataFrame:
    rows = []
    for name, feedback, path in PAIRED:
        a = averted_by_draw(path)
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
    table.to_csv(SUPPLEMENT / "tableS_sensitivity.csv", index=False)
    print(table[["analysis", "averted", "averted_low", "averted_high", "averted_pct", "incidence_pct",
                 "incidence_pct_low", "incidence_pct_high"]].round(1).to_string(index=False))
    paired = paired_table()
    paired.to_csv(SUPPLEMENT / "tableS12_sensitivity_paired.csv", index=False)
    print(paired.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
