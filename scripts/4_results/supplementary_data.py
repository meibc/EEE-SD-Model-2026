#!/usr/bin/env python3
"""Supplementary Data workbook: the large tables that accompany the Supplementary Methods.

Sheets: README; state results of halving AHS by feedback value (from tableS_state_effects.csv); the state
precision screen for all states with AMIS data (cited in Supplementary Methods S1.7); and
the paired sensitivity results at full precision (tableS12_sensitivity_paired.csv); plus the data sheets listed in README.
Table references point to Supplementary Methods sections, not table numbers, so renumbering does not break them. Run after
table1_fig4_ahs_reduction.py and tableS11_S12_sensitivity.py. Aggregates only; no respondent-level AMIS data.

Output: results/paper/supplement/Supplementary_Data.xlsx
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources, style  # noqa: E402

SUPPLEMENT = sources.SUPPLEMENT
SCREEN = ROOT / "results/02_inputs/state_screen/state_effective_n_screen.csv"
CDC_STOCKS = ROOT / "results/00_cdc/cdc_stocks.csv"
RAKING = ROOT / "results/01_weights/state_raking_diagnostics.csv"
INPUT_DRAWS = ROOT / "results/02_inputs/state_bootstrap/state_input_draws.csv.gz"
POINT_INPUTS = ROOT / "results/01_weights/state_model_inputs.xlsx"
CEILING = ROOT / "results/02_inputs/prep_ceiling.csv"
CEILING_DRAWS = ROOT / "results/02_inputs/prep_ceiling_draws.csv"
AHS_PREP = ROOT / "results/02_inputs/ahs_prep_evidence.csv"
REFERENCE_FIT = ROOT / "results/03_fits/primary/fits/primary_fb_0.npz"
EPI_CALIBRATION = ROOT / "results/02_inputs/epi_fit/period_fit_summary.csv"
EPI_POSTERIOR = ROOT / "results/02_inputs/epi_fit/posterior.nc"    # primary calibration (75% PrEP effectiveness)
CENSUS_DIVISIONS = {"1": "New England", "2": "Middle Atlantic", "3": "East North Central", "4": "West North Central",
                    "5": "South Atlantic", "6": "East South Central", "7": "West South Central", "8": "Mountain",
                    "9": "Pacific"}
FEEDBACK_LABEL = {-0.15: "Feedback (−0.15)", 0.0: "No feedback (0)", 0.075: "Feedback (+0.075)"}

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
    "q25_cell_neff": "25th percentile n_eff", "median_cell_neff": "Median n_eff",
    "q75_cell_neff": "75th percentile n_eff", "max_cell_neff": "Maximum n_eff",
    "primary_precision_screen": "Primary set (24 states)",
    "median55_precision_screen": "Less restrictive set (25 states)",
    "strict_precision_screen": "Stricter set (22 states)",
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
    ("State results", "Halving anticipated healthcare stigma (AHS), by state and feedback setting: infections "
     "averted 2025–2036, as a percentage of baseline and per 100,000 MSM per year; change in 2036 incidence; AHS in "
     "2023–2024 and baseline AHS in 2036. Medians and 95% intervals across 500 linked draws "
     "(Supplementary Methods S4–S5)."),
    ("State screen", "Survey precision for every state with AMIS data: complete state-period-measure cells and the "
     "distribution of cell-specific Kish effective sample sizes (n_eff), with membership of the primary, less "
     "restrictive and stricter sets (Supplementary Methods S1.7)."),
    ("Sensitivity results", "The sensitivity results table at full precision: infections averted by halving AHS and by "
     "stigma-resilient services, and their paired difference, for each specification (Supplementary Methods S6)."),
    ("PrEP counts (annual)", "Annual PrEP users among MSM (AIDSVu male PrEP users x 0.98) and the indication-based "
     "denominator (CDC AtlasPlus persons prescribed PrEP / PrEP coverage), by state, with the imputation used for "
     "missing denominators (Supplementary Methods S1.4)."),
    ("Weighting (state-period)", "State-period survey weighting: respondents, Kish effective sample size, weight "
     "coefficient of variation, share of weights capped, raking convergence, whether the PrEP margin was used, and "
     "current or past-year PrEP use unweighted, as targeted (PrEP users / indication-based denominator) and after weighting "
     "(Supplementary Methods S1.4-S1.5)."),
    ("Model inputs", "Weighted state-period estimates of the eight measures used to fit the prevention-system model "
     "(AHS wording-adjusted), for the nation, Census divisions and states: point estimate and median and 95% interval "
     "across the 500 respondent-bootstrap draws, and the share of draws in which a state value came from its "
     "division because the state estimate was unavailable (Supplementary Methods S1.6, S5.1)."),
    ("Ceilings and ratios", "By state: the PrEP ceiling (reported use plus willingness among men without AHS, AMIS "
     "2022-2024) before and after empirical-Bayes shrinkage, with its 95% interval across bootstrap replicates; and "
     "the adjusted AHS-PrEP prevalence ratio (AMIS 2017-2021) before and after shrinkage, with 95% intervals "
     "(Supplementary Methods S2.4)."),
    ("Fitted parameters", "Prevention-system model, reference specification (no feedback): estimated pathway, "
     "persistence and drift coefficients and the PrEP growth rate for the nation, Census divisions and states. "
     "Median and 95% interval across the 500 bootstrap refits, and the share of refits at zero (the bound for "
     "sign-constrained pathways). Centred-logit scale, per two-year step (Supplementary Methods S2)."),
    ("HIV calibration", "HIV incidence model calibration, all 48 calibrated states: observed CDC period means (new "
     "diagnoses, estimated incidence) against the posterior median and 90% interval of the expected period mean, "
     "relative error and coverage; primary states flagged (Supplementary Methods S3.4)."),
    ("HIV model posteriors", "HIV incidence model, primary calibration (48 states, 2,000 posterior draws): posterior "
     "median and 95% credible interval of the shared parameters (risk-behavior elasticity, negative binomial "
     "dispersion), the hierarchical parameters (Census-division means of the incidence scaling and diagnosis-rate "
     "parameters, the pooled means of the initial undiagnosed fraction and post-2020 diagnosis multiplier, and the "
     "between-state standard deviations, on the log or logit scale of the prior) and each state's parameters; "
     "primary states flagged. Between-state SDs describe dispersion across states, not posterior uncertainty; the "
     "between-state SD of the undiagnosed fraction was fixed (Supplementary Methods S3.3)."),
]


def q(x, axis=None) -> tuple:
    return tuple(np.nanquantile(x, [0.5, 0.025, 0.975], axis=axis))


def prep_counts() -> pd.DataFrame:
    """Annual PrEP users (MSM) and indication-based denominators by state."""
    c = pd.read_csv(CDC_STOCKS)
    c = c[c["Indicator"].isin(["PrEP", "PrEP Eligible"])]
    wide = c.pivot_table(index=["St_Abbr", "Year"], columns="Indicator", values="Cases", aggfunc="first")
    method = c[c["Indicator"] == "PrEP Eligible"].set_index(["St_Abbr", "Year"])["imputation_method"]
    out = wide.join(method.rename("Denominator imputation")).reset_index()
    return out.rename(columns={"St_Abbr": "State", "PrEP": "PrEP users (MSM)",
                               "PrEP Eligible": "Indication-based denominator"})


def weighting() -> pd.DataFrame:
    r = pd.read_csv(RAKING)
    for col in ["unweighted_prep", "target_prep", "weighted_prep"]:
        r[col] = 100 * r[col]
    return r.rename(columns={
        "state_calc": "State", "year_group": "Period", "n": "Respondents", "n_eff": "Kish effective sample size",
        "weight_cv": "Weight coefficient of variation", "share_capped": "Share of weights capped",
        "rake_converged": "Raking converged", "prep_margin": "PrEP margin used",
        "unweighted_prep": "PrEP use, unweighted (%)", "target_prep": "PrEP target (%)",
        "weighted_prep": "PrEP use, weighted (%)"})


def model_inputs() -> pd.DataFrame:
    d = pd.read_csv(INPUT_DRAWS)
    g = d.groupby(["unit", "geography_type", "year_group", "variable"])
    out = g["model_draw"].quantile([0.5, 0.025, 0.975]).unstack()
    out.columns = ["Median (%)", "2.5th percentile (%)", "97.5th percentile (%)"]
    out = 100 * out
    out["Share of draws from division"] = g["value_source"].apply(lambda v: float((v == "division_fallback").mean()))
    out = out.reset_index()
    point = pd.read_excel(POINT_INPUTS, sheet_name="trends")
    year_group = {2018: "2017-2018", 2020: "2019-2020", 2022: "2021-2022", 2024: "2023-2024"}
    point = point.assign(year_group=point["Year"].map(year_group), point=100 * point["Value"])
    out = out.merge(point[["Geography", "year_group", "Indicator", "point"]], how="left",
                    left_on=["unit", "year_group", "variable"], right_on=["Geography", "year_group", "Indicator"])
    out["variable"] = out["variable"].map(style.MEASURE_LABELS)
    out = out.rename(columns={"unit": "Unit", "geography_type": "Level", "year_group": "Period",
                              "variable": "Measure", "point": "Point estimate (%)"})
    return out[["Unit", "Level", "Period", "Measure", "Point estimate (%)", "Median (%)", "2.5th percentile (%)",
                "97.5th percentile (%)", "Share of draws from division"]]


def ceilings_and_ratios() -> pd.DataFrame:
    c = pd.read_csv(CEILING)
    c = c[c["unit_kind"] == "state"]
    draws = pd.read_csv(CEILING_DRAWS)
    draws = draws[draws["draw"] > 0].groupby("unit_id")["ceiling"].quantile([0.025, 0.975]).unstack()
    draws.columns = ["Ceiling, 2.5th percentile", "Ceiling, 97.5th percentile"]
    c = c.set_index("unit_id").join(draws)
    c = c.rename(columns={"ceiling_raw": "Ceiling, unpooled", "ceiling": "Ceiling, after shrinkage",
                          "n_eff": "Ceiling effective sample size", "shrinkage": "Ceiling shrinkage weight"})
    c = c[["Ceiling, unpooled", "Ceiling, after shrinkage", "Ceiling, 2.5th percentile", "Ceiling, 97.5th percentile",
           "Ceiling effective sample size", "Ceiling shrinkage weight"]]
    a = pd.read_csv(AHS_PREP).set_index("state")
    z = 1.959964
    a["pooled_low"], a["pooled_high"] = (np.exp(a["log_apr_pooled"] - z * a["se_pooled"]),
                                         np.exp(a["log_apr_pooled"] + z * a["se_pooled"]))
    a = a.rename(columns={"n": "Prevalence ratio: respondents", "n_ahs": "Prevalence ratio: respondents with AHS",
                          "apr": "Prevalence ratio, unpooled", "apr_low": "Unpooled, 2.5th percentile",
                          "apr_high": "Unpooled, 97.5th percentile", "apr_pooled": "Prevalence ratio, after shrinkage",
                          "pooled_low": "After shrinkage, 2.5th percentile",
                          "pooled_high": "After shrinkage, 97.5th percentile"})
    a = a[["Prevalence ratio: respondents", "Prevalence ratio: respondents with AHS", "Prevalence ratio, unpooled",
           "Unpooled, 2.5th percentile", "Unpooled, 97.5th percentile", "Prevalence ratio, after shrinkage",
           "After shrinkage, 2.5th percentile", "After shrinkage, 97.5th percentile"]]
    out = c.join(a, how="outer").rename_axis("State").reset_index()
    out["State"] = out["State"].replace({"POOLED": "Random-effects mean (pooled)"})
    return out


def fitted_parameters() -> pd.DataFrame:
    from config.dynamic import DynamicConfig
    from pipeline.dynamic_fit import model_structure
    f = np.load(REFERENCE_FIT, allow_pickle=True)
    v = [str(x) for x in f["v_names"]]
    M, fixed = model_structure(DynamicConfig(), v)
    ok = f["success_stack"]                                            # draw x unit
    J = np.where(ok[:, :, None, None], f["J"], np.nan)
    drift = np.where(ok[:, :, None], f["drift"], np.nan)
    prep = v.index("prep_used")
    label = style.MEASURE_LABELS
    rows = []
    for k, unit in enumerate(f["unit_ids"]):
        for i in range(len(v)):                                        # i: target, j: source
            for j in range(len(v)):
                if not M[i, j] or not np.isnan(fixed[i, j]):
                    continue
                x = J[:, k, i, j]
                kind = "Persistence" if i == j else "Pathway"
                name = label[v[i]] if i == j else f"{label[v[j]]} → {label[v[i]]}"
                rows.append((str(unit), kind, name, *q(x), float(np.nanmean(np.abs(x) < 1e-6))))
            x = drift[:, k, i]
            if i == prep:
                rows.append((str(unit), "PrEP growth rate", label[v[i]], *q(x), np.nan))
            elif not np.allclose(np.nan_to_num(x), 0):
                rows.append((str(unit), "Drift", label[v[i]], *q(x), np.nan))
    return pd.DataFrame(rows, columns=["Unit", "Parameter type", "Parameter", "Median", "2.5th percentile",
                                       "97.5th percentile", "Share of refits at zero"])


def hiv_calibration(primary: set) -> pd.DataFrame:
    e = pd.read_csv(EPI_CALIBRATION).dropna(subset=["observed"])      # incidence has no target after 2022
    e["Primary state"] = e["state"].isin(primary)
    return e.rename(columns={"state": "State", "outcome": "Outcome", "period": "Period",
                             "observed": "Observed period mean", "posterior_p05": "Posterior 5th percentile",
                             "posterior_median": "Posterior median", "posterior_p95": "Posterior 95th percentile",
                             "relative_error_median": "Relative error of median",
                             "covered_90pct": "Observed within 90% interval"})


def posterior_parameters(primary: set) -> pd.DataFrame:
    """Posterior median and 95% credible interval of the HIV incidence model parameters (pipeline/epi_fit.py)."""
    import xarray as xr
    from core.transforms import inverse_logit
    from pipeline.epi_fit import RHO_LOGIT_SD
    post = xr.open_dataset(EPI_POSTERIOR, group="posterior")
    flat = lambda v: post[v].stack(sample=("chain", "draw")).transpose(..., "sample").values
    rows = []
    def add(level, unit, name, symbol, scale, x):
        rows.append((level, unit, name, symbol, scale, *q(x)))
    add("Shared", "All states", "Risk-behavior elasticity", "α", "Natural", flat("alpha_global"))
    add("Shared", "All states", "Negative binomial dispersion (incidence likelihood)", "ϕ", "Natural", flat("phi_inc"))
    for k, d in enumerate(post["division"].values):
        div = CENSUS_DIVISIONS.get(str(d), str(d))
        add("Census division", div, "Incidence scaling parameter, division mean", "exp(μβ,d)", "Natural",
            np.exp(flat("mu_beta_div")[k]))
        add("Census division", div, "Diagnosis-rate parameter, division mean", "exp(μκ,d)", "Natural",
            np.exp(flat("mu_log_kappa_div")[k]))
    add("Pooled", "All states", "Initial undiagnosed fraction, pooled mean", "logit⁻¹(μρ)", "Natural",
        inverse_logit(flat("mu_logit_rho")))
    add("Pooled", "All states", "Post-2020 diagnosis multiplier, pooled mean", "exp(μm)", "Natural",
        np.exp(flat("mu_log_post")))
    add("Between-state SD", "All states", "Incidence scaling parameter", "σβ", "Log", flat("sigma_beta"))
    add("Between-state SD", "All states", "Diagnosis-rate parameter", "σκ", "Log", flat("sigma_log_kappa"))
    add("Between-state SD", "All states", "Post-2020 diagnosis multiplier", "σm", "Log", flat("sigma_log_post"))
    rows.append(("Between-state SD", "All states", "Initial undiagnosed fraction (fixed)", "σρ", "Logit",
                 RHO_LOGIT_SD, np.nan, np.nan))
    states = [str(g) for g in post["state"].values]
    for var, name, symbol in (("beta_inc", "Incidence scaling parameter", "βg"),
                              ("kappa", "Diagnosis-rate parameter", "κg"),
                              ("rho", "Initial undiagnosed fraction", "ρg"),
                              ("post_multiplier", "Post-2020 diagnosis multiplier", "mg")):
        x = flat(var)
        for k, g in enumerate(states):
            add("State", g, name, symbol, "Natural", x[k])
    out = pd.DataFrame(rows, columns=["Level", "Unit", "Parameter", "Symbol", "Scale", "Posterior median",
                                      "2.5th percentile", "97.5th percentile"])
    out["Primary state"] = [bool(u in primary) if lv == "State" else None for lv, u in zip(out["Level"], out["Unit"])]
    return out


def main() -> None:
    state = pd.read_csv(SUPPLEMENT / "tableS_state_effects.csv")
    state["feedback"] = state["feedback"].map(FEEDBACK_LABEL)          # AHS columns are already percent
    state = state[list(STATE_COLUMNS)].rename(columns=STATE_COLUMNS)
    screen = pd.read_csv(SCREEN)[list(SCREEN_COLUMNS)].rename(columns=SCREEN_COLUMNS)
    paired = pd.read_csv(SUPPLEMENT / "tableS12_sensitivity_paired.csv")
    paired = paired[list(PAIRED_COLUMNS)].rename(columns=PAIRED_COLUMNS)
    out = SUPPLEMENT / "Supplementary_Data.xlsx"
    with pd.ExcelWriter(out) as xl:
        pd.DataFrame(README, columns=["Sheet", "Contents"]).to_excel(xl, sheet_name="README", index=False)
        state.round(3).to_excel(xl, sheet_name="State results", index=False)
        screen.round(1).to_excel(xl, sheet_name="State screen", index=False)
        paired.round(3).to_excel(xl, sheet_name="Sensitivity results", index=False)
        extra = {"PrEP counts (annual)": prep_counts(), "Weighting (state-period)": weighting(),
                 "Model inputs": model_inputs(), "Ceilings and ratios": ceilings_and_ratios(),
                 "Fitted parameters": fitted_parameters(),
                 "HIV calibration": hiv_calibration(set(np.load(REFERENCE_FIT)["selected_states"])),
                 "HIV model posteriors": posterior_parameters(set(np.load(REFERENCE_FIT)["selected_states"]))}
        for name, table in extra.items():
            table.round(4).to_excel(xl, sheet_name=name, index=False)
    print(f"wrote {out}: {len(state)} state rows, {len(screen)} screened states, {len(paired)} specifications; "
          + ", ".join(f"{k} {len(t)} rows" for k, t in extra.items()))


if __name__ == "__main__":
    main()
