"""Model specifications: the primary model at each PrEP -> AHS feedback value, and the sensitivity analyses.

The model itself (PrEP mixture, logistic diffusion toward each state's ceiling, feedback outside J) is described
in pipeline/dynamic_fit.py. "Primary" is the paper's model.
Keys:
    feedback           PrEP -> AHS feedback b (every specification): at each two-year step AHS (centred logit)
                       moves by b x the centred logit of population PrEP use in the previous step
    shrinkage_off      geographic shrinkage weights set to 0 (config/shrinkage.py)
    evidence           "all_years": AHS-PrEP prevalence ratio from all AMIS cycles (both AHS wordings)
    ratio_attenuation  share by which the log AHS-PrEP prevalence ratio is moved toward the null (r -> r^(1 - a)),
                       a bias analysis for treating the cross-sectional association as causal
    drift_scale        equilibrium scale of the drift regularization (default DRIFT_EQUILIBRIUM_SCALE)

Drift: every measure except PrEP has a zero-centred drift c. With persistence phi, a drift c alone moves the
measure's long-run level by c / (1 - phi) on the logit scale, so its regularization scale is set from how far that
level may plausibly move: tau_c = (1 - phi_target) x drift_scale, with phi_target the measure's persistence
regularization centre. PrEP's drift is its diffusion growth rate, not regularized.
"""

DRIFT_EQUILIBRIUM_SCALE = 0.70           # logit; one scale of long-run departure from the state's 2018-2024 level.

SPECIFICATIONS = {
    # Primary model, one fit per feedback value (results/03_fits/primary). The values come from profiling b on the
    # observed trends (scripts/3_model/06_profile_feedback.py, 60 bootstrap replicates; each replicate's best b is
    # the grid value with the lowest summed loss): with wording-adjusted AHS the median best b is +0.075 (2.5th-97.5th
    # percentiles -0.15 to +0.15); with unadjusted AHS, +0.375 (+0.15 to +0.45). Main set: -0.15 (the lower end of
    # the best-fitting range), 0 (no feedback, the reference) and +0.075 (the median best-fitting value).
    # Sensitivity: +0.15 (the upper end) and unadjusted_fb_pos375 below.
    "primary_fb_neg15": {"feedback": -0.15},
    "primary_fb_0": {"feedback": 0.0},
    "primary_fb_pos075": {"feedback": 0.075},
    "primary_fb_pos15": {"feedback": 0.15},
    # No AHS wording adjustment: fitted on the unadjusted inputs (run_pipeline.sh, --input-draws) at their
    # median best-fitting feedback (+0.375), with the prevalence ratio from all cycles
    "unadjusted_fb_pos375": {"feedback": 0.375, "evidence": "all_years"},
    # Unadjusted inputs with everything else as in primary_fb_0 (no feedback, 2017-2021 prevalence ratio): isolates
    # the wording adjustment from the feedback and prevalence-ratio changes in unadjusted_fb_pos375
    "unadjusted_fb_0": {"feedback": 0.0},
    # Sensitivity analyses: primary_fb_0 with one change (results/05_sensitivity/specifications). The HIV incidence
    # model sensitivity (alpha_wide: wider prior on alpha) reuses the primary_fb_0 fit (run_pipeline.sh).
    "evidence_all_years": {"feedback": 0.0, "evidence": "all_years"},
    "no_hierarchy": {"feedback": 0.0, "shrinkage_off": True},
    "drift_tight": {"feedback": 0.0, "drift_scale": 0.35},
    "drift_loose": {"feedback": 0.0, "drift_scale": 1.4},
    "ratio_attenuated_25": {"feedback": 0.0, "ratio_attenuation": 0.25},
    "ratio_attenuated_50": {"feedback": 0.0, "ratio_attenuation": 0.50},
}
