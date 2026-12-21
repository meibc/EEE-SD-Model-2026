"""Model specifications: the primary model at each PrEP -> AHS feedback value, and the sensitivity analyses.

The model itself (PrEP mixture, logistic diffusion toward each state's ceiling, feedback outside J) is described
in pipeline/dynamic_fit.py. "Primary" is the paper's model.
Keys:
    feedback           PrEP -> AHS feedback b (every specification): at each two-year step AHS (centred logit)
                       moves by b x the centred logit of population PrEP use in the previous step
    shrinkage_off      geographic shrinkage weights set to 0 (config/shrinkage.py)
    persistence_shift  persistence regularization centers shifted (every measure with one), capped at PERSISTENCE_CAP
    evidence           "all_years": AHS-PrEP prevalence ratio from all AMIS cycles (both AHS wordings)
    drift_scale        equilibrium scale of the drift regularization (default DRIFT_EQUILIBRIUM_SCALE)
    drift_selective    drift only for AHS and condomless sex, scale SELECTIVE_DRIFT_TAU (the earlier specification)

Drift: every measure except PrEP has a zero-centred drift c. With persistence phi, a drift c alone moves the
measure's long-run level by c / (1 - phi) on the logit scale, so its regularization scale is set from how far that
level may plausibly move: tau_c = (1 - phi_target) x drift_scale, with phi_target the measure's persistence
regularization centre (after any persistence_shift). PrEP's drift is its diffusion growth rate, not regularized.
"""

PERSISTENCE_CAP = 0.98
DRIFT_EQUILIBRIUM_SCALE = 0.70           # logit; one scale of long-run departure from the state's 2018-2024 level.
                                         # At persistence 0.5 this gives 0.35, the earlier scale for AHS and condomless sex
SELECTIVE_DRIFT_TAU = {"stigma_ahs": 0.35, "risk_behavior": 0.35}

SPECIFICATIONS = {
    # Primary model, one fit per feedback value (results/03_fits/primary). The values come from profiling b on the
    # observed trends (scripts/3_model/06_profile_feedback.py, 60 bootstrap replicates; each replicate's best b is
    # the grid value with the lowest summed loss): with wording-adjusted AHS the median best b is +0.15 (2.5th-97.5th
    # percentiles -0.075 to +0.30); with unadjusted AHS, +0.45 (+0.225 to +0.60). Main set: -0.075 (the lower end of
    # the best-fitting range), 0 (no feedback, the reference) and +0.15 (the median best-fitting value).
    # Sensitivity: +0.30 (the upper end) and unadjusted_fb_pos45 below.
    "primary_fb_neg075": {"feedback": -0.075},
    "primary_fb_0": {"feedback": 0.0},
    "primary_fb_pos15": {"feedback": 0.15},
    "primary_fb_pos30": {"feedback": 0.30},
    # No AHS wording adjustment: fitted on the unadjusted inputs (run_pipeline.sh, --input-draws) at their
    # median best-fitting feedback (+0.45), with the prevalence ratio from all cycles
    "unadjusted_fb_pos45": {"feedback": 0.45, "evidence": "all_years"},
    # Sensitivity analyses: primary_fb_0 with one change (results/05_sensitivity/specifications)
    "evidence_all_years": {"feedback": 0.0, "evidence": "all_years"},
    "persistence_low": {"feedback": 0.0, "persistence_shift": -0.10},
    "persistence_high": {"feedback": 0.0, "persistence_shift": 0.10},
    "no_hierarchy": {"feedback": 0.0, "shrinkage_off": True},
    "drift_tight": {"feedback": 0.0, "drift_scale": 0.35},
    "drift_loose": {"feedback": 0.0, "drift_scale": 1.4},
    "drift_selective": {"feedback": 0.0, "drift_selective": True},
    # The same changes at feedback -0.075, for the comparison between halving AHS and stigma-resilient services
    "evidence_all_years_fb_neg075": {"feedback": -0.075, "evidence": "all_years"},
    "persistence_low_fb_neg075": {"feedback": -0.075, "persistence_shift": -0.10},
    "persistence_high_fb_neg075": {"feedback": -0.075, "persistence_shift": 0.10},
    "no_hierarchy_fb_neg075": {"feedback": -0.075, "shrinkage_off": True},
    "drift_tight_fb_neg075": {"feedback": -0.075, "drift_scale": 0.35},
    "drift_loose_fb_neg075": {"feedback": -0.075, "drift_scale": 1.4},
    "drift_selective_fb_neg075": {"feedback": -0.075, "drift_selective": True},
}
