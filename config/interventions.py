"""Scenario definitions for the paper.

Intervention codes say which measure changes and how (models/scenarios/intervention.py); scenarios combine
them. AHS targets are set relative to each draw's own 2024 (last observed) level and held there, never above
the baseline path, so their size does not depend on the projected baseline. Stigma-resilient services raise the
AHS-PrEP prevalence ratio r toward 1 (ratio_gap_closed, pipeline/projection.py). Changes start after 2026 and
reach full strength over ``--intervention-duration-steps`` two-year steps (config/projection.py: one step, so
full strength in 2028).
"""

INTERVENTION_CODEBOOK = {
    "halve_ahs_from_2024": {"var": "stigma_ahs", "delta": -0.5, "effect": "probability_relative_to_last_observed",
                            "label": "Reduce anticipated healthcare stigma to half its 2024 level"},
    "hold_ahs_at_2024": {"var": "stigma_ahs", "delta": 0.0, "effect": "probability_relative_to_last_observed",
                         "label": "Hold anticipated healthcare stigma at or below its 2024 level"},
}

SCENARIO_CODEBOOK = {
    "halve_ahs": {"intervention_codes": ["halve_ahs_from_2024"],
                  "label": "Halve anticipated healthcare stigma from its 2024 level"},
    "resilient_services": {"intervention_codes": [], "ratio_gap_closed": 0.5,
                           "label": ("Stigma-resilient services: half the PrEP gap for men with AHS closed "
                                     "(1 - r halved), AHS unchanged")},
    "ahs_no_worsening": {"intervention_codes": ["hold_ahs_at_2024"],
                         "label": "Anticipated healthcare stigma held at or below its 2024 level"},
}
PAPER_SCENARIOS = ("halve_ahs", "resilient_services", "ahs_no_worsening")

# Dose-response grid (supplement figure): AHS reduced by 10-100% of its 2024 level, or 10-100% of the PrEP gap
# for men with AHS (1 - r) closed. The 50% points match halve_ahs and resilient_services.
DOSE_LEVELS = tuple(range(10, 101, 10))
for _pct in DOSE_LEVELS:
    INTERVENTION_CODEBOOK[f"reduce_ahs_{_pct}_from_2024"] = {
        "var": "stigma_ahs", "delta": -_pct / 100, "effect": "probability_relative_to_last_observed",
        "label": f"Reduce anticipated healthcare stigma by {_pct}% of its 2024 level"}
    SCENARIO_CODEBOOK[f"dose_ahs_{_pct}"] = {
        "intervention_codes": [f"reduce_ahs_{_pct}_from_2024"],
        "label": f"Anticipated healthcare stigma reduced by {_pct}% of its 2024 level"}
    SCENARIO_CODEBOOK[f"dose_services_{_pct}"] = {
        "intervention_codes": [], "ratio_gap_closed": _pct / 100,
        "label": f"Stigma-resilient services: {_pct}% of the PrEP gap for men with AHS closed"}
DOSE_SCENARIOS = tuple(f"dose_{kind}_{p}" for kind in ("ahs", "services") for p in DOSE_LEVELS)
