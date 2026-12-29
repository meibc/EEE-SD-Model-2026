"""Research bundle: the epidemiological bundle joined to a dynamic-model fit.

The bundle (read by ``artifacts.standardized_runtime``) carries, for the fitted
states only: the HIV incidence model posterior and CDC inputs (the base bundle,
pipeline/epi_fit.py); for each draw, the fitted transition matrices, drifts, state
anchors (mean logit per measure) and AHS-PrEP prevalence ratio (scripts/2_evidence/01);
the PrEP feedback b and each state's PrEP ceiling; and the observed point estimates and
each draw's own observed inputs (both from the model-input file, scripts/3_model/01).

Key names (``sem_*``, ``cdc_*``, ``sem_fit_J_last``) are the dashboard's standardized schema
(EEE-Model-Dashboard-Integration) and are kept as they are.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from data.state_inputs import StateInputs

# Base-bundle (pipeline/epi_fit.py) fields, by where their state axis is.
GEO_AXIS0 = {"geo_ids", "cdc_raw", "cdc_raw_native", "cdc_kappa_prep", "cdc_risk0"}
GEO_AXIS1 = {"cdc_beta", "cdc_alpha", "cdc_kdx", "cdc_U0", "cdc_post_multiplier"}
GLOBAL_KEYS = {"schema_version", "model_years", "cdc_native_years", "cdc_raw_names"}


def build_research_bundle(base_path: Path, fit_path: Path, output_path: Path, input_draws_path: Path,
                          require_success: bool = True) -> dict:
    """Subset the base bundle to the fitted states, attach the fit, and write it.

    Returns a manifest (states, draws and SHA-256 of the inputs and output), also written next to
    the bundle as JSON.
    """
    with np.load(base_path) as d:
        arrays = {k: d[k] for k in d.files}
    with np.load(fit_path) as d:
        fit = {k: d[k] for k in d.files}
    states = fit["selected_states"].astype(str).tolist()
    geos = arrays["geo_ids"].astype(str).tolist()
    units = fit["unit_ids"].astype(str).tolist()
    v_names = fit["v_names"].astype(str).tolist()
    inputs = StateInputs.load(input_draws_path)
    if inputs.v_names != v_names or not np.array_equal(inputs.years, fit["years"]):
        raise ValueError("Input-draw variables/years do not match the fit")
    if len(states) != len(set(states)):
        raise ValueError("Duplicate selected states")
    unknown = set(arrays) - GEO_AXIS0 - GEO_AXIS1 - GLOBAL_KEYS
    if unknown:
        raise ValueError(f"Unrecognized bundle fields: {sorted(unknown)}")
    ix = [geos.index(s) for s in states]
    fx = [units.index(s) for s in states]
    if require_success and not np.all(fit["success_stack"][:, fx]):
        raise ValueError("State fits contain optimizer failures")

    for key in GEO_AXIS0:
        arrays[key] = arrays[key][ix]
    for key in GEO_AXIS1:
        arrays[key] = arrays[key][:, ix]
    arrays["sem_v_names"] = np.array(v_names)
    arrays["sem_obs_years"] = arrays["sem_pred_years"] = np.asarray(fit["years"], dtype=int)
    arrays["sem_J_samples"] = fit["J"][:, fx]
    arrays["sem_drift_samples"] = fit["drift"][:, fx]
    arrays["sem_anchor_logits"] = fit["anchor_logits"][:, fx]                 # draw x state x measure
    arrays["sem_ahs_prep_apr"] = fit["ahs_prep_apr"][:, fx]                   # draw x state
    # The PrEP row of J, drift and anchors refers to P0 / ceiling (pipeline/dynamic_fit.py).
    arrays["sem_mixture_prep_to_ahs"] = np.asarray(fit["mixture_prep_to_ahs"], dtype=float)     # b
    arrays["sem_mixture_prep_ceiling"] = np.asarray(fit["mixture_prep_ceiling"], dtype=float)[fx]
    if "mixture_prep_ceiling_samples" in fit:                                   # draw x state, the draw's own ceiling
        arrays["sem_mixture_prep_ceiling_samples"] = np.asarray(fit["mixture_prep_ceiling_samples"], dtype=float)[:, fx]
    # Medians over draws ("J_last" is the dashboard's key name); the website file starts from these
    # (scripts/6_dashboard/build_website_npz.py).
    arrays["sem_fit_J_last"] = np.nanmedian(arrays["sem_J_samples"], axis=0)
    arrays["sem_fit_drift"] = np.nanmedian(arrays["sem_drift_samples"], axis=0)
    sx = inputs.unit_index(states)
    arrays["sem_obs"] = inputs.observed_point[sx]                                # state x measure x period
    draws = np.asarray(fit["input_draw_indices"], dtype=int)
    arrays["sem_obs_samples"] = inputs.observed_draws[draws][:, sx].astype(float)  # draw x state x measure x period

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    manifest = {
        "states": states,
        "dynamic_draws": int(arrays["sem_J_samples"].shape[0]),
        "base_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "fit_sha256": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    output_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
