"""Hierarchical fit of one input draw: the nation, then each Census division followed by its states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.optimization import OptimConfig
from config.shrinkage import ShrinkageConfig
from .jacobian import JacobianEstimator
from models.dynamic.mixture import prep_pathway_shift
from models.dynamic.transforms import FeatureTransformer


def shrinkage_reference(unit, config: ShrinkageConfig, national_J, division_J: dict):
    """Reference J and shrinkage weight for a unit.

    The nation is not shrunk; each division is shrunk toward the national J with
    weight wJ; each state toward its division's J with weight
    wJ_state * state_n_ref / n, where n is the state's respondent count (states
    sheet), so larger samples are shrunk less.
    """
    if unit.kind == "division" and national_J is not None:
        return national_J, config.wJ
    if unit.kind == "state":
        n = unit.sample_size or config.state_n_ref
        return division_J.get(unit.census_div), config.wJ_state * config.state_n_ref / max(n, 1.0)
    return None, None


@dataclass
class FitSettings:
    """Everything a hierarchical fit needs besides the data: optimizer and shrinkage settings, the
    pathway signs and priors (J[target, source]; persistence on the diagonal) and the drift priors."""
    opt: OptimConfig
    shrink: ShrinkageConfig
    sign: np.ndarray
    prior_mean: np.ndarray
    prior_tau: np.ndarray
    drift_enabled: np.ndarray
    drift_mean: np.ndarray
    drift_tau: np.ndarray
    fixed: np.ndarray | None = None    # J entries held at a given value (NaN = estimated); see jacobian.get_bounds


@dataclass(frozen=True)
class UnitFit:
    """One unit's fit in one draw."""
    J: np.ndarray
    anchor: np.ndarray
    drift: np.ndarray
    diagnostics: dict
    hierarchy_weight: float | None


def fit_hierarchy(units, unit_Y: list[np.ndarray], settings: FitSettings, M: np.ndarray,
                  unit_offsets: list[np.ndarray], prep: int, population_prep: list[np.ndarray]) -> list[UnitFit]:
    """Fit every unit of one draw in order, each centred at its own mean logit (state anchor) and shrunk
    toward its parent's fitted J.

    ``units`` must list each parent before its children (nation, then each division and its states);
    ``unit_Y`` holds each unit's modelled proportions (measure x period; PrEP row P0 / ceiling); ``unit_offsets``
    each unit's known input per step (measure x period; the PrEP -> AHS feedback; models/dynamic/estimation/loss.py).
    The pathways from PrEP (row ``prep``) act on each unit's observed population PrEP ``population_prep`` (by period;
    models/dynamic/mixture.step_input).
    """
    opt = settings.opt
    fits, us_J, division_J = [], None, {}
    for k, (unit, Y, offset) in enumerate(zip(units, unit_Y, unit_offsets)):
        anchor = FeatureTransformer.state_anchor(Y)
        Xbar = FeatureTransformer(reference_logits=anchor).transform(Y)
        prep_shift = (prep, prep_pathway_shift(population_prep[k], population_prep[k], Xbar[prep]))
        J_ref, wJ = shrinkage_reference(unit, settings.shrink, us_J, division_J)
        # PrEP growth rate (not regularized): the optimizer starts at the unit's mean observed step in its PrEP row
        drift_start = np.asarray(settings.drift_mean, dtype=float).copy()
        step = np.nanmean(np.diff(Xbar[prep]))
        drift_start[prep] = step if np.isfinite(step) else 0.0
        result = JacobianEstimator(opt).fit(
            Xbar=Xbar, M=M, sign_mask=settings.sign, J_ref=J_ref, wJ=wJ,
            structural_prior_mean=settings.prior_mean, structural_prior_tau=settings.prior_tau,
            drift_enabled=settings.drift_enabled, drift_prior_mean=drift_start,
            drift_prior_tau=settings.drift_tau, fixed=settings.fixed, offset=offset, prep_shift=prep_shift,
        )
        fits.append(UnitFit(result.J, anchor, result.drift, result.diagnostics, wJ))
        if unit.kind == "nation":
            us_J = result.J
        elif unit.kind == "division":
            division_J[unit.census_div] = result.J
    return fits
