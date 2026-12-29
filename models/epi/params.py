"""HIV incidence model parameters, inputs and outputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POST_YEAR = 2021        # the diagnosis multiplier (post_multiplier) applies from this year
RISK_BASELINE_FLOOR = 0.05      # lower bound on a state's baseline risk behaviour (risk0)
RISK_RATIO_BOUNDS = (0.5, 3.0)  # risk behaviour relative to baseline, limited to this range


@dataclass
class EpiParams:
    """HIV incidence model parameters for one geography and posterior draw (pipeline/epi_fit.py).

    beta             incidence scaling (supplement beta_g)
    kdx              diagnosis rate per unit of testing (supplement kappa_g)
    U0               undiagnosed infections in the first year (rho_g x estimated prevalence)
    alpha            risk-behaviour elasticity, shared by all states
    risk0            baseline risk behaviour, the state's first fit year (fixed, not a draw)
    post_multiplier  diagnosis multiplier from POST_YEAR (supplement m_g)
    prep_effectiveness  average effectiveness of reported PrEP use, fixed (bundle key cdc_kappa_prep)
    """

    beta: float
    kdx: float
    U0: float
    alpha: float
    risk0: float = 1.0
    post_multiplier: float = 1.0
    prep_effectiveness: float = 1.0


@dataclass
class EpiInputs:
    """Annual inputs: HIV testing, PrEP use and risk behaviour from the dynamic model; PrEP-eligible and not
    virally suppressed counts from CDC (models/epi/input_adapter.py)."""
    years: np.ndarray
    hiv_testing: np.ndarray
    prep_on: np.ndarray
    N_elig: np.ndarray
    risk_behavior: np.ndarray
    no_vs: np.ndarray


@dataclass
class EpiOutput:
    """HIV incidence model output for one geography and draw."""
    unit_id: str
    years: np.ndarray
    prep_on_count: np.ndarray
    incidence: np.ndarray
    diagnosed: np.ndarray
    undiagnosed: np.ndarray
