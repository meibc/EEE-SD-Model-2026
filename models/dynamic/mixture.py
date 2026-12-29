"""The PrEP mixture, shared by the fit (pipeline/dynamic_fit.py) and the projection (pipeline/projection.py).

Population PrEP is a mixture over men with and without AHS: P = (1 - A) P0 + A P1, with P0 PrEP use among men
without AHS, A the AHS prevalence, r the unit's access-adjusted AHS-PrEP prevalence ratio and P1 = min(r P0, 1) PrEP
use among men with AHS. Drawn ratios can exceed 1, so P1 is capped at 1; below the cap P = P0 (1 - A (1 - r)).
The model's PrEP row is P0 / ceiling. The PrEP -> AHS feedback b acts on population PrEP P, outside J.
"""
from __future__ import annotations

import numpy as np

from core.transforms import LOGIT_EPS, logit


def prep_with_ahs(p0: np.ndarray, ratio) -> np.ndarray:
    """P1, PrEP use among men with AHS: r P0, capped at 1."""
    return np.minimum(np.asarray(ratio, dtype=float) * np.asarray(p0, dtype=float), 1.0)


def population_prep(p0: np.ndarray, ahs: np.ndarray, ratio) -> np.ndarray:
    """Population PrEP P = (1 - A) P0 + A min(r P0, 1)."""
    a = np.asarray(ahs, dtype=float)
    return (1 - a) * np.asarray(p0, dtype=float) + a * prep_with_ahs(p0, ratio)


def prep_without_ahs(prep: np.ndarray, ahs: np.ndarray, ratio, clip: bool = True) -> np.ndarray:
    """P0, PrEP use among men without AHS, inverting P = (1 - A) P0 + A min(r P0, 1): P0 = P / (1 - A (1 - r))
    below the cap, (P - A) / (1 - A) where r P0 would exceed 1. ``clip``: bound to [0, 0.999] as in the fit."""
    p, a, r = np.asarray(prep, dtype=float), np.asarray(ahs, dtype=float), np.asarray(ratio, dtype=float)
    p0 = p / (1 - a * (1 - r))
    p0 = np.where(r * p0 > 1, (p - a) / np.maximum(1 - a, 1e-12), p0)
    return np.clip(p0, 0.0, 0.999) if clip else p0


def prep_logit(prep: np.ndarray) -> np.ndarray:
    """Logit of population PrEP, clipped as in the fit (FeatureTransformer)."""
    return logit(prep, LOGIT_EPS)


def prep_pathway_shift(prep: np.ndarray, observed_prep: np.ndarray, x_prep: np.ndarray) -> np.ndarray:
    """What the pathways from PrEP in J add to their input so that they act on population PrEP P rather than on the
    model's PrEP coordinate x_prep (centred logit of P0 / ceiling): the centred logit of P (centred, as for the
    feedback, at the unit's mean logit of observed population PrEP) minus x_prep."""
    return prep_logit(prep) - prep_logit(observed_prep).mean() - np.asarray(x_prep, dtype=float)


def step_input(J: np.ndarray, x: np.ndarray, prep: int, shift: float | None = None) -> np.ndarray:
    """J x with, if ``shift`` is given, the pathways from PrEP (column ``prep`` of J off its diagonal) acting on
    x_prep + shift (population PrEP; prep_pathway_shift). PrEP's own row keeps its diffusion coordinate."""
    out = J @ x
    if shift is not None:
        col = J[:, prep].copy()
        col[prep] = 0.0
        out = out + col * shift
    return out


def feedback_input(prep: np.ndarray, observed_prep: np.ndarray, b: float) -> np.ndarray:
    """The PrEP -> AHS feedback's input to AHS (centred logit) for population PrEP ``prep``: b x its centred logit,
    centred at the unit's mean logit of observed population PrEP (the state anchor, as for every measure). A known
    input in the fit (DynamicFitRunner.feedback_offsets) and applied at each two-year step in the projection."""
    return b * (prep_logit(prep) - prep_logit(observed_prep).mean())
