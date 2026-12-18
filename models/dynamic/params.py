"""Prevention-system (dynamic) model parameters for one unit and draw, as read from a research bundle
(artifacts/standardized_runtime.StandardizedDynamicLoader)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class DynamicParams:
    """Transition matrix, drift, centring and observed inputs for one unit in one draw."""

    J: np.ndarray
    drift: np.ndarray | None = None
    reference_probs: np.ndarray | None = None
    # State anchors (mean logit per measure) for this draw: they define the centred-logit space. The bundle loader
    # always sets them; reference_probs (a fixed reference level) is the alternative FeatureTransformer accepts.
    reference_logits: np.ndarray | None = None
    # Observed probability-scale inputs (variables x observed periods) for this
    # draw; projections hold these fixed and start from the last period.
    observed: np.ndarray | None = None
