"""Probabilities <-> centred logits for the dynamic (prevention-system) model."""
import numpy as np
from core.transforms import LOGIT_EPS, inverse_logit, logit


class FeatureTransformer:
    """Probability-space to centered-logit-space transformer.

    Forward transform:
        X = logit(Y) - reference_logit

    The reference is either given as probabilities or directly as logits; the
    state-anchored model uses each unit's own mean logit over the observed periods
    (``state_anchor``).
    """

    def __init__(self, reference_probs=None, eps=LOGIT_EPS, reference_logits=None):
        self.eps = eps
        self.reference_probs = None if reference_probs is None else np.asarray(reference_probs, dtype=float)
        if reference_logits is not None:
            self.reference_logits = np.asarray(reference_logits, dtype=float)
            if self.reference_logits.ndim != 1:
                raise ValueError("reference_logits must be 1D")
        elif self.reference_probs is not None:
            if self.reference_probs.ndim != 1:
                raise ValueError("reference_probs must be 1D")
            if not np.all((self.reference_probs > 0) & (self.reference_probs < 1)):
                raise ValueError("reference_probs must be in (0, 1)")
            self.reference_logits = logit(self.reference_probs, self.eps)
        else:
            self.reference_logits = None

    @staticmethod
    def state_anchor(Ybar, eps=LOGIT_EPS):
        """A unit's anchor: the mean logit of each measure over its observed periods (m,)."""
        Y = np.clip(np.asarray(Ybar, dtype=float), eps, 1 - eps)
        return logit(Y, eps).mean(axis=1)

    def _ref_logits_for(self, Ybar):
        if self.reference_logits is None:
            return np.zeros(Ybar.shape[0], dtype=float)
        if Ybar.shape[0] != self.reference_logits.size:
            raise ValueError(f"Reference length mismatch: {self.reference_logits.size} vs {Ybar.shape[0]}")
        return self.reference_logits

    def transform(self, Ybar):
        """Centred logits (measure x period) of proportions clipped to [eps, 1 - eps]."""
        Ybar = np.clip(Ybar, self.eps, 1 - self.eps)
        ref = self._ref_logits_for(Ybar)
        return logit(Ybar, self.eps) - ref[:, None]

    def inverse_transform(self, X):
        """Proportions from centred logits (measure first; any further dimensions, e.g. period)."""
        arr = np.asarray(X, dtype=float)
        ref = self.reference_logits
        if ref is None:
            ref = np.zeros(arr.shape[0], dtype=float)
        shifted = arr + ref.reshape((ref.size,) + (1,) * (arr.ndim - 1))
        return inverse_logit(shifted)
