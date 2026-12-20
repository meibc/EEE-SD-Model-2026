"""One geographic unit (nation, Census division or state): its identifiers, survey years and CDC series."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass
class Unit:
    id: str
    kind: str                           # "nation", "division", "state"

    amis_years: np.ndarray                   # (T,)
    amis_values: np.ndarray                  # (m, T)

    cdc_years: np.ndarray | None = None         # (T_cdc,); CDC series, set only when units are rebuilt from a bundle
    cdc_values: np.ndarray | None = None        # (m, T_cdc)
    cdc_names: list[str] | None = None

    sample_size: float | None = None    # states: respondents over all periods; sets the shrinkage weight (config/shrinkage.py)
    census_div: int | None = None       # Census division (the state's parent in the hierarchical fit)

    def get_cdc(self, name: str) -> np.ndarray | None:
        """Get single CDC variable by name."""
        if self.cdc_names is None or self.cdc_values is None:
            return None
        idx = self.cdc_names.index(name)
        return self.cdc_values[idx, :]
