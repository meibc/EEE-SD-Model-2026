"""The prevention-system (dynamic) model's measures and its regularization tables.

config/dynamic_variables.csv     one row per measure: drift (enabled, centre, tau) and persistence (centre, tau);
                                 reference_prob is reported in the supplement and used by the website's fixed
                                 centring (scripts/6_dashboard), not by the fit (each unit is centred at its own mean)
config/dynamic_pathway_priors.csv one row per pathway, J[target, source]: sign (1, -1 or both), centre and tau.
                                 Pathways that model_structure (pipeline/dynamic_fit.py) removes from J are kept,
                                 because the optimizer's default start draws numbers for every signed row
                                 (models/dynamic/estimation/jacobian._initialize_JmI0)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DynamicConfig:
    """The model's measures (in model order) and the arrays built from the two tables."""

    # Variables
    v_names: list[str] = field(default_factory=lambda: [
        "stigma_ahs", "stigma_gss", "stigma_family",
        "out_gid", "seehcp", "risk_behavior", "prep_used",
        "hivtest12",
    ])

    # One row per measure: drift and persistence regularization (and the reported reference probability).
    variable_config_path: Path = Path(__file__).resolve().parent / "dynamic_variables.csv"

    # Edge-level structural priors for the J matrix. One row is one directional
    # relationship, using J[target, source] orientation.
    structural_prior_path: Path = Path(__file__).resolve().parent / "dynamic_pathway_priors.csv"


    def _variable_config(self) -> pd.DataFrame:
        df = pd.read_csv(self.variable_config_path)
        names = df["variable"].astype(str)
        if names.duplicated().any():
            raise ValueError(f"Duplicate variables in {self.variable_config_path.name}: {sorted(set(names[names.duplicated()]))}")
        missing, extra = set(self.v_names) - set(names), set(names) - set(self.v_names)
        if missing or extra:
            raise ValueError(f"{self.variable_config_path.name} must list exactly the model's measures; "
                             f"missing {sorted(missing)}, extra {sorted(extra)}")
        return df

    def structural_prior_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sign mask, regularization centres and taus (m x m, J[target, source]; NaN = none).

        Off-diagonal entries come from the pathway table (columns source, target, sign, prior_mean, prior_tau).
        Every row needs a sign: 1 or -1 constrains the pathway's direction, "both" permits it without a sign
        constraint (sign 0; see allowed_mask). The diagonal (persistence) comes from the measures table.
        """
        sign, mean, tau, _ = self._structural_table()
        return sign, mean, tau

    def allowed_mask(self) -> np.ndarray:
        """Off-diagonal pathways that are estimated (signed or "both")."""
        return self._structural_table()[3]

    def _structural_table(self):
        df = pd.read_csv(self.structural_prior_path)
        m = len(self.v_names)
        idx = {v: i for i, v in enumerate(self.v_names)}
        sign = np.zeros((m, m), dtype=int)
        allowed = np.zeros((m, m), dtype=bool)
        mean = np.full((m, m), np.nan, dtype=float)
        tau = np.full((m, m), np.nan, dtype=float)
        dup = df.loc[df.duplicated(["source", "target"], keep=False), ["source", "target"]].astype(str)
        duplicated = sorted(set(zip(dup["source"], dup["target"])))
        if duplicated:
            raise ValueError(f"Duplicate pathways in {self.structural_prior_path.name}: {duplicated}")
        for row in df.to_dict(orient="records"):
            src = str(row["source"])
            tgt = str(row["target"])
            unknown = [v for v in (src, tgt) if v not in idx]
            if unknown:
                raise ValueError(f"Pathway {src} -> {tgt} in {self.structural_prior_path.name} uses unknown measure(s) {unknown}")
            i = idx[tgt]
            j = idx[src]
            if i == j:
                continue
            sign_val = str(row.get("sign", "")).strip().lower()
            if sign_val == "both":
                allowed[i, j] = True
            elif sign_val in ("1", "-1", "1.0", "-1.0"):
                sign[i, j] = int(float(sign_val))
                allowed[i, j] = True
            else:
                raise ValueError(f"Pathway {src} -> {tgt} needs a sign of 1, -1 or both (got {row.get('sign')!r})")
            pm = row.get("prior_mean", np.nan)
            pt = row.get("prior_tau", np.nan)
            if pd.notna(pm) and str(pm).strip() != "":
                mean[i, j] = float(pm)
            if pd.notna(pt) and str(pt).strip() != "":
                tau[i, j] = float(pt)

        # Persistence (the diagonal of J): from the measures table
        for row in self._variable_config().to_dict(orient="records"):
            k = idx[str(row["variable"])]
            pm = row.get("persistence_prior_mean", np.nan)
            pt = row.get("persistence_prior_tau", np.nan)
            if pd.notna(pm) and str(pm).strip() != "":
                mean[k, k] = float(pm)
            if pd.notna(pt) and str(pt).strip() != "":
                tau[k, k] = float(pt)
        return sign, mean, tau, allowed

    def drift_prior_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Which measures have an estimated drift term, and its regularization centre and tau (by measure).

        A blank tau for an enabled measure is set from its persistence target (pipeline/dynamic_fit.specification;
        config/specifications.py)."""
        m = len(self.v_names)
        enabled = np.zeros(m, dtype=bool)
        mean = np.zeros(m, dtype=float)
        tau = np.full(m, np.nan, dtype=float)
        df = self._variable_config()
        idx = {v: i for i, v in enumerate(self.v_names)}
        for row in df.to_dict(orient="records"):
            var = str(row["variable"])
            k = idx[var]
            enabled[k] = bool(int(row["drift_enabled"]))
            pm = row.get("drift_prior_mean", np.nan)
            pt = row.get("drift_prior_tau", np.nan)
            if pd.notna(pm) and str(pm).strip() != "":
                mean[k] = float(pm)
            if pd.notna(pt) and str(pt).strip() != "":
                tau[k] = float(pt)
            if enabled[k] and np.isfinite(tau[k]) and tau[k] <= 0:
                raise ValueError(f"Drift variable {var} has a non-positive drift_prior_tau")
        return enabled, mean, tau
