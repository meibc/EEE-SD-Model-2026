"""Hierarchical dynamic-model fits across input draws, for each model specification.

For each input draw, the nation, the nine Census divisions and the selected states are fitted in that order; each
division is shrunk toward the national transition matrix and each state toward its division (fit_hierarchy,
models/dynamic/estimation/hierarchy.py; every unit by JacobianEstimator). The fit is in state-anchored logit space:
each measure is centred at the unit's own mean logit over the observed periods, so the pathways act on departures
from a unit's usual level and fixed differences between units (access, local climate) stay in the anchor. The fit
uses the unit's trajectory, the pathway and persistence priors, the drift priors, shrinkage toward the parent unit
and the stability penalty.

The model's PrEP structure (``model_structure``; models/dynamic/mixture.py):
  - AHS enters PrEP through the respondent-level mixture P = P0 (1 - A (1 - r)). Each draw takes each unit's
    access-adjusted AHS-PrEP prevalence ratio r (scripts/2_evidence/01) from the pooled estimate and its posterior
    SE (log scale). r is a total effect (it includes the routes through disclosure and testing).
  - The PrEP row of the state is P0 / ceiling (each unit's willingness ceiling, scripts/2_evidence/03) and follows
    logistic diffusion: persistence held at 1, no inputs, so logit(P0 / ceiling) moves by the unit's PrEP drift
    (growth rate) each step. The growth rate is estimated from each unit's own trajectory, without regularization.
  - PrEP -> AHS is the held feedback b, acting on population PrEP outside J: a known input to AHS in the fit
    (feedback_offsets), applied at each two-year step in the projection (pipeline/projection.py).
  - The pathways from PrEP in J (to HIV testing and condomless sex) act on population PrEP P, not on the PrEP
    coordinate P0 / ceiling, so a change in AHS or r reaches them through P (models/dynamic/mixture.step_input; in
    the fit through prep_shift).

Drift: every measure except PrEP has a zero-centred drift, regularized with scale (1 - persistence target) x
DRIFT_EQUILIBRIUM_SCALE, so that the long-run shift it allows, c / (1 - phi), has the same scale for every measure
(config/specifications.py).

Model specifications (config/specifications.py) set b and, for the sensitivity analyses, change one component.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd

from config.dynamic import DynamicConfig
from config.fit import EVIDENCE_SEED
from config.optimization import OptimConfig
from config.shrinkage import ShrinkageConfig
from config.specifications import DRIFT_EQUILIBRIUM_SCALE, SPECIFICATIONS
from data.state_inputs import StateInputs
from models.dynamic.estimation.hierarchy import FitSettings, UnitFit, fit_hierarchy
from models.dynamic.mixture import feedback_input, prep_without_ahs

INPUTS_DIR = Path(__file__).resolve().parents[1] / "results/02_inputs"
EVIDENCE_PATH = INPUTS_DIR / "ahs_prep_evidence.csv"                       # scripts/2_evidence/01
EVIDENCE_ALL_YEARS_PATH = INPUTS_DIR / "ahs_prep_evidence_all_years.csv"   # scripts/2_evidence/01
PREP_CEILING_PATH = INPUTS_DIR / "prep_ceiling.csv"                        # scripts/2_evidence/03
PREP_CEILING_DRAWS_PATH = INPUTS_DIR / "prep_ceiling_draws.csv"            # scripts/2_evidence/03, by bootstrap draw
LOSS_COMPONENTS = ("LX", "LJ", "L_prior_J", "L_prior_c", "L_stab")


# =============================================================================
# Specifications and model structure
# =============================================================================

@dataclass
class Specification:
    """One model specification: its fit settings, the PrEP -> AHS feedback b, the AHS-PrEP evidence file and the
    share by which the log prevalence ratio is moved toward the null (0 in all but the bias analysis)."""
    name: str
    fit: FitSettings
    feedback: float
    evidence_path: Path
    ratio_attenuation: float = 0.0


def model_structure(config: DynamicConfig, v_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The pathways estimated in J (M: 1 = estimated) and the entries held at a value (fixed: NaN = estimated).

    PrEP row (P0 / ceiling): persistence held at 1 and no inputs (logistic diffusion); AHS reaches PrEP through
    the mixture, so neither AHS -> PrEP nor the routes covered by r are in J. PrEP -> AHS is the feedback b,
    outside J.
    """
    ahs, prep = v_names.index("stigma_ahs"), v_names.index("prep_used")
    M = np.eye(len(v_names), dtype=int) + config.allowed_mask().astype(int)
    M[prep] = 0
    M[prep, prep] = 1
    M[ahs, prep] = 0
    fixed = np.full((len(v_names), len(v_names)), np.nan)
    fixed[prep, prep] = 1.0
    return M, fixed


def specification(name: str, config: DynamicConfig, v_names: list[str], change: dict | None = None) -> Specification:
    """The model's settings with this specification's feedback and change applied.

    ``change`` (keys as in config/specifications.py) is taken from SPECIFICATIONS[name] unless given, as for the
    feedback profile (scripts/3_model/06)."""
    if change is None:
        if name not in SPECIFICATIONS:
            raise ValueError(f"Unknown specification {name!r}; expected one of {list(SPECIFICATIONS)}")
        change = SPECIFICATIONS[name]
    opt, shrink = OptimConfig(), ShrinkageConfig()
    sign, prior_mean, prior_tau = config.structural_prior_arrays()
    drift_enabled, drift_mean, drift_tau = config.drift_prior_arrays()

    if change.get("shrinkage_off"):
        shrink.wJ = 0.0
        shrink.wJ_state = 0.0

    prep = v_names.index("prep_used")
    # PrEP growth rate: not regularized (no scale)
    drift_tau[prep] = np.nan
    # Drift scale from the equilibrium it allows: tau_c = (1 - persistence target) x drift_scale
    from_persistence = drift_enabled & ~np.isfinite(drift_tau)
    from_persistence[prep] = False
    drift_tau[from_persistence] = ((1.0 - np.diag(prior_mean)[from_persistence])
                                   * float(change.get("drift_scale", DRIFT_EQUILIBRIUM_SCALE)))
    regularized = drift_enabled.copy()
    regularized[prep] = False
    if not np.all(np.isfinite(drift_tau[regularized]) & (drift_tau[regularized] > 0)):
        raise ValueError(f"Specification {name!r}: every enabled drift except PrEP needs a positive scale")

    _, fixed = model_structure(config, v_names)
    prior_mean = np.where(np.isfinite(fixed), np.nan, prior_mean)   # no prior on held entries
    # PrEP drift = growth rate of logit(P0 / ceiling) per step. Not regularized; the optimizer starts each unit at
    # its mean observed step (models/dynamic/estimation/hierarchy.py)

    fit = FitSettings(opt=opt, shrink=shrink, sign=sign, prior_mean=prior_mean, prior_tau=prior_tau,
                      drift_enabled=drift_enabled, drift_mean=drift_mean, drift_tau=drift_tau, fixed=fixed)
    return Specification(name=name, fit=fit, feedback=float(change["feedback"]),
                         evidence_path=EVIDENCE_ALL_YEARS_PATH if change.get("evidence") == "all_years" else EVIDENCE_PATH,
                         ratio_attenuation=float(change.get("ratio_attenuation", 0.0)))


def prevalence_ratios(units, draw_indices: np.ndarray, evidence_path: Path = EVIDENCE_PATH) -> np.ndarray:
    """Each unit's access-adjusted AHS-PrEP prevalence ratio, per draw (draw x unit).

    States use their pooled (empirical-Bayes) ratio; divisions, the nation and any state
    without an estimate use the random-effects mean. Each draw takes the ratio from
    N(log pooled ratio, posterior SE) (seeded by the source draw index, so draws are paired
    across specifications).
    """
    evidence = pd.read_csv(evidence_path).set_index("state")[["log_apr_pooled", "se_pooled"]].astype(float)
    ids = pd.Index([str(u.id) for u in units])
    table = evidence.reindex(ids)
    table.loc[~ids.isin(evidence.index)] = evidence.loc["POOLED"].to_numpy()   # divisions, nation, states without an estimate
    log_apr, sd = table["log_apr_pooled"].to_numpy(), table["se_pooled"].to_numpy()
    z = np.array([np.random.default_rng([EVIDENCE_SEED, int(d)]).standard_normal(len(units)) for d in draw_indices])
    return np.exp(log_apr + sd * z)


def prep_ceilings(unit_ids: list[str], source_draw_ids: np.ndarray) -> np.ndarray:
    """Each unit's PrEP ceiling in each input draw (draw x unit): the ceiling estimated in the same bootstrap
    replicate as the draw's inputs, states shrunk toward the random-effects mean (scripts/2_evidence/03)."""
    table = pd.read_csv(PREP_CEILING_DRAWS_PATH).pivot(index="draw", columns="unit_id", values="ceiling")
    missing_units = sorted(set(unit_ids) - set(table.columns))
    missing_draws = sorted(set(int(d) for d in source_draw_ids) - set(table.index))
    if missing_units or missing_draws:
        raise ValueError(f"No PrEP ceiling draws for units {missing_units} or bootstrap draws {missing_draws[:5]} "
                         f"({PREP_CEILING_DRAWS_PATH})")
    return table.loc[np.asarray(source_draw_ids, dtype=int), unit_ids].to_numpy(dtype=float)


# =============================================================================
# Runner
# =============================================================================

class DynamicFitRunner:
    """Fits one model specification to every selected input draw: the nation, the Census divisions and
    the selected states (models/dynamic/estimation/hierarchy.py), collecting the fits and their diagnostics."""

    def __init__(self, name: str, inputs: StateInputs, selected_states: list[str], draw_indices: np.ndarray,
                 change: dict | None = None):
        self.config = DynamicConfig()
        if inputs.v_names != list(self.config.v_names):
            raise ValueError("Model-input measures do not match the model")
        self.v_names, self.years = inputs.v_names, inputs.years
        self.ahs, self.prep = self.v_names.index("stigma_ahs"), self.v_names.index("prep_used")
        self.selected_states = list(selected_states)
        self.draw_indices = np.asarray(draw_indices, dtype=int)          # positions in the model-input file
        self.source_draw_ids = inputs.source_draw_ids[self.draw_indices]  # their bootstrap IDs (scripts/1_data/04)
        self.units = self._select_units(inputs)
        self.unit_ids = [str(u.id) for u in self.units]
        # Input draws for these units: draw x unit x measure x period (in fitting order)
        self.draws = np.asarray(inputs.observed_draws, dtype=float)[self.draw_indices][:, inputs.unit_index(self.unit_ids)]

        self.spec = specification(name, self.config, self.v_names, change)
        self.M, _ = model_structure(self.config, self.v_names)
        # Bias analysis (ratio_attenuated_*): log r moved toward the null by the specification's share
        self.aprs = prevalence_ratios(self.units, self.draw_indices, self.spec.evidence_path) ** (1.0 - self.spec.ratio_attenuation)
        self.ceilings = prep_ceilings(self.unit_ids, self.source_draw_ids)     # draw x unit
        self.fits: list[list[UnitFit]] = []
        self.diagnostics: list[dict] = []

    def _select_units(self, inputs: StateInputs):
        """The nation, the divisions and the selected states, in the model-input order."""
        keep = set(self.selected_states)
        units = [u for u in inputs.units if u.kind != "state" or str(u.id) in keep]
        missing = keep - {str(u.id) for u in units if u.kind == "state"}
        if missing:
            raise ValueError(f"Selected states missing from the model inputs: {sorted(missing)}")
        # Each unit is shrunk toward its parent, so the parent must be fitted first: the nation before any
        # division, and a state's division before the state.
        fitted = set()
        for u in units:
            parent = {"division": "nation", "state": f"division {u.census_div}"}.get(u.kind)
            if parent is not None and parent not in fitted:
                raise ValueError(f"{u.kind} {u.id} comes before its parent ({parent})")
            fitted.add("nation" if u.kind == "nation" else f"division {u.census_div}" if u.kind == "division" else u.id)
        return units

    def unit_data(self, d: int) -> list[np.ndarray]:
        """The proportions the fit models in draw ``d`` (measure x period, by unit): observed, with PrEP replaced by
        P0 / ceiling."""
        out = []
        for k in range(len(self.units)):
            Y = self.draws[d, k].copy()
            Y[self.prep] = np.clip(prep_without_ahs(Y[self.prep], Y[self.ahs], self.aprs[d, k]) / self.ceilings[d, k],
                                   0.0, 0.999)
            out.append(Y)
        return out

    def feedback_offsets(self, d: int) -> list[np.ndarray]:
        """Each unit's known input per step (measure x period): the held PrEP -> AHS feedback acting on observed
        population PrEP (feedback_input)."""
        offsets = []
        for k in range(len(self.units)):
            prep = self.draws[d, k, self.prep]
            offset = np.zeros_like(self.draws[d, k])
            offset[self.ahs] = feedback_input(prep, prep, self.spec.feedback)
            offsets.append(offset)
        return offsets

    def fit_draw(self, d: int) -> list[UnitFit]:
        """Fit draw ``d`` through the hierarchy."""
        population_prep = [self.draws[d, k, self.prep] for k in range(len(self.units))]
        return fit_hierarchy(self.units, self.unit_data(d), self.spec.fit, self.M, self.feedback_offsets(d),
                             self.prep, population_prep)

    def run(self) -> "DynamicFitRunner":
        """Fit every draw, collecting the fits and one diagnostics row per draw and unit."""
        t0 = time.time()
        for d in range(len(self.draw_indices)):
            draw_fits = self.fit_draw(d)
            self.fits.append(draw_fits)
            self.diagnostics += [self._diagnostics_row(d, unit, fit) for unit, fit in zip(self.units, draw_fits)]
            success = np.mean([fit.diagnostics.get("success", False) for fit in draw_fits])
            print(f"{self.spec.name}: draw {d + 1}/{len(self.draw_indices)}; success={success:.3f}; "
                  f"elapsed={time.time() - t0:.1f}s", flush=True)
        return self

    def _diagnostics_row(self, d: int, unit, fit: UnitFit) -> dict:
        """Optimizer outcome and loss components for one unit in one draw."""
        diag = fit.diagnostics
        components = diag.get("final_components", {})
        return {
            "variant": self.spec.name, "draw": d, "input_draw_index": int(self.draw_indices[d]),
            "unit_id": str(unit.id), "unit_kind": str(unit.kind),
            "success": bool(diag.get("success", False)), "optimizer_status": diag.get("status"),
            "optimizer_message": diag.get("message"), "final_loss": float(diag.get("final_loss", np.nan)),
            "hierarchy_weight": np.nan if fit.hierarchy_weight is None else float(fit.hierarchy_weight),
            "best_start": diag.get("best_start"),
            "start_loss_spread": float(np.ptp(diag.get("start_losses", [np.nan]))),
            **{c: float(components.get(c, np.nan)) for c in LOSS_COMPONENTS},
        }

    def save(self, output_path: Path) -> None:
        """Write fitted arrays and diagnostics.

        ``J`` is draw x unit x target measure x source measure. ``drift`` and ``anchor_logits`` are
        draw x unit x measure; prevalence ratios and success flags are draw x unit.
        """
        def stack(value, dtype=np.float32):
            return np.array([[value(fit) for fit in draw_fits] for draw_fits in self.fits], dtype=dtype)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path, variant=np.array(self.spec.name), J=stack(lambda f: f.J),
            drift=stack(lambda f: f.drift), anchor_logits=stack(lambda f: f.anchor),
            success_stack=stack(lambda f: f.diagnostics.get("success", False), bool),
            unit_ids=np.asarray(self.unit_ids), v_names=np.asarray(self.v_names), years=self.years,
            input_draw_indices=self.draw_indices, source_draw_ids=self.source_draw_ids,
            selected_states=np.asarray(self.selected_states),
            ahs_prep_apr=self.aprs,                                                     # draw x unit
            ahs_prep_evidence_path=np.asarray(str(self.spec.evidence_path)),
            mixture_prep_to_ahs=np.array(self.spec.feedback),                          # b
            mixture_prep_ceiling=np.median(self.ceilings, axis=0),                     # by unit (median over draws)
            mixture_prep_ceiling_samples=self.ceilings,                                 # draw x unit
        )
        pd.DataFrame(self.diagnostics).to_csv(output_path.with_suffix(".loss_components.csv"), index=False)


def fit_specification(name: str, draw_indices: np.ndarray, selected_states: list[str], inputs: StateInputs,
                      output_path: Path) -> None:
    """Fit one specification to the selected draws and save the results (scripts/3_model/03)."""
    DynamicFitRunner(name, inputs, selected_states, draw_indices).run().save(output_path)
