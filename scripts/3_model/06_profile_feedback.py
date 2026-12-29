#!/usr/bin/env python3
"""Profile the PrEP -> AHS feedback b: refit the primary model with b held at each value on a grid and record each
draw's loss summed over all units (nation, divisions, states). Each draw's best b is the grid value with the lowest
summed loss. Run for the wording-adjusted AHS inputs (the primary) and the unadjusted ones (with the prevalence
ratio from all AMIS cycles, as in unadjusted_fb_pos375).

This chose the feedback values (config/specifications.py): with adjusted AHS the median best b is +0.075 and its
95% range is -0.15 to +0.15; with unadjusted AHS the median is +0.375. Profiled on the first --n-draws input draws
(default 60).

Outputs (results/05_sensitivity/feedback_profile/):
  profile_<inputs>.csv   loss by b, draw and unit
  best_b.csv             best b by inputs: median, 95% range across draws, share of draws with b <= 0
  loss_curve.csv         mean summed loss above its minimum, by inputs and b
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.state_inputs import StateInputs  # noqa: E402
from pipeline.dynamic_fit import DynamicFitRunner  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "05_sensitivity/feedback_profile"
INPUTS = {"adjusted": (RESULTS / "02_inputs/state_inputs.npz", {}),
          "unadjusted": (RESULTS / "02_inputs/state_inputs_ahs_unadjusted.npz", {"evidence": "all_years"})}
GRID = np.round(np.arange(-0.3, 0.9001, 0.075), 3)
STATES = RESULTS / "02_inputs/state_screen/primary_states.csv"


def profile_one(job) -> list[dict]:
    """Fit every unit of the first ``n_draws`` draws with b held at ``b``; the final loss of each draw and unit."""
    which, b, n_draws = job
    path, change = INPUTS[which]
    states = pd.read_csv(STATES)["state"].astype(str).tolist()
    runner = DynamicFitRunner(f"profile_{which}_{b}", StateInputs.load(path), states, np.arange(n_draws),
                              change={"feedback": float(b), **change})
    rows = []
    for d in range(n_draws):
        for unit, fit in zip(runner.unit_ids, runner.fit_draw(d)):
            rows.append({"b": b, "draw": d, "unit": unit, "loss": fit.diagnostics["final_loss"],
                         "success": fit.diagnostics["success"]})
    return rows


def best_b(profile: pd.DataFrame) -> np.ndarray:
    """Each draw's best b: the grid value with the lowest loss summed over all units."""
    total = profile.groupby(["draw", "b"])["loss"].sum().unstack()
    return total.columns.to_numpy(dtype=float)[np.argmin(total.to_numpy(), axis=1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-draws", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("MAX_JOBS", 3)),
                        help="Fits run in parallel (default: MAX_JOBS, as in run_pipeline.sh, or 3).")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(w, b, args.n_draws) for w in INPUTS for b in GRID]
    with Pool(args.jobs) as pool:
        results = pool.map(profile_one, jobs)
    summary, curves = [], []
    for which in INPUTS:
        profile = pd.DataFrame([r for (w, _, _), rows in zip(jobs, results) if w == which for r in rows])
        profile.to_csv(OUT / f"profile_{which}.csv", index=False)
        best = best_b(profile)
        summary.append({"inputs": which, "draws": len(best), "failures": int((~profile["success"]).sum()),
                        "best_b_median": float(np.median(best)), "best_b_low": float(np.percentile(best, 2.5)),
                        "best_b_high": float(np.percentile(best, 97.5)), "share_b_le_0": float(np.mean(best <= 0)),
                        "share_at_grid_edge": float(np.mean((best <= GRID[0]) | (best >= GRID[-1])))})
        mean = profile.groupby(["draw", "b"])["loss"].sum().groupby("b").mean()
        curves.append(pd.DataFrame({"inputs": which, "b": mean.index, "loss_above_min": (mean - mean.min()).to_numpy()}))
    pd.DataFrame(summary).to_csv(OUT / "best_b.csv", index=False)
    pd.concat(curves).to_csv(OUT / "loss_curve.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
