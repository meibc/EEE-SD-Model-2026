"""Population-level check of the estimated pathways: what the state trajectories say about each pathway without the
model's regularization or geographic shrinkage. Supporting evidence (Supplementary Methods S2.2), not fit targets.

For each estimated pathway source -> target (config/dynamic_pathway_priors.csv, without the pathways the model does
not estimate in its transition matrix: those into PrEP use and PrEP -> AHS), ordinary least squares on the state
input draws (logit scale, wording-adjusted AHS, population PrEP), one regression per draw:
    change   d target ~ d source + target(t) + source(t) + interval     (change on change, adjusted for both
                                                                         starting levels; interval fixed effects)
    lagged   target(t+1) ~ target(t) + all of the target's estimated sources at t + interval
             (the target's row of the transition, unregularized and pooled across states)
Rows are state transitions 2018->2020, 2020->2022, 2022->2024. Two state sets: all 49 states in the inputs and the
24 primary states. Reported per pathway: median coefficient across draws, the median of the per-draw 95% CI, and
the share of draws with the pathway's expected sign (pathways with no sign constraint: the share positive).

Inputs: results/02_inputs/state_inputs.npz (scripts/3_model/01), results/02_inputs/state_screen/primary_states.csv
Output: results/02_inputs/state_change_regressions.csv

Run from the repository root: python scripts/2_evidence/07_state_change_regressions.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "results" / "02_inputs"
EPS = 1e-3                                   # probabilities clipped to [EPS, 1 - EPS] before the logit


def ols(y: np.ndarray, X: np.ndarray, k: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and standard errors of columns k."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    return beta[k], se[k]


def main() -> None:
    d = np.load(INPUTS / "state_inputs.npz")
    v = [str(x) for x in d["v_names"]]
    units, kinds = [str(u) for u in d["unit_ids"]], [str(k) for k in d["unit_kinds"]]
    p = np.clip(d["observed_draws"].astype(float), EPS, 1 - EPS)          # draw, unit, measure, year
    x = np.log(p / (1 - p))
    primary = set(pd.read_csv(INPUTS / "state_screen" / "primary_states.csv")["state"])
    sets = {"all_states": [i for i, k in enumerate(kinds) if k == "state"],
            "primary_states": [i for i, u in enumerate(units) if u in primary]}

    pw = pd.read_csv(ROOT / "config" / "dynamic_pathway_priors.csv")
    pw = pw[(pw.target != "prep_used") & ~((pw.source == "prep_used") & (pw.target == "stigma_ahs"))]
    n_steps = x.shape[3] - 1

    rows = []
    for set_name, idx in sets.items():
        n = len(idx) * n_steps
        interval = np.tile(np.eye(n_steps)[:, 1:], (len(idx), 1))
        now = x[:, idx][..., :-1].transpose(0, 1, 3, 2).reshape(len(x), n, len(v))         # draw, row, measure
        nxt = x[:, idx][..., 1:].transpose(0, 1, 3, 2).reshape(len(x), n, len(v))
        for target, group in pw.groupby("target"):
            t = v.index(target)
            sources = [v.index(s) for s in group.source]
            fits = {}
            for draw in range(len(x)):
                one = np.ones((n, 1))
                for s in sources:                                            # change model, one source at a time
                    X = np.column_stack([one, nxt[draw, :, s] - now[draw, :, s], now[draw, :, t], now[draw, :, s],
                                         interval])
                    fits.setdefault(("change", s), []).append(ols(nxt[draw, :, t] - now[draw, :, t], X, [1]))
                X = np.column_stack([one, now[draw, :, t], now[draw][:, sources], interval])   # lagged row model
                b, se = ols(nxt[draw, :, t], X, list(range(2, 2 + len(sources))))
                for j, s in enumerate(sources):
                    fits.setdefault(("lagged", s), []).append((b[j:j + 1], se[j:j + 1]))
            for (model, s), res in fits.items():
                b = np.array([r[0][0] for r in res])
                se = np.array([r[1][0] for r in res])
                sign = str(group.loc[group.source == v[s], "sign"].iloc[0])
                expected = 1.0 if sign == "both" else float(sign)
                rows.append(dict(source=v[s], target=target, sign=sign,
                                 tier=group.loc[group.source == v[s], "evidence_tier"].iloc[0],
                                 state_set=set_name, model=model, n_rows=n, n_draws=len(b),
                                 beta_median=np.median(b), ci_low_median=np.median(b - 1.96 * se),
                                 ci_high_median=np.median(b + 1.96 * se),
                                 expected_sign_share=np.mean(np.sign(b) == expected)))

    out = pd.DataFrame(rows).sort_values(["state_set", "model", "target", "source"])
    out.to_csv(INPUTS / "state_change_regressions.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.drop(columns=["n_draws"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
