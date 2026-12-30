#!/usr/bin/env python3
"""Weighted stigma and PrEP trajectories by demographic group.

Descriptive companion to the state analysis; no group-specific dynamic models.

- Trajectories: national age-PrEP weighted estimates for six marginal groups
  (Black non-Hispanic, Hispanic/Latino, White non-Hispanic; ages 18-24, 25-34,
  >=35) over the observed AMIS waves, with 95% intervals from the 500
  respondent-bootstrap replicates (scripts/5_demographic/01_group_bootstrap.R). Estimates are the
  weighted proportions in each wave (no smoothing).
- Change 2017 -> 2024 with bootstrap intervals.

Outputs: CSVs in --output-dir (results/08_demographic/); the figure in
results/paper/supplement/figS3_group_trajectories.{png,pdf} (Fig. S3; caption: lines are weighted estimates by AMIS wave, no
2020 wave; bands are 95% intervals across the bootstrap replicates; AHS is as measured, shading marks the reworded
items from AMIS 2022).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources, style  # noqa: E402

RESULTS = sources.RESULTS

GROUPS = {
    "Race and ethnicity": ["black_nh", "hispanic_latino", "white_nh"],
    "Age": ["age_under_24", "age_25_34", "age_35_plus"],
}
LABELS = {
    "black_nh": "Black, non-Hispanic", "hispanic_latino": "Hispanic/Latino", "white_nh": "White, non-Hispanic",
    "age_under_24": "Age 18–24", "age_25_34": "Age 25–34", "age_35_plus": "Age ≥35",
}
VARIABLES = {
    "prep_used": "PrEP use",
    "stigma_ahs": "Anticipated\nhealthcare stigma",
    "stigma_gss": "General\nsocial stigma",
    "stigma_family": "Family\nstigma",
}
COLORS = [style.BLUE, style.VERMILLION, style.GREEN]      # the three groups in each row (Okabe-Ito)
MARKERS = ["o", "s", "^"]
YEARS = [2017, 2018, 2019, 2021, 2022, 2023, 2024]     # AMIS waves (no 2020); ticks at each, labels at some
YEAR_LABELS = {2017: "’17", 2019: "’19", 2021: "’21", 2024: "’24"}


def trajectories(draws: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    q = draws.groupby(["population_id", "variable", "Year"])["value"].quantile([0.025, 0.975]).unstack()
    q.columns = ["p025", "p975"]
    est = points.set_index(["population_id", "variable", "Year"])["value"].rename("estimate")
    return pd.concat([est, q], axis=1).reset_index()


def changes(draws: pd.DataFrame, points: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    wide = draws.pivot_table(index=["population_id", "variable", "draw"], columns="Year", values="value")
    delta = 100 * (wide[last] - wide[first])
    q = delta.groupby(["population_id", "variable"]).quantile([0.025, 0.975]).unstack()
    q.columns = ["change_p025", "change_p975"]
    pts = points.pivot_table(index=["population_id", "variable"], columns="Year", values="value")
    out = pd.DataFrame({f"estimate_{first}": 100 * pts[first], f"estimate_{last}": 100 * pts[last],
                        "change_pp": 100 * (pts[last] - pts[first])}).join(q)
    out["interval_excludes_zero"] = (out["change_p025"] > 0) | (out["change_p975"] < 0)
    return out.reset_index()


def plot(traj: pd.DataFrame, path: Path) -> None:
    """Supplementary figure: one row per grouping (race and ethnicity, age), one column per measure; weighted
    estimates by AMIS wave with 95% bootstrap intervals, all panels on one y-axis. Group identity is shown by
    colour and marker."""
    style.apply()
    fig, axes = plt.subplots(len(GROUPS), len(VARIABLES), figsize=(style.WIDTH, 4.8), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.35, "wspace": 0.12})
    top = 100 * traj.loc[traj.variable.isin(VARIABLES), "p975"].max()       # highest plotted interval
    axes[0, 0].set_ylim(0, 10 * np.ceil(top / 10))
    axes[0, 0].yaxis.set_major_locator(plt.MultipleLocator(10))
    for r, (row_label, pops) in enumerate(GROUPS.items()):
        for c, (var, title) in enumerate(VARIABLES.items()):
            ax = axes[r, c]
            if var == "stigma_ahs":                      # measured series: items reworded from AMIS 2022
                ax.axvspan(2021.5, 2024.5, color="#f2f2f2", zorder=0, lw=0)
                if r == 0:
                    ax.text(2024.15, 0.97, "Revised wording", transform=ax.get_xaxis_transform(), ha="center", va="top",
                            rotation=90, fontsize=style.FONT, color=style.MUTED)
            for pop, color, marker in zip(pops, COLORS, MARKERS):
                d = traj[(traj.population_id == pop) & (traj.variable == var)].sort_values("Year")
                ax.fill_between(d.Year, 100 * d.p025, 100 * d.p975, color=color, alpha=0.09, lw=0)
                ax.plot(d.Year, 100 * d.estimate, color=color, lw=1.4, marker=marker, ms=3.2, label=LABELS[pop])
            if r == 0:
                ax.set_title(title, loc="left")
            if c == 0:
                ax.set_ylabel("Weighted estimate (%)")
            ax.set_xlim(2016.5, 2024.5)
            ax.set_xticks(YEARS)
            ax.set_xticklabels([YEAR_LABELS.get(y, "") for y in YEARS])
            ax.grid(axis="x", visible=False)
        axes[r, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.6, borderaxespad=0)
    style.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap-dir", type=Path, default=RESULTS / "02_inputs/group_bootstrap")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "08_demographic")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pops = [p for group in GROUPS.values() for p in group]
    draws = pd.read_csv(args.bootstrap_dir / "group_draws.csv.gz")
    points = pd.read_csv(args.bootstrap_dir / "group_trajectories.csv")
    draws = draws[draws.population_id.isin(pops)]
    points = points[points.population_id.isin(pops)]

    traj = trajectories(draws, points)
    years = sorted(points.Year.unique())
    change = changes(draws, points, years[0], years[-1])

    traj.to_csv(args.output_dir / "group_trajectories.csv", index=False)
    change.to_csv(args.output_dir / "group_change_2017_2024.csv", index=False)
    sources.SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    plot(traj, sources.SUPPLEMENT / "figS3_group_trajectories")

    show = change[change.variable.isin(VARIABLES)].copy()
    show["change"] = show.apply(lambda r: f"{r.change_pp:+.1f} ({r.change_p025:+.1f} to {r.change_p975:+.1f})", axis=1)
    print(show.pivot(index="population_id", columns="variable", values="change").loc[pops].to_string())
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
