#!/usr/bin/env python3
"""Supplement: observed PrEP-AHS co-evolution by state (Supplementary figure).

Fig. S   Observed current or past-year PrEP use and anticipated healthcare stigma (AHS) by state over the four
         periods (2017-18 to 2023-24; median across respondent-bootstrap draws), one panel per state, all
         panels on the same axes.
         These co-movements are what the PrEP -> AHS feedback profile (scripts/3_model/06) is fitted to.
         (Projected AHS by state is the supplementary figure in scripts/4_results/table1_fig4_ahs_reduction.py.)

Outputs: results/paper/supplement/figS_coevolution.{png,pdf}; results/paper/source_data/figS_coevolution_paths.csv.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources, style  # noqa: E402
from reporting.summaries import observed_paths, primary_states  # noqa: E402

SUPPLEMENT, DATA = sources.SUPPLEMENT, sources.SOURCE_DATA
PERIOD_LABELS = {2018: "2017–18", 2020: "2019–20", 2022: "2021–22", 2024: "2023–24"}


def figure(paths: pd.DataFrame) -> plt.Figure:
    style.apply()
    states = sorted(primary_states())
    ncol = 6
    nrow = -(-len(states) // ncol)
    fig = plt.figure(figsize=(style.WIDTH, 5.2))
    top = fig.add_gridspec(nrow, ncol, left=0.08, right=0.98, top=0.91, bottom=0.1, hspace=0.35, wspace=0.12)
    wide = paths.pivot_table(index=["state", "year"], columns="measure", values="level").reset_index()
    xmax, ymax = wide["prep_used"].max() * 1.08, wide["stigma_ahs"].max() * 1.12
    for i, s in enumerate(states):
        ax = fig.add_subplot(top[i // ncol, i % ncol])
        d = wide[wide["state"].eq(s)].sort_values("year")
        ax.plot(d["prep_used"], d["stigma_ahs"], color=style.MUTED, lw=1, zorder=1)
        xy = d[["prep_used", "stigma_ahs"]].values
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=style.MUTED, lw=1,
                                                                         mutation_scale=5, shrinkA=2, shrinkB=2))
        ax.scatter(d["prep_used"].iloc[1:-1], d["stigma_ahs"].iloc[1:-1], s=9, color="#9a9a9a", zorder=2, lw=0)
        ax.scatter(d["prep_used"].iloc[[0]], d["stigma_ahs"].iloc[[0]], s=14, color="white", edgecolor=style.INK,
                   zorder=3, lw=0.8)
        ax.scatter(d["prep_used"].iloc[[-1]], d["stigma_ahs"].iloc[[-1]], s=14, color=style.INK, zorder=3)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.text(0.04, 0.93, s, transform=ax.transAxes, fontsize=style.FONT, fontweight="bold", va="top")
        if i % ncol:
            ax.set_yticklabels([])
        if i < len(states) - ncol:                         # x labels on the bottom panel of each column
            ax.set_xticklabels([])
        ax.tick_params(labelsize=style.FONT)
    fig.text(0.53, 0.02, "PrEP use (%)", ha="center")
    fig.text(0.012, 0.5, "Anticipated healthcare stigma (%)", rotation=90, va="center")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec=style.INK, ms=4, label="2017–18"),
                        plt.Line2D([], [], marker="o", ls="", color="#9a9a9a", ms=3, label="2019–20, 2021–22"),
                        plt.Line2D([], [], marker="o", ls="", color=style.INK, ms=4, label="2023–24")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.995), fontsize=style.FONT)
    return fig


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    paths = observed_paths(("prep_used", "stigma_ahs"))
    paths.to_csv(DATA / "figS_coevolution_paths.csv", index=False)
    style.save(figure(paths), SUPPLEMENT / "figS_coevolution")


if __name__ == "__main__":
    main()
