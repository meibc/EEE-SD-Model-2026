#!/usr/bin/env python3
"""Supplement: dose-response of the two AHS strategies (the comparison in Fig. 3 across intervention sizes).

Fig. S   Infections averted 2025-2036, summed over the primary states within each draw, against intervention
         size (10-100%), for reducing anticipated healthcare stigma (AHS) by that share of its 2024 level and for
         stigma-resilient services closing that share of the PrEP gap for men with AHS (1 - r), AHS unchanged;
         one panel per PrEP -> AHS feedback value; median and 95% interval across draws. Both strategies scale the
         same term, A(1 - r), and at 100% they meet for every feedback value (both give all men the PrEP use of men
         without AHS). AHS cuts are set from the 2024 level and held, so a 0% cut is holding AHS at its 2024 level
         (the paper's hold scenario), which averts infections whenever baseline AHS rises: slightly without
         feedback, more with positive feedback. Without feedback the two curves therefore differ at small sizes
         and nearly coincide from about 40% up (equal at 50% to within 1%). The dotted line marks
         halving AHS; the services size that averts as many infections is the equivalent size (per draw, by linear
         interpolation on that draw's services curve; median and 95% interval in the source data).
         Equal percentages are not equal effort or cost.

Inputs: results/04_scenarios/dose_response/<primary_fb_*>/ (scripts/3_model/05 with
config.interventions.DOSE_SCENARIOS).
Outputs: results/paper/supplement/figS_dose_response.{png,pdf}; in results/paper/source_data/,
figS_dose_response.csv (averted by feedback, strategy and size) and figS_dose_equivalence.csv.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config.interventions import DOSE_LEVELS  # noqa: E402
from reporting import sources, style  # noqa: E402
from reporting.summaries import END_YEAR, interval, primary_states  # noqa: E402

DOSE = sources.RESULTS / "04_scenarios/dose_response"
RUNS = {k: DOSE / p.name for k, p in sources.FEEDBACK.items()}
STRATEGIES = {"ahs": ("-", "o", "Reduce anticipated healthcare stigma"),
              "services": ("--", "s", "Stigma-resilient services")}


def averted_draws() -> pd.DataFrame:
    """Infections averted 2025-2036 (primary states summed within draw) by feedback, strategy, size and draw;
    size 0 is added as zero."""
    states, rows = primary_states(), []
    for feedback, path in RUNS.items():
        e = pd.read_csv(path / "scenario_endpoint_epi_draws.csv.gz")
        e = e[e["unit_id"].isin(states) & e["variable"].eq("incidence_cumulative") & e["year"].eq(END_YEAR)
              & e["scenario"].str.startswith("dose_")]
        t = e.groupby(["scenario", "draw"])[["baseline", "scenario_value"]].sum()
        a = (t["baseline"] - t["scenario_value"]).rename("averted").reset_index()
        parts = a["scenario"].str.extract(r"dose_(\w+)_(\d+)")
        rows.append(a.assign(feedback=feedback, strategy=parts[0], size=parts[1].astype(int)).drop(columns="scenario"))
    d = pd.concat(rows, ignore_index=True)
    # Size 0: services is the baseline (zero); an AHS cut of 0% still holds AHS at its 2024 level, i.e. the paper's
    # ahs_no_worsening scenario (same bundle and seed, so the draws are paired)
    zero = (d.loc[d["strategy"].eq("services"), ["feedback", "strategy", "draw"]].drop_duplicates()
            .assign(size=0, averted=0.0))
    held = []
    for feedback, path in sources.FEEDBACK.items():
        e = pd.read_csv(path / "scenario_endpoint_epi_draws.csv.gz")
        e = e[e["unit_id"].isin(states) & e["variable"].eq("incidence_cumulative") & e["year"].eq(END_YEAR)
              & e["scenario"].eq("ahs_no_worsening")]
        t = e.groupby("draw")[["baseline", "scenario_value"]].sum()
        held.append((t["baseline"] - t["scenario_value"]).rename("averted").reset_index()
                    .assign(feedback=feedback, strategy="ahs", size=0))
    return pd.concat([zero, *held, d], ignore_index=True)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    keys = ["feedback", "strategy", "size"]
    return (pd.DataFrame.from_dict({k: interval(g["averted"]) for k, g in d.groupby(keys)}, orient="index")
            .rename_axis(keys))


def equivalence(d: pd.DataFrame, target: int = 50) -> pd.DataFrame:
    """Per draw, the services size that averts as many infections as reducing AHS by ``target``% (linear
    interpolation; above 100% when even closing the whole gap averts fewer); summarized by feedback value."""
    out = {}
    for feedback, g in d.groupby("feedback"):
        w = g.pivot_table(index="draw", columns=["strategy", "size"], values="averted")
        sizes = np.array([0, *DOSE_LEVELS], dtype=float)
        eq = []
        for _, r in w.iterrows():
            curve, goal = r["services"].reindex(sizes.astype(int)).to_numpy(), r[("ahs", target)]
            if goal > curve[-1]:
                eq.append(np.inf)
            else:
                eq.append(float(np.interp(goal, curve, sizes)) if np.all(np.diff(curve) > 0) else np.nan)
        eq = np.array(eq)
        s = interval(eq[np.isfinite(eq)])
        s["share_above_100"] = float(np.mean(np.isinf(eq)))
        s["share_services_bigger"] = float(np.mean(eq > target))  # services must be larger than the AHS cut
        out[feedback] = s
    return pd.DataFrame(out).T.rename_axis("feedback")


def figure(s: pd.DataFrame, eq: pd.DataFrame) -> plt.Figure:
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH, 2.6), sharey=True)
    ymax = s["high"].max() / 1000 * 1.05
    for ax, feedback in zip(axes, RUNS):
        for strategy, (ls, marker, label) in STRATEGIES.items():
            x = s.loc[(feedback, strategy)]
            ax.fill_between(x.index, x["low"] / 1000, x["high"] / 1000, color=style.INK, alpha=0.08, lw=0)
            ax.plot(x.index, x["median"] / 1000, ls=ls, marker=marker, ms=3.5, lw=1.2, color=style.INK,
                    mfc="white" if strategy == "services" else style.INK, label=label)
        goal = s.loc[(feedback, "ahs", 50), "median"] / 1000
        e = eq.loc[feedback, "median"]
        ax.axhline(goal, color=style.MUTED, lw=0.8, ls=":", zorder=0)
        if np.isfinite(e):
            ax.plot([e, e], [0, goal], color=style.MUTED, lw=0.8, ls=":")
            ax.annotate(f"services ≈ {e:.0f}%", xy=(e, goal), xytext=(4, -12), textcoords="offset points",
                        color=style.MUTED, fontsize=style.FONT)
        ax.set_title(style.LABELS[feedback])
        ax.set_xlim(0, 102)
        ax.set_ylim(0, ymax)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Intervention size (%)")
    axes[0].set_ylabel("HIV infections averted, 2025–2036 (thousands)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    return fig


def main() -> None:
    d = averted_draws()
    s, eq = summary(d), equivalence(d)
    sources.SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    s.round(1).to_csv(sources.SOURCE_DATA / "figS_dose_response.csv")
    eq.round(3).to_csv(sources.SOURCE_DATA / "figS_dose_equivalence.csv")
    style.save(figure(s, eq), sources.SUPPLEMENT / "figS_dose_response")
    print(s.loc[(slice(None), slice(None), [50, 100]), ["median", "low", "high"]].round(0).to_string())
    print(eq.round(2).to_string())


if __name__ == "__main__":
    main()
