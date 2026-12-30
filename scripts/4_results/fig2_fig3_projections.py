#!/usr/bin/env python3
"""Results, section 2: projections over time (Figs 2 and 3).

Fig. 2   Anticipated healthcare stigma (AHS), the primary states combined (state values weighted by MSM
         population, the weights of the HIV incidence model): observed 2017-18 to 2023-24 (wording-adjusted, as in the
         model; median and 95% interval across respondent-bootstrap draws), then 2024-2036 without intervention
         for each PrEP -> AHS feedback value (-0.15 affirming care, 0 the reference, +0.075 the best fit to the
         wording-adjusted trends; median and 95% interval across draws), and AHS halved from its 2024 level, drawn
         for no feedback (the target is capped at each setting's own baseline: the halved paths differ in 2026, before
         the intervention starts, and by less than 0.2 points from 2028 on). Also observed AHS as
         measured (not adjusted for the 2022 item change; its projection is in the sensitivity analyses).
Fig. 3   HIV infections averted 2025-2036, summed over the primary states within each draw, by feedback value,
         for halving AHS, stigma-resilient services (half the PrEP gap for men with AHS closed, AHS unchanged)
         and holding AHS at or below its 2024 level; median and 95% interval across draws.
Fig. S   Change in annual HIV incidence over 2024-2036, pooled over the primary states, relative to the paired
         baseline, for the three scenarios at each feedback value (the time course behind Fig. 3).

Outputs: results/paper/main/fig2_ahs_projections.{png,pdf} and fig3_hiv_infections_averted.{png,pdf};
results/paper/supplement/figS_incidence_trajectories.{png,pdf}; in results/paper/source_data/, fig3_ahs_observed.csv,
fig3_ahs_trajectories.csv, fig3_averted.csv, fig3_strategy_difference.csv (halving AHS minus services, paired
within draws) and fig3_incidence_trajectories.csv.
"""

from __future__ import annotations

from pathlib import Path
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reporting import sources, style  # noqa: E402
from data.state_inputs import StateInputs  # noqa: E402
from reporting.summaries import END_YEAR, averted_by_draw, interval, primary_states  # noqa: E402

MAIN, SUPPLEMENT, DATA = sources.MAIN, sources.SUPPLEMENT, sources.SOURCE_DATA
START_YEAR = 2024
FIRST_YEAR = 2018
PERIOD_LABELS = {2018: "2017–18", 2020: "2019–20", 2022: "2021–22", 2024: "2023–24"}
SCENARIOS = {"halve_ahs": "Halve anticipated healthcare stigma",
             "ahs_no_worsening": "Hold anticipated healthcare stigma at its 2024 level",
             "resilient_services": "Stigma-resilient services"}
# Fig. 3: feedback values on the x-axis and how each scenario is drawn (one ink colour; strategies differ by line
# style and marker, so colour stays reserved for the feedback values in Fig. 2)
AVERTED_RUNS = sources.FEEDBACK
AVERTED_X = sources.FEEDBACK_VALUES
AVERTED_STYLE = {"halve_ahs": ("-", "o", "Halve anticipated\nhealthcare stigma", -0.005),
                 "resilient_services": ("--", "s", "Stigma-resilient services", 0.005),
                 "ahs_no_worsening": (":", "D", "Hold anticipated healthcare\nstigma at its 2024 level", -0.005)}
# (line style, marker, label, x dodge)


def _summarize(values: pd.Series, keys: list[str]) -> pd.DataFrame:
    return pd.DataFrame.from_dict({k: interval(g) for k, g in values.groupby(keys)}, orient="index").rename_axis(keys)


def msm_weights() -> pd.Series:
    """MSM population by primary state (inputs/msm_state_population.csv, median)."""
    return pd.read_csv(sources.MSM_POPULATION).set_index("state")["median"].reindex(primary_states())


def pooled(values: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """MSM-weighted mean of ``cols`` across states (unit_id) within ``keys``."""
    w = values["unit_id"].map(msm_weights())
    weighted = values[cols].mul(w, axis=0).assign(w=w, **{k: values[k] for k in keys}).groupby(keys).sum()
    return weighted[cols].div(weighted["w"], axis=0)


def observed_ahs(path: Path = sources.INPUT_DRAWS) -> pd.DataFrame:
    """Observed AHS (percent; wording-adjusted, or as measured from the unadjusted inputs) for the primary states
    combined (MSM-weighted) per respondent-bootstrap draw, summarized across draws, by period."""
    inputs = StateInputs.load(path)
    states = primary_states()
    cols = [inputs.unit_ids.index(s) for s in states]
    x = 100 * inputs.observed_draws[:, cols, inputs.v_names.index("stigma_ahs")]       # draw x state x period
    w = msm_weights().to_numpy()
    pooled_draws = np.einsum("dsp,s->dp", x, w / w.sum())
    summary = {int(y): interval(pooled_draws[:, i]) for i, y in enumerate(inputs.years)}
    return pd.DataFrame(summary).T.rename_axis("year")


def ahs_trajectories(runs: dict[str, Path]) -> pd.DataFrame:
    """AHS (percent) for the primary states combined (MSM-weighted) per draw, then summarized across draws,
    by feedback value, year and arm (no intervention, AHS halved)."""
    states = primary_states()
    out = {}
    for feedback, path in runs.items():
        s = pd.read_csv(path / "scenario_endpoint_dynamic_draws.csv.gz")
        s = s[s["unit_id"].isin(states) & s["variable"].eq("stigma_ahs") & s["scenario"].eq("halve_ahs")]
        per_draw = 100 * pooled(s, ["year", "draw"], ["baseline", "scenario_value"])
        arms = {"no_intervention": "baseline", "ahs_halved": "scenario_value"}
        out[feedback] = pd.concat({arm: _summarize(per_draw[col], ["year"]) for arm, col in arms.items()},
                                  names=["arm"])
    return pd.concat(out, names=["feedback"])


def incidence_trajectories(runs: dict[str, Path]) -> pd.DataFrame:
    """Change (percent) in annual incidence summed over the primary states, per draw relative to the paired
    baseline, by feedback value, scenario and year."""
    states = primary_states()
    out = {}
    for feedback, path in runs.items():
        e = pd.read_csv(path / "scenario_endpoint_epi_draws.csv.gz")
        e = e[e["unit_id"].isin(states) & e["variable"].eq("incidence") & e["scenario"].isin(SCENARIOS)]
        t = e.groupby(["scenario", "year", "draw"])[["baseline", "scenario_value"]].sum()
        out[feedback] = _summarize(100 * (t["scenario_value"] / t["baseline"] - 1), ["scenario", "year"])
    return pd.concat(out, names=["feedback"])


def averted_draws(runs: dict[str, Path]) -> pd.Series:
    """Infections averted 2025-2036 summed over the primary states within each draw, by feedback value, scenario
    and draw (draws are paired across scenarios: the same seed and parameter draws)."""
    return pd.concat({feedback: averted_by_draw(path, SCENARIOS) for feedback, path in runs.items()},
                     names=["feedback"])


def averted(draws: pd.Series) -> pd.DataFrame:
    """Summary across draws of infections averted, by feedback value and scenario."""
    return _summarize(draws, ["feedback", "scenario"])


def strategy_difference(draws: pd.Series) -> pd.DataFrame:
    """Halving AHS minus stigma-resilient services, paired within draws, by feedback value: summary across draws
    and the share of draws in which halving AHS averts more."""
    d = (draws.xs("halve_ahs", level="scenario") - draws.xs("resilient_services", level="scenario")).dropna()
    summary = _summarize(d, ["feedback"])
    summary["share_halving_higher"] = [float((d.xs(f, level="feedback") > 0).mean())
                                       for f in summary.index.get_level_values("feedback")]
    return summary


def ahs_figure(ahs: pd.DataFrame, obs: pd.DataFrame, measured: pd.DataFrame | None) -> plt.Figure:
    """Fig. 2: observed and projected anticipated healthcare stigma under the three feedback values. ``obs``:
    observed wording-adjusted values (the model input); ``measured``: as measured, for context (None: left out)."""
    style.apply()
    order = list(ahs.index.get_level_values("feedback").unique())
    observed = float(obs.loc[START_YEAR, "median"])
    c_un = style.UNADJUSTED
    fig, a = plt.subplots(figsize=(style.WIDTH, 3.0))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.97, bottom=0.12)
    a.axvspan(FIRST_YEAR - 0.5, START_YEAR, color="#f4f4f4", zorder=0, lw=0)
    a.errorbar(obs.index, obs["median"], yerr=[obs["median"] - obs["low"], obs["high"] - obs["median"]],
               color=style.OBSERVED, marker="D", ms=3.5, lw=1.6, elinewidth=0.8, capsize=0, zorder=4)
    if measured is not None:
        o = measured
        a.errorbar(o.index + 0.15, o["median"], yerr=[o["median"] - o["low"], o["high"] - o["median"]], color=c_un,
                   marker="s", ms=3.2, mfc="white", lw=1.2, ls="--", elinewidth=0.7, capsize=0, zorder=4)
        a.text(START_YEAR - 0.2, o.loc[START_YEAR, "median"] + 0.6, "As measured", fontsize=style.FONT, color=c_un,
               ha="right", va="bottom")
        a.text(START_YEAR - 0.2, observed - 1.4, "Wording-adjusted\n(model input)", fontsize=style.FONT,
               color=style.OBSERVED, ha="right", va="top")
    else:
        a.text(START_YEAR - 0.2, observed - 1.4, "Observed\n(wording-adjusted)", fontsize=style.FONT,
               color=style.OBSERVED, ha="right", va="top")
    a.text(2021, 0.6, "Observed", fontsize=style.FONT, color=style.MUTED, ha="center")
    a.text(2025.2, 0.6, "Projected", fontsize=style.FONT, color=style.MUTED, ha="left")
    halved = ahs.loc[("0", "ahs_halved")]          # no-feedback path; the other settings differ by <0.2 points from 2028
    x = [START_YEAR] + list(halved.index)
    a.plot(x, [observed] + list(halved["median"]), color=style.MUTED, lw=1.3, ls="--")
    a.text(2028.4, halved["median"].iloc[-1] + 0.35, "Halved", fontsize=style.FONT, color=style.MUTED,
           va="bottom")
    for feedback in order:
        c, base = style.COLORS[feedback], ahs.loc[(feedback, "no_intervention")]
        yb = [observed] + list(base["median"])
        a.fill_between(x, [observed] + list(base["low"]), [observed] + list(base["high"]), color=c, alpha=0.12, lw=0)
        a.plot(x, yb, color=c, lw=2, marker=style.MARKERS[feedback], ms=4, markevery=[len(x) - 1],
               label=style.LABELS[feedback])                # marker at 2036 only
    a.set_xlim(FIRST_YEAR - 0.5, 2039.3)
    a.spines["bottom"].set_bounds(FIRST_YEAR - 0.5, 2036.5)
    a.set_xticks(range(FIRST_YEAR, 2037, 2))
    a.set_xticklabels([PERIOD_LABELS.get(y, str(y)) for y in range(FIRST_YEAR, 2037, 2)], fontsize=style.FONT)
    a.set_ylim(0, None)
    a.yaxis.set_major_locator(plt.MultipleLocator(5))
    a.set_ylabel("Anticipated healthcare stigma (%)")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=1, fontsize=style.FONT, frameon=False,
             handlelength=2.2, borderaxespad=0.2)
    return fig


def averted_figure(averted_: pd.DataFrame) -> plt.Figure:
    """Fig. 3: HIV infections averted 2025-2036 by feedback value, the three scenarios."""
    style.apply()
    fig, b = plt.subplots(figsize=(style.WIDTH, 2.8))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.97, bottom=0.17)
    b.axvline(0, color=style.MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
    feedbacks = list(AVERTED_X)
    xs = np.array([AVERTED_X[f] for f in feedbacks])
    ink = style.INK
    ends = {}
    for code, (ls, marker, label, dx) in AVERTED_STYLE.items():
        d = averted_.xs(code, level="scenario").reindex(feedbacks)
        b.plot(xs + dx, d["median"], color=ink, lw=1.6, ls=ls, zorder=2)
        b.vlines(xs + dx, d["low"], d["high"], color=ink, lw=1.0, zorder=3)
        b.plot(xs + dx, d["median"], marker=marker, color=ink, mfc="white" if marker == "D" else ink, ms=5,
               mew=1.2, ls="none", zorder=4)
        ends[label] = d["median"].iloc[-1]
    span = xs.max() - xs.min()               # x limits follow the feedback values, so they survive a change of values
    pad = 0.15 * span
    gap = 0.16 * max(ends.values())          # direct labels at the right, pushed apart when close
    placed = []
    for label, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        b.text(xs[-1] + 0.055 * span, y, label, fontsize=style.FONT, va="center", ha="left", linespacing=1.1)
    b.set_xlim(xs.min() - pad, xs.max() + 0.45 * span)   # room at the right for the direct labels
    b.spines["bottom"].set_bounds(xs.min() - pad, xs.max() + pad)
    b.set_xticks(xs)
    b.set_xticklabels([style.LABELS[f] for f in feedbacks], fontsize=style.FONT)
    b.set_xlabel(style.FEEDBACK_TITLE)
    b.set_ylim(0, None)
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    b.set_ylabel("HIV infections averted,\n2025–2036")
    return fig


def incidence_figure(incidence: pd.DataFrame) -> plt.Figure:
    """Supplement: change in annual incidence over time, one panel per scenario, each feedback value."""
    style.apply()
    order = list(incidence.index.get_level_values("feedback").unique())
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(style.WIDTH, 2.8), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.82, bottom=0.3, wspace=0.12)
    lo, hi = min(incidence["low"].min(), 0), max(incidence["high"].max(), 0)
    for ax, (code, label) in zip(axes, SCENARIOS.items()):
        ax.axhline(0, color=style.MUTED, lw=0.8)
        for feedback in order:
            d, c = incidence.loc[(feedback, code)], style.COLORS[feedback]
            x = [START_YEAR] + list(d.index)
            ax.fill_between(x, [0] + list(d["low"]), [0] + list(d["high"]), color=c, alpha=0.09, lw=0)
            ax.plot(x, [0] + list(d["median"]), color=c, lw=1.8, marker=style.MARKERS[feedback], ms=4,
                    markevery=[len(x) - 1])            # marker at 2036 only
        ax.set_title(textwrap.fill(label, 30), loc="left", fontsize=style.FONT)   # long names wrap, never overlap
        ax.set_ylim(lo * 1.05, hi * 1.05 + 0.5)
        ax.set_xticks(range(START_YEAR, 2037, 4))
    axes[0].set_ylabel("Change in annual\nHIV incidence (%)")
    handles = [plt.Line2D([], [], color=style.COLORS[f], marker=style.MARKERS[f], lw=1.8, ms=4) for f in order]
    fig.legend(handles, [style.LABELS[f] for f in order], title=style.FEEDBACK_TITLE,
               title_fontsize=style.FONT, loc="lower center", ncol=3, fontsize=style.FONT, bbox_to_anchor=(0.5, 0.0))
    return fig


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    obs, obs_unadjusted = observed_ahs(), observed_ahs(sources.INPUT_DRAWS_UNADJUSTED)
    pd.concat({"adjusted": obs, "unadjusted": obs_unadjusted}, names=["ahs"]).to_csv(DATA / "fig3_ahs_observed.csv")
    ahs, incidence = ahs_trajectories(sources.FEEDBACK), incidence_trajectories(sources.FEEDBACK)
    ahs.to_csv(DATA / "fig3_ahs_trajectories.csv")
    incidence.to_csv(DATA / "fig3_incidence_trajectories.csv")
    draws = averted_draws(AVERTED_RUNS)
    avert = averted(draws)
    avert.to_csv(DATA / "fig3_averted.csv")
    strategy_difference(draws).to_csv(DATA / "fig3_strategy_difference.csv")
    style.save(ahs_figure(ahs, obs, obs_unadjusted), MAIN / "fig2_ahs_projections")
    style.save(averted_figure(avert), MAIN / "fig3_hiv_infections_averted")
    style.save(incidence_figure(incidence), SUPPLEMENT / "figS_incidence_trajectories")
    print(avert["median"].unstack("feedback").round(0).to_string())


if __name__ == "__main__":
    main()
