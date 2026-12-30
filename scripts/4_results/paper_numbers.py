#!/usr/bin/env python3
"""Every number quoted in the paper, in paper order, formatted as it is written in the text.

Reads the outputs of the other results scripts and the demographic stage, so run_pipeline.sh runs it last.
Sections: (1) observed trajectories by state and demographic group; (2) the AHS-PrEP association, the
PrEP -> AHS feedback profile and projected AHS; (3) effects of reducing AHS, pooled, by state and in
the sensitivity analyses; then Methods counts and supplement diagnostics. Results are given for each main
feedback value (-0.15, 0 the reference, +0.075). Each line names its source file.
Intervals are 95% unless marked IQR.

Output: results/paper/paper_numbers.md
"""

from __future__ import annotations

from pathlib import Path
import sys

import arviz as az
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config.fit import BOOTSTRAP_DRAWS, FIT_DRAWS  # noqa: E402
from config.projection import N_SAMPLES  # noqa: E402
from reporting import sources  # noqa: E402
from reporting.style import MEASURE_LABELS  # noqa: E402

PAPER, DATA = sources.PAPER, sources.SOURCE_DATA
IN = sources.RESULTS / "02_inputs"
GROUPS = {"black_nh": "Black, non-Hispanic", "hispanic_latino": "Hispanic/Latino", "white_nh": "White, non-Hispanic",
          "age_under_24": "age 18–24", "age_25_34": "age 25–34", "age_35_plus": "age ≥35"}
FEEDBACK = {"neg15": "feedback −0.15 (affirming care)", "0": "no feedback (reference)",
            "pos075": "feedback +0.075 (best fit)"}
VALUES = sources.FEEDBACK_VALUES
lines: list[str] = []


def out(text: str = "") -> None:
    lines.append(text)


def pct(x: float, signed: bool = False) -> str:
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


def signed(x: float) -> str:
    return pct(x, signed=True)


def two(x: float) -> str:
    return f"{x:.2f}"


def pp(x: float) -> str:
    return f"{x:+.1f} points"


def ci(m: float, lo: float, hi: float, f=lambda v: f"{v:.1f}") -> str:
    return f"{f(m)} (95% {f(lo)} to {f(hi)})"


def count(x: float) -> str:
    return f"{x:,.0f}"


def trajectories() -> None:
    out("## 1. Observed trajectories")
    out("")
    nat = pd.read_csv(DATA / "fig1_national.csv").set_index("survey_year")
    out("National (Fig. 1), AMIS 2017 to 2024, national weights, 95% intervals. [source_data/fig1_national.csv]")
    out("")
    series = {"stigma_ahs": "Anticipated healthcare stigma, as measured",
              "stigma_ahs_adjusted": "Anticipated healthcare stigma, wording-adjusted",
              "ehs": "Experienced healthcare stigma"} | {m: label for m, label in MEASURE_LABELS.items()
                                                         if m != "stigma_ahs"}
    for col, label in series.items():
        a, b = nat.loc[2017], nat.loc[2024]
        out(f"- **{label}:** {ci(a[col], a[f'{col}_low'], a[f'{col}_high'], pct)} in 2017, "
            f"{ci(b[col], b[f'{col}_low'], b[f'{col}_high'], pct)} in 2024 ({pp(b[col] - a[col])}); "
            f"2022 {pct(nat.loc[2022, col])} (2021 {pct(nat.loc[2021, col])}).")
    out("")
    sc = pd.read_csv(DATA / "figS2_state_changes.csv")
    out(f"By state (supplement heatmap), primary states: {sc.state.nunique()}. Levels are medians across states; "
        "changes 2018 to 2024 in percentage points; 'clear' = 95% interval of the change excludes zero. "
        "AHS is wording-adjusted. [source_data/figS2_state_changes.csv]")
    out("")
    for m, g in sc.groupby("measure", sort=False):
        low, high = g.loc[g.level_2024.idxmin()], g.loc[g.level_2024.idxmax()]
        down, up = g.loc[g.change.idxmin()], g.loc[g.change.idxmax()]
        clear = "; ".join(f"{d} in all {len(h)} states" if len(h) == len(g) else
                          f"{d} in {', '.join(f'{r.state} ({pp(r.change)})' for r in h.itertuples())}"
                          for d, h in g[g.direction != "no clear change"].groupby("direction"))
        out(f"- **{MEASURE_LABELS[m]}:** {pct(g.level_2018.median())} in 2018, {pct(g.level_2024.median())} in 2024; "
            f"2024 range {low.state} {pct(low.level_2024)} to {high.state} {pct(high.level_2024)}. "
            f"Median change {pp(g.change.median())} ({down.state} {pp(down.change)} to {up.state} {pp(up.change)}). "
            f"Clear change: {clear or 'none'}.")
    out("")
    gc = pd.read_csv(sources.RESULTS / "08_demographic/group_change_2017_2024.csv")
    out("Demographic groups, national weights, 2017 to 2024 (AHS as measured, not wording-adjusted). "
        "* = 95% interval excludes zero. [results/08_demographic/group_change_2017_2024.csv]")
    out("")
    for v in ("prep_used", "stigma_ahs", "stigma_gss", "stigma_family"):
        g = gc[gc.variable == v].set_index("population_id").loc[list(GROUPS)]
        items = ", ".join(f"{GROUPS[p]} {r.estimate_2017:.1f}% to {r.estimate_2024:.1f}% "
                          f"({pp(r.change_pp)}{'*' if r.interval_excludes_zero else ''})" for p, r in g.iterrows())
        out(f"- **{MEASURE_LABELS[v]}:** {items}.")
    out("")


def relationship() -> None:
    out("## 2. The AHS–PrEP association, the PrEP → AHS feedback profile and projected AHS")
    out("")
    a = pd.read_csv(DATA / "ahs_prep_association.csv").iloc[0]
    out("- Pooled prevalence ratio of PrEP use, AHS vs none (AMIS 2017–2021): "
        f"{ci(a.pooled_apr, a.pooled_low, a.pooled_high, two)}; "
        f"states after pooling {a.state_pooled_min:.2f} to {a.state_pooled_max:.2f} "
        f"(unpooled {a.state_unpooled_min:.2f} to {a.state_unpooled_max:.2f}). [source_data/ahs_prep_association.csv]")
    st = pd.read_csv(IN / "stigma_types_prep.csv").query("model == 'mutually_adjusted'").set_index("term")
    out("- Stigma measures and PrEP use, mutually adjusted prevalence ratios (AMIS 2017–2021): " + "; ".join(
        f"{MEASURE_LABELS[t]} {ci(r.pr, r.low, r.high, two)}" for t, r in st.iterrows())
        + ". [results/02_inputs/stigma_types_prep.csv]")
    w = pd.read_csv(IN / "wording/shift_2022.csv").set_index("measure")
    est = w["estimate"]
    out(f"- 2022 item change, AMIS 2022 vs 2021 (log-odds): AHS {est['ahs']:.3f} (SE {w.loc['ahs', 'se']:.3f}); "
        f"unchanged items: experienced healthcare stigma {est['ehs']:.2f}, general social {est['gss']:.2f}, "
        f"family {est['family']:.2f}. [results/02_inputs/wording/shift_2022.csv]")
    bb = pd.read_csv(sources.FEEDBACK_PROFILE / "best_b.csv").set_index("inputs")
    for inputs, label in (("adjusted", "wording-adjusted AHS"),
                          ("unadjusted", "AHS not adjusted for the 2022 item change")):
        r = bb.loc[inputs]
        out(f"- PrEP → AHS feedback best fitting the observed trends ({label}; {r.draws:.0f} draws): "
            f"{ci(r.best_b_median, r.best_b_low, r.best_b_high, lambda v: f'{v:+.2f}' if round(v, 2) == round(v, 3) else f'{v:+.3f}')}; "
            f"{100 * r.share_b_le_0:.0f}% of draws at or below 0. [results/05_sensitivity/feedback_profile/best_b.csv]")
    # Scoring check: the same saved unit losses, summed over a subset of the geographic levels (no refit).
    prof = pd.read_csv(sources.FEEDBACK_PROFILE / "profile_adjusted.csv")
    level = np.where(prof.unit.eq("USA"), "nation", np.where(prof.unit.str.startswith("div_"), "division", "state"))
    parts = []
    for label, keep in (("nation, divisions and states (as fitted)", {"nation", "division", "state"}),
                        ("states only", {"state"}), ("nation and divisions only", {"nation", "division"})):
        loss = prof[np.isin(level, list(keep))].groupby(["draw", "b"]).loss.sum().reset_index()
        best = loss.loc[loss.groupby("draw").loss.idxmin(), "b"]
        parts.append(f"{label} {ci(best.median(), best.quantile(0.025), best.quantile(0.975), lambda v: f'{v:+.3f}')}, "
                     f"{100 * (best <= 0).mean():.0f}% at or below 0")
    out("- Feedback profile by the geographic levels scored (wording-adjusted AHS; saved unit losses re-summed, "
        "no refit): " + "; ".join(parts) + ". [results/05_sensitivity/feedback_profile/profile_adjusted.csv]")
    t = pd.read_csv(DATA / "fig2_ahs_trajectories.csv", dtype={"feedback": str}).set_index(["feedback", "arm", "year"])
    for f, label in FEEDBACK.items():
        b0, b1 = t.loc[(f, "no_intervention", 2026)], t.loc[(f, "no_intervention", 2036)]
        h = t.loc[(f, "ahs_halved", 2036)]
        out(f"- AHS, primary states combined (MSM-weighted; Fig. 2), {label}: {pct(b0['median'])} in 2026 to "
            f"{ci(b1['median'], b1.low, b1.high, pct)} in 2036 without intervention; "
            f"{pct(h['median'])} with AHS halved "
            f"({b1['median'] - h['median']:.1f} points removed). [source_data/fig2_ahs_trajectories.csv]")
    pa = pd.read_csv(DATA / "projected_ahs_by_state.csv")
    out(f"- Projected 2036 AHS without intervention, median state (observed 2024: {pct(pa.observed_2024.median())}): "
        + "; ".join(f"{label} {pct(pa[f'{f}_2036'].median())}" for f, label in FEEDBACK.items()) + ".")
    top = pa[pa.pos075_share_above_30 >= 0.3].sort_values("pos075_2036", ascending=False)
    listed = ", ".join(
        f"{r['state']} {pct(r['observed_2024'])} → {pct(r['pos075_2036'])} "
        f"({100 * r['pos075_share_above_30']:.0f}% of draws; no feedback {pct(r['0_2036'])})" for _, r in top.iterrows())
    out("- States with ≥30% of draws above 30% AHS in 2036 (feedback +0.075): " + (listed or "none")
        + ". [source_data/projected_ahs_by_state.csv]")
    ob = pd.read_csv(DATA / "figS7_nonusers_observed.csv").set_index("survey_year")
    cycles = "; ".join(f"{y} ratio {r.ratio:.2f} (95% {r.ratio_low:.2f} to {r.ratio_high:.2f}), "
                       f"PrEP {100 * r.prep:.0f}%, AHS {100 * r.ahs:.1f}% vs {100 * r.ahs_nonusers:.1f}% "
                       "among non-users"
                       for y, r in ob.iterrows())
    out("- Who remains without PrEP, observed (national, AHS as measured; ratio = AHS among PrEP non-users ÷ AHS "
        "among all men): " + cycles + ". [source_data/figS7_nonusers_observed.csv]")
    pj = pd.read_csv(DATA / "figS7_nonusers_projected.csv").set_index(["run", "year", "measure"])
    runs = {("observed", 2018): "2017-18", ("observed", 2024): "2023-24"}
    for f, label in FEEDBACK.items():
        runs[(f"{f}_no_intervention", 2036)] = f"2036, {label}"
    runs[("0_ahs_halved", 2036)] = "2036, AHS halved"
    def nonusers(run, y):
        q = pj.loc[(run, y, "ahs_nonusers")]
        return ci(q["median"], q["low"], q["high"], pct)

    out("- Who remains without PrEP, primary states combined (supplement figure; MSM-weighted, wording-adjusted; "
        "AHS among all men → among PrEP non-users, ratio): " + "; ".join(
            f"{label} {pct(pj.loc[(run, y, 'ahs_all'), 'median'])} → {nonusers(run, y)}, "
            f"×{pj.loc[(run, y, 'ratio'), 'median']:.2f}" for (run, y), label in runs.items())
        + ". [source_data/figS7_nonusers_projected.csv]")
    out("")


def effects() -> None:
    out("## 3. Effects of reducing AHS")
    out("")
    t1 = pd.read_csv(sources.MAIN / "table1_effects.csv")
    ref = t1[t1.feedback.eq(0.0)]
    out(f"Pooled over the primary states; infections averted 2025–2036. Baseline infections 2025–2036: "
        f"{count(ref.baseline_cumulative_median.iloc[0])} (no feedback). [main/table1_effects.csv]")
    out("")
    labels = {VALUES[f]: label for f, label in FEEDBACK.items()}
    for r in t1.itertuples():
        out(f"- **{r.scenario}, {labels[r.feedback]}:** {ci(r.averted_median, r.averted_low, r.averted_high, count)} "
            f"averted, {pct(r.averted_pct_median)} of baseline "
            f"({pct(r.averted_pct_low)} to {pct(r.averted_pct_high)}); 2036 incidence "
            f"{ci(r.incidence_pct_median, r.incidence_pct_low, r.incidence_pct_high, signed)}.")
    out("")
    sd = pd.read_csv(DATA / "fig3_strategy_difference.csv", dtype={"feedback": str}).set_index("feedback")
    out("Halving AHS minus stigma-resilient services, infections averted 2025–2036, paired within draws. "
        "[source_data/fig3_strategy_difference.csv]")
    out("")
    for p, label in FEEDBACK.items():
        r = sd.loc[p]
        out(f"- **{label[0].upper() + label[1:]}:** {ci(r['median'], r['low'], r['high'], lambda v: f'{v:+,.0f}')}; "
            f"halving AHS higher in {100 * r['share_halving_higher']:.0f}% of draws.")
    out("")
    ts = pd.read_csv(sources.SUPPLEMENT / "tableS_state_effects.csv")
    out("By state, halving AHS (medians; 2036 incidence change, infections averted, per 100,000 MSM per year). "
        "[supplement/tableS_state_effects.csv]")
    out("")
    for p, label in FEEDBACK.items():
        g = ts[ts.feedback == VALUES[p]]
        inc = g.sort_values("incidence_change_2036_pct_median")
        change = inc.incidence_change_2036_pct_median

        def top(col, fmt):
            return ", ".join(f"{r.state} {fmt(r[col])}" for _, r in g.nlargest(3, col).iterrows())
        out(f"- **{label[0].upper() + label[1:]}:** median state {signed(change.median())}; range "
            f"{inc.state.iloc[0]} {signed(change.iloc[0])} to {inc.state.iloc[-1]} {signed(change.iloc[-1])}. "
            f"Most averted: {top('infections_averted_median', count)}. "
            f"Per 100,000 MSM per year: {top('averted_per_100k_msm_year_median', lambda x: f'{x:.1f}')}.")
    for col, name in (("averted_per_100k_msm_year_median", "per 100,000 MSM per year"),
                      ("infections_averted_median", "infections averted")):
        w = ts.pivot(index="state", columns="feedback", values=col)
        rho = w.corr(method="spearman").to_numpy()[[0, 0, 1], [1, 2, 2]]
        out(f"- State ranking across feedback values ({name}): Spearman correlation "
            f"{rho.min():.2f} to {rho.max():.2f}.")
    v = pd.read_csv(DATA / "fig4_variance_shares.csv").set_index("factor")
    v.columns = v.columns.astype(str)
    names = {"burden": "baseline infection rate", "gap": "AHS points removed",
             "prep_per_point": "PrEP gain per AHS point"}
    for p, label in FEEDBACK.items():
        out(f"- Share of between-state variation in infections averted per MSM ({label}): "
            + ", ".join(f"{names[f]} {100 * v.loc[f, p]:.0f}%" for f in names)
            + ". [source_data/fig4_variance_shares.csv]")
    out("")
    out("Sensitivity, halving AHS, pooled. [supplement/tableS11_sensitivity.csv]")
    out("")
    for r in pd.read_csv(sources.SUPPLEMENT / "tableS11_sensitivity.csv").itertuples():
        out(f"- **{r.analysis}:** {ci(r.averted, r.averted_low, r.averted_high, count)} averted "
            f"({pct(r.averted_pct)}); 2036 incidence "
            f"{ci(r.incidence_pct, r.incidence_pct_low, r.incidence_pct_high, signed)}.")
    out("")


def methods_and_supplement() -> None:
    out("## Methods counts")
    out("")
    screen = pd.read_csv(IN / "state_screen/state_effective_n_screen.csv")
    spec = pd.read_csv(sources.SUPPLEMENT / "tableS_model_specification.csv")
    idata = az.from_netcdf(IN / "epi_fit/posterior.nc")
    post = idata.posterior.sizes
    out(f"- States passing the primary screen: {int(screen.primary_precision_screen.sum())}; stricter screen: "
        f"{int(screen.strict_precision_screen.sum())}. [results/02_inputs/state_screen/state_effective_n_screen.csv]")
    out(f"- Respondent-bootstrap replicates: {BOOTSTRAP_DRAWS}; "
        f"prevention-system model fits per specification: {FIT_DRAWS}; "
        f"paired simulations per scenario run: {N_SAMPLES}. [config/fit.py, config/projection.py]")
    out(f"- Permitted off-diagonal pathways: {spec.component.str.startswith('Pathway regularization').sum()}. "
        "[supplement/tableS_model_specification.csv]")
    out(f"- HIV incidence model posterior: {post['chain']} chains × {post['draw']} draws "
        f"= {post['chain'] * post['draw']:,}.")
    out("")
    out("## Supplement diagnostics")
    out("")
    diag = az.summary(idata, kind="diagnostics")
    out(f"- HIV incidence model fit: {int(idata.sample_stats.diverging.sum())} divergences, "
        f"maximum R-hat {diag.r_hat.max():.2f}, minimum bulk ESS {diag.ess_bulk.min():.0f}, "
        f"minimum tail ESS {diag.ess_tail.min():.0f}. [results/02_inputs/epi_fit/posterior.nc]")
    cal = pd.read_csv(DATA / "tableS9_epi_calibration.csv")
    out("- HIV incidence model calibration, observed in the 90% interval (median absolute error): " + "; ".join(
        f"{r.outcome} {r.period} {100 * r.coverage_90:.0f}% ({r.median_abs_error_pct:.1f}%)" for r in cal.itertuples())
        + ". [source_data/tableS9_epi_calibration.csv]")
    d = pd.read_csv(DATA / "figS5_dynamic_fit.csv")
    d["error"] = 100 * (d.fitted_median - d.observed).abs()
    by = d.groupby("measure").agg(mae=("error", "mean"), covered=("covered", "mean")).loc[list(MEASURE_LABELS)]
    out("- Prevention-system model fit, mean absolute error in points "
        "(share of observed values consistent with the fit): "
        + "; ".join(f"{MEASURE_LABELS[m]} {r.mae:.1f} ({100 * r.covered:.0f}%)" for m, r in by.iterrows())
        + f"; overall {100 * d.covered.mean():.0f}%. [source_data/figS5_dynamic_fit.csv]")


def main() -> None:
    out("# Paper numbers")
    out("")
    out("Generated by scripts/4_results/paper_numbers.py; sources are relative to results/paper/ unless they start "
        "with results/.")
    out("")
    trajectories()
    relationship()
    effects()
    methods_and_supplement()
    (PAPER / "paper_numbers.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {PAPER / 'paper_numbers.md'}")


if __name__ == "__main__":
    main()
