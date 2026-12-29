# EEE-SD-Model-2026

Code for the paper's state-level analysis of anticipated healthcare stigma (AHS) and HIV prevention among men
who have sex with men (MSM) in the United States, 2017-2036. Survey data from the American Men's Internet Survey
(AMIS, 2017-2024) and CDC surveillance are combined in two linked models:

- **Prevention-system model:** how eight survey measures (three stigma measures, disclosure, healthcare visits,
  condomless sex, PrEP use and HIV testing) change together in two-year steps in each of 24 states. PrEP use is
  a mixture of use among men with and without AHS, P = P0 [1 - A (1 - r)], with P0 following logistic diffusion
  toward a state-specific ceiling. Feedback from PrEP use to AHS is a coefficient b, examined at three values.
  The model is fitted to 500 respondent-bootstrap replicates, with shrinkage from the nation to Census divisions
  to states.
- **HIV incidence model:** a reduced-form model of HIV incidence and diagnoses, calibrated to CDC surveillance
  by hierarchical Bayesian estimation, that turns projected PrEP use, condomless sex and HIV testing into
  infections.

The scenarios project both models to 2036 and compare halving AHS, holding AHS at its 2024 level and
stigma-resilient services (halving the gap in PrEP use between men with and without AHS) with the baseline.

## Paper terms and code names

| In the paper | In the code |
|---|---|
| Prevention-system model | the "dynamic model": `models/dynamic/`, `pipeline/dynamic_fit.py` |
| HIV incidence model | the "epi model": `models/epi/`, `pipeline/epi_fit.py` |
| Transition matrix J, drift c | `J`, `drift` (or `u`) |
| Regularization center and scale | `prior_mean`, `prior_tau` (`config/dynamic_*.csv`); drift: `drift_prior_mean`, `drift_prior_tau`, with the scale (1 - persistence target) x 0.70 (`config/specifications.py`) |
| Feedback (-0.15), No feedback (0), Feedback (+0.075) | specifications `primary_fb_neg15`, `primary_fb_0`, `primary_fb_pos075` |
| Sensitivity: feedback +0.15; unadjusted AHS (its best-fitting feedback +0.375 with the all-cycle prevalence ratio; and with no feedback, otherwise as the reference) | `primary_fb_pos15`; `unadjusted_fb_pos375`, `unadjusted_fb_0` |
| Sensitivity: all-cycle prevalence ratio; prevalence ratio attenuated 25% and 50% toward the null; no geographic shrinkage; drift scale 0.35 and 1.4 | `evidence_all_years`; `ratio_attenuated_25`, `ratio_attenuated_50`; `no_hierarchy`; `drift_tight`, `drift_loose` |
| Sensitivity: wider prior on alpha; full PrEP protection (effectiveness 1 instead of 0.75) (HIV incidence model) | `results/02_inputs/epi_fit_alpha_wide`, `epi_fit_full_protection`; bundles and scenarios `alpha_wide`, `prep_full_protection` |
| Halving AHS; holding AHS at its 2024 level; stigma-resilient services | scenarios `halve_ahs`; `ahs_no_worsening`; `resilient_services` |
| Anticipated healthcare stigma; general social stigma; family stigma | `stigma_ahs`; `stigma_gss`; `stigma_family` |
| Disclosure to provider; healthcare provider visit | `out_gid`; `seehcp` |
| Condomless anal sex with a partner of positive or unknown HIV status | `risk_behavior` |
| Past-year PrEP use; HIV testing frequency | `prep_used`; `hivtest12` |

The research bundles keep the array names (`sem_*`, `cdc_*`) of the StigmaScope dashboard's file layout, so the
same reader works for both.

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | The analysis, in run order: `1_data/` (R), `2_evidence/` (R), `3_model/` (Python), `4_results/` (Python), `5_demographic/` (R and Python), `6_dashboard/` (exploratory dashboard) |
| `config/` | Model settings: measures, pathways and regularization (CSV), fitting, projection and scenario settings, model specifications |
| `models/` | Model equations: `dynamic/` (estimation, transforms, PrEP mixture), `epi/` (HIV incidence model), `scenarios/` (interventions) |
| `pipeline/` | Fitting and projection runners, scenario runs and their summaries |
| `data/` | The model-input file and per-unit input containers |
| `artifacts/` | Writer and reader of the research bundle (fitted parameters joined with the HIV incidence model posterior) |
| `core/` | Shared helpers (logit transforms, year grids) |
| `reporting/` | Output paths, summaries and figure style shared by the results scripts |
| `inputs/` | Data inputs (see Data) |

`eee-model-workflow.html` (open in a browser) is a diagram of how the scripts, modules and outputs connect.

## Requirements

- **R** 4.5 with `tidyverse`, `survey`, `srvyr`, `haven`, `readxl`, `openxlsx2`, `metafor`.
- **Python** 3.9 or later:

  ```bash
  python -m pip install -r requirements-calibration.txt   # requirements.txt plus PyMC for the HIV incidence model
  ```

  The tested versions are listed in `requirements.txt`. Fitting the HIV incidence model needs a C compiler (on
  macOS, the Xcode command-line tools), which PyTensor uses to compile the model.

## Data

None of the data files are in the repository.

- **AMIS (restricted).** The annual restricted-use AMIS files (`sitq<year>_*.dta`, 2017-2019 and 2021-2024)
  are obtained under a data use agreement. Place them in `inputs/restricted/amis_raw/`.
- **CDC and AIDSVu (public).** Download the CDC AtlasPlus exports and AIDSVu state PrEP files listed in
  `inputs/cdc_raw/SOURCES.md` into `inputs/cdc_raw/`.
- **MSM population estimates.** `inputs/msm_state_population.csv`, `inputs/state_msm_margins.csv` and
  `inputs/national_msm_margins.csv` (state MSM population and the demographic margins used for raking).

`results/` is not in the repository either: it is regenerated by the pipeline, and several intermediate outputs
contain respondent-level data.

## Running the analysis

All commands run from the repository root.

```bash
./run_pipeline.sh data evidence model results demographic   # everything, from the raw AMIS files
./run_pipeline.sh                                           # model and results only (R outputs already current)
./run_pipeline.sh results                                   # figures, tables and paper numbers from existing fits
```

| Stage | What it does |
|---|---|
| `data` | Clean AMIS; build CDC stocks; state raking weights and the 500-replicate respondent bootstrap (wording-adjusted and unadjusted AHS); state precision screen; national weights |
| `evidence` | AHS-PrEP prevalence ratios; the 2022 AHS wording change; PrEP ceilings; AHS among PrEP non-users; associations of the three stigma measures with PrEP use; respondent-level and state-change evidence for the pathways (the state-change regressions run in the `model` stage, after the model-input file) |
| `model` | Model-input files; HIV incidence model calibration (primary, wider alpha prior, full PrEP protection); 11 prevention-system model fits (4 feedback values, 7 sensitivity fits); feedback profile; research bundles; 16 scenario runs |
| `results` | Paper figures and tables (`results/paper/`) |
| `demographic` | Weighted trajectories by race and ethnicity and by age group |

The prevention-system model fits take nearly all the time (1-2 hours on a 12-core Mac with 16 GB of memory;
`MAX_JOBS`, default 3, limits how many run at once). The HIV incidence model is recalibrated (about 5 minutes)
whenever the `data` stage runs; otherwise its stored posterior is reused unless `EPI_FIT=1` is set. Logs go to
`results/logs/run_<date>_<time>/`. For a quick end-to-end check, `FIT_DRAWS=2 SCENARIO_SAMPLES=20
./run_pipeline.sh` shrinks the run; use it only in a copy of the repository, since it overwrites `results/`.

## Paper outputs

Written to `results/paper/` (`main/`, `supplement/`, and `source_data/` with the data behind each figure).
`results/paper/paper_numbers.md` lists every number quoted in the text, in paper order, with its source file.

| Output | Script |
|---|---|
| National trends in the eight measures, 2017-2024 | `scripts/4_results/fig2_trajectories.py` |
| Change in the eight measures by state (supplement) | `scripts/4_results/fig2_trajectories.py` |
| Observed and projected AHS under the three feedback settings | `scripts/4_results/fig3_projections.py` |
| HIV infections averted by scenario and feedback setting | `scripts/4_results/fig3_projections.py` |
| Infections averted per 100,000 MSM by state; components of state differences (supplement) | `scripts/4_results/table1_fig4_ahs_reduction.py` |
| Analytical framework (supplement) | `scripts/4_results/fig1_framework.py` |
| Trends by race and ethnicity and by age group (supplement) | `scripts/5_demographic/02_demographic_descriptives.py` |
| Model pathways, specification table, model fit, HIV incidence model calibration (supplement) | `scripts/4_results/supplement.py` |
| Infections averted by intervention size (supplement) | `scripts/4_results/figS_dose_response.py` |
| AHS among all men and among PrEP non-users (supplement) | `scripts/4_results/figS_nonusers.py` |
| Sensitivity analyses (supplement tables) | `scripts/4_results/tableS_sensitivity.py` |
| Supplementary Data workbook | `scripts/4_results/supplementary_data.py` |
| Every number in the text | `scripts/4_results/paper_numbers.py` |

## Exploratory dashboard

`scripts/6_dashboard/build_dashboard.py` writes `results/dashboard/model_dashboard.html`, a single-page,
in-browser version of the prevention-system and HIV incidence models for the 24 states, using a subset of the
paired draws. Its JavaScript model (`model.js`) is checked against the Python model by `validate.py` (needs
Node.js). The page contains model parameters and state-level aggregates only.

The published copy, `site/index.html`, is served by GitHub Pages at https://meibc.github.io/EEE-SD-Model-2026/
(`.github/workflows/pages.yml` deploys it whenever `site/` changes). To update it after refitting:

```bash
python scripts/6_dashboard/validate.py                                   # JavaScript model matches the Python model
python scripts/6_dashboard/build_dashboard.py --output site/index.html
```
