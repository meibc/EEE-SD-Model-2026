#!/bin/bash
# Run the analysis from the repository root, stage by stage.
#
#   ./run_pipeline.sh                   model + results (default: the R outputs are current)
#   ./run_pipeline.sh data evidence model results demographic
#   EPI_FIT=1 ./run_pipeline.sh model   also refit the HIV incidence model (about 5 minutes). Without it the stored
#                                       posterior in results/02_inputs/epi_fit is reused, unless the data
#                                       stage runs: new survey inputs always refit the HIV incidence model.
#
# Stages (scripts/<stage>/, numbered in run order):
#   data         R: AMIS file, CDC stocks, state weights and bootstrap (wording-adjusted and unadjusted),
#                precision screen, reported constants, national weights   needs inputs/restricted/ (AMIS)
#   evidence     R: AHS-PrEP prevalence ratio, 2022 wording items, PrEP ceilings,
#                AHS among PrEP non-users by cycle, associations of the three stigma measures with PrEP use,
#                respondent-level evidence for the pathways (the state-change regressions, 2_evidence/07, run in the
#                model stage because they read the model-input file)
#   model        Python: model-input files, dynamic-model fits (in parallel), bundles, scenario runs (in parallel)
#   results      Python: paper figures and tables, and every number quoted in the text (results/paper/)
#   demographic  R + Python: demographic-group trajectories (results/08_demographic/; figure in results/paper/supplement/)
#
# Logs go to results/logs/run_<date>_<time>/. Settings: config/ (specifications.py, projection.py, ...).
# FIT_DRAWS and SCENARIO_SAMPLES (defaults in config/fit.py and config/projection.py) shrink the run for a quick
# end-to-end check; use them only in a copy of the repository, since the outputs overwrite results/.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
STAGES=${*:-model results}
for s in $STAGES; do
  case $s in data|evidence|model|results|demographic) ;;
    *) echo "unknown stage: $s (choose from data evidence model results demographic)"; exit 1 ;;
  esac
done
LOG=results/logs/run_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG"

IN=results/02_inputs
PRIMARY=results/03_fits/primary
PRIMARY_SPECS="primary_fb_neg15 primary_fb_0 primary_fb_pos075 primary_fb_pos15"   # primary model, one fit per PrEP -> AHS feedback value (main set -0.15, 0, +0.075; supplement +0.15)
SENS=results/05_sensitivity/specifications
SENS_SPECS="evidence_all_years no_hierarchy drift_tight drift_loose ratio_attenuated_25 ratio_attenuated_50"   # primary_fb_0 with one change
EPI_ALPHA_WIDE=$IN/epi_fit_alpha_wide                                                 # sensitivity: HIV incidence model with a wider alpha prior
EPI_FULL=$IN/epi_fit_full_protection                                                  # sensitivity: reported PrEP use fully protective (effectiveness 1)
DOSE_SPECS="primary_fb_neg15 primary_fb_0 primary_fb_pos075"                           # dose-response (config/interventions.py DOSE_SCENARIOS)
UNADJ_SPECS="unadjusted_fb_pos375 unadjusted_fb_0"                                     # supplement: no AHS wording adjustment (its best-fitting feedback; no feedback)
UNADJ_INPUTS=$IN/state_inputs_ahs_unadjusted.npz

has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[$(date +%H:%M:%S)] $1"; }
# Parallel jobs: `job NAME COMMAND [ARGS...]` starts COMMAND in the background (log $LOG/NAME.log), at most MAX_JOBS
# at a time (default 3: each scenario run holds its draws in memory, and 16 at once exhausted 16 GB); `wait_jobs`
# waits for all of them and fails if any failed.
MAX_JOBS=${MAX_JOBS:-3}
JOB_PIDS=()
JOB_NAMES=()
job() {
  local name=$1
  shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do sleep 5; done
  "$@" > "$LOG/$name.log" 2>&1 &
  JOB_PIDS+=($!)
  JOB_NAMES+=("$name")
}
wait_jobs() {
  local i status=0
  [ ${#JOB_PIDS[@]} -eq 0 ] && return 0
  for i in "${!JOB_PIDS[@]}"; do
    wait "${JOB_PIDS[$i]}" || { echo "  FAILED: ${JOB_NAMES[$i]} (see $LOG/${JOB_NAMES[$i]}.log)"; status=1; }
  done
  JOB_PIDS=()
  JOB_NAMES=()
  return $status
}

step "stages: $STAGES; logs in $LOG"

if has data; then
  step "data"
  Rscript scripts/1_data/01_clean_amis.R > "$LOG/data_01_clean_amis.log" 2>&1
  Rscript scripts/1_data/02_build_cdc_stocks.R > "$LOG/data_02_cdc_stocks.log" 2>&1
  Rscript scripts/1_data/03_state_weights.R > "$LOG/data_03_state_weights.log" 2>&1
  AHS_WORDING=unadjusted Rscript scripts/1_data/03_state_weights.R > "$LOG/data_03_state_weights_unadjusted.log" 2>&1
  Rscript scripts/1_data/04_state_bootstrap.R > "$LOG/data_04_bootstrap.log" 2>&1
  AHS_WORDING=unadjusted Rscript scripts/1_data/04_state_bootstrap.R > "$LOG/data_04_bootstrap_unadjusted.log" 2>&1
  Rscript scripts/1_data/05_state_precision_screen.R > "$LOG/data_05_precision_screen.log" 2>&1
  # Without --write-config: config/ priors are not overwritten (pass it by hand after reviewing the constants).
  Rscript scripts/1_data/06_reported_constants.R > "$LOG/data_06_reported_constants.log" 2>&1
  Rscript scripts/1_data/07_national_weights.R > "$LOG/data_07_national_weights.log" 2>&1
fi

if has evidence; then
  step "evidence"
  Rscript scripts/2_evidence/01_ahs_prep_evidence.R > "$LOG/evidence_01_ahs_prep.log" 2>&1
  Rscript scripts/2_evidence/02_wording_items.R > "$LOG/evidence_02_wording.log" 2>&1
  Rscript scripts/2_evidence/03_prep_diffusion.R > "$LOG/evidence_03_prep_diffusion.log" 2>&1
  Rscript scripts/2_evidence/04_ahs_among_nonusers.R > "$LOG/evidence_04_nonusers.log" 2>&1
  Rscript scripts/2_evidence/05_stigma_types_prep.R > "$LOG/evidence_05_stigma_types.log" 2>&1
  Rscript scripts/2_evidence/06_pathway_associations.R > "$LOG/evidence_06_pathways.log" 2>&1
fi

if has model; then
  step "model: model-input files (wording-adjusted and unadjusted)"
  $PY scripts/3_model/01_build_state_inputs.py > "$LOG/model_01_inputs.log" 2>&1
  $PY scripts/3_model/01_build_state_inputs.py \
    --bootstrap-path $IN/state_bootstrap_ahs_unadjusted/state_input_draws.csv.gz \
    --data-path results/01_weights/state_model_inputs_ahs_unadjusted.xlsx \
    --output-path $UNADJ_INPUTS > "$LOG/model_01_inputs_unadjusted.log" 2>&1
  # Pathway evidence from state changes between survey periods (reads the model-input file)
  $PY scripts/2_evidence/07_state_change_regressions.py > "$LOG/evidence_07_state_changes.log" 2>&1

  if has data && [ "${EPI_FIT:-0}" != 1 ]; then
    EPI_FIT=1
    step "model: HIV incidence model fit runs because the data stage changed its survey inputs"
  fi
  if [ "${EPI_FIT:-0}" = 1 ]; then
    step "model: HIV incidence model fit (about 5 minutes)"
    $PY scripts/3_model/02_fit_epi_model.py > "$LOG/model_02_epi_fit.log" 2>&1
    $PY scripts/3_model/02_fit_epi_model.py --alpha-upper 1 --alpha-logit-sd 1 --output-dir $EPI_ALPHA_WIDE \
      > "$LOG/model_02_epi_fit_alpha_wide.log" 2>&1
    $PY scripts/3_model/02_fit_epi_model.py --prep-effectiveness 1 --output-dir $EPI_FULL > "$LOG/model_02_epi_fit_full_protection.log" 2>&1
  else
    step "model: HIV incidence model fit skipped (stored posterior reused; EPI_FIT=1 to refit)"
  fi

  step "model: dynamic-model fits, all specifications in parallel (about 2 hours)"
  FIT="$PY scripts/3_model/03_fit_dynamic_model.py --force ${FIT_DRAWS:+--n-draws $FIT_DRAWS}"
  for s in $PRIMARY_SPECS; do job "fit_$s" $FIT --specifications "$s" --output-dir "$PRIMARY"; done
  for s in $SENS_SPECS; do job "fit_$s" $FIT --specifications "$s" --output-dir "$SENS"; done
  for s in $UNADJ_SPECS; do job "fit_$s" $FIT --specifications "$s" --output-dir "$SENS" --input-draws "$UNADJ_INPUTS"; done
  wait_jobs
  $PY - <<'EOF2'
import glob, numpy as np
bad = {f: int((~np.load(f)["success_stack"]).sum()) for f in sorted(glob.glob("results/0[35]_*/**/fits/*.npz", recursive=True))}
print("optimizer failures:", {k: v for k, v in bad.items() if v} or "none")
EOF2

  step "model: PrEP -> AHS feedback profile (chose the feedback values; config/specifications.py)"
  $PY scripts/3_model/06_profile_feedback.py > "$LOG/model_06_profile.log" 2>&1

  step "model: bundles"
  BUNDLE="$PY scripts/3_model/04_build_bundle.py"
  mkdir -p $PRIMARY/bundles $SENS/bundles
  for s in $PRIMARY_SPECS; do
    $BUNDLE --fit $PRIMARY/fits/$s.npz --output $PRIMARY/bundles/$s.npz >> "$LOG/model_04_bundle.log" 2>&1
  done
  for s in $SENS_SPECS; do
    $BUNDLE --fit $SENS/fits/$s.npz --output $SENS/bundles/$s.npz >> "$LOG/model_04_bundle.log" 2>&1
  done
  for s in $UNADJ_SPECS; do
    $BUNDLE --fit $SENS/fits/$s.npz --input-draws $UNADJ_INPUTS --output $SENS/bundles/$s.npz >> "$LOG/model_04_bundle.log" 2>&1
  done
  # HIV incidence model sensitivity: the reference fit (no feedback) with the wider-alpha incidence posterior
  $BUNDLE --fit $PRIMARY/fits/primary_fb_0.npz --base $EPI_ALPHA_WIDE/epi_bundle.npz --output $SENS/bundles/alpha_wide.npz \
    >> "$LOG/model_04_bundle.log" 2>&1
  $BUNDLE --fit $PRIMARY/fits/primary_fb_0.npz --base $EPI_FULL/epi_bundle.npz --output $SENS/bundles/prep_full_protection.npz \
    >> "$LOG/model_04_bundle.log" 2>&1

  step "model: scenario runs in parallel"
  # Report years, samples, seed and timing (full strength in 2028) come from config/projection.py.
  RUN="$PY scripts/3_model/05_run_scenarios.py --save-draw-level-endpoints ${SCENARIO_SAMPLES:+--n-samples $SCENARIO_SAMPLES}"
  SCEN="--scenario halve_ahs --scenario resilient_services --scenario ahs_no_worsening"
  for s in $PRIMARY_SPECS; do
    job "scen_$s" $RUN $SCEN --standardized-input-path "$PRIMARY/bundles/$s.npz" --output-dir "results/04_scenarios/primary/$s"
  done
  for s in $SENS_SPECS $UNADJ_SPECS alpha_wide prep_full_protection; do
    job "scen_$s" $RUN $SCEN --standardized-input-path "$SENS/bundles/$s.npz" --output-dir "$SENS/scenarios/$s"
  done
  DOSE=$($PY -c "from config.interventions import DOSE_SCENARIOS; print(' '.join('--scenario ' + s for s in DOSE_SCENARIOS))")
  for s in $DOSE_SPECS; do
    job "dose_$s" $RUN $DOSE --standardized-input-path "$PRIMARY/bundles/$s.npz" --output-dir "results/04_scenarios/dose_response/$s"
  done
  wait_jobs
fi

if has results; then
  step "results"
  for f in fig1_framework fig2_trajectories fig3_projections table1_fig4_ahs_reduction tableS_sensitivity figS_coevolution figS_nonusers figS_dose_response supplement supplementary_data; do
    $PY scripts/4_results/$f.py > "$LOG/results_$f.log" 2>&1
  done
fi

if has demographic; then
  step "demographic"
  Rscript scripts/5_demographic/01_group_bootstrap.R > "$LOG/demographic_01_bootstrap.log" 2>&1
  $PY scripts/5_demographic/02_demographic_descriptives.py > "$LOG/demographic_02_descriptives.log" 2>&1
fi

if has results || has demographic; then
  # Last, because it reads the demographic outputs as well as the results.
  step "paper numbers"
  $PY scripts/4_results/paper_numbers.py > "$LOG/results_paper_numbers.log" 2>&1
fi

step "done"
