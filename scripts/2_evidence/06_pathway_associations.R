# Individual-level associations for the pathways estimated in the prevention-system model: supporting evidence for
# their direction and regularization tier (Supplementary Methods S2.2), not targets for the fit.
#
# For each estimated pathway source -> target (config/dynamic_pathway_priors.csv, without the pathways the model
# does not estimate in its transition matrix: those into PrEP use and PrEP -> AHS), survey-weighted Poisson models
# of the target, as in scripts/2_evidence/01 and 05 (median-55 states, old-wording cycles 2017-2021 so that AHS is
# measured consistently, each state-period weighted to its sample size, demographic confounders, AMIS cycle and
# state fixed effects, so the associations are within states):
#   single    the source alone, plus confounders
#   mutual    all of the target's estimated sources together, plus confounders (the target's row of the model)
# Prevalence ratios with 95% CIs. These are cross-sectional associations: they speak to direction and plausibility,
# not to the lagged population-level coefficients, and a reciprocal pair (AHS <-> disclosure, AHS <-> provider
# visit) cannot be separated by direction.
#
# Inputs: results/01_weights/state_raked.rds (scripts/1_data/03), results/02_inputs/state_screen/median55_states.csv
# Output: results/02_inputs/pathway_associations.csv (source, target, sign, tier, model, prevalence ratio, 95% CI, n)
#
# Run from the repository root: Rscript scripts/2_evidence/06_pathway_associations.R

suppressPackageStartupMessages({
  library(tidyverse)
  library(survey)
})

output_path <- "results/02_inputs/pathway_associations.csv"
old_wording_last_year <- 2021
confounders <- c("insur_bin", "agecat", "rdrace", "school4", "cycle", "state_calc")
states <- read_csv("results/02_inputs/state_screen/median55_states.csv", show_col_types = FALSE)$state

pathways <- read_csv("config/dynamic_pathway_priors.csv", show_col_types = FALSE) %>%
  filter(target != "prep_used", !(source == "prep_used" & target == "stigma_ahs")) %>%
  select(source, target, sign, tier = evidence_tier)

amis <- readRDS("results/01_weights/state_raked.rds")$variables %>%
  filter(state_calc %in% states, survey_year <= old_wording_last_year) %>%
  group_by(state_calc, year_group) %>%
  mutate(weight = raked_weight * n()) %>%          # each state-period weighted to its sample size
  ungroup() %>%
  mutate(cycle = factor(survey_year), across(c(insur_bin, agecat, rdrace, school4, state_calc), factor))

# Prevalence ratios for `sources` from a survey-weighted Poisson model of `target` (complete cases)
fit <- function(target, sources, model) {
  df <- amis %>% select(all_of(c(target, sources, confounders)), weight) %>% drop_na()
  design <- svydesign(ids = ~1, weights = ~weight, data = df)
  f <- svyglm(reformulate(c(sources, confounders), target), design = design, family = quasipoisson())
  ci <- confint(f)[sources, , drop = FALSE]
  tibble(target = target, source = sources, model = model, pr = exp(coef(f)[sources]),
         low = exp(ci[, 1]), high = exp(ci[, 2]), n = nrow(df))
}

single <- map2_dfr(pathways$target, pathways$source, ~ fit(.x, .y, "single"))
mutual <- pathways %>%
  group_by(target) %>%
  group_map(~ fit(.y$target, .x$source, "mutual")) %>%
  bind_rows()

results <- bind_rows(single, mutual) %>%
  left_join(pathways, by = c("source", "target")) %>%
  select(source, target, sign, tier, model, pr, low, high, n) %>%
  arrange(target, source, model)

write_csv(results, output_path)
print(results, n = Inf)
