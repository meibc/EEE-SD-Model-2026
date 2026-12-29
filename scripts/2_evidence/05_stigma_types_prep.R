# Associations of the three stigma measures with PrEP use: why only anticipated healthcare stigma (AHS) is linked to
# PrEP use directly (through the mixture) and general social and family stigma only through their pathways to AHS.
#
# Survey-weighted Poisson models of current or past-year PrEP use, as in scripts/2_evidence/01 (same states, old-wording cycles
# 2017-2021, each state-period weighted to its sample size, same confounders, plus state fixed effects so that
# the associations are within states, as in 01), among respondents with all three
# stigma measures: (1) AHS alone, (2) AHS, general social and family stigma together, and (3) three exclusive
# groups (no stigma; general social or family stigma only; AHS) against no stigma.
#
# Inputs: results/01_weights/state_raked.rds (scripts/1_data/03), results/02_inputs/state_screen/median55_states.csv
# Output: results/02_inputs/stigma_types_prep.csv (model, term, prevalence ratio, 95% CI, n; group shares)
#
# Run from the repository root: Rscript scripts/2_evidence/05_stigma_types_prep.R

suppressPackageStartupMessages({
  library(tidyverse)
  library(survey)
})

output_path <- "results/02_inputs/stigma_types_prep.csv"
old_wording_last_year <- 2021
confounders <- c("insur_bin", "agecat", "rdrace", "school4", "risk_behavior", "cycle")
states <- read_csv("results/02_inputs/state_screen/median55_states.csv", show_col_types = FALSE)$state

amis <- readRDS("results/01_weights/state_raked.rds")$variables %>%
  filter(state_calc %in% states, survey_year <= old_wording_last_year) %>%
  group_by(state_calc, year_group) %>%
  mutate(weight = raked_weight * n()) %>%
  ungroup() %>%
  mutate(cycle = factor(survey_year), across(c(insur_bin, agecat, rdrace, school4), factor)) %>%
  select(prep_used, stigma_ahs, stigma_gss, stigma_family, all_of(confounders), state_calc, weight) %>%
  drop_na() %>%
  mutate(state_calc = factor(state_calc),
         group = factor(case_when(stigma_ahs == 1 ~ "ahs",
                                  stigma_gss == 1 | stigma_family == 1 ~ "other_stigma_only",
                                  TRUE ~ "no_stigma"),
                        levels = c("no_stigma", "other_stigma_only", "ahs")))

design <- svydesign(ids = ~1, weights = ~weight, data = amis)
rhs <- paste(c(confounders, "state_calc"), collapse = " + ")

fit <- function(terms, model) {
  f <- svyglm(as.formula(paste("prep_used ~", terms, "+", rhs)), design = design, family = quasipoisson())
  k <- grep("^stigma_|^group", names(coef(f)), value = TRUE)
  ci <- confint(f)[k, , drop = FALSE]
  tibble(model = model, term = k, pr = exp(coef(f)[k]), low = exp(ci[, 1]), high = exp(ci[, 2]))
}

shares <- svymean(~group, design)
results <- bind_rows(
  fit("stigma_ahs", "ahs_only"),
  fit("stigma_ahs + stigma_gss + stigma_family", "mutually_adjusted"),
  fit("group", "groups_vs_no_stigma")
) %>%
  mutate(n = nrow(amis)) %>%
  bind_rows(tibble(model = "group_share", term = sub("^group", "", names(coef(shares))),
                   pr = unname(coef(shares)), n = nrow(amis)))

write_csv(results, output_path)
print(results)
