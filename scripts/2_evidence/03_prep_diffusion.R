# Input for the PrEP diffusion (pipeline/dynamic_fit.py): each unit's PrEP ceiling. (The growth rate toward it is
# estimated in the fit from each unit's own trajectory.)
#
# Ceiling: the share of men without anticipated healthcare stigma (AHS) who use PrEP or would be willing to.
# Ceiling = users + (1 - users) x willing non-users, among respondents without AHS, AMIS 2022-2024, state
# weights. State estimates are shrunk toward their random-effects mean on the logit scale (empirical Bayes, as for
# the prevalence ratio in scripts/2_evidence/01: sampling variance 1 / (n_eff K (1 - K)), Kish effective n; mean and
# between-state variance by REML, metafor::rma, primary states). States without an estimate strictly between 0 and 1
# take the random-effects mean.
# Divisions and the nation are respondent-count-weighted averages of their states' shrunk ceilings, as the
# model inputs average states into divisions (data/workbook.py).
#
# Inputs: results/01_weights/state_raked.rds, results/01_weights/state_model_inputs.xlsx (states sheet),
#         results/02_inputs/state_screen/primary_states.csv, inputs/restricted/amis_raw (willing_prep, 2022-2024)
# Output: results/02_inputs/prep_ceiling.csv (unit_id, unit_kind, ceiling, and for states the unshrunk estimate,
#         effective n and shrinkage weight). Aggregates only.
#
# Run from the repository root: Rscript scripts/2_evidence/03_prep_diffusion.R

suppressPackageStartupMessages({
  library(haven)
  library(metafor)
  library(readxl)
  library(tidyverse)
})

output_path <- "results/02_inputs/prep_ceiling.csv"
raw_files <- c(amis_22 = "sitq2022_analysis_fulldata_noid.dta", amis_23 = "sitq2023_analysis_final_noid.dta",
               amis_24 = "sitq2024_analysis_final_NOID.dta")

# Willingness (1 willing, 0 not; other codes missing), matched to the analytic file by row ID
willing <- imap_dfr(raw_files, function(file, survey) {
  path <- file.path("inputs/restricted/amis_raw", file)
  column <- names(read_dta(path, n_max = 0))
  d <- read_dta(path, col_select = all_of(column[tolower(column) == "willing_prep"]))
  tibble(rowID = paste(survey, seq_len(nrow(d)), sep = "_"), willing = as.numeric(zap_labels(d[[1]])))
}) %>% mutate(willing = if_else(willing %in% c(0, 1), willing, NA_real_))

men <- readRDS("results/01_weights/state_raked.rds")$variables %>%
  filter(survey_year >= 2022, stigma_ahs == 0, !is.na(prep_used)) %>%
  left_join(willing, by = "rowID") %>% mutate(w = raked_weight)

ceiling_of <- function(d) {
  users <- weighted.mean(d$prep_used, d$w)
  nonusers <- filter(d, prep_used == 0, !is.na(willing))
  tibble(users = users, willing_nonusers = weighted.mean(nonusers$willing, nonusers$w),
         n_eff = sum(d$w)^2 / sum(d$w^2)) %>%
    mutate(ceiling_raw = users + (1 - users) * willing_nonusers)
}

primary <- read_csv("results/02_inputs/state_screen/primary_states.csv", show_col_types = FALSE)$state

# States: empirical-Bayes shrinkage of logit(ceiling) toward the random-effects mean (REML)
all_states <- read_excel("results/01_weights/state_model_inputs.xlsx", sheet = "states")$state_calc
states <- men %>% group_by(unit_id = state_calc) %>% group_modify(~ ceiling_of(.x)) %>% ungroup() %>%
  right_join(tibble(unit_id = all_states), by = "unit_id") %>%
  mutate(y = qlogis(ceiling_raw), v = 1 / (n_eff * ceiling_raw * (1 - ceiling_raw)))
meta <- with(filter(states, unit_id %in% primary, is.finite(v)), rma(yi = y, vi = v, method = "REML"))
mu <- as.numeric(meta$b)
tau2 <- meta$tau2
states <- states %>%
  mutate(shrinkage = if_else(is.finite(v), v / (v + tau2), 1),
         ceiling = if_else(is.finite(v), plogis(shrinkage * mu + (1 - shrinkage) * y), plogis(mu)), unit_kind = "state")

# Divisions and nation: respondent-count-weighted averages of state ceilings (data/workbook.py)
counts <- read_excel("results/01_weights/state_model_inputs.xlsx", sheet = "states") %>%
  select(unit_id = state_calc, n, Census_div) %>% inner_join(select(states, unit_id, ceiling), by = "unit_id")
divisions <- counts %>% group_by(Census_div) %>% summarise(ceiling = weighted.mean(ceiling, n)) %>%
  transmute(unit_id = paste0("div_", Census_div), unit_kind = "division", ceiling)
nation <- tibble(unit_id = "USA", unit_kind = "nation", ceiling = weighted.mean(counts$ceiling, counts$n))

out <- bind_rows(nation, divisions,
                 select(states, unit_id, unit_kind, ceiling, ceiling_raw, n_eff, shrinkage))
write_csv(out, output_path)

cat(sprintf("Primary-state ceiling, random-effects mean: %.3f; between-state SD (logit): %.3f; I^2 %.0f%%\n",
            plogis(mu), sqrt(tau2), meta$I2))
print(out %>% filter(unit_kind != "state" | unit_id %in% primary) %>% mutate(across(where(is.numeric), ~ round(.x, 3))) %>%
        as.data.frame(), row.names = FALSE)
