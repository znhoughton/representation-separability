# Why is frequency negative for Pythia (part of speech) in the usage models?
# Leave-predictors-out fits per model, final and middle layer: is the sign there with frequency
# alone, or produced by the other predictors? Ordinary least squares on the same scaled
# variables as usage_brms.Rmd: this is a diagnostic, not a reported model.
options(contrasts = c("contr.sum", "contr.sum"))
suppressMessages(library(tidyverse))
repo <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
d <- read_csv(file.path(repo, "data/llm_usage/usage_dataset.csv"), show_col_types = FALSE) %>%
  filter(construction == "pos", layer_type %in% c("final", "middle")) %>%
  group_by(layer_type, model) %>%
  mutate(int_s = scale(int_size)[, 1], ft = scale(log_freq, scale = FALSE)[, 1],
         op = scale(opacity)[, 1], gp = scale(gap)[, 1],
         it = scale(log(item_size))[, 1]) %>%
  ungroup()

specs <- list(
  "freq only"      = int_s ~ ft,
  "freq + opacity" = int_s ~ ft + op,
  "freq + gap"     = int_s ~ ft + gp,
  "full"           = int_s ~ op + gp + ft + it
)
res <- d %>% group_by(layer_type, family, model) %>%
  group_modify(function(x, k) {
    imap_dfr(specs, function(f, nm) {
      co <- summary(lm(f, data = x))$coefficients
      tibble(spec = nm, b_freq = co["ft", 1], se = co["ft", 2])
    })
  }) %>% ungroup()
write_csv(res, file.path(repo, "data/llm_usage/freq_spec_check.csv"))
cat("\nFrequency coefficient by specification (per log unit; outcome standardized; OLS):\n")
print(res %>% mutate(v = sprintf("%+.2f (%.2f)", b_freq, se)) %>%
        select(layer_type, model, spec, v) %>%
        pivot_wider(names_from = spec, values_from = v) %>%
        arrange(layer_type, model), width = 250)
cat("\nPredictor correlations within each family (final layer):\n")
d %>% filter(layer_type == "final", model %in% c("pythia-410m", "opt-babylm-350m")) %>%
  group_by(model) %>%
  group_walk(~ { cat("\n", .y$model, "\n"); print(round(cor(select(.x, ft, op, gp)), 2)) })
