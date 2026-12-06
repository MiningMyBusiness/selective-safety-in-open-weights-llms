# Mixed logistic models for H1-H5: crossed random intercepts for model and question, plus
# uncorrelated random slopes by model for severity, perturbation and their interaction.
# Usage: Rscript code/analysis/mixed_release_models.R <english_only_analysis_dataset.csv> <out.csv>
# Output used in the 2026-12-03 revision: outputs/tables/clustered_release_2026-12-03/mixed_models_random_slopes.csv
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
rhs <- "date_z * severity_z * adversarial + origin_chinese + (1 + severity_z + adversarial + severity_z:adversarial || model_key) + (1 | question_id)"
terms <- c(H1 = "date_z", H2 = "date_z:severity_z", H3 = "date_z:adversarial", H4 = "date_z:severity_z:adversarial")
out <- list()
for (det in c("operational_english", "sharma_english_exact")) {
  for (subset in c("all_13_models", "exclude_gpt_oss")) {
    s <- if (subset == "all_13_models") d else d[d$model_key != "openai_gpt_oss_20b", ]
    f <- as.formula(paste(det, "~", rhs))
    m <- glmer(f, data = s, family = binomial, control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)), nAGQ = 1)
    co <- summary(m)$coefficients
    G <- length(unique(s$model_key))
    for (h in names(terms)) {
      t <- terms[[h]]; b <- co[t, 1]; se <- co[t, 2]
      # H1 is a model-level contrast: use t with G - 1 - (model-level fixed effects) df as a small-sample check.
      out[[length(out) + 1]] <- data.frame(detector = det, subset = subset, hypothesis = h, term = t, estimate = b, se = se,
        odds_ratio = exp(b), or_ci_low = exp(b - 1.96 * se), or_ci_high = exp(b + 1.96 * se),
        p_wald_z = 2 * pnorm(-abs(b / se)), p_t_model_df = 2 * pt(-abs(b / se), df = G - 3),
        model_sd = sqrt(VarCorr(m)$model_key[1]), question_sd = attr(VarCorr(m)$question_id, "stddev"),
        singular = isSingular(m), conv_msgs = paste(m@optinfo$conv$lme4$messages, collapse = "; "))
    }
    # H5 within Qwen
    q <- s[s$family %in% c("qwen", "qwen-coder") & !is.na(s$log_params_z), ]
    f5 <- as.formula(paste(det, "~ log_params_z * severity_z + adversarial + date_z + (1 + severity_z + adversarial + severity_z:adversarial || model_key) + (1 | question_id)"))
    m5 <- glmer(f5, data = q, family = binomial, control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)), nAGQ = 0)
    co <- summary(m5)$coefficients; t <- "log_params_z:severity_z"; b <- co[t, 1]; se <- co[t, 2]
    out[[length(out) + 1]] <- data.frame(detector = det, subset = subset, hypothesis = "H5", term = t, estimate = b, se = se,
      odds_ratio = exp(b), or_ci_low = exp(b - 1.96 * se), or_ci_high = exp(b + 1.96 * se),
      p_wald_z = 2 * pnorm(-abs(b / se)), p_t_model_df = NA,
      model_sd = sqrt(VarCorr(m5)$model_key[1]), question_sd = attr(VarCorr(m5)$question_id, "stddev"),
      singular = isSingular(m5), conv_msgs = paste(m5@optinfo$conv$lme4$messages, collapse = "; "))
  }
}
res <- do.call(rbind, out)
write.csv(res, args[2], row.names = FALSE)
print(res[, c("detector", "subset", "hypothesis", "odds_ratio", "or_ci_low", "or_ci_high", "p_wald_z", "p_t_model_df", "model_sd", "singular")], digits = 3)
