# ============================================================
# Shannon Mutual Information (Global + Per-Race)
# + CSV Export
# ============================================================

library(tidyverse)
library(text2vec)
library(glmnet)
library(xgboost)

# ------------------------------------------------------------
# 1. Load saved models + preprocessing objects
# ------------------------------------------------------------
glmnet_model      <- readRDS("glmnet_model.rds")
logreg_model      <- readRDS("logreg_model.rds")
xgb_model         <- readRDS("xgb_model.rds")
tfidf_transformer <- readRDS("tfidf_transformer.rds")
vectorizer        <- readRDS("vectorizer.rds")

test_df <- read_csv("test_notes_4class.csv")
feature_name_map <- read_csv("feature_name_map.csv")

race_levels <- sort(unique(test_df$race_4class))
race_levels <- race_levels[!is.na(race_levels)]

# ------------------------------------------------------------
# 2. Rebuild TF-IDF test matrix
# ------------------------------------------------------------
it_test <- itoken(test_df$multimedia_text_content, progressbar = FALSE)
dtm_test <- create_dtm(it_test, vectorizer)
dtm_test_tfidf <- transform(dtm_test, tfidf_transformer)

# Critical for XGBoost
colnames(dtm_test_tfidf) <- feature_name_map$clean

# ------------------------------------------------------------
# 3. Generate note-level probabilities
# ------------------------------------------------------------

# GLMNET
glmnet_probs <- predict(glmnet_model,
                        newx = dtm_test_tfidf,
                        s = "lambda.min",
                        type = "response")
glmnet_probs <- as.matrix(glmnet_probs[,,1])
colnames(glmnet_probs) <- race_levels

# Ridge
logreg_probs <- predict(logreg_model,
                        newx = dtm_test_tfidf,
                        s = "lambda.min",
                        type = "response")
logreg_probs <- as.matrix(logreg_probs[,,1])
colnames(logreg_probs) <- race_levels

# XGBoost
dtest <- xgb.DMatrix(data = dtm_test_tfidf)
xgb_probs <- matrix(predict(xgb_model, dtest),
                    ncol = length(race_levels),
                    byrow = TRUE)
colnames(xgb_probs) <- race_levels

# ------------------------------------------------------------
# 4. Aggregate to patient-level predictions
# ------------------------------------------------------------
aggregate_patient <- function(probs) {
  
  prob_df <- as.data.frame(probs)
  prob_df$person_id_conceal <- test_df$person_id_conceal
  prob_df$truth <- test_df$race_4class
  
  prob_df %>%
    group_by(person_id_conceal) %>%
    summarise(across(all_of(race_levels), mean),
              truth = first(truth),
              .groups = "drop") %>%
    mutate(
      predicted = race_levels[max.col(across(all_of(race_levels)))]
    )
}

glmnet_pp <- aggregate_patient(glmnet_probs)
logreg_pp <- aggregate_patient(logreg_probs)
xgb_pp    <- aggregate_patient(xgb_probs)

# ------------------------------------------------------------
# 5. Global Shannon Mutual Information
# ------------------------------------------------------------
compute_shannon_global <- function(patient_df) {
  
  patient_df$truth     <- as.factor(patient_df$truth)
  patient_df$predicted <- as.factor(patient_df$predicted)
  
  joint_tbl <- table(patient_df$truth, patient_df$predicted)
  joint_p   <- joint_tbl / sum(joint_tbl)
  
  row_p <- rowSums(joint_p)
  col_p <- colSums(joint_p)
  
  H_Y      <- -sum(row_p[row_p > 0] * log2(row_p[row_p > 0]))
  H_Yhat   <- -sum(col_p[col_p > 0] * log2(col_p[col_p > 0]))
  H_joint  <- -sum(joint_p[joint_p > 0] * log2(joint_p[joint_p > 0]))
  
  MI <- H_Y + H_Yhat - H_joint
  
  tibble(
    H_Y              = round(H_Y,4),
    H_Yhat           = round(H_Yhat,4),
    H_joint          = round(H_joint,4),
    info_gain_bits   = round(MI,4),
    norm_leakage     = round(MI / H_Y,4),
    norm_leakage_pct = round(100 * MI / H_Y,2)
  )
}

# ------------------------------------------------------------
# 6. Per-Race Shannon Contribution
# ------------------------------------------------------------
compute_shannon_per_race <- function(patient_df) {
  
  patient_df$truth     <- as.factor(patient_df$truth)
  patient_df$predicted <- as.factor(patient_df$predicted)
  
  joint_tbl <- table(patient_df$truth, patient_df$predicted)
  joint_p   <- joint_tbl / sum(joint_tbl)
  
  row_p <- rowSums(joint_p)
  col_p <- colSums(joint_p)
  
  race_levels <- rownames(joint_p)
  per_race_mi <- numeric(length(race_levels))
  
  for (i in seq_along(race_levels)) {
    for (j in seq_along(col_p)) {
      if (joint_p[i,j] > 0) {
        per_race_mi[i] <- per_race_mi[i] +
          joint_p[i,j] *
          log2(joint_p[i,j] / (row_p[i] * col_p[j]))
      }
    }
  }
  
  H_Y <- -sum(row_p[row_p > 0] * log2(row_p[row_p > 0]))
  total_mi <- sum(per_race_mi)
  
  tibble(
    race = race_levels,
    info_gain_bits = round(per_race_mi,4),
    pct_of_total_mi = round(100 * per_race_mi / total_mi,2),
    norm_leakage_per_race = round(per_race_mi / H_Y,4),
    norm_leakage_pct = round(100 * per_race_mi / H_Y,2)
  )
}

# ------------------------------------------------------------
# 7. Compute + Export
# ------------------------------------------------------------
glmnet_global <- compute_shannon_global(glmnet_pp) %>% mutate(model="GLMNET_LASSO")
logreg_global <- compute_shannon_global(logreg_pp) %>% mutate(model="LogReg_Ridge")
xgb_global    <- compute_shannon_global(xgb_pp)    %>% mutate(model="XGBoost")

global_mi_table <- bind_rows(glmnet_global, logreg_global, xgb_global)

write_csv(global_mi_table, "shannon_global_mi.csv")

glmnet_per_race <- compute_shannon_per_race(glmnet_pp) %>% mutate(model="GLMNET_LASSO")
logreg_per_race <- compute_shannon_per_race(logreg_pp) %>% mutate(model="LogReg_Ridge")
xgb_per_race    <- compute_shannon_per_race(xgb_pp)    %>% mutate(model="XGBoost")

per_race_table <- bind_rows(glmnet_per_race, logreg_per_race, xgb_per_race)

write_csv(per_race_table, "shannon_per_race_mi.csv")

cat("\nFiles exported:\n")
cat("  • shannon_global_mi.csv\n")
cat("  • shannon_per_race_mi.csv\n")