# ============================================================
# FULL EHR AI SAFETY AUDIT PIPELINE
# Demographic Signal Leakage — Multi-class Race Classification
# Version: 2.6.0-perf-SHAP  (adds STEP 15.X SHAP attribution)
# ============================================================
# PERFORMANCE CHANGES v2.6.0 → v2.6.0-perf  (NO modeling logic altered)
#
#  [P1]  Added data.table + stringi to package list.
#  [P2]  STEP 9.5 — Race-term scrubbing: stringi ICU regex (3-5x faster).
#  [P3]  STEP 9.6 — ALL-CAPS token extraction: stri_extract_all_regex
#        + data.table rep/unlist expansion.
#  [P4]  remove_rare_allcaps(): O(total_tokens) hash-set lookup.
#  [P5]  clean_structural_artifacts_v2(): all stringr → stringi.
#  [P6]  STEP 9.6 — chunked parallel dispatch via parLapply().
#  [P7]  STEP 9.6b — same str_extract_all+unnest → stri+data.table treatment.
#  [P8]  remove_quasi_identifiers(): O(total_tokens) hash-set approach.
#  [P9]  STEP 9.6b — chunked parallel dispatch.
#  [P10] train_df / test_df re-derivation: data.table keyed subset.
#  [P11] Bootstrap: future.apply::future_lapply (fork-based).
#
# INTEGRATION CHANGE (v2.6.0-perf-integrated)
#  [INT-1] STEP 8a — 20-category note taxonomy (note_category_20) from the
#          NOTE CATEGORY COLLAPSE script is now applied to df_clean as a
#          dedicated step, immediately after the 8-class STEP 8 collapse.
#          Because it runs while df_clean is still a tibble (before setDT),
#          every subsequent fast_train / fast_test re-derivation automatically
#          carries note_category_20.
#  [INT-2] STEP 15.10 — inline re-derivation of note_category_20 on test_df
#          removed; the pre-computed column is used directly, guaranteeing
#          exact category–label consistency throughout the pipeline.
#
# SHAP ADDITION (v2.6.0-perf-SHAP)
#  [SHAP-1] STEP 15.X inserted immediately after XGBoost note-level
#           predictions are computed and before STEP 13 patient aggregation.
#           Uses xgboost::predict(..., predcontrib = TRUE); handles both
#           list-of-K-matrices and flat-matrix output formats.
#           Exports: shap_feature_importance.csv, plot_shap_importance.png
#
# FIX LOG
#  [FIX-STEP15.5] CE_baseline recomputed per-patient (not H_Y).
# ============================================================

# ============================================================
# SECTION 0: Packages
# ============================================================
required_packages <- c(
  "tidyverse", "rsample",
  "text2vec",  "stopwords",
  "glmnet",    "xgboost",  "Matrix",
  "pROC",      "yardstick","caret",    "MLmetrics",
  "doParallel","foreach",
  "ggplot2",   "patchwork","viridis",
  "sessioninfo",
  "rcompanion",
  "data.table",
  "stringi",
  "future",
  "future.apply",
  "flextable",
  "officer",
  "readr"
)
new_pkgs <- required_packages[
  !required_packages %in% installed.packages()[, "Package"]
]
if (length(new_pkgs) > 0) {
  message("Installing: ", paste(new_pkgs, collapse = ", "))
  install.packages(new_pkgs, dependencies = TRUE, quiet = TRUE,
                   repos = "https://cloud.r-project.org")
}
invisible(lapply(required_packages, library, character.only = TRUE))
library(parallel)

GLOBAL_SEED <- 42
set.seed(GLOBAL_SEED)
nCores <- 20L
Sys.setenv(
  OMP_NUM_THREADS      = nCores,
  MKL_NUM_THREADS      = nCores,
  OPENBLAS_NUM_THREADS = nCores
)
cl <- makeCluster(nCores)
registerDoParallel(cl)
cat("Parallel backend registered with", nCores, "cores.\n")

# ============================================================
# pub_theme — shared ggplot2 theme used by all diagnostic plots
# Defined here (before any plotting step) so it is available
# pipeline-wide, including STEP 15.X which runs before STEP 17.
# ============================================================
pub_theme <- theme_minimal(base_size = 13) +
  theme(strip.text       = element_text(face = "bold", size = 12),
        legend.position  = "bottom",
        legend.title     = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.border     = element_rect(colour = "grey80", fill = NA, linewidth = 0.4),
        axis.title       = element_text(face = "bold"),
        plot.title       = element_text(face = "bold", size = 14, hjust = 0.5),
        plot.subtitle    = element_text(size = 10, hjust = 0.5, colour = "grey40"))

# ============================================================
# STEP 0: Load data
# ============================================================
setwd("/N/u/natmaxey/Quartz")
df <- read_csv("temr_Notes_202602141031_ner_redacted_cpu.csv")
cat("Total rows:", nrow(df), "\n")
cat("Unique patients:", n_distinct(df$person_id_conceal), "\n")
glimpse(df)
df %>% count(race,           sort = TRUE) %>% print()
df %>% count(report_title,   sort = TRUE) %>% print(n = 50)
df %>% count(report_concept, sort = TRUE) %>% print(n = 30)
df %>% select(report_length, report_year, year_of_birth) %>% summary() %>% print()

# ============================================================
# STEP 1: Inspect ambiguous race values
# ============================================================
df %>%
  filter(race == "M") %>%
  select(person_id_conceal, race, gender, report_title, multimedia_text_content) %>%
  slice_head(n = 20) %>% print()

known_races <- c(
  "White", "Black", "Black/African American",
  "Hispanic/Latino", "Multiracial", "Unknown/Not Documented",
  "Other", "H", "Spanish", "M", "Unknown",
  "Asian/Pacific/Hawaiian", "American Indian/Alaskan", "Indian"
)
df %>% filter(!race %in% known_races) %>% count(race, sort = TRUE) %>% print()

# ============================================================
# STEP 2: Clean race labels
# ============================================================
df <- df %>%
  mutate(
    race_clean = case_when(
      race == "White"                       ~ "White",
      race %in% c("Black",
                  "Black/African American") ~ "Black",
      race %in% c("Hispanic/Latino",
                  "Spanish", "H")           ~ "Hispanic",
      race %in% c("Asian/Pacific/Hawaiian",
                  "Indian")                 ~ "Asian",
      race == "American Indian/Alaskan"     ~ "American_Indian",
      race %in% c("Multiracial",
                  "Other", "M")             ~ "Other",
      TRUE                                  ~ NA_character_
    )
  )
df %>% filter(is.na(race_clean)) %>% count(race, sort = TRUE) %>% print()

# ============================================================
# STEP 3: Remove unknown / missing race
# ============================================================
df_clean <- df %>% filter(!is.na(race_clean))
df_clean <- df_clean %>%
  mutate(multimedia_text_content =
           stringi::stri_replace_all_fixed(
             multimedia_text_content, "[NAME_REDACTED]", " "))
cat("Notes after removing unknowns:", nrow(df_clean), "\n")
cat("Patients:", n_distinct(df_clean$person_id_conceal), "\n")

# ============================================================
# STEP 4: Resolve race conflicts — plurality vote
# ============================================================
patient_race_check <- df_clean %>%
  group_by(person_id_conceal) %>%
  summarise(n_distinct_race = n_distinct(race_clean),
            races_found = paste(sort(unique(race_clean)), collapse = " | "),
            .groups = "drop")
conflicted <- patient_race_check %>% filter(n_distinct_race > 1)
cat("Patients with conflicting race labels:", nrow(conflicted), "\n")
print(conflicted)

patient_race_final <- df_clean %>%
  group_by(person_id_conceal, race_clean) %>%
  summarise(n_notes = n(), .groups = "drop") %>%
  group_by(person_id_conceal) %>%
  slice_max(order_by = n_notes, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  select(person_id_conceal, race_clean)

df_clean <- df_clean %>%
  select(-race_clean) %>%
  inner_join(patient_race_final, by = "person_id_conceal")

# ============================================================
# STEP 5: Collapse to 4-class
# ============================================================
df_clean <- df_clean %>%
  mutate(
    race_4class = case_when(
      race_clean == "Black"                        ~ "Black",
      race_clean == "White"                        ~ "White",
      race_clean == "Hispanic"                     ~ "Hispanic",
      race_clean %in% c("Asian","American_Indian",
                        "Other")                   ~ "Other",
      TRUE                                         ~ NA_character_
    )
  )
na_check <- df_clean %>% filter(is.na(race_4class))
cat("Rows with NA race_4class:", nrow(na_check), "\n")
if (nrow(na_check) > 0) na_check %>% count(race_clean, sort = TRUE) %>% print()

# ============================================================
# STEP 6: Patient-level counts + class weights
# ============================================================
patient_race_4class <- df_clean %>% distinct(person_id_conceal, race_4class)
patient_counts_4class <- patient_race_4class %>%
  count(race_4class, name = "n_patients") %>%
  mutate(pct  = round(100 * n_patients / sum(n_patients), 1),
         flag = ifelse(n_patients < 50, "⚠️  Too small", "OK")) %>%
  arrange(desc(n_patients))
cat("\nPatient-level race_4class distribution:\n")
print(patient_counts_4class)

note_counts   <- df_clean %>% count(race_4class, name = "n")
total_notes   <- sum(note_counts$n)
n_classes     <- nrow(note_counts)
class_weights <- note_counts %>%
  mutate(weight = total_notes / (n_classes * n)) %>%
  arrange(race_4class)
cat("\nClass weights:\n")
print(class_weights)

# ============================================================
# STEP 6.5: Provider-level racial clustering analysis  [R15]
# ============================================================
provider_col <- df_clean %>%
  select(matches("provider|author|attending|signer", ignore.case = TRUE)) %>%
  names() %>%
  first()

if (is.na(provider_col) || length(provider_col) == 0) {
  warning(paste(
    "No provider/author column detected in df_clean.",
    "Skipping STEP 6.5. Set provider_col manually if the column",
    "exists under a different name."
  ))
  provider_col    <- NULL
  skewed_surnames <- character(0)
} else {
  cat(sprintf("\nSTEP 6.5: Provider clustering analysis on column '%s'\n",
              provider_col))
  
  patient_provider <- df_clean %>%
    rename(provider = !!provider_col) %>%
    filter(!is.na(provider), nchar(trimws(provider)) > 0) %>%
    group_by(person_id_conceal, provider) %>%
    summarise(n_notes = n(), .groups = "drop") %>%
    group_by(person_id_conceal) %>%
    slice_max(n_notes, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    left_join(patient_race_4class, by = "person_id_conceal")
  
  provider_race_tbl <- patient_provider %>%
    group_by(provider) %>%
    filter(n() >= 10) %>%
    ungroup() %>%
    count(provider, race_4class) %>%
    pivot_wider(names_from = race_4class, values_from = n, values_fill = 0)
  
  cat(sprintf("Providers with ≥10 patients: %d\n", nrow(provider_race_tbl)))
  
  provider_matrix <- provider_race_tbl %>%
    select(-provider) %>%
    as.matrix()
  
  chi_result <- chisq.test(provider_matrix, simulate.p.value = TRUE, B = 1000)
  cramer_v   <- rcompanion::cramerV(provider_matrix)
  
  cat(sprintf(
    "\nProvider × race_4class association:\n  Chi-sq = %.2f, p = %.4f (simulated)\n  Cramér's V = %.4f\n",
    chi_result$statistic, chi_result$p.value, cramer_v
  ))
  if (cramer_v > 0.15) {
    cat("  ⚠️  Cramér's V > 0.15: meaningful provider-race clustering present.\n",
        "     Provider surname scrubbing is strongly recommended.\n")
  } else {
    cat("  ✓  Cramér's V ≤ 0.15: provider clustering is weak.\n")
  }
  
  provider_skew <- patient_provider %>%
    group_by(provider) %>%
    filter(n() >= 10) %>%
    summarise(
      n_patients    = n(),
      dominant_race = names(which.max(table(race_4class))),
      dominant_pct  = round(100 * max(table(race_4class)) / n(), 1),
      .groups = "drop"
    ) %>%
    arrange(desc(dominant_pct))
  
  cat("\nTop 20 providers by racial skew (dominant race %):\n")
  print(head(provider_skew, 20))
  write_csv(provider_skew, "provider_race_skew.csv")
  
  skewed_providers <- provider_skew %>%
    filter(dominant_pct >= 50, n_patients >= 10) %>%
    pull(provider)
  
  extract_surname <- function(name_vec) {
    name_vec %>%
      str_to_upper() %>%
      str_extract("^[A-Z]+") %>%
      na.omit() %>%
      unique() %>%
      .[nchar(.) >= 3]
  }
  
  skewed_surnames <- extract_surname(skewed_providers)
  cat(sprintf("\n%d provider surnames queued for scrubbing.\n",
              length(skewed_surnames)))
  if (length(skewed_surnames) > 0) {
    cat("Surnames to scrub:", paste(head(skewed_surnames, 20), collapse = ", "), "\n")
  }
  
  write_csv(patient_provider, "patient_provider_race.csv")
  cat("Patient-provider-race table saved to patient_provider_race.csv\n")
}

# ============================================================
# STEP 7: Explore leakage-risk columns
# ============================================================
df_clean %>%
  count(report_concept, race_4class) %>%
  pivot_wider(names_from = race_4class, values_from = n,
              values_fill = 0) %>%
  print(n = 40)

df_clean %>%
  group_by(race_4class) %>%
  summarise(mean_length   = mean(report_length,   na.rm = TRUE),
            median_length = median(report_length, na.rm = TRUE),
            sd_length     = sd(report_length,     na.rm = TRUE),
            n_notes       = n(),
            .groups = "drop") %>%
  print()

# ============================================================
# STEP 8: Collapse report_title → 8 note categories
# ============================================================
df_clean <- df_clean %>%
  mutate(
    note_category = case_when(
      str_detect(report_title,
                 regex("progress note|h&p|history.*physical|admission note|
               discharge summary|discharge note|attending|
               interval note|daily note|soap",
                       ignore_case = TRUE, comments = TRUE)) ~ "Physician_Narrative",
      
      str_detect(report_title,
                 regex("consult|consultation|referral|specialist",
                       ignore_case = TRUE))                  ~ "Specialty_Consult",
      
      str_detect(report_title,
                 regex("nurs|occupational therapy|physical therapy|
               respiratory therapy|speech|dietary|nutrition|
               social work|case management|\\bOT\\b|\\bPT\\b|\\bRT\\b",
                       ignore_case = TRUE, comments = TRUE)) ~ "Nursing_Allied_Health",
      
      str_detect(report_title,
                 regex("radiol|imaging|\\bxr\\b|x-ray|\\bct\\b|\\bmri\\b|
               ultrasound|\\bus\\b|nuclear|pet scan|fluoroscop|
               mammograph|echocardio",
                       ignore_case = TRUE, comments = TRUE)) ~ "Imaging_Report",
      
      str_detect(report_title,
                 regex("procedure|operative|op note|surgery|surgical|
               endoscop|bronchoscop|colonoscop|cardiac cath|
               intervention|anesthes",
                       ignore_case = TRUE, comments = TRUE)) ~ "Procedure_Report",
      
      str_detect(report_title,
                 regex("pathol|cytol|biopsy|lab|microbiol|culture|
               hematol|blood|urine|specimen",
                       ignore_case = TRUE, comments = TRUE)) ~ "Pathology_Lab",
      
      str_detect(report_title,
                 regex("scanned|scan doc|admin|consent|legal|letter|
               correspondence|fax|authorization|insurance|prior auth",
                       ignore_case = TRUE, comments = TRUE)) ~ "Administrative_Scanned",
      
      TRUE ~ "Other"
    )
  )
df_clean %>%
  filter(note_category == "Other") %>%
  count(report_title, sort = TRUE) %>%
  print(n = 30)
df_clean %>%
  count(note_category, sort = TRUE) %>%
  mutate(pct = round(100 * n / sum(n), 1)) %>%
  print()

# ============================================================
# STEP 8a: 20-Category Note Taxonomy  [INT-1]
# Applied to df_clean (tibble) before setDT so that all subsequent
# fast_train / fast_test re-derivations automatically carry note_category_20.
# Categories are identical to the NOTE CATEGORY COLLAPSE script.
# ============================================================
cat("\n── STEP 8a: 20-Category Note Taxonomy ──────────────────────────────\n")
df_clean <- df_clean %>%
  mutate(
    note_category_20 = case_when(
      
      # ── Physician narrative ────────────────────────────────────────────────
      str_detect(report_title,
                 regex("progress note|daily note|visit note|staff note|clinic note",
                       ignore_case = TRUE)
      ) ~ "Physician Progress Notes",
      
      str_detect(report_title,
                 regex("admission note|h&p|history and physical",
                       ignore_case = TRUE)
      ) ~ "Admission / H&P",
      
      str_detect(report_title,
                 regex("discharge summary|discharge note",
                       ignore_case = TRUE)
      ) ~ "Discharge Summaries",
      
      # ── Nursing / allied health ────────────────────────────────────────────
      str_detect(report_title,
                 regex("nurse|nursing|triage",
                       ignore_case = TRUE)
      ) ~ "Nursing Notes",
      
      str_detect(report_title,
                 regex("physical therapy|pt ",
                       ignore_case = TRUE)
      ) ~ "Physical Therapy",
      
      str_detect(report_title,
                 regex("occupational therapy|ot ",
                       ignore_case = TRUE)
      ) ~ "Occupational Therapy",
      
      str_detect(report_title,
                 regex("speech|aud",
                       ignore_case = TRUE)
      ) ~ "Speech Pathology",
      
      str_detect(report_title,
                 regex("diet|nutrition",
                       ignore_case = TRUE)
      ) ~ "Dietary / Nutrition",
      
      str_detect(report_title,
                 regex("social work|sw ",
                       ignore_case = TRUE)
      ) ~ "Social Work",
      
      # ── Imaging ───────────────────────────────────────────────────────────
      str_detect(report_title,
                 regex("xr|xray",
                       ignore_case = TRUE)
      ) ~ "X-ray Imaging",
      
      str_detect(report_title,
                 regex("ct",
                       ignore_case = TRUE)
      ) ~ "CT Imaging",
      
      str_detect(report_title,
                 regex("mri",
                       ignore_case = TRUE)
      ) ~ "MRI Imaging",
      
      str_detect(report_title,
                 regex("ultrasound|\\bus\\b",
                       ignore_case = TRUE)
      ) ~ "Ultrasound Imaging",
      
      str_detect(report_title,
                 regex("echo|echocardiogram",
                       ignore_case = TRUE)
      ) ~ "Cardiac Echo",
      
      str_detect(report_title,
                 regex("scan|nuc med|spect",
                       ignore_case = TRUE)
      ) ~ "Nuclear Medicine",
      
      # ── Procedures ────────────────────────────────────────────────────────
      str_detect(report_title,
                 regex("operative|operation|op note|surgery",
                       ignore_case = TRUE)
      ) ~ "Surgical Reports",
      
      str_detect(report_title,
                 regex("procedure",
                       ignore_case = TRUE)
      ) ~ "Procedure Notes",
      
      str_detect(report_title,
                 regex("biopsy|bx ",
                       ignore_case = TRUE)
      ) ~ "Biopsy / Pathology",
      
      str_detect(report_title,
                 regex("cytology|pap smear",
                       ignore_case = TRUE)
      ) ~ "Cytology",
      
      # ── Consults ──────────────────────────────────────────────────────────
      str_detect(report_title,
                 regex("consult",
                       ignore_case = TRUE)
      ) ~ "Consultation Notes",
      
      str_detect(report_title,
                 regex("initial eval|re-eval",
                       ignore_case = TRUE)
      ) ~ "Specialty Evaluation",
      
      # ── Administrative ────────────────────────────────────────────────────
      str_detect(report_title,
                 regex("scanned|form|contract|consent|education",
                       ignore_case = TRUE)
      ) ~ "Administrative / Forms",
      
      TRUE ~ "Other"
    )
  )

# ── Distribution summary & Word-document export ───────────────────────────────
note_category_20_table <- df_clean %>%
  count(note_category_20, name = "Number_of_Notes") %>%
  mutate(Percent = round(100 * Number_of_Notes / sum(Number_of_Notes), 3)) %>%
  arrange(desc(Number_of_Notes))
cat("\n20-category distribution (all cleaned notes):\n")
print(note_category_20_table)
write_csv(note_category_20_table, "note_category_distribution_20groups.csv")

ft_20 <- flextable(note_category_20_table) %>%
  set_header_labels(
    note_category_20 = "Note Category",
    Number_of_Notes  = "Number of Notes",
    Percent          = "Percent (%)"
  ) %>%
  theme_booktabs() %>%
  autofit()
doc_20 <- read_docx() %>%
  body_add_par("Table: Distribution of Clinical Note Categories",
               style = "heading 1") %>%
  body_add_flextable(ft_20)
print(doc_20, target = "note_category_distribution_table.docx")
cat("Saved: note_category_distribution_20groups.csv\n")
cat("Saved: note_category_distribution_table.docx\n")
cat(sprintf("── STEP 8a complete ─────────────────────────────────────────────────\n"))

# ============================================================
# STEP 8.5: Note-category × race distribution test  [R16]
# ============================================================
cat("\n── STEP 8.5: Note-category × race_4class association ───────────────\n")
note_cat_tbl <- df_clean %>%
  count(note_category, race_4class) %>%
  pivot_wider(names_from = race_4class, values_from = n, values_fill = 0)
note_cat_matrix <- note_cat_tbl %>% select(-note_category) %>% as.matrix()
rownames(note_cat_matrix) <- note_cat_tbl$note_category
chi_notecat    <- chisq.test(note_cat_matrix, simulate.p.value = TRUE, B = 1000)
cramer_notecat <- rcompanion::cramerV(note_cat_matrix)
cat(sprintf(
  "Note-category × race_4class:\n  Chi-sq = %.2f, p = %.4f (simulated)\n  Cramér's V = %.4f\n",
  chi_notecat$statistic, chi_notecat$p.value, cramer_notecat
))
if (cramer_notecat > 0.10) {
  cat(paste(
    "  ⚠️  Cramér's V > 0.10: note-category is racially skewed.",
    "\n     Template boilerplate from dominant note types may encode",
    "\n     race indirectly. Consider stratified analysis by note_category.\n"
  ))
} else {
  cat("  ✓  Cramér's V ≤ 0.10: note-category skew is minimal.\n")
}
cat("\nNote-category distribution by race_4class (row %):\n")
note_cat_tbl %>%
  mutate(row_total = rowSums(across(-note_category)),
         across(-c(note_category, row_total),
                ~ round(100 * . / row_total, 1),
                .names = "pct_{.col}")) %>%
  select(note_category, starts_with("pct_")) %>%
  print()
write_csv(note_cat_tbl, "note_category_race_counts.csv")
cat("Note-category × race table saved to note_category_race_counts.csv\n")

# ============================================================
# STEP 8.6: Utilization-intensity leakage analysis  [R17]
# ============================================================
cat("\n── STEP 8.6: Utilization-intensity leakage analysis ────────────────\n")
utilization <- df_clean %>%
  group_by(person_id_conceal, race_4class) %>%
  summarise(n_notes = n(), .groups = "drop")
cat("Notes-per-patient summary by race_4class:\n")
utilization %>%
  group_by(race_4class) %>%
  summarise(median_notes = median(n_notes),
            mean_notes   = round(mean(n_notes), 1),
            p75          = quantile(n_notes, 0.75),
            max_notes    = max(n_notes),
            .groups = "drop") %>%
  arrange(desc(median_notes)) %>%
  print()

kw_result <- kruskal.test(n_notes ~ race_4class, data = utilization)
cat(sprintf(
  "\nKruskal-Wallis test (notes/patient ~ race_4class):\n  H = %.3f, df = %d, p = %.4e\n",
  kw_result$statistic, kw_result$parameter, kw_result$p.value
))
pw_wilcox <- pairwise.wilcox.test(
  utilization$n_notes, utilization$race_4class,
  p.adjust.method = "BH"
)
cat("\nPairwise Wilcoxon (BH-corrected):\n")
print(pw_wilcox$p.value)

n_util      <- nrow(utilization)
k_util      <- length(unique(utilization$race_4class))
eta_sq_util <- (kw_result$statistic - k_util + 1) / (n_util - k_util)
cat(sprintf("  Eta-squared (approx.) = %.4f\n", eta_sq_util))
if (kw_result$p.value < 0.05 && eta_sq_util > 0.01) {
  cat(paste(
    "  ⚠️  Significant utilization difference detected.",
    "\n     Low-utilization sensitivity analysis (STEP 15.7) will run.\n"
  ))
  RUN_UTILIZATION_SENSITIVITY <- TRUE
} else {
  cat("  ✓  No meaningful utilization difference by race.\n")
  RUN_UTILIZATION_SENSITIVITY <- FALSE
}
UTIL_THRESHOLD <- median(utilization$n_notes)
cat(sprintf("  Median notes per patient: %.0f (used as cutoff in STEP 15.7)\n",
            UTIL_THRESHOLD))
write_csv(utilization, "utilization_notes_per_patient.csv")
cat("Utilization table saved to utilization_notes_per_patient.csv\n")

# ============================================================
# STEP 9: Stratified patient-level train / test split
# ============================================================
set.seed(GLOBAL_SEED)
patient_split <- patient_race_4class %>%
  initial_split(prop = 0.80, strata = race_4class)
train_ids <- training(patient_split)$person_id_conceal
test_ids  <- testing(patient_split)$person_id_conceal

# [P10] Build keyed data.table for O(log n) train/test re-derivation
setDT(df_clean, key = "person_id_conceal")
.train_ids_dt <- data.table(person_id_conceal = train_ids)
.test_ids_dt  <- data.table(person_id_conceal = test_ids)
fast_train <- function(dc) dc[.train_ids_dt, on = "person_id_conceal", nomatch = 0L] %>% as_tibble()
fast_test  <- function(dc) dc[.test_ids_dt,  on = "person_id_conceal", nomatch = 0L] %>% as_tibble()

train_df <- fast_train(df_clean)
test_df  <- fast_test(df_clean)

overlap <- intersect(train_ids, test_ids)
cat("\nPatient overlap between train and test:", length(overlap),
    ifelse(length(overlap) == 0, " ✓ Clean", " ✗ LEAKAGE DETECTED"), "\n")

bind_rows(
  train_df %>% distinct(person_id_conceal, race_4class) %>%
    count(race_4class) %>% mutate(pct = round(100*n/sum(n),1), split="Train"),
  test_df  %>% distinct(person_id_conceal, race_4class) %>%
    count(race_4class) %>% mutate(pct = round(100*n/sum(n),1), split="Test")
) %>%
  pivot_wider(names_from = split, values_from = c(n, pct)) %>%
  arrange(desc(n_Train)) %>% print()

cat("\nNote-category distribution: Train vs. Test\n")
bind_rows(
  train_df %>% count(note_category) %>% mutate(pct=round(100*n/sum(n),1), split="Train"),
  test_df  %>% count(note_category) %>% mutate(pct=round(100*n/sum(n),1), split="Test")
) %>%
  pivot_wider(names_from = split, values_from = c(n, pct)) %>%
  print()

# ============================================================
# STEP 9.5: Scrub racial / ethnic terms
# ============================================================
race_scrub_terms <- c(
  "black", "african american", "african-american",
  "afr am", "afr. am.", "\\baa\\b",
  "white", "caucasian",
  "hispanic", "latino", "latina", "latinx",
  "\\bh/l\\b", "\\bhl\\b", "non-hispanic", "non hispanic",
  "\\basian\\b", "asian american", "asian-american",
  "pacific islander", "\\bapi\\b",
  "american indian", "alaska native", "alaskan native",
  "native american", "\\bai/an\\b", "indigenous",
  "multiracial", "mixed race", "biracial",
  "non-white", "nonwhite"
)
race_regex <- paste0(
  "(?i)\\b(", paste(race_scrub_terms, collapse = "|"), ")\\b"
)
.race_regex_opts <- stringi::stri_opts_regex(case_insensitive = TRUE)
scrub_race_terms_fn <- function(text_vec) {
  stringi::stri_replace_all_regex(
    text_vec, race_regex, "[DEMO_REDACTED]",
    opts_regex = .race_regex_opts
  )
}
cat("Scrubbing racial/ethnic terms...\n")
df_clean[, multimedia_text_content :=
           scrub_race_terms_fn(multimedia_text_content)]

set.seed(GLOBAL_SEED)
sample_notes <- df_clean %>%
  slice_sample(n = min(500, nrow(df_clean))) %>%
  pull(multimedia_text_content)
spot_terms <- c("black","white","hispanic","caucasian",
                "african american","latino","asian")
surviving <- map_dfr(spot_terms, function(term) {
  tibble(term = term,
         n_surviving = sum(str_detect(sample_notes,
                                      regex(paste0("\\b",term,"\\b"),
                                            ignore_case=TRUE))))
})
cat("\nSurviving race terms (all should be 0):\n")
print(surviving)
if (any(surviving$n_surviving > 0))
  warning("Race terms survived scrubbing — inspect race_scrub_terms.")

df_clean %>%
  filter(str_detect(multimedia_text_content, fixed("[DEMO_REDACTED]"))) %>%
  slice_head(n = 20) %>%
  select(person_id_conceal, race_4class, report_title,
         multimedia_text_content) %>%
  write_csv("scrub_audit_sample.csv")
cat("Scrub audit sample saved.\n")

# [P10] Re-derive train/test
train_df <- fast_train(df_clean)
test_df  <- fast_test(df_clean)

# ============================================================
# STEP 9.6: Structural Artifact Cleaning  [R12][R18] — v2.4.1
# ============================================================
CLINICAL_ACRONYM_ALLOWLIST <- c(
  "IV","IM","PO","PR","SQ","SC","SL","NG","GT",
  "QD","BID","TID","QID","PRN","QHS","QAM","QPM",
  "NPO","AC","PC","STAT",
  "HR","BP","RR","BMI","WBC","RBC","HGB","HCT",
  "PLT","INR","PTT","BUN","ALT","AST","ALP","GGT",
  "LDH","ESR","CRP","TSH","PSA","GFR","BNP",
  "ICU","CCU","NICU","PICU","ED","ER","OR","PACU","SNF",
  "ECG","EKG","EEG","MRI","CT","PET","CXR",
  "CHF","CAD","COPD","DM","HTN","DVT","PE",
  "UTI","URI","STI","HIV","HCV","HBV","TB",
  "CVA","TIA","MI","STEMI","NSTEMI",
  "GERD","IBD","IBS","CKD","ESRD",
  "DNR","DNI","CMO","POA","AMA","HIPAA"
)
ALLCAPS_PATIENT_THRESHOLD <- 5L
NEAR_EMPTY_CHAR_THRESHOLD <- 10L
DROP_NEAR_EMPTY_NOTES     <- TRUE

cat("\n── [FIX-2] Deriving rare ALL-CAPS removal vocabulary from training data\n")
{
  .ac_lists <- stringi::stri_extract_all_regex(
    train_df$multimedia_text_content, "\\b[A-Z]{3,}\\b"
  )
  allcaps_train_raw_dt <- data.table(
    person_id_conceal = rep(train_df$person_id_conceal, lengths(.ac_lists)),
    tokens            = unlist(.ac_lists, use.names = FALSE)
  )[!(tokens %in% CLINICAL_ACRONYM_ALLOWLIST)]
  
  allcaps_patient_freq <- allcaps_train_raw_dt[,
                                               .(n_patients = uniqueN(person_id_conceal)),
                                               by = tokens
  ][order(n_patients)] %>% as_tibble()
  
  rm(.ac_lists, allcaps_train_raw_dt)
}

rare_allcaps_tokens   <- allcaps_patient_freq %>%
  filter(n_patients <= ALLCAPS_PATIENT_THRESHOLD) %>%
  pull(tokens)
common_allcaps_tokens <- allcaps_patient_freq %>%
  filter(n_patients > ALLCAPS_PATIENT_THRESHOLD) %>%
  pull(tokens)
cat(sprintf("ALL-CAPS token inventory (training corpus):\n"))
cat(sprintf("  Total distinct (excl. allow-list) : %d\n", nrow(allcaps_patient_freq)))
cat(sprintf("  Rare   (<=%d patients) — will remove: %d\n",
            ALLCAPS_PATIENT_THRESHOLD, length(rare_allcaps_tokens)))
cat(sprintf("  Common (>%d patients)  — preserved  : %d\n",
            ALLCAPS_PATIENT_THRESHOLD, length(common_allcaps_tokens)))
cat(sprintf("  Allow-list protected               : %d\n",
            length(CLINICAL_ACRONYM_ALLOWLIST)))
write_csv(allcaps_patient_freq, "allcaps_token_patient_freq.csv")

# ── [P4] Shared token-suppression helpers ────────────────────────────────────
.make_hash_set <- function(tokens) {
  tokens <- tokens[!is.na(tokens)]
  tokens <- tokens[nchar(tokens) > 0L]
  tokens <- unique(tokens)
  e      <- new.env(hash = TRUE, parent = emptyenv())
  e$keys <- tokens
  e
}
.apply_token_suppression <- function(text_vec, hash_set,
                                     lowercase_lookup = TRUE) {
  splits <- stringi::stri_split_regex(text_vec, "\\b")
  vapply(splits, function(parts) {
    keys       <- if (lowercase_lookup) stringi::stri_trans_tolower(parts) else parts
    parts[keys %in% hash_set$keys] <- " "
    stringi::stri_join(parts, collapse = "")
  }, character(1L), USE.NAMES = FALSE)
}
remove_rare_allcaps <- function(text_vec, rare_tokens) {
  if (length(rare_tokens) == 0L) return(text_vec)
  hs  <- .make_hash_set(rare_tokens)
  out <- .apply_token_suppression(text_vec, hs, lowercase_lookup = FALSE)
  stringi::stri_trim_both(
    stringi::stri_replace_all_regex(out, "\\s{2,}", " ")
  )
}
clean_structural_artifacts_v2 <- function(text_vec,
                                          provider_surnames = character(0),
                                          rare_allcaps      = character(0)) {
  text_vec <- stringi::stri_replace_all_regex(text_vec, "<[^>]+>", " ")
  text_vec <- stringi::stri_replace_all_regex(text_vec, "&[a-zA-Z0-9#]{2,8};", " ")
  text_vec <- stringi::stri_replace_all_regex(
    text_vec,
    "(?i)[a-zA-Z_]{2,20}\\s*=\\s*['\"].*?['\"]", " "
  )
  text_vec <- stringi::stri_replace_all_regex(text_vec, "\\b\\d{5,}\\b", " ")
  text_vec <- stringi::stri_replace_all_regex(text_vec, "\\b\\w*\\d{3,}\\w*\\b", " ")
  text_vec <- stringi::stri_replace_all_regex(text_vec, "\\b[A-Z]{3,}(?=\\s*:)", " ")
  text_vec <- stringi::stri_replace_all_regex(text_vec, "_+", " ")
  text_vec <- stringi::stri_replace_all_regex(text_vec, "[^a-zA-Z0-9\\s]{2,}", " ")
  text_vec <- stringi::stri_replace_all_regex(text_vec, "\\s+", " ")
  text_vec <- stringi::stri_trim_both(text_vec)
  
  text_vec <- remove_rare_allcaps(text_vec, rare_allcaps)
  
  if (length(provider_surnames) > 0L) {
    sur_pat  <- paste0("(?i)\\b(",
                       paste(provider_surnames, collapse = "|"),
                       ")\\b")
    text_vec <- stringi::stri_replace_all_regex(text_vec, sur_pat,
                                                "[PROVIDER_REDACTED]")
  }
  text_vec
}
rough_token_freq <- function(text_vec, n_top = 20L) {
  tokens <- unlist(str_split(text_vec, "\\s+"))
  tokens <- tokens[nchar(tokens) > 1L]
  sort(table(tokens), decreasing = TRUE)[seq_len(n_top)]
}

set.seed(GLOBAL_SEED)
diag_idx        <- sample(nrow(df_clean), min(2000L, nrow(df_clean)))
diag_sample_pre <- df_clean$multimedia_text_content[diag_idx]
cat("── Top 20 tokens BEFORE structural cleaning ─────────────────────────\n")
pre_freq <- rough_token_freq(diag_sample_pre)
print(pre_freq)

cat(sprintf(
  "\nApplying structural artifact cleaning (v2.4.1) [parallel, %d cores]...\n  Total notes          : %d\n  Provider surnames    : %d\n  Rare ALL-CAPS tokens : %d\n",
  nCores, nrow(df_clean), length(skewed_surnames), length(rare_allcaps_tokens)
))
{
  .text_in     <- df_clean$multimedia_text_content
  .n           <- length(.text_in)
  .chunk_size  <- ceiling(.n / nCores)
  .chunks      <- split(seq_len(.n),
                        ceiling(seq_len(.n) / .chunk_size))
  
  clusterExport(cl,
                c("clean_structural_artifacts_v2", "remove_rare_allcaps",
                  ".make_hash_set", ".apply_token_suppression"),
                envir = environment())
  clusterEvalQ(cl, library(stringi))
  
  .cleaned_chunks <- parLapply(cl, .chunks,
                               function(idx, text_vec, surnames, rare_tokens) {
                                 clean_structural_artifacts_v2(
                                   text_vec[idx],
                                   provider_surnames = surnames,
                                   rare_allcaps      = rare_tokens
                                 )
                               },
                               text_vec    = .text_in,
                               surnames    = skewed_surnames,
                               rare_tokens = rare_allcaps_tokens
  )
  df_clean[, multimedia_text_content := unlist(.cleaned_chunks, use.names = FALSE)]
  rm(.text_in, .chunks, .cleaned_chunks)
}
cat("Structural cleaning applied.\n")

diag_sample_post <- df_clean$multimedia_text_content[diag_idx]
cat("\n── Top 20 tokens AFTER structural cleaning ──────────────────────────\n")
post_freq <- rough_token_freq(diag_sample_post)
print(post_freq)

diag_compare <- tibble(
  rank         = seq_len(20L),
  token_before = names(pre_freq),
  count_before = as.integer(pre_freq),
  token_after  = names(post_freq),
  count_after  = as.integer(post_freq)
)
print(diag_compare)
write_csv(diag_compare, "artifact_cleaning_token_comparison.csv")

cl_synthetic <- sum(str_count(diag_sample_post, "\\bCL\\b"))
cat(sprintf("[FIX-1] Synthetic 'CL' token count in sample : %d  %s\n",
            cl_synthetic,
            ifelse(cl_synthetic == 0L, "✓  No masking artifact",
                   "⚠️  Unexpected — inspect corpus")))
mask_residue <- sum(str_detect(diag_sample_post, fixed("__CL__")))
cat(sprintf("[FIX-1] '__CL__' mask residue in sample      : %d  %s\n",
            mask_residue,
            ifelse(mask_residue == 0L, "✓", "⚠️  Mask not fully removed")))

hard_checks <- tibble(
  check   = c("HTML tags", "Long numerics (>=5 digits)"),
  pattern = c("<[^>]+>",   "\\b\\d{5,}\\b"),
  n_surviving = map_int(c("<[^>]+>", "\\b\\d{5,}\\b"),
                        ~ sum(str_detect(diag_sample_post, .x)))
) %>% mutate(status = ifelse(n_surviving == 0L, "✓", "⚠️  INSPECT"))
print(hard_checks)

cat(sprintf(
  "\n── [FIX-3] Near-empty note analysis (<%d chars) ─────────────────────\n",
  NEAR_EMPTY_CHAR_THRESHOLD
))
df_clean[, note_char_count := nchar(multimedia_text_content)]
n_near_empty <- sum(df_clean$note_char_count < NEAR_EMPTY_CHAR_THRESHOLD)
cat(sprintf(
  "Notes with <%d chars post-cleaning: %d of %d (%.2f%%)\n",
  NEAR_EMPTY_CHAR_THRESHOLD, n_near_empty, nrow(df_clean),
  100 * n_near_empty / nrow(df_clean)
))
NEAR_EMPTY_SKEWED <- FALSE
if (n_near_empty > 0L) {
  empty_race_tbl <- df_clean %>%
    mutate(near_empty = note_char_count < NEAR_EMPTY_CHAR_THRESHOLD) %>%
    count(race_4class, near_empty) %>%
    pivot_wider(names_from   = near_empty,
                values_from  = n,
                values_fill  = 0L,
                names_prefix = "ne_") %>%
    rename(n_normal     = ne_FALSE,
           n_near_empty = ne_TRUE) %>%
    mutate(total     = n_normal + n_near_empty,
           pct_empty = round(100 * n_near_empty / total, 1L))
  
  cat("\nNear-empty note distribution by race_4class:\n")
  print(empty_race_tbl)
  
  chi_mat_empty <- empty_race_tbl %>%
    select(n_normal, n_near_empty) %>%
    as.matrix()
  rownames(chi_mat_empty) <- empty_race_tbl$race_4class
  
  chi_empty    <- chisq.test(chi_mat_empty, simulate.p.value = TRUE, B = 1000L)
  cramer_empty <- rcompanion::cramerV(chi_mat_empty)
  
  cat(sprintf(
    "\nNear-empty skew test:\n  Chi-sq = %.2f,  p = %.4f (simulated)\n  Cramér's V = %.4f\n",
    chi_empty$statistic, chi_empty$p.value, cramer_empty
  ))
  
  NEAR_EMPTY_SKEWED <- (chi_empty$p.value < 0.05 && cramer_empty > 0.05)
  
  if (NEAR_EMPTY_SKEWED) {
    cat("  ⚠️  Near-empty notes are racially skewed — dropping recommended.\n")
  } else {
    cat("  ✓  Near-empty note distribution is not meaningfully skewed by race.\n")
  }
  
  df_clean %>%
    filter(note_char_count < NEAR_EMPTY_CHAR_THRESHOLD) %>%
    select(person_id_conceal, race_4class, report_title,
           note_char_count, multimedia_text_content) %>%
    write_csv("near_empty_notes_post_cleaning.csv")
  
  if (DROP_NEAR_EMPTY_NOTES) {
    cat(sprintf(
      "\nDROP_NEAR_EMPTY_NOTES = TRUE: removing %d notes <%d chars.\n",
      n_near_empty, NEAR_EMPTY_CHAR_THRESHOLD
    ))
    n_notes_before <- nrow(df_clean)
    df_clean <- df_clean[note_char_count >= NEAR_EMPTY_CHAR_THRESHOLD]
    cat(sprintf("  Notes: %d -> %d (dropped %d)\n",
                n_notes_before, nrow(df_clean),
                n_notes_before - nrow(df_clean)))
    
    setkey(df_clean, person_id_conceal)
    train_df <- fast_train(df_clean)
    test_df  <- fast_test(df_clean)
    
    lost_train <- length(train_ids) - n_distinct(train_df$person_id_conceal)
    lost_test  <- length(test_ids)  - n_distinct(test_df$person_id_conceal)
    if (lost_train > 0L || lost_test > 0L) {
      warning(sprintf("%d train / %d test patients now have zero notes.",
                      lost_train, lost_test))
      train_ids <<- unique(train_df$person_id_conceal)
      test_ids  <<- unique(test_df$person_id_conceal)
      .train_ids_dt <<- data.table(person_id_conceal = train_ids)
      .test_ids_dt  <<- data.table(person_id_conceal = test_ids)
    }
  } else {
    if (NEAR_EMPTY_SKEWED)
      warning("Near-empty notes are racially skewed but DROP_NEAR_EMPTY_NOTES = FALSE.")
    train_df <- fast_train(df_clean)
    test_df  <- fast_test(df_clean)
  }
} else {
  cat(sprintf("✓  No notes with <%d chars — no skew analysis required.\n",
              NEAR_EMPTY_CHAR_THRESHOLD))
  train_df <- fast_train(df_clean)
  test_df  <- fast_test(df_clean)
}
cat(sprintf(
  "\n── STEP 9.6 complete (v2.4.1) ───────────────────────────────────────\n  df_clean : %d notes | %d patients\n  train_df : %d notes | %d patients\n  test_df  : %d notes | %d patients\n\n",
  nrow(df_clean),  n_distinct(df_clean$person_id_conceal),
  nrow(train_df),  n_distinct(train_df$person_id_conceal),
  nrow(test_df),   n_distinct(test_df$person_id_conceal)
))

# ============================================================
# STEP 9.6b: Lexical Identifier Suppression  [R21][R22] — v2.6.0
# ============================================================
LEXICAL_COVERAGE_MIN_RATE <- 0.010
MEDICAL_ALLOWLIST <- c(
  "abdomen","abdominal","adrenal","aorta","aortic","atrial","atrium",
  "axilla","axillary","bladder","bronchi","bronchial","cardiac","cardio",
  "cerebral","cervical","clavicle","colon","colonic","corneal","cortex",
  "cranial","dental","dermal","diaphragm","duodenal","duodenum","femoral",
  "femur","fibula","frontal","gastric","hepatic","humeral","humerus",
  "iliac","ileum","inguinal","intestinal","jejunum","jugular","laryngeal",
  "larynx","lateral","lumbar","lymph","lymphatic","mandible","medial",
  "mediastinal","meningeal","meninges","mitral","myocardial","nasal",
  "occipital","oropharynx","parietal","pelvic","peritoneal","pleural",
  "popliteal","portal","pulmonary","radial","renal","sacral","scapula",
  "sclera","sigmoid","spinal","splenic","sternal","sternum","subclavian",
  "temporal","thoracic","tibial","tibia","tracheal","trachea","tricuspid",
  "ulnar","ureteral","ureter","urethral","uterine","uterus","vaginal",
  "vascular","venous","ventricular","vertebral","visceral",
  "acute","bilateral","chronic","diffuse","distal","edema","erythema",
  "exudate","focal","hyper","hypo","induration","infiltrate","ischemia",
  "laceration","lesion","lumen","malignant","mass","murmur","necrosis",
  "nodule","obstruction","occlusion","pallor","polyp","proximal","purulent",
  "rupture","sclerosis","sepsis","stenosis","stricture","swelling","syncope",
  "thrombosis","tenderness","tumor","ulcer","unstable","effusion",
  "acetaminophen","albuterol","amlodipine","amoxicillin","aspirin",
  "atorvastatin","azithromycin","cefazolin","ceftriaxone","ciprofloxacin",
  "clindamycin","clopidogrel","dexamethasone","diltiazem","diphenhydramine",
  "enalapril","enoxaparin","furosemide","gabapentin","gentamicin",
  "heparin","hydralazine","hydrochlorothiazide","hydrocodone","hydroxyzine",
  "ibuprofen","insulin","ketorolac","labetalol","lansoprazole","lisinopril",
  "lorazepam","losartan","metformin","metoprolol","metronidazole","morphine",
  "naproxen","omeprazole","ondansetron","oxycodone","pantoprazole",
  "piperacillin","prednisone","propofol","sertraline","simvastatin",
  "tacrolimus","tazobactam","vancomycin","warfarin","zolpidem",
  "biopsy","catheter","colonoscopy","computed","consult","culture",
  "drainage","echocardiogram","endoscopy","incision","infusion","injection",
  "irrigation","laparoscopy","oncology","pathology","radiology","resection",
  "surgery","thoracotomy","transfusion","transplant","ultrasound","ventilator",
  "alert","allergic","allergy","ambulatory","assessment","baseline",
  "breathing","clinical","complaint","diagnosis","discharge","documented",
  "dosage","elevated","evaluated","examination","family","follow","history",
  "hospital","imaging","impression","improved","indicated","intervention",
  "laboratory","medications","monitoring","negative","normal","noted",
  "observed","ordered","oriented","outpatient","physical","plan","positive",
  "present","primary","procedure","progress","prophylaxis","protocol",
  "recommend","referral","reported","responded","reviewed","significant",
  "stable","started","status","symptoms","therapy","treatment","vital",
  "spanish","interpreter"
)
combined_allowlist_lower <- unique(c(
  tolower(CLINICAL_ACRONYM_ALLOWLIST),
  tolower(MEDICAL_ALLOWLIST)
))

cat("\n── STEP 9.6b: Lexical Identifier Suppression (v2.6.0) ───────────────\n")
cat(sprintf("  LEXICAL_COVERAGE_MIN_RATE : %.4f (%.1f%%)\n",
            LEXICAL_COVERAGE_MIN_RATE, 100 * LEXICAL_COVERAGE_MIN_RATE))
cat(sprintf("  Combined allow-list size  : %d tokens\n",
            length(combined_allowlist_lower)))
cat("\nExtracting alphabetic tokens from training corpus...\n")
{
  .stopwords_en <- stopwords::stopwords("en")
  .alpha_lists  <- stringi::stri_extract_all_regex(
    train_df$multimedia_text_content, "\\b[A-Za-z]{3,}\\b"
  )
  alpha_train_raw_dt <- data.table(
    person_id_conceal = rep(train_df$person_id_conceal, lengths(.alpha_lists)),
    tokens            = unlist(.alpha_lists, use.names = FALSE)
  )
  alpha_train_raw_dt[, token_lower := stringi::stri_trans_tolower(tokens)]
  alpha_train_raw_dt <- alpha_train_raw_dt[
    !(token_lower %in% .stopwords_en) &
      !(token_lower %in% combined_allowlist_lower)
  ]
  cat(sprintf("  Raw (token, patient) pairs: %d\n", nrow(alpha_train_raw_dt)))
  rm(.alpha_lists)
}

total_training_patients <- n_distinct(train_df$person_id_conceal)
cat(sprintf("  Distinct training patients (denominator): %d\n",
            total_training_patients))

alpha_patient_freq <- alpha_train_raw_dt[,
                                         .(n_patients = uniqueN(person_id_conceal)),
                                         by = token_lower
][, coverage_rate := n_patients / total_training_patients
][order(coverage_rate)] %>% as_tibble()
rm(alpha_train_raw_dt)

suppressed_tokens <- alpha_patient_freq %>%
  filter(coverage_rate < LEXICAL_COVERAGE_MIN_RATE) %>%
  pull(token_lower)
retained_tokens   <- alpha_patient_freq %>%
  filter(coverage_rate >= LEXICAL_COVERAGE_MIN_RATE) %>%
  pull(token_lower)
FORCED_SUPPRESS   <- c("shepard", "pryor", "lindsey", "sherman", "judd")
suppressed_tokens <- unique(c(suppressed_tokens, FORCED_SUPPRESS))
retained_tokens   <- setdiff(retained_tokens, FORCED_SUPPRESS)

effective_int_threshold <- floor(LEXICAL_COVERAGE_MIN_RATE * total_training_patients)
cat(sprintf(
  "\nLexical suppression summary:\n  Proportional threshold   : %.1f%% of training patients\n  Effective integer cutoff : n < %d of %d patients\n  Quasi-identifiers suppressed : %d\n  Corpus-wide tokens retained  : %d\n  Allow-list protected         : %d\n",
  100 * LEXICAL_COVERAGE_MIN_RATE,
  effective_int_threshold, total_training_patients,
  length(suppressed_tokens), length(retained_tokens),
  length(combined_allowlist_lower)
))
write_csv(alpha_patient_freq, "alpha_token_coverage_rates.csv")

remove_quasi_identifiers <- function(text_vec, suppressed) {
  if (length(suppressed) == 0L) return(text_vec)
  hs  <- .make_hash_set(suppressed)
  out <- .apply_token_suppression(text_vec, hs, lowercase_lookup = TRUE)
  stringi::stri_trim_both(
    stringi::stri_replace_all_regex(out, "\\s{2,}", " ")
  )
}

cat(sprintf(
  "\nApplying lexical identifier suppression to df_clean (%d notes) [parallel, %d cores]...\n",
  nrow(df_clean), nCores
))
{
  .text_in    <- df_clean$multimedia_text_content
  .n          <- length(.text_in)
  .chunk_size <- ceiling(.n / nCores)
  .chunks     <- split(seq_len(.n),
                       ceiling(seq_len(.n) / .chunk_size))
  
  clusterExport(cl,
                c("remove_quasi_identifiers", ".make_hash_set", ".apply_token_suppression"),
                envir = environment())
  
  .suppressed_chunks <- parLapply(cl, .chunks,
                                  function(idx, text_vec, suppressed) {
                                    remove_quasi_identifiers(text_vec[idx], suppressed = suppressed)
                                  },
                                  text_vec   = .text_in,
                                  suppressed = suppressed_tokens
  )
  df_clean[, multimedia_text_content := unlist(.suppressed_chunks, use.names = FALSE)]
  rm(.text_in, .chunks, .suppressed_chunks)
}
cat("Lexical identifier suppression applied.\n")

known_leakers <- c("jamison","pryor","stokes","lindsey","lovelace",
                   "andrea","sherman","judd","tunstill","sheldon",
                   "shepard","watkins","loren","raquel","woodrow",
                   "strickland","travis","FREDDIE")
set.seed(GLOBAL_SEED)
spot_sample_9b <- df_clean %>%
  slice_sample(n = min(1000L, nrow(df_clean))) %>%
  pull(multimedia_text_content)
spot_results_9b <- map_dfr(known_leakers, function(nm) {
  tibble(
    token       = nm,
    n_surviving = sum(str_detect(spot_sample_9b,
                                 regex(paste0("\\b", nm, "\\b"),
                                       ignore_case = TRUE)))
  )
})
cat("\nSpot-check — known quasi-identifiers surviving in sample of 1,000 notes:\n")
print(spot_results_9b)
if (any(spot_results_9b$n_surviving > 0)) {
  warning("One or more known quasi-identifiers still present.")
} else {
  cat("✓  All known quasi-identifiers successfully suppressed.\n")
}
write_csv(spot_results_9b, "lexical_suppression_spot_check.csv")

setkey(df_clean, person_id_conceal)
train_df <- fast_train(df_clean)
test_df  <- fast_test(df_clean)

cat(sprintf(
  "\n── STEP 9.6b complete (v2.6.0) ──────────────────────────────────────\n  df_clean : %d notes | %d patients\n  train_df : %d notes | %d patients\n  test_df  : %d notes | %d patients\n\n",
  nrow(df_clean),  n_distinct(df_clean$person_id_conceal),
  nrow(train_df),  n_distinct(train_df$person_id_conceal),
  nrow(test_df),   n_distinct(test_df$person_id_conceal)
))

stopCluster(cl)
registerDoSEQ()
cat("PSOCK cluster stopped after STEP 9.6b. Bootstrap will use parallel::mclapply (fork).\n")

# ============================================================
# STEP 10: Text tokenization (train vocabulary ONLY)
# ============================================================
train_text   <- train_df$multimedia_text_content
test_text    <- test_df$multimedia_text_content
race_levels  <- sort(unique(df_clean$race_4class))
race_levels  <- race_levels[!is.na(race_levels)]
race_levels  <- trimws(race_levels)
race_levels  <- race_levels[nchar(race_levels) > 0L]
train_labels <- factor(train_df$race_4class, levels = race_levels)
test_labels  <- factor(test_df$race_4class,  levels = race_levels)

options(text2vec_threads = 20L)
it_train_vocab <- itoken(train_text, progressbar = FALSE)
vocab <- create_vocabulary(it_train_vocab,
                           stopwords = stopwords::stopwords("en"))
vocab <- prune_vocabulary(vocab,
                          term_count_min     = 150,
                          doc_proportion_max = 0.75,
                          vocab_term_max     = 20000)
cat("Vocabulary size after pruning:", nrow(vocab), "\n")
vectorizer    <- vocab_vectorizer(vocab)
it_train_dtm  <- itoken(train_text, progressbar = FALSE)
dtm_train     <- create_dtm(it_train_dtm, vectorizer)
it_test_dtm   <- itoken(test_text,  progressbar = FALSE)
dtm_test      <- create_dtm(it_test_dtm,  vectorizer)
tfidf_transformer <- TfIdf$new()
dtm_train_tfidf   <- fit_transform(dtm_train, tfidf_transformer)
dtm_test_tfidf    <- transform(dtm_test,      tfidf_transformer)
rm(dtm_train, dtm_test)
gc()
cat("Train DTM:", dim(dtm_train_tfidf), "\n")
cat("Test DTM: ", dim(dtm_test_tfidf),  "\n")

# ============================================================
# STEP 11: Model 1 — GLMNET LASSO
# ============================================================
registerDoParallel(cores = 20L)
set.seed(GLOBAL_SEED + 1)
cat("\nFitting GLMNET LASSO...\n")
glmnet_penalty <- class_weights %>% arrange(race_4class) %>% pull(weight)
glmnet_model <- cv.glmnet(
  x            = dtm_train_tfidf,
  y            = train_labels,
  family       = "multinomial",
  type.measure = "class",
  parallel     = TRUE,
  weights      = glmnet_penalty[as.numeric(train_labels)]
)
cat("lambda.min:", glmnet_model$lambda.min, "\n")
glmnet_probs           <- predict(glmnet_model, newx = dtm_test_tfidf,
                                  s = "lambda.min", type = "response")
glmnet_probs           <- as.matrix(glmnet_probs[,,1])
colnames(glmnet_probs) <- race_levels
gc()

# ============================================================
# STEP 11.5: Model 2 — Ridge Logistic Regression
# ============================================================
set.seed(GLOBAL_SEED + 3)
cat("\nFitting Ridge Logistic Regression...\n")
logreg_model <- cv.glmnet(
  x            = dtm_train_tfidf,
  y            = train_labels,
  family       = "multinomial",
  alpha        = 0,
  type.measure = "class",
  parallel     = TRUE,
  weights      = glmnet_penalty[as.numeric(train_labels)]
)
cat("lambda.min:", logreg_model$lambda.min, "\n")
logreg_probs           <- predict(logreg_model, newx = dtm_test_tfidf,
                                  s = "lambda.min", type = "response")
logreg_probs           <- as.matrix(logreg_probs[,,1])
colnames(logreg_probs) <- race_levels
stopImplicitCluster()
gc()

# ============================================================
# STEP 12: Model 3 — XGBoost
# ============================================================
set.seed(GLOBAL_SEED + 2)
train_numeric <- as.numeric(train_labels) - 1
test_numeric  <- as.numeric(test_labels)  - 1

detect_xgb_device <- function() {
  xgb_ver <- tryCatch(as.numeric_version(packageVersion("xgboost")),
                      error = function(e) as.numeric_version("0.0.0"))
  gpu_ok <- tryCatch({
    tiny <- xgb.DMatrix(
      data  = Matrix::sparseMatrix(i=1:3,j=1:3,x=1:3), label=c(0,1,0))
    if (xgb_ver >= "2.0.0")
      xgboost(data=tiny,nrounds=1,objective="binary:logistic",
              device="cuda",verbose=0)
    else
      xgboost(data=tiny,nrounds=1,objective="binary:logistic",
              tree_method="gpu_hist",verbose=0)
    TRUE
  }, error=function(e) FALSE, warning=function(w) FALSE)
  list(version=xgb_ver, gpu_available=gpu_ok)
}
xgb_env <- detect_xgb_device()
cat(sprintf("\nXGBoost %s | GPU: %s\n",
            as.character(xgb_env$version),
            ifelse(xgb_env$gpu_available,"CUDA (H200)","CPU fallback")))

xgb_weights         <- glmnet_penalty[as.numeric(train_labels)]
raw_feature_names   <- colnames(dtm_train_tfidf)
clean_feature_names <- make.names(
  gsub('[^a-zA-Z0-9_]','_', raw_feature_names), unique=TRUE)
colnames(dtm_train_tfidf) <- clean_feature_names
colnames(dtm_test_tfidf)  <- clean_feature_names
feature_name_map <- tibble(clean = clean_feature_names,
                           original = raw_feature_names)
write_csv(feature_name_map, "feature_name_map.csv")

dtrain    <- xgb.DMatrix(data=dtm_train_tfidf, label=train_numeric,
                         weight=xgb_weights)
dtest     <- xgb.DMatrix(data=dtm_test_tfidf)
num_class <- length(race_levels)

if (xgb_env$gpu_available) {
  xgb_params <- list(
    objective         = "multi:softprob",
    num_class         = num_class,
    eval_metric       = "mlogloss",
    device            = "cuda",
    predictor         = "gpu_predictor",
    tree_method       = "hist",
    grow_policy       = "lossguide",
    max_leaves        = 128L,
    max_depth         = 0L,
    eta               = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.3,
    min_child_weight  = 5,
    max_bin           = 512L,
    sampling_method   = "gradient_based",
    nthread           = 20L
  )
  nrounds_xgb <- 600L
} else {
  message("GPU unavailable — CPU fallback.")
  xgb_params <- list(
    objective        = "multi:softprob",
    num_class        = num_class,
    eval_metric      = "mlogloss",
    tree_method      = "hist",
    max_depth        = 6L,
    eta              = 0.1,
    subsample        = 0.8,
    colsample_bytree = 0.3,
    min_child_weight = 5,
    nthread          = 20L
  )
  nrounds_xgb <- 200L
}

xgb_model <- xgb.train(params=xgb_params, data=dtrain,
                       nrounds=nrounds_xgb, verbose=1, print_every_n=50)
gc()

xgb_probs           <- matrix(predict(xgb_model, dtest),
                              ncol=num_class, byrow=TRUE)
colnames(xgb_probs) <- race_levels
cat("XGBoost done. Dim:", dim(xgb_probs), "\n")

# ============================================================
# STEP 15.X: SHAP Feature Attribution (XGBoost)
# ============================================================
# SHAP values represent the contribution of each feature to model predictions,
# allowing identification of tokens driving classification.
# This section computes SHAP values using xgboost's built-in predcontrib method,
# aggregates across all classes (mean absolute SHAP), maps features back to
# original tokens via feature_name_map, and exports a ranked table + plot.
# Inserted here: AFTER xgb_probs is computed, BEFORE patient-level aggregation.
# ============================================================

cat("\n── STEP 15.X: SHAP Feature Attribution (XGBoost) ───────────────────\n")

# ── Step 1: Subset test data for speed (first 10,000 rows) ───────────────────
# Large datasets make predcontrib slow; 10k rows gives stable importance estimates.
shap_n_rows   <- min(10000L, nrow(dtm_test_tfidf))
dtm_test_shap <- dtm_test_tfidf[seq_len(shap_n_rows), , drop = FALSE]
cat(sprintf("  Using first %d of %d test rows for SHAP computation.\n",
            shap_n_rows, nrow(dtm_test_tfidf)))
dtest_shap <- xgb.DMatrix(data = dtm_test_shap)

# ── Step 2: Compute SHAP contributions (predcontrib = TRUE) ──────────────────
# For multi:softprob with K classes, xgboost returns per-class contribution
# matrices. Each matrix is n_rows × (n_features + 1) — the +1 is the BIAS term.
# Different xgboost versions return either a list of K matrices or one flat matrix.
cat("  Computing SHAP contributions (predcontrib = TRUE)...\n")
shap_raw        <- predict(xgb_model, dtest_shap, predcontrib = TRUE)
n_features_shap <- ncol(dtm_test_shap)   # number of TF-IDF features (no BIAS)

if (is.list(shap_raw)) {
  # Standard multi-class output: list of K matrices, each n × (p+1)
  n_classes_shap <- length(shap_raw)
  cat(sprintf("  SHAP output: list of %d class matrices (%d rows × %d cols each).\n",
              n_classes_shap, nrow(shap_raw[[1]]), ncol(shap_raw[[1]])))
  # Drop the BIAS column (last column) from each class matrix
  shap_list <- lapply(shap_raw, function(m) m[, seq_len(n_features_shap), drop = FALSE])
  
} else {
  # Flat matrix output: n_rows × (K × (n_features + 1))
  # Reshape into a list of K matrices, excluding the BIAS column per class block
  n_cols_per_class <- n_features_shap + 1L
  n_classes_shap   <- ncol(shap_raw) / n_cols_per_class
  cat(sprintf(
    "  SHAP output: flat matrix (%d rows × %d cols). Reshaping for %d classes.\n",
    nrow(shap_raw), ncol(shap_raw), n_classes_shap
  ))
  shap_list <- lapply(seq_len(n_classes_shap), function(k) {
    col_start <- (k - 1L) * n_cols_per_class + 1L
    col_end   <- col_start + n_features_shap - 1L   # exclude last (BIAS) col of each block
    shap_raw[, col_start:col_end, drop = FALSE]
  })
}

# ── Step 3: Aggregate SHAP values across all classes ─────────────────────────
# Compute (1/K) * sum_k [ mean_i |phi_{i,k,j}| ] for each feature j.
# This gives one importance score per token that is class-agnostic, representing
# its average absolute influence on predictions regardless of which class it drives.
cat("  Aggregating mean absolute SHAP across classes...\n")
shap_abs_per_class <- lapply(shap_list, function(m) colMeans(abs(m)))
shap_mean_abs      <- Reduce("+", shap_abs_per_class) / length(shap_abs_per_class)

# ── Step 4: Build importance table and map back to original tokens ────────────
shap_importance <- tibble(
  feature       = names(shap_mean_abs),       # clean (sanitised) feature names
  mean_abs_shap = as.numeric(shap_mean_abs)
) %>%
  left_join(feature_name_map, by = c("feature" = "clean")) %>%  # recover original token
  mutate(
    label = coalesce(original, feature),       # prefer original token for display
    rank  = dense_rank(desc(mean_abs_shap))
  ) %>%
  arrange(rank)

# Top-20 subset for display and plotting
shap_top20 <- shap_importance %>% slice_head(n = 20L)

# ── Step 5: Console output — Top 20 features ─────────────────────────────────
cat("\n── Top 20 Features by Mean Absolute SHAP (XGBoost) ─────────────────\n")
cat(sprintf("  %-4s  %-30s  %s\n", "Rank", "Original Token", "Mean |SHAP|"))
cat(strrep("-", 55), "\n")
for (i in seq_len(nrow(shap_top20))) {
  r <- shap_top20[i, ]
  cat(sprintf("  %-4d  %-30s  %.6f\n", r$rank, r$label, r$mean_abs_shap))
}

# ── Step 6: Export CSV ────────────────────────────────────────────────────────
# Output: shap_feature_importance.csv
# Columns: feature (clean sanitised name), mean_abs_shap, rank
shap_export <- shap_importance %>%
  select(feature, mean_abs_shap, rank)
write_csv(shap_export, "shap_feature_importance.csv")
cat(sprintf("\nSaved: shap_feature_importance.csv  (%d features)\n", nrow(shap_export)))

# ── Step 7: Publication-quality horizontal bar chart ─────────────────────────
# Horizontal bar chart, Top 20 features, clean labels (original tokens),
# viridis fill scale, pub_theme for consistency with rest of pipeline.
p_shap <- shap_top20 %>%
  mutate(label = factor(label, levels = rev(label))) %>%   # rank order on y-axis
  ggplot(aes(x = mean_abs_shap, y = label, fill = mean_abs_shap)) +
  geom_col(width = 0.75, show.legend = FALSE) +
  scale_fill_viridis_c(option = "D", begin = 0.15, end = 0.85, direction = -1) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(
    title    = "Top 20 Features — XGBoost SHAP Attribution",
    subtitle = sprintf(
      "Mean absolute SHAP across all %d classes | n = %d test notes",
      length(shap_list), shap_n_rows
    ),
    x = "Mean |SHAP value| (averaged across classes)",
    y = "Token (original)"
  ) +
  pub_theme +
  theme(
    axis.text.y   = element_text(size = 10),
    plot.subtitle = element_text(size = 9, colour = "grey40")
  )

ggsave("plot_shap_importance.png", p_shap, width = 9, height = 7, dpi = 300)
cat("Saved: plot_shap_importance.png\n")

# ── Cleanup: free large SHAP intermediates to keep HPC memory lean ───────────
rm(shap_raw, shap_list, shap_abs_per_class, dtm_test_shap, dtest_shap)
gc()

cat(sprintf("\n── STEP 15.X complete ────────────────────────────────────────────────\n\n"))

# ============================================================
# STEP 13: Aggregate note-level probs → patient-level
# ============================================================
get_predicted_class <- function(probs, lvls)
  factor(lvls[max.col(probs)], levels=lvls)

aggregate_to_patient <- function(probs, df, truth, lvls) {
  prob_df                   <- as.data.frame(probs)
  colnames(prob_df)         <- lvls
  prob_df$person_id_conceal <- df$person_id_conceal
  prob_df$truth             <- as.character(truth)
  prob_df %>%
    group_by(person_id_conceal) %>%
    summarise(across(all_of(lvls), mean), truth=first(truth), .groups="drop") %>%
    mutate(truth     = factor(truth, levels=lvls),
           predicted = get_predicted_class(as.matrix(pick(all_of(lvls))), lvls))
}

glmnet_pp <- aggregate_to_patient(glmnet_probs, test_df, test_labels, race_levels)
logreg_pp <- aggregate_to_patient(logreg_probs, test_df, test_labels, race_levels)
xgb_pp    <- aggregate_to_patient(xgb_probs,    test_df, test_labels, race_levels)
cat("Patient-level test rows — GLMNET:", nrow(glmnet_pp),
    "| LogReg:", nrow(logreg_pp), "| XGBoost:", nrow(xgb_pp), "\n")

# ============================================================
# STEP 14: Core metric functions
# ============================================================
ovr_counts <- function(predicted, truth, lvls) {
  map_dfr(lvls, function(cls) {
    tibble(class=cls,
           tp = sum(predicted==cls & truth==cls),
           fp = sum(predicted==cls & truth!=cls),
           fn = sum(predicted!=cls & truth==cls),
           tn = sum(predicted!=cls & truth!=cls))
  })
}
calc_auc_ovr <- function(probs, truth, lvls) {
  map_dfr(lvls, function(cls) {
    if (!cls %in% colnames(probs))
      return(tibble(class = cls, auc = NA_real_))
    y_true <- as.integer(truth == cls)
    y_prob <- probs[, cls]
    if (length(unique(y_true)) < 2L)
      return(tibble(class = cls, auc = NA_real_))
    tryCatch({
      r <- pROC::roc(y_true, y_prob, quiet = TRUE)
      tibble(class = cls, auc = as.numeric(pROC::auc(r)))
    }, error = function(e) tibble(class = cls, auc = NA_real_))
  })
}
calc_macro_auc <- function(probs, truth, lvls)
  mean(calc_auc_ovr(probs, truth, lvls)$auc)

# ============================================================
# STEP 15: Bootstrap all metrics
# ============================================================
boot_all_metrics <- function(patient_df, lvls, n_boot = 800, boot_seed = 99) {
  n           <- nrow(patient_df)
  iter_chunks <- split(seq_len(n_boot),
                       ceiling(seq_len(n_boot) / ceiling(n_boot / nCores)))
  prob_mat  <- as.matrix(patient_df[, lvls, drop = FALSE])
  truth_vec <- patient_df$truth
  
  chunk_results <- future.apply::future_lapply(
    iter_chunks,
    function(iter_chunk) {
      set.seed(boot_seed + iter_chunk[1])
      records <- vector("list", length(iter_chunk))
      for (j in seq_along(iter_chunk)) {
        idx <- sample.int(n, replace = TRUE)
        pb  <- prob_mat[idx, , drop = FALSE]
        tv  <- truth_vec[idx]
        if (length(unique(tv)) < length(lvls)) next
        counts_b <- ovr_counts(get_predicted_class(pb, lvls), tv, lvls)
        auc_b    <- calc_auc_ovr(pb, tv, lvls)
        records[[j]] <- dplyr::left_join(counts_b, auc_b, by = "class") |>
          dplyr::mutate(sensitivity = tp/(tp+fn), specificity = tn/(tn+fp),
                        ppv = tp/(tp+fp),         npv = tn/(tn+fn),
                        boot = iter_chunk[j])
      }
      dplyr::bind_rows(records)
    },
    future.seed = TRUE
  )
  bind_rows(chunk_results)
}

compute_point_estimates <- function(patient_df, lvls) {
  probs  <- as.matrix(patient_df[,lvls])
  counts <- ovr_counts(patient_df$predicted, patient_df$truth, lvls)
  aucs   <- calc_auc_ovr(probs, patient_df$truth, lvls)
  counts %>% left_join(aucs, by="class") %>%
    mutate(sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
           ppv=tp/(tp+fp),         npv=tn/(tn+fn),
           macro_auc_pt=mean(auc, na.rm=TRUE))
}

summarise_boot <- function(boot_raw, point_df, lvls) {
  per_class_ci <- boot_raw %>%
    group_by(class) %>%
    summarise(
      auc_lo =quantile(auc,         0.025,na.rm=TRUE),
      auc_hi =quantile(auc,         0.975,na.rm=TRUE),
      sens_lo=quantile(sensitivity, 0.025,na.rm=TRUE),
      sens_hi=quantile(sensitivity, 0.975,na.rm=TRUE),
      spec_lo=quantile(specificity, 0.025,na.rm=TRUE),
      spec_hi=quantile(specificity, 0.975,na.rm=TRUE),
      ppv_lo =quantile(ppv,         0.025,na.rm=TRUE),
      ppv_hi =quantile(ppv,         0.975,na.rm=TRUE),
      npv_lo =quantile(npv,         0.025,na.rm=TRUE),
      npv_hi =quantile(npv,         0.975,na.rm=TRUE),
      n_valid=sum(!is.na(auc)), .groups="drop"
    )
  macro_ci <- boot_raw %>%
    group_by(boot) %>%
    summarise(m=mean(auc,na.rm=TRUE),.groups="drop") %>%
    pull(m) %>%
    quantile(c(0.025,0.975),na.rm=TRUE)
  final <- point_df %>%
    select(class,auc,sensitivity,specificity,ppv,npv,macro_auc_pt) %>%
    left_join(per_class_ci, by="class") %>%
    mutate(macro_auc   =round(unique(macro_auc_pt),4),
           macro_auc_lo=round(macro_ci[1],4),
           macro_auc_hi=round(macro_ci[2],4),
           across(c(auc,sensitivity,specificity,ppv,npv),~round(.x,4)),
           across(ends_with("_lo")|ends_with("_hi"),~round(.x,4))) %>%
    select(-macro_auc_pt)
  list(per_class=final,
       macro_auc=unique(final$macro_auc),
       macro_ci =c(unique(final$macro_auc_lo),unique(final$macro_auc_hi)))
}

rm(train_text, test_text)
gc()

options(future.fork.enable = TRUE)
plan(multicore, workers = 20L)
cat("\nBootstrapping GLMNET...\n")
glmnet_boot_raw <- boot_all_metrics(glmnet_pp, race_levels, boot_seed=101)
cat("Bootstrapping LogReg...\n")
logreg_boot_raw <- boot_all_metrics(logreg_pp, race_levels, boot_seed=103)
cat("Bootstrapping XGBoost...\n")
xgb_boot_raw    <- boot_all_metrics(xgb_pp,    race_levels, boot_seed=102)
plan(sequential)
gc()

glmnet_pt      <- compute_point_estimates(glmnet_pp, race_levels)
logreg_pt      <- compute_point_estimates(logreg_pp, race_levels)
xgb_pt         <- compute_point_estimates(xgb_pp,    race_levels)
glmnet_metrics <- summarise_boot(glmnet_boot_raw, glmnet_pt, race_levels)
logreg_metrics <- summarise_boot(logreg_boot_raw, logreg_pt, race_levels)
xgb_metrics    <- summarise_boot(xgb_boot_raw,    xgb_pt,    race_levels)

print_metrics_table <- function(metrics, model_name) {
  cat(sprintf(
    "\n══════════════════════════════════════════════════════\n %s\n Macro AUC: %.4f [%.4f, %.4f]\n══════════════════════════════════════════════════════\n",
    model_name, metrics$macro_auc, metrics$macro_ci[1], metrics$macro_ci[2]
  ))
  metrics$per_class %>%
    mutate(
      AUC         = sprintf("%.3f [%.3f-%.3f]", auc,         auc_lo,  auc_hi),
      Sensitivity = sprintf("%.3f [%.3f-%.3f]", sensitivity, sens_lo, sens_hi),
      Specificity = sprintf("%.3f [%.3f-%.3f]", specificity, spec_lo, spec_hi),
      PPV         = sprintf("%.3f [%.3f-%.3f]", ppv,         ppv_lo,  ppv_hi),
      NPV         = sprintf("%.3f [%.3f-%.3f]", npv,         npv_lo,  npv_hi)
    ) %>%
    select(Class=class, AUC, Sensitivity, Specificity, PPV, NPV) %>%
    print()
}
print_metrics_table(glmnet_metrics, "GLMNET LASSO")
print_metrics_table(logreg_metrics, "Logistic Regression Ridge")
print_metrics_table(xgb_metrics,    "XGBoost")

make_export_table <- function(metrics, model_name) {
  metrics$per_class %>%
    transmute(model=model_name, class,
              macro_auc   =metrics$macro_auc,
              macro_auc_lo=metrics$macro_ci[1],
              macro_auc_hi=metrics$macro_ci[2],
              auc, auc_lo, auc_hi,
              sensitivity, sens_lo, sens_hi,
              specificity, spec_lo, spec_hi,
              ppv, ppv_lo, ppv_hi,
              npv, npv_lo, npv_hi)
}
full_metrics_table <- bind_rows(
  make_export_table(glmnet_metrics,"GLMNET_LASSO"),
  make_export_table(logreg_metrics,"LogReg_Ridge"),
  make_export_table(xgb_metrics,   "XGBoost")
)
print(full_metrics_table, n=Inf)

# ============================================================
# STEP 15.5: Shannon Mutual Information (Global + Per-Race)
# ============================================================
compute_shannon_global <- function(patient_df) {
  patient_df$truth     <- as.factor(patient_df$truth)
  patient_df$predicted <- as.factor(patient_df$predicted)
  joint_tbl <- table(patient_df$truth, patient_df$predicted)
  joint_p   <- joint_tbl / sum(joint_tbl)
  row_p <- rowSums(joint_p)
  col_p <- colSums(joint_p)
  H_Y     <- -sum(row_p[row_p > 0] * log2(row_p[row_p > 0]))
  H_Yhat  <- -sum(col_p[col_p > 0] * log2(col_p[col_p > 0]))
  H_joint <- -sum(joint_p[joint_p > 0] * log2(joint_p[joint_p > 0]))
  MI <- H_Y + H_Yhat - H_joint
  tibble(H_Y=round(H_Y,4), H_Yhat=round(H_Yhat,4), H_joint=round(H_joint,4),
         info_gain_bits=round(MI,4), norm_leakage=round(MI/H_Y,4),
         norm_leakage_pct=round(100*MI/H_Y,2))
}
compute_shannon_per_race <- function(patient_df) {
  patient_df$truth     <- as.factor(patient_df$truth)
  patient_df$predicted <- as.factor(patient_df$predicted)
  joint_tbl <- table(patient_df$truth, patient_df$predicted)
  joint_p   <- joint_tbl / sum(joint_tbl)
  row_p <- rowSums(joint_p)
  col_p <- colSums(joint_p)
  lvls_local  <- rownames(joint_p)
  per_race_mi <- numeric(length(lvls_local))
  for (i in seq_along(lvls_local))
    for (j in seq_along(col_p))
      if (joint_p[i, j] > 0)
        per_race_mi[i] <- per_race_mi[i] +
    joint_p[i, j] * log2(joint_p[i, j] / (row_p[i] * col_p[j]))
  H_Y      <- -sum(row_p[row_p > 0] * log2(row_p[row_p > 0]))
  total_mi <- sum(per_race_mi)
  tibble(race=lvls_local,
         info_gain_bits=round(per_race_mi,4),
         pct_of_total_mi=round(100*per_race_mi/total_mi,2),
         norm_leakage_per_race=round(per_race_mi/H_Y,4),
         norm_leakage_pct=round(100*per_race_mi/H_Y,2))
}

glmnet_mi_global <- compute_shannon_global(glmnet_pp) %>% mutate(model = "GLMNET_LASSO")
logreg_mi_global <- compute_shannon_global(logreg_pp) %>% mutate(model = "LogReg_Ridge")
xgb_mi_global    <- compute_shannon_global(xgb_pp)    %>% mutate(model = "XGBoost")
mi_table <- bind_rows(glmnet_mi_global, logreg_mi_global, xgb_mi_global) %>%
  select(model, H_Y, H_Yhat, H_joint, info_gain_bits, norm_leakage, norm_leakage_pct)
cat("\n── Shannon MI — Global (I(Y; Ŷ)) ───────────────────────────────────\n")
print(mi_table)
for (i in seq_len(nrow(mi_table))) {
  row <- mi_table[i, ]
  sev <- case_when(
    row$norm_leakage < 0.10 ~ "MINIMAL   — little extractable racial signal",
    row$norm_leakage < 0.25 ~ "MODERATE  — meaningful leakage present",
    row$norm_leakage < 0.50 ~ "SERIOUS   — substantial racial signal extractable",
    TRUE                    ~ "CRITICAL  — model encodes race near-perfectly"
  )
  cat(sprintf("  %s: MI=%.4f bits | norm_leakage=%.2f%%  [%s]\n",
              row$model, row$info_gain_bits, row$norm_leakage_pct, sev))
}
write_csv(mi_table, "shannon_global_mi.csv")
cat("Saved: shannon_global_mi.csv\n")

glmnet_mi_per_race <- compute_shannon_per_race(glmnet_pp) %>% mutate(model = "GLMNET_LASSO")
logreg_mi_per_race <- compute_shannon_per_race(logreg_pp) %>% mutate(model = "LogReg_Ridge")
xgb_mi_per_race    <- compute_shannon_per_race(xgb_pp)    %>% mutate(model = "XGBoost")
per_race_mi_table <- bind_rows(glmnet_mi_per_race, logreg_mi_per_race, xgb_mi_per_race) %>%
  select(model, race, info_gain_bits, pct_of_total_mi, norm_leakage_per_race, norm_leakage_pct)
cat("\n── Shannon MI — Per Race Class ──────────────────────────────────────\n")
print(per_race_mi_table, n = Inf)
write_csv(per_race_mi_table, "shannon_per_race_mi.csv")
cat("Saved: shannon_per_race_mi.csv\n")

glmnet_mi <- glmnet_mi_global
logreg_mi <- logreg_mi_global
xgb_mi    <- xgb_mi_global
H_Y       <- glmnet_mi$H_Y

# ============================================================
# STEP 15.6: Sensitivity Analysis — AUC before vs. after cleaning
# ============================================================
PRECLEANING_AUC <- list(
  GLMNET_LASSO = NA_real_,
  LogReg_Ridge = NA_real_,
  XGBoost      = NA_real_
)
sensitivity_auc <- tibble(
  model            = c("GLMNET_LASSO","LogReg_Ridge","XGBoost"),
  auc_precleaning  = c(PRECLEANING_AUC$GLMNET_LASSO,
                       PRECLEANING_AUC$LogReg_Ridge,
                       PRECLEANING_AUC$XGBoost),
  auc_postcleaning = c(glmnet_metrics$macro_auc,
                       logreg_metrics$macro_auc,
                       xgb_metrics$macro_auc),
  delta_auc        = auc_postcleaning - auc_precleaning,
  interpretation   = case_when(
    is.na(auc_precleaning)  ~ "Pre-cleaning AUC not provided — populate PRECLEANING_AUC",
    abs(delta_auc) < 0.02   ~ "Minimal change: quasi-identifiers did not inflate AUC",
    delta_auc < -0.02       ~ "AUC decreased: quasi-identifiers were driving leakage",
    delta_auc > 0.02        ~ "AUC increased post-suppression (unexpected — investigate)"
  )
)
cat("\n── Sensitivity: AUC Before vs. After Lexical Suppression ───────────\n")
print(sensitivity_auc)
write_csv(sensitivity_auc, "sensitivity_analysis_auc.csv")

# ============================================================
# STEP 15.7: Utilization-stratified AUC  [R20]
# ============================================================
if (RUN_UTILIZATION_SENSITIVITY) {
  cat(sprintf(
    "\n── STEP 15.7: Low-utilization sensitivity analysis (<=%d notes) ───\n",
    UTIL_THRESHOLD
  ))
  low_util_ids <- utilization %>%
    filter(n_notes <= UTIL_THRESHOLD) %>%
    pull(person_id_conceal)
  
  run_util_analysis <- function(patient_df, lvls, model_name, low_ids) {
    sub <- patient_df %>% filter(person_id_conceal %in% low_ids)
    if (nrow(sub) < 20 || length(unique(sub$truth)) < length(lvls)) {
      cat(sprintf("  %s: insufficient patients in low-util stratum — skipping.\n",
                  model_name))
      return(NULL)
    }
    probs <- as.matrix(sub[,lvls])
    aucs  <- calc_auc_ovr(probs, sub$truth, lvls)
    tibble(model      = model_name,
           stratum    = sprintf("Low-util (<=%d notes)", UTIL_THRESHOLD),
           n_patients = nrow(sub),
           macro_auc  = round(mean(aucs$auc, na.rm=TRUE), 4)) %>%
      bind_cols(aucs %>% select(class,auc) %>%
                  pivot_wider(names_from=class, values_from=auc,
                              names_prefix="auc_"))
  }
  
  util_results <- bind_rows(
    run_util_analysis(glmnet_pp, race_levels, "GLMNET_LASSO", low_util_ids),
    run_util_analysis(logreg_pp, race_levels, "LogReg_Ridge", low_util_ids),
    run_util_analysis(xgb_pp,    race_levels, "XGBoost",      low_util_ids)
  )
  
  full_auc_ref <- tibble(
    model      = c("GLMNET_LASSO","LogReg_Ridge","XGBoost"),
    stratum    = "Full test set",
    n_patients = nrow(glmnet_pp),
    macro_auc  = c(glmnet_metrics$macro_auc,
                   logreg_metrics$macro_auc,
                   xgb_metrics$macro_auc)
  )
  
  util_comparison <- bind_rows(full_auc_ref, util_results) %>%
    arrange(model, stratum)
  
  cat("\nMacro AUC — Full test set vs. low-utilization stratum:\n")
  print(util_comparison %>% select(model, stratum, n_patients, macro_auc))
  
  util_wide <- util_comparison %>%
    select(model, stratum, macro_auc) %>%
    pivot_wider(names_from=stratum, values_from=macro_auc) %>%
    mutate(auc_drop = `Full test set` - .[[3]],
           concern  = ifelse(auc_drop > 0.05,
                             "⚠️  AUC drops >0.05 in low-util patients — utilization amplification likely",
                             "✓  AUC stable in low-util stratum"))
  
  for (i in seq_len(nrow(util_wide)))
    cat(sprintf("  %s: %s\n", util_wide$model[i], util_wide$concern[i]))
  
  write_csv(util_comparison, "utilization_stratified_auc.csv")
} else {
  cat("\nSTEP 15.7 skipped: no significant utilization difference by race (STEP 8.6).\n")
}

# ============================================================
# STEP 15.9: Note-Volume Sensitivity Analysis
# ============================================================
cat("\n── STEP 15.9: Note-Volume Sensitivity Analysis ──────────────────────\n")
set.seed(GLOBAL_SEED)
test_1note_idx <- test_df %>%
  mutate(.row_idx = row_number()) %>%
  group_by(person_id_conceal) %>%
  slice_sample(n = 1) %>%
  ungroup() %>%
  pull(.row_idx)
test_5note_idx <- test_df %>%
  mutate(.row_idx = row_number()) %>%
  group_by(person_id_conceal) %>%
  slice_sample(n = 5) %>%
  ungroup() %>%
  pull(.row_idx)
cat(sprintf(
  "  Note counts used:\n    All notes           : %d notes | %d patients\n    ≤5 notes/patient    : %d notes | %d patients\n    1 note/patient      : %d notes | %d patients\n",
  nrow(test_df),          n_distinct(test_df$person_id_conceal),
  length(test_5note_idx), n_distinct(test_df$person_id_conceal[test_5note_idx]),
  length(test_1note_idx), n_distinct(test_df$person_id_conceal[test_1note_idx])
))

compute_nvs_macro_auc <- function(note_idx,
                                  glmnet_probs, logreg_probs, xgb_probs,
                                  test_df, test_labels, lvls) {
  sub_df     <- test_df[note_idx, ]
  sub_labels <- test_labels[note_idx]
  sub_glmnet <- glmnet_probs[note_idx, , drop = FALSE]
  sub_logreg <- logreg_probs[note_idx, , drop = FALSE]
  sub_xgb    <- xgb_probs[note_idx,    , drop = FALSE]
  pp_glmnet <- aggregate_to_patient(sub_glmnet, sub_df, sub_labels, lvls)
  pp_logreg <- aggregate_to_patient(sub_logreg, sub_df, sub_labels, lvls)
  pp_xgb    <- aggregate_to_patient(sub_xgb,    sub_df, sub_labels, lvls)
  tibble(
    macro_auc_glmnet = round(calc_macro_auc(as.matrix(pp_glmnet[, lvls]), pp_glmnet$truth, lvls), 4),
    macro_auc_logreg = round(calc_macro_auc(as.matrix(pp_logreg[, lvls]), pp_logreg$truth, lvls), 4),
    macro_auc_xgb    = round(calc_macro_auc(as.matrix(pp_xgb[, lvls]),    pp_xgb$truth,    lvls), 4)
  )
}
nvs_1note <- compute_nvs_macro_auc(test_1note_idx, glmnet_probs, logreg_probs, xgb_probs,
                                   test_df, test_labels, race_levels)
nvs_5note <- compute_nvs_macro_auc(test_5note_idx, glmnet_probs, logreg_probs, xgb_probs,
                                   test_df, test_labels, race_levels)
nvs_all   <- tibble(macro_auc_glmnet = glmnet_metrics$macro_auc,
                    macro_auc_logreg = logreg_metrics$macro_auc,
                    macro_auc_xgb    = xgb_metrics$macro_auc)
note_volume_sensitivity <- tibble(
  setting          = c("1_note_per_patient", "5_notes_per_patient", "all_notes"),
  macro_auc_glmnet = c(nvs_1note$macro_auc_glmnet, nvs_5note$macro_auc_glmnet, nvs_all$macro_auc_glmnet),
  macro_auc_logreg = c(nvs_1note$macro_auc_logreg, nvs_5note$macro_auc_logreg, nvs_all$macro_auc_logreg),
  macro_auc_xgb    = c(nvs_1note$macro_auc_xgb,    nvs_5note$macro_auc_xgb,    nvs_all$macro_auc_xgb)
)
cat("\n── Note Volume Sensitivity Analysis ─────────────────────────────────\n")
cat(sprintf("%-25s %-10s %-10s %-10s\n", "Setting", "GLMNET", "LogReg", "XGBoost"))
cat(strrep("-", 58), "\n")
for (i in seq_len(nrow(note_volume_sensitivity))) {
  cat(sprintf("%-25s %-10.4f %-10.4f %-10.4f\n",
              note_volume_sensitivity$setting[i],
              note_volume_sensitivity$macro_auc_glmnet[i],
              note_volume_sensitivity$macro_auc_logreg[i],
              note_volume_sensitivity$macro_auc_xgb[i]))
}
auc_gain_glmnet <- nvs_all$macro_auc_glmnet - nvs_1note$macro_auc_glmnet
auc_gain_logreg <- nvs_all$macro_auc_logreg - nvs_1note$macro_auc_logreg
auc_gain_xgb    <- nvs_all$macro_auc_xgb    - nvs_1note$macro_auc_xgb
cat(sprintf(
  "\nAUC gain (all notes vs. 1 note/patient):\n  GLMNET: %+.4f | LogReg: %+.4f | XGBoost: %+.4f\n",
  auc_gain_glmnet, auc_gain_logreg, auc_gain_xgb
))
max_gain <- max(abs(c(auc_gain_glmnet, auc_gain_logreg, auc_gain_xgb)), na.rm = TRUE)
if (max_gain < 0.02) {
  cat("  ✓  AUC is stable across note-volume conditions (Δ < 0.02).\n")
} else if (max_gain < 0.05) {
  cat("  ⚠️  Modest AUC variation across note-volume conditions (0.02 ≤ Δ < 0.05).\n")
} else {
  cat("  ⚠️  Substantial AUC variation across note-volume conditions (Δ ≥ 0.05).\n")
}
write_csv(note_volume_sensitivity, "note_volume_sensitivity_auc.csv")
cat(sprintf("\n── STEP 15.9 complete ────────────────────────────────────────────────\n\n"))

# ============================================================
# STEP 15.10: Note-Type Stratified Model Performance — All 22 Categories
# ============================================================
cat("\n── STEP 15.10: Note-Type Stratified Model Performance (All 22 Categories) ──\n")
stopifnot("note_category_20" %in% names(test_df))
cat("\n20-category note classification — test set distribution:\n")
note_cat_dist <- test_df %>%
  count(note_category_20, sort = TRUE) %>%
  mutate(pct = round(100 * n / sum(n), 1))
print(note_cat_dist, n = 30)
EXCLUDED_NOTE_STRATA <- c("Biopsy / Pathology", "Administrative / Forms")
all_note_strata <- note_cat_dist %>%
  filter(!note_category_20 %in% EXCLUDED_NOTE_STRATA) %>%
  pull(note_category_20)
cat(sprintf("\n  Strata to evaluate : %d\n", length(all_note_strata)))
cat(sprintf("  Strata excluded    : %d  (%s)\n",
            length(EXCLUDED_NOTE_STRATA),
            paste(EXCLUDED_NOTE_STRATA, collapse = "; ")))
NOTE_STRAT_MIN_NOTES    <- 10L
NOTE_STRAT_MIN_PATIENTS <- 10L
run_note_stratum_auc <- function(stratum, typed_df, gl_probs, lr_probs, xb_probs,
                                 note_labels, lvls) {
  idx     <- which(typed_df$note_category_20 == stratum)
  n_notes <- length(idx)
  empty_row <- tibble(note_category=stratum, n_notes=n_notes,
                      n_patients=NA_integer_, n_race_classes=NA_integer_,
                      glmnet_macro_auc=NA_real_, logreg_macro_auc=NA_real_,
                      xgb_macro_auc=NA_real_, status=NA_character_)
  if (n_notes < NOTE_STRAT_MIN_NOTES) {
    cat(sprintf("  %-30s : SKIP — only %d notes\n", stratum, n_notes))
    return(empty_row %>% mutate(status = sprintf("skipped: %d notes < %d",
                                                 n_notes, NOTE_STRAT_MIN_NOTES)))
  }
  sub_df <- typed_df[idx, ]; sub_labels <- note_labels[idx]
  sub_gl <- gl_probs[idx,,drop=FALSE]; sub_lr <- lr_probs[idx,,drop=FALSE]
  sub_xb <- xb_probs[idx,,drop=FALSE]
  pp_gl <- aggregate_to_patient(sub_gl, sub_df, sub_labels, lvls)
  pp_lr <- aggregate_to_patient(sub_lr, sub_df, sub_labels, lvls)
  pp_xb <- aggregate_to_patient(sub_xb, sub_df, sub_labels, lvls)
  n_pts <- nrow(pp_gl); n_race_found <- length(unique(pp_gl$truth))
  if (n_pts < NOTE_STRAT_MIN_PATIENTS) {
    cat(sprintf("  %-30s : SKIP — only %d patients\n", stratum, n_pts))
    return(empty_row %>% mutate(n_patients=n_pts, n_race_classes=n_race_found,
                                status=sprintf("skipped: %d patients < %d",
                                               n_pts, NOTE_STRAT_MIN_PATIENTS)))
  }
  if (n_race_found < 2L) {
    cat(sprintf("  %-30s : SKIP — only %d race class(es)\n", stratum, n_race_found))
    return(empty_row %>% mutate(n_patients=n_pts, n_race_classes=n_race_found,
                                status="skipped: < 2 race classes in stratum"))
  }
  safe_macro_auc <- function(pp)
    tryCatch(round(calc_macro_auc(as.matrix(pp[,lvls]), pp$truth, lvls), 4),
             error=function(e) NA_real_, warning=function(w)
               tryCatch(round(calc_macro_auc(as.matrix(pp[,lvls]), pp$truth, lvls), 4),
                        error=function(e2) NA_real_))
  glmnet_auc <- safe_macro_auc(pp_gl)
  logreg_auc <- safe_macro_auc(pp_lr)
  xgb_auc    <- safe_macro_auc(pp_xb)
  cat(sprintf("  %-30s : n_notes=%5d | n_pts=%4d | GLMNET=%-6s LogReg=%-6s XGB=%-6s\n",
              stratum, n_notes, n_pts,
              ifelse(is.na(glmnet_auc),"NA",sprintf("%.4f",glmnet_auc)),
              ifelse(is.na(logreg_auc),"NA",sprintf("%.4f",logreg_auc)),
              ifelse(is.na(xgb_auc),  "NA",sprintf("%.4f",xgb_auc))))
  tibble(note_category=stratum, n_notes=n_notes, n_patients=n_pts,
         n_race_classes=n_race_found, glmnet_macro_auc=glmnet_auc,
         logreg_macro_auc=logreg_auc, xgb_macro_auc=xgb_auc, status="evaluated")
}
cat("\n")
note_type_results <- map_dfr(
  all_note_strata,
  ~ run_note_stratum_auc(.x, test_df, glmnet_probs, logreg_probs, xgb_probs,
                         test_labels, race_levels)
) %>% arrange(desc(n_notes))

cat("\n── Note-Type Stratified AUC — All 22 Categories ────────────────────\n")
cat(sprintf("%-32s %7s %7s %8s %8s %8s  %s\n",
            "Note Category","N Notes","N Pts","GLMNET","LogReg","XGBoost","Status"))
cat(strrep("-", 85), "\n")
for (i in seq_len(nrow(note_type_results))) {
  r <- note_type_results[i, ]
  cat(sprintf("%-32s %7d %7s %8s %8s %8s  %s\n",
              r$note_category, r$n_notes,
              ifelse(is.na(r$n_patients),"N/A",as.character(r$n_patients)),
              ifelse(is.na(r$glmnet_macro_auc),"N/A",sprintf("%.4f",r$glmnet_macro_auc)),
              ifelse(is.na(r$logreg_macro_auc),"NA", sprintf("%.4f",r$logreg_macro_auc)),
              ifelse(is.na(r$xgb_macro_auc),   "N/A",sprintf("%.4f",r$xgb_macro_auc)),
              ifelse(is.na(r$status),"",r$status)))
}
evaluated <- note_type_results %>% filter(status == "evaluated")
skipped   <- note_type_results %>% filter(status != "evaluated")
cat(sprintf("\n  Strata evaluated : %d of %d\n  Strata skipped   : %d\n",
            nrow(evaluated), nrow(note_type_results), nrow(skipped)))
if (nrow(skipped) > 0)
  for (i in seq_len(nrow(skipped)))
    cat(sprintf("    %-30s  [%s]\n", skipped$note_category[i], skipped$status[i]))

if (nrow(evaluated) >= 2L) {
  auc_vals_glmnet <- na.omit(evaluated$glmnet_macro_auc)
  auc_vals_xgb    <- na.omit(evaluated$xgb_macro_auc)
  glmnet_range <- diff(range(auc_vals_glmnet, na.rm=TRUE))
  xgb_range    <- diff(range(auc_vals_xgb,    na.rm=TRUE))
  max_range    <- max(glmnet_range, xgb_range, na.rm=TRUE)
  cat(sprintf(
    "\n  AUC range across evaluated strata:\n    GLMNET: min=%.4f  max=%.4f  range=%.4f\n    XGBoost: min=%.4f  max=%.4f  range=%.4f\n",
    min(auc_vals_glmnet), max(auc_vals_glmnet), glmnet_range,
    min(auc_vals_xgb),    max(auc_vals_xgb),    xgb_range
  ))
  if (max_range < 0.05) {
    cat("  ✓  AUC range < 0.05: performance is consistent across note types.\n")
  } else if (max_range < 0.10) {
    cat("  ⚠️  AUC range 0.05–0.10: moderate variation across note types.\n")
  } else {
    cat("  ⚠️  AUC range ≥ 0.10: substantial variation across note types.\n")
  }
  cat("\n  Top-3 strata by GLMNET macro AUC:\n")
  evaluated %>% arrange(desc(glmnet_macro_auc)) %>% slice_head(n=3) %>%
    select(note_category, n_notes, n_patients, glmnet_macro_auc) %>% print()
  cat("\n  Bottom-3 strata by GLMNET macro AUC (evaluated only):\n")
  evaluated %>% arrange(glmnet_macro_auc) %>% slice_head(n=3) %>%
    select(note_category, n_notes, n_patients, glmnet_macro_auc) %>% print()
}
if (nrow(evaluated) >= 2L) {
  p_note_strat <- evaluated %>%
    select(note_category, glmnet_macro_auc, logreg_macro_auc, xgb_macro_auc) %>%
    pivot_longer(cols=ends_with("_macro_auc"), names_to="model", values_to="macro_auc") %>%
    mutate(model=recode(model, glmnet_macro_auc="GLMNET_LASSO",
                        logreg_macro_auc="LogReg_Ridge", xgb_macro_auc="XGBoost"),
           note_category=factor(note_category,
                                levels=evaluated %>% arrange(glmnet_macro_auc) %>%
                                  pull(note_category))) %>%
    ggplot(aes(x=macro_auc, y=note_category, colour=model, shape=model)) +
    geom_point(size=3, alpha=0.85, position=position_dodge(width=0.5)) +
    geom_vline(xintercept=0.5, linetype="dashed", colour="grey40", linewidth=0.4) +
    scale_colour_viridis_d(option="D", begin=0.1, end=0.85) +
    scale_x_continuous(limits=c(0.4,1.0), breaks=seq(0.4,1.0,0.1)) +
    labs(title="Note-Type Stratified Macro AUC — All 22 Categories",
         subtitle="Each stratum evaluated independently | Dashed = chance",
         x="Macro AUC (OvR, patient-level)", y="Note Category",
         colour="Model", shape="Model") +
    pub_theme + theme(axis.text.y=element_text(size=9))
  ggsave("plot_note_type_stratified_auc.png", p_note_strat, width=11, height=7, dpi=300)
  cat("\nSaved: plot_note_type_stratified_auc.png\n")
}
note_type_stratified_auc <- note_type_results %>%
  select(note_category, n_notes, n_patients, n_race_classes,
         glmnet_macro_auc, logreg_macro_auc, xgb_macro_auc, status)
write_csv(note_type_stratified_auc, "note_type_stratified_auc.csv")
cat("Saved: note_type_stratified_auc.csv\n")
cat(sprintf("\n── STEP 15.10 complete ───────────────────────────────────────────────\n\n"))

# ============================================================
# STEP 15.8: Ablation Analysis — Lexical Suppression  [R22]
# ============================================================
cat("\n── STEP 15.8: Ablation Analysis — Lexical Suppression (v2.6.0) ─────\n")
version_ablation <- tibble(
  version  = c("v2.4.1","v2.5.0","v2.6.0"),
  cleaning = c("Structural artifact cleaning only",
               "Structural + lexical suppression (fixed n=20)",
               "Structural + lexical suppression (proportional 0.5%)"),
  glmnet_auc = c(PRECLEANING_AUC$GLMNET_LASSO, NA_real_, glmnet_metrics$macro_auc),
  logreg_auc = c(NA_real_,                      NA_real_, logreg_metrics$macro_auc),
  xgb_auc    = c(PRECLEANING_AUC$XGBoost,       NA_real_, xgb_metrics$macro_auc)
) %>%
  mutate(
    delta_glmnet = glmnet_auc - glmnet_auc[version == "v2.4.1"],
    interpretation = case_when(
      is.na(glmnet_auc)        ~ "Populate from prior run",
      abs(delta_glmnet) < 0.02 ~ "Minimal change",
      delta_glmnet < -0.02     ~ "AUC decreased: quasi-identifiers were driving leakage",
      delta_glmnet > 0.02      ~ "AUC increased post-suppression (unexpected — investigate)"
    )
  )
cat("\n── Table A: Pipeline Version Ablation ───────────────────────────────\n")
print(version_ablation)
write_csv(version_ablation, "ablation_version_comparison.csv")

ABLATION_THRESHOLDS <- c(0.001, 0.005, 0.010, 0.020)
run_threshold_ablation <- function(threshold, freq_tbl, total_pts, dtm_test,
                                   feat_map, glmnet_mod, logreg_mod, xgb_mod,
                                   lvls, test_truth) {
  suppress_at_thr <- freq_tbl %>% filter(coverage_rate < threshold) %>% pull(token_lower)
  suppress_cols   <- feat_map %>% filter(str_to_lower(original) %in% suppress_at_thr) %>% pull(clean)
  dtm_ablated     <- dtm_test
  valid_cols      <- intersect(suppress_cols, colnames(dtm_ablated))
  if (length(valid_cols) > 0L) dtm_ablated[, valid_cols] <- 0
  
  safe_macro_auc <- function(probs_mat)
    tryCatch(mean(map_dbl(lvls, function(cls) {
      r <- roc(as.integer(test_truth==cls), probs_mat[,cls], quiet=TRUE)
      as.numeric(auc(r))
    }), na.rm=TRUE), error=function(e) NA_real_)
  
  gp <- predict(glmnet_mod, newx=dtm_ablated, s="lambda.min", type="response")
  gp <- as.matrix(gp[,,1]); colnames(gp) <- lvls
  gp_pt <- as.data.frame(gp) %>%
    mutate(person_id_conceal=test_df$person_id_conceal, truth=as.character(test_truth)) %>%
    group_by(person_id_conceal) %>%
    summarise(across(all_of(lvls),mean), truth=first(truth), .groups="drop")
  glmnet_abl <- safe_macro_auc(as.matrix(gp_pt[,lvls]))
  
  lp <- predict(logreg_mod, newx=dtm_ablated, s="lambda.min", type="response")
  lp <- as.matrix(lp[,,1]); colnames(lp) <- lvls
  lp_pt <- as.data.frame(lp) %>%
    mutate(person_id_conceal=test_df$person_id_conceal, truth=as.character(test_truth)) %>%
    group_by(person_id_conceal) %>%
    summarise(across(all_of(lvls),mean), truth=first(truth), .groups="drop")
  logreg_abl <- safe_macro_auc(as.matrix(lp_pt[,lvls]))
  
  dtest_abl <- xgb.DMatrix(data=dtm_ablated)
  xp <- matrix(predict(xgb_mod, dtest_abl), ncol=length(lvls), byrow=TRUE)
  colnames(xp) <- lvls
  xp_pt <- as.data.frame(xp) %>%
    mutate(person_id_conceal=test_df$person_id_conceal, truth=as.character(test_truth)) %>%
    group_by(person_id_conceal) %>%
    summarise(across(all_of(lvls),mean), truth=first(truth), .groups="drop")
  xgb_abl <- safe_macro_auc(as.matrix(xp_pt[,lvls]))
  
  tibble(threshold_rate=threshold, threshold_pct=sprintf("%.1f%%",100*threshold),
         effective_n_cutoff=floor(threshold*total_pts),
         n_tokens_suppressed=length(suppress_at_thr),
         n_tfidf_features_zeroed=length(valid_cols),
         glmnet_macro_auc=round(glmnet_abl,4),
         logreg_macro_auc=round(logreg_abl,4),
         xgb_macro_auc=round(xgb_abl,4))
}
threshold_ablation <- map_dfr(
  ABLATION_THRESHOLDS,
  ~ run_threshold_ablation(.x, alpha_patient_freq, total_training_patients,
                           dtm_test_tfidf, feature_name_map,
                           glmnet_model, logreg_model, xgb_model,
                           race_levels, test_labels)
)
cat("\nTable B: Threshold × Macro AUC (post-hoc zero-out)\n")
print(threshold_ablation, n=Inf)
write_csv(threshold_ablation, "ablation_threshold_sensitivity.csv")

auc_range_glmnet <- diff(range(threshold_ablation$glmnet_macro_auc, na.rm=TRUE))
auc_range_xgb    <- diff(range(threshold_ablation$xgb_macro_auc,    na.rm=TRUE))
cat(sprintf(
  "\nRobustness:\n  GLMNET AUC range: %.4f | XGBoost AUC range: %.4f\n  %s\n",
  auc_range_glmnet, auc_range_xgb,
  ifelse(max(auc_range_glmnet, auc_range_xgb, na.rm=TRUE) < 0.03,
         "✓  AUC stable across threshold range.",
         "⚠️  AUC varies >0.03 — inspect token distribution.")
))

p_threshold_ablation <- threshold_ablation %>%
  select(threshold_pct, glmnet_macro_auc, logreg_macro_auc, xgb_macro_auc) %>%
  pivot_longer(cols=ends_with("_macro_auc"), names_to="model", values_to="macro_auc") %>%
  mutate(model=str_remove(model,"_macro_auc") %>%
           recode(glmnet="GLMNET_LASSO",logreg="LogReg_Ridge",xgb="XGBoost"),
         threshold_pct=factor(threshold_pct,
                              levels=paste0(100*ABLATION_THRESHOLDS,"%"))) %>%
  ggplot(aes(x=threshold_pct,y=macro_auc,colour=model,group=model)) +
  geom_line(linewidth=0.9) + geom_point(size=3) +
  geom_hline(yintercept=0.5,linetype="dashed",colour="grey40",linewidth=0.4) +
  scale_colour_viridis_d(option="D",begin=0.1,end=0.85) +
  scale_y_continuous(limits=c(0.4,1.0),breaks=seq(0.4,1.0,0.05)) +
  labs(title="Threshold Sensitivity: Macro AUC vs. Coverage Rate Cutoff",
       subtitle="Post-hoc zero-out ablation | Dashed = chance",
       x="Lexical Coverage Threshold (% of training patients)",
       y="Macro AUC (OvR)", colour="Model") + pub_theme

p_version_ablation <- version_ablation %>%
  filter(!is.na(glmnet_auc)) %>%
  select(version, glmnet_auc, xgb_auc) %>%
  pivot_longer(cols=c(glmnet_auc,xgb_auc), names_to="model", values_to="macro_auc") %>%
  mutate(model=recode(model,glmnet_auc="GLMNET_LASSO",xgb_auc="XGBoost")) %>%
  ggplot(aes(x=version,y=macro_auc,fill=model)) +
  geom_col(position=position_dodge(width=0.6),width=0.5,alpha=0.85) +
  geom_hline(yintercept=0.5,linetype="dashed",colour="grey40",linewidth=0.4) +
  scale_fill_viridis_d(option="D",begin=0.2,end=0.75) +
  scale_y_continuous(limits=c(0.4,1.0),breaks=seq(0.4,1.0,0.1)) +
  labs(title="Version Ablation: Macro AUC Across Pipeline Versions",
       subtitle="Populate v2.4.1 and v2.5.0 AUC values from prior runs",
       x="Pipeline Version",y="Macro AUC (OvR)",fill="Model") + pub_theme

ggsave("plot_ablation_threshold.png", p_threshold_ablation, width=9, height=5, dpi=300)
ggsave("plot_ablation_version.png",   p_version_ablation,   width=8, height=5, dpi=300)
cat(sprintf("\n── STEP 15.8 complete ────────────────────────────────────────────────\n\n"))

# ============================================================
# STEP 16a–c: Confusion matrices and Brier score
# ============================================================
cat("\n── Confusion Matrices ───────────────────────────────────────────────\n")
cat("GLMNET:\n");  print(confusionMatrix(glmnet_pp$predicted, glmnet_pp$truth))
cat("LogReg:\n");  print(confusionMatrix(logreg_pp$predicted, logreg_pp$truth))
cat("XGBoost:\n"); print(confusionMatrix(xgb_pp$predicted,    xgb_pp$truth))

compute_brier <- function(probs, truth, lvls) {
  truth_mat <- model.matrix(~0+truth,
                            data=data.frame(truth=factor(truth,levels=lvls)))
  colnames(truth_mat) <- lvls
  mean(rowSums((probs - truth_mat)^2))
}
glmnet_brier <- compute_brier(as.matrix(glmnet_pp[,race_levels]),glmnet_pp$truth,race_levels)
logreg_brier <- compute_brier(as.matrix(logreg_pp[,race_levels]),logreg_pp$truth,race_levels)
xgb_brier    <- compute_brier(as.matrix(xgb_pp[,race_levels]),   xgb_pp$truth,   race_levels)
cat("\nBrier — GLMNET:", round(glmnet_brier,4),
    " | LogReg:", round(logreg_brier,4),
    " | XGBoost:", round(xgb_brier,4), "\n")

# ============================================================
# STEP 16d: Summary comparison table
# ============================================================
results_summary <- tibble(
  model            = c("GLMNET_LASSO","LogReg_Ridge","XGBoost"),
  macro_auc        = c(glmnet_metrics$macro_auc,   logreg_metrics$macro_auc,   xgb_metrics$macro_auc),
  macro_ci_lo      = c(glmnet_metrics$macro_ci[1], logreg_metrics$macro_ci[1], xgb_metrics$macro_ci[1]),
  macro_ci_hi      = c(glmnet_metrics$macro_ci[2], logreg_metrics$macro_ci[2], xgb_metrics$macro_ci[2]),
  brier            = c(glmnet_brier, logreg_brier, xgb_brier),
  H_Y              = H_Y,
  H_Yhat           = c(glmnet_mi$H_Yhat,          logreg_mi$H_Yhat,          xgb_mi$H_Yhat),
  H_joint          = c(glmnet_mi$H_joint,          logreg_mi$H_joint,         xgb_mi$H_joint),
  info_gain_bits   = c(glmnet_mi$info_gain_bits,   logreg_mi$info_gain_bits,  xgb_mi$info_gain_bits),
  norm_leakage     = c(glmnet_mi$norm_leakage,     logreg_mi$norm_leakage,    xgb_mi$norm_leakage),
  norm_leakage_pct = c(glmnet_mi$norm_leakage_pct, logreg_mi$norm_leakage_pct,xgb_mi$norm_leakage_pct)
)
cat("\n── Model Comparison ─────────────────────────────────────────────────\n")
print(results_summary)
per_class_summary <- full_metrics_table %>%
  select(model, class, macro_auc, auc, auc_lo, auc_hi,
         sensitivity, sens_lo, sens_hi, specificity, spec_lo, spec_hi,
         ppv, ppv_lo, ppv_hi, npv, npv_lo, npv_hi)
print(per_class_summary, n=Inf)

# ============================================================
# STEP 17: Diagnostic plots + Multinomial Calibration Assessment
# ============================================================
p_auc_compare <- per_class_summary %>%
  ggplot(aes(x=reorder(class,auc), y=auc, fill=model, color=model)) +
  geom_col(position=position_dodge(width=0.7), width=0.6, alpha=0.85) +
  geom_errorbar(aes(ymin=auc_lo,ymax=auc_hi),
                position=position_dodge(width=0.7), width=0.25, linewidth=0.6) +
  geom_hline(yintercept=0.5, linetype="dashed", colour="grey40", linewidth=0.5) +
  scale_y_continuous(limits=c(0,1), breaks=seq(0,1,0.1)) +
  scale_fill_viridis_d(option="D", begin=0.2, end=0.75) +
  scale_color_viridis_d(option="D", begin=0.2, end=0.75) +
  coord_flip() +
  labs(title="Patient-Level OvR AUC by Race Group",
       subtitle="Error bars = Bootstrap 95% CI | Dashed = chance",
       x="Race Group", y="AUC", fill="Model", color="Model") +
  pub_theme

build_roc_df <- function(patient_df, lvls, model_name) {
  map_dfr(lvls, function(cls) {
    r <- roc(as.integer(patient_df$truth==cls), patient_df[[cls]], quiet=TRUE)
    tibble(fpr=1-r$specificities, tpr=r$sensitivities,
           class=cls, auc=round(as.numeric(auc(r)),3), model=model_name)
  })
}
roc_df_all <- bind_rows(
  build_roc_df(glmnet_pp, race_levels, "GLMNET_LASSO"),
  build_roc_df(logreg_pp, race_levels, "LogReg_Ridge"),
  build_roc_df(xgb_pp,    race_levels, "XGBoost")
)
p_roc <- ggplot(roc_df_all, aes(x=fpr,y=tpr,color=model,linetype=model)) +
  geom_line(linewidth=0.8) +
  geom_abline(slope=1,intercept=0,linetype="dotted",colour="grey60",linewidth=0.4) +
  facet_wrap(~class, nrow=2) +
  scale_color_viridis_d(option="D", begin=0.1, end=0.85) +
  labs(title="ROC Curves — All Models (Patient-Level OvR)",
       x="False Positive Rate", y="True Positive Rate",
       color="Model", linetype="Model") + pub_theme

xgb_importance <- tryCatch({
  xgb.importance(model=xgb_model) %>% as_tibble() %>%
    left_join(feature_name_map, by=c("Feature"="clean")) %>%
    mutate(Feature=coalesce(original,Feature)) %>%
    select(-original) %>% slice_head(n=30)
}, error=function(e) { warning("xgb.importance failed"); NULL })

p_importance <- if (!is.null(xgb_importance))
  ggplot(xgb_importance, aes(x=Gain, y=reorder(Feature,Gain))) +
  geom_col(fill=viridis::viridis(1,option="D",begin=0.4), alpha=0.85) +
  labs(title="Top 30 Features — XGBoost (v2.6.0 post lexical suppression)",
       subtitle="Verify: no provider names / rare identifiers in top features",
       x="Gain", y="Token") + pub_theme

if (!is.null(provider_col) && exists("provider_skew")) {
  p_provider_skew <- provider_skew %>%
    slice_head(n=30) %>%
    ggplot(aes(x=dominant_pct, y=reorder(provider, dominant_pct),
               fill=dominant_race)) +
    geom_col(alpha=0.85) +
    scale_fill_viridis_d(option="D") +
    labs(title="Top 30 Providers by Racial Skew",
         x="% Dominant Race", y="Provider", fill="Dominant Race") + pub_theme
  ggsave("plot_provider_skew.png", p_provider_skew, width=10, height=8, dpi=300)
}
ggsave("plot_auc_compare.png",  p_auc_compare, width=9,  height=6, dpi=300)
ggsave("plot_roc.png",          p_roc,         width=9,  height=6, dpi=300)
if (!is.null(xgb_importance))
  ggsave("plot_importance.png", p_importance,  width=9,  height=8, dpi=300)
cat("Diagnostic plots saved.\n")

# ── Multinomial Calibration (Van Hoorde et al. 2014) ─────────────────────────
if (!requireNamespace("nnet",    quietly=TRUE)) install.packages("nnet")
if (!requireNamespace("splines", quietly=TRUE)) install.packages("splines")
suppressPackageStartupMessages({ library(nnet); library(splines) })
ref_class <- race_levels[1]
non_ref   <- race_levels[-1]

extract_eta_glmnet <- function(glmnet_mod, race_lvls) {
  link_arr  <- predict(glmnet_mod, newx=dtm_test_tfidf, s="lambda.min", type="link")
  link_mat  <- link_arr[,,1,drop=TRUE]
  if (is.null(colnames(link_mat))) colnames(link_mat) <- race_lvls
  ref       <- race_lvls[1]
  eta_notes <- link_mat[,race_lvls[-1],drop=FALSE] - link_mat[,ref]
  colnames(eta_notes) <- paste0("eta_", seq_along(race_lvls[-1])+1L)
  df_eta <- as.data.frame(eta_notes)
  df_eta$person_id_conceal <- test_df$person_id_conceal
  df_eta %>% group_by(person_id_conceal) %>%
    summarise(across(starts_with("eta_"), mean, .names="{.col}"), .groups="drop")
}
extract_eta_xgb <- function(patient_df, race_lvls) {
  ref     <- race_lvls[1]
  p_ref   <- pmax(as.numeric(patient_df[[ref]]), 1e-15)
  eta_mat <- vapply(race_lvls[-1], function(cls)
    log(pmax(as.numeric(patient_df[[cls]]),1e-15)) - log(p_ref),
    numeric(nrow(patient_df)))
  if (is.vector(eta_mat)) eta_mat <- matrix(eta_mat, ncol=1)
  colnames(eta_mat) <- paste0("eta_", seq_along(race_lvls[-1])+1L)
  data.frame(person_id_conceal=patient_df$person_id_conceal,
             eta_mat, stringsAsFactors=FALSE)
}
eta_glmnet <- extract_eta_glmnet(glmnet_model, race_levels)
eta_logreg <- extract_eta_glmnet(logreg_model, race_levels)
eta_xgb    <- extract_eta_xgb(xgb_pp, race_levels)

fit_van_hoorde_calibration <- function(patient_df, eta_df, race_lvls, model_label) {
  eta_names <- setdiff(names(eta_df), "person_id_conceal")
  cal_data  <- patient_df %>%
    select(person_id_conceal, truth) %>%
    left_join(eta_df, by="person_id_conceal") %>%
    filter(complete.cases(.)) %>%
    mutate(truth=factor(as.character(truth), levels=race_lvls))
  formula_cal <- as.formula(paste("truth ~", paste(eta_names, collapse=" + ")))
  model_null  <- nnet::multinom(truth~1, data=cal_data, trace=FALSE, MaxNWts=10000, maxit=500)
  model_cal   <- nnet::multinom(formula_cal, data=cal_data, trace=FALSE, MaxNWts=10000, maxit=500)
  coef_mat <- coef(model_cal)
  vcov_try <- tryCatch(vcov(model_cal), error=function(e) NULL)
  if (!is.null(vcov_try)) {
    se_vec <- sqrt(abs(diag(vcov_try)))
    n_coef <- length(as.vector(t(coef_mat)))
    se_mat <- matrix(se_vec[seq_len(n_coef)], nrow=nrow(coef_mat), ncol=ncol(coef_mat),
                     byrow=TRUE, dimnames=dimnames(coef_mat))
  } else {
    se_mat <- matrix(NA_real_, nrow(coef_mat), ncol(coef_mat), dimnames=dimnames(coef_mat))
  }
  z_mat <- coef_mat / se_mat
  p_mat <- 2 * pnorm(abs(z_mat), lower.tail=FALSE)
  coef_tbl <- map_dfr(rownames(coef_mat), function(cls)
    tibble(model=model_label, class=cls, term=colnames(coef_mat),
           term_type=ifelse(colnames(coef_mat)=="(Intercept)",
                            "calibration_intercept","calibration_slope"),
           estimate=round(coef_mat[cls,],4), std_error=round(se_mat[cls,],4),
           z_value=round(z_mat[cls,],4),     p_value=round(p_mat[cls,],5),
           sig=case_when(p_mat[cls,]<0.001~"***",p_mat[cls,]<0.01~"**",
                         p_mat[cls,]<0.05~"*",   p_mat[cls,]<0.10~".",TRUE~"")))
  ll_null <- as.numeric(logLik(model_null))
  ll_cal  <- as.numeric(logLik(model_cal))
  lr_stat <- 2*(ll_cal-ll_null)
  df_lr   <- nrow(coef_mat)*length(eta_names)
  p_lr    <- pchisq(lr_stat, df=df_lr, lower.tail=FALSE)
  list(model_label=model_label, model_cal=model_cal, model_null=model_null,
       coef_tbl=coef_tbl, lr_stat=round(lr_stat,4), lr_df=df_lr,
       lr_p=round(p_lr,5), cal_data=cal_data, eta_names=eta_names)
}
cat("  Fitting recalibration models...\n")
cal_glmnet <- fit_van_hoorde_calibration(glmnet_pp, eta_glmnet, race_levels, "GLMNET_LASSO")
cal_logreg <- fit_van_hoorde_calibration(logreg_pp, eta_logreg, race_levels, "LogReg_Ridge")
cal_xgb    <- fit_van_hoorde_calibration(xgb_pp,    eta_xgb,    race_levels, "XGBoost")

print_cal_summary <- function(cal_res) {
  interp <- case_when(
    cal_res$lr_p < 0.001 ~ "Significant miscalibration (p < 0.001)",
    cal_res$lr_p < 0.05  ~ "Evidence of miscalibration (p < 0.05)",
    cal_res$lr_p < 0.10  ~ "Marginal miscalibration (p < 0.10)",
    TRUE                 ~ "No significant miscalibration (p >= 0.10)"
  )
  cat(sprintf("  %-14s  LR = %8.3f  df = %2d  p = %.5f  [%s]\n",
              cal_res$model_label, cal_res$lr_stat, cal_res$lr_df, cal_res$lr_p, interp))
}
cat("\n── Global Calibration LR Test (Van Hoorde et al. 2014) ─────────────\n")
for (cr in list(cal_glmnet, cal_logreg, cal_xgb)) print_cal_summary(cr)

cal_coef_all <- bind_rows(cal_glmnet$coef_tbl, cal_logreg$coef_tbl, cal_xgb$coef_tbl)
print(cal_coef_all, n=Inf)

lr_rows <- tibble(
  model="", class=NA_character_, term="LR_test_global", term_type="global_calibration_LR",
  estimate=c(cal_glmnet$lr_stat, cal_logreg$lr_stat, cal_xgb$lr_stat),
  std_error=NA_real_, z_value=NA_real_,
  p_value=c(cal_glmnet$lr_p, cal_logreg$lr_p, cal_xgb$lr_p),
  sig=case_when(c(cal_glmnet$lr_p,cal_logreg$lr_p,cal_xgb$lr_p)<0.001~"***",
                c(cal_glmnet$lr_p,cal_logreg$lr_p,cal_xgb$lr_p)<0.01~"**",
                c(cal_glmnet$lr_p,cal_logreg$lr_p,cal_xgb$lr_p)<0.05~"*",
                c(cal_glmnet$lr_p,cal_logreg$lr_p,cal_xgb$lr_p)<0.10~".",TRUE~"")
) %>% mutate(model=c("GLMNET_LASSO","LogReg_Ridge","XGBoost"))
cal_summary_export <- bind_rows(cal_coef_all, lr_rows)
write_csv(cal_summary_export, "multinomial_calibration_summary.csv")

make_multinomial_cal_plot <- function(cal_res, race_lvls, model_label, outfile) {
  cal_data  <- cal_res$cal_data
  model_fit <- cal_res$model_cal
  eta_names <- cal_res$eta_names
  non_r     <- race_lvls[-1]
  ref       <- race_lvls[1]
  plot_df <- map_dfr(seq_along(non_r), function(k) {
    eta_k   <- eta_names[k]; cls <- non_r[k]
    x_vals  <- cal_data[[eta_k]]; y_obs <- as.integer(cal_data$truth==cls)
    x_range <- range(x_vals, na.rm=TRUE)
    grid_x  <- seq(x_range[1], x_range[2], length.out=200)
    grid_df <- as.data.frame(setNames(lapply(eta_names, function(en)
      if (en==eta_k) grid_x else rep(median(cal_data[[en]],na.rm=TRUE),200)),
      eta_names))
    grid_df$truth <- factor(ref, levels=race_lvls)
    p_pred_raw <- predict(model_fit, newdata=grid_df, type="probs")
    if (is.vector(p_pred_raw)) {
      p_parametric <- rep(NA_real_, 200)
    } else {
      if (!is.null(colnames(p_pred_raw)) && cls %in% colnames(p_pred_raw)) {
        p_parametric <- p_pred_raw[, cls]
      } else {
        col_k <- which(non_r==cls)
        p_parametric <- if (col_k<=ncol(p_pred_raw)) p_pred_raw[,col_k]
        else rep(NA_real_,200)
      }
    }
    sp_fit   <- tryCatch(glm(y~splines::ns(x,df=3),
                             data=data.frame(y=y_obs,x=x_vals),family=binomial()),
                         error=function(e) NULL)
    p_spline <- if (!is.null(sp_fit))
      predict(sp_fit, newdata=data.frame(x=grid_x), type="response")
    else rep(NA_real_,200)
    brks <- unique(quantile(x_vals, probs=seq(0,1,0.1), na.rm=TRUE))
    if (length(brks)<3) brks <- c(min(x_vals)-1, max(x_vals)+1)
    bins <- cut(x_vals, breaks=brks, include.lowest=TRUE)
    obs_df <- tibble(
      x=as.numeric(tapply(x_vals,bins,median,na.rm=TRUE)),
      y=as.numeric(tapply(y_obs, bins,mean,  na.rm=TRUE)),
      size=as.numeric(tapply(y_obs,bins,length)), cls=cls, type="Observed"
    ) %>% filter(!is.na(x))
    curve_df <- tibble(x=c(grid_x,grid_x), y=c(p_parametric,p_spline),
                       cls=cls, type=rep(c("Parametric","Spline (NS, df=3)"),each=200),
                       size=NA_real_)
    bind_rows(curve_df, obs_df)
  })
  p_out <- plot_df %>%
    filter(type %in% c("Parametric","Spline (NS, df=3)")) %>%
    ggplot(aes(x=x,y=y,colour=type,linetype=type)) +
    geom_line(linewidth=0.85,na.rm=TRUE) +
    geom_point(data=filter(plot_df,type=="Observed"),
               aes(x=x,y=y,size=size), colour="black",shape=16,alpha=0.65,
               inherit.aes=FALSE) +
    facet_wrap(~cls, scales="free_x",
               labeller=as_labeller(function(x) paste("Class:",x))) +
    scale_colour_manual(values=c("Parametric"="blue","Spline (NS, df=3)"="red"),
                        name="Curve type") +
    scale_linetype_manual(values=c("Parametric"="solid","Spline (NS, df=3)"="dashed"),
                          name="Curve type") +
    scale_size_continuous(range=c(1.5,5), name="N in bin") +
    scale_y_continuous(limits=c(0,1), breaks=seq(0,1,0.2)) +
    labs(title=sprintf("Multinomial Calibration Curves — %s", model_label),
         subtitle=paste0("Van Hoorde et al. (2014) | Reference: ",ref_class),
         x=expression(eta[k]~"(log-odds linear predictor vs. reference)"),
         y=expression(hat(P)(Y==k))) +
    pub_theme + theme(legend.position="bottom")
  ggsave(outfile, p_out, width=12, height=7, dpi=300)
  cat(sprintf("  Saved: %s\n", outfile))
  invisible(p_out)
}
cat("\nGenerating multinomial calibration curves...\n")
make_multinomial_cal_plot(cal_glmnet, race_levels, "GLMNET_LASSO", "plot_multinomial_calibration_glmnet.png")
make_multinomial_cal_plot(cal_logreg, race_levels, "LogReg_Ridge",  "plot_multinomial_calibration_logreg.png")
make_multinomial_cal_plot(cal_xgb,    race_levels, "XGBoost",       "plot_multinomial_calibration_xgb.png")
cat(sprintf("\n── STEP 17 complete ─────────────────────────────────────────────────\n\n"))

# ============================================================
# STEP 18: Save all outputs
# ============================================================
write_csv(df_clean,                  "df_clean_4class.csv")
write_csv(train_df,                  "train_notes_4class.csv")
write_csv(test_df,                   "test_notes_4class.csv")
write_csv(patient_counts_4class,     "patient_race_4class_counts.csv")
write_csv(results_summary,           "model_comparison_macro_auc.csv")
write_csv(per_class_summary,         "per_class_auc_breakdown.csv")
write_csv(full_metrics_table,        "metrics_bootstrapped_95ci.csv")
write_csv(cal_summary_export,        "multinomial_calibration_summary.csv")
write_csv(mi_table,                  "shannon_global_mi.csv")
write_csv(per_race_mi_table,         "shannon_per_race_mi.csv")
write_csv(diag_compare,              "artifact_cleaning_token_comparison.csv")
write_csv(sensitivity_auc,           "sensitivity_analysis_auc.csv")
write_csv(note_volume_sensitivity,   "note_volume_sensitivity_auc.csv")
write_csv(note_category_20_table,    "note_category_distribution_20groups.csv")
write_csv(alpha_patient_freq,        "alpha_token_coverage_rates.csv")
write_csv(spot_results_9b,           "lexical_suppression_spot_check.csv")
write_csv(version_ablation,          "ablation_version_comparison.csv")
write_csv(threshold_ablation,        "ablation_threshold_sensitivity.csv")
write_csv(shap_export,               "shap_feature_importance.csv")   # [SHAP-1]

saveRDS(glmnet_model,      "glmnet_model.rds")
saveRDS(logreg_model,      "logreg_model.rds")
saveRDS(xgb_model,         "xgb_model.rds")
saveRDS(tfidf_transformer, "tfidf_transformer.rds")
saveRDS(vectorizer,        "vectorizer.rds")
cat("\nAll outputs saved to /N/u/natmaxey/Quartz/\n")

# ============================================================
# STEP 19: Session info
# ============================================================
session <- sessioninfo::session_info()
print(session)
capture.output(print(session), file="session_info.txt")
cat("Session info saved.\n")
cat("\nPipeline v2.6.0-perf-SHAP complete.\n")