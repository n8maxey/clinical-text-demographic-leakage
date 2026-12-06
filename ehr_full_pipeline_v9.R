# ============================================================
# FULL EHR AI SAFETY AUDIT PIPELINE
# Demographic Signal Leakage — Multi-class Race Classification
# Version: 9.0.0 — reproducible threshold refits, complete bootstrap intervals, and race-stratified predictor summaries
# ============================================================
# VERSION 9 WORKFLOW
#  - Keeps the v8 source file unchanged.
#  - Uses a separate Quartz run directory and checkpoint schema.
#  - Adds 800 patient-level bootstrap intervals to performance and information estimates.
#  - Refits vocabulary, TF-IDF, and all three models at each lexical threshold.
#  - Uses the training-set median for missing or nonfinite age values.
#  - Exports patient-level predictor summaries by harmonized race.
#  - Uses a fixed seed and records session and checkpoint metadata.
# ============================================================

# ============================================================
# SECTION 0: Packages
# ============================================================
XGB_LIB <- "/geode3/home/u060/natmaxey/Quartz/R/xgboost_gcc9/4.4"
if (!dir.exists(XGB_LIB)) stop("XGBoost library directory not found: ", XGB_LIB)
user_libs <- strsplit(Sys.getenv("R_LIBS", unset=""), .Platform$path.sep,
                      fixed=TRUE)[[1]]
user_libs <- user_libs[nzchar(user_libs) & dir.exists(user_libs)]
# Keep the GCC 9-built XGBoost overlay first. R_LIBS may contain the older,
# incompatible XGBoost installation, so it must not override this directory.
.libPaths(unique(c(XGB_LIB, user_libs, .libPaths())))
if (!identical(as.character(utils::packageVersion("xgboost", lib.loc=XGB_LIB)),
               "1.7.11.1")) {
  stop("Expected xgboost 1.7.11.1 in ", XGB_LIB,
       "; background job would otherwise select an incompatible installation.")
}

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
  "readr",
  "gdtools"
)
new_pkgs <- required_packages[
  !required_packages %in% rownames(installed.packages())
]
if (length(new_pkgs) > 0 && identical(Sys.getenv("EHR_INSTALL_MISSING_PACKAGES"), "1")) {
  message("Installing explicitly requested packages: ", paste(new_pkgs, collapse = ", "))
  install.packages(new_pkgs, dependencies = TRUE, quiet = TRUE,
                   repos = "https://cloud.r-project.org")
  new_pkgs <- required_packages[
    !required_packages %in% rownames(installed.packages())
  ]
}
if (length(new_pkgs) > 0) {
  stop("Required R packages are missing: ", paste(new_pkgs, collapse = ", "),
       ". Install them in your user library before submitting the HPC run.")
}
if (packageVersion("gdtools") < package_version("0.5.3")) {
  stop("gdtools >= 0.5.3 is required by flextable. The active library has ",
       as.character(packageVersion("gdtools")),
       "; install/update it in the user library shown by .libPaths().")
}
invisible(lapply(required_packages, library, character.only = TRUE))
library(parallel)

GLOBAL_SEED <- 42L
BOOTSTRAP_REPLICATES <- 800L
BOOTSTRAP_SEED <- GLOBAL_SEED + 59L
set.seed(GLOBAL_SEED)
nCores <- suppressWarnings(as.integer(Sys.getenv(
  "EHR_CORES", unset=Sys.getenv("SLURM_CPUS_PER_TASK",
    unset=Sys.getenv("NSLOTS", unset="4")))))
if (is.na(nCores) || nCores < 1L) stop("EHR_CORES must be a positive integer.")
resume_preprocessing_override <- Sys.getenv("EHR_RESUME_PREPROCESSING", unset="auto")
resume_count_override <- Sys.getenv("EHR_RESUME_COUNT_MATRICES", unset="auto")
# Checkpoint reuse requires the same script hash by default. Set
# EHR_ALLOW_CHECKPOINT_CODE_MISMATCH=1 only when a downstream-only change is safe.
ALLOW_CHECKPOINT_CODE_MISMATCH <- identical(
  Sys.getenv("EHR_ALLOW_CHECKPOINT_CODE_MISMATCH", unset="0"), "1"
)
QUARTZ_ROOT <- "/N/u/natmaxey/Quartz"
RUN_DIR <- file.path(QUARTZ_ROOT, "ehr_full_pipeline_v9")
dir.create(RUN_DIR, recursive=TRUE, showWarnings=FALSE)
setwd(RUN_DIR)
Sys.umask("0077")
CHECKPOINT_DIR <- file.path(getwd(), "pipeline_checkpoints")
dir.create(CHECKPOINT_DIR, showWarnings=FALSE, recursive=TRUE)
Sys.chmod(CHECKPOINT_DIR, mode="0700")
PREPROCESSING_CHECKPOINT <- file.path(CHECKPOINT_DIR, "preprocessing_state_v9.rds")
COUNT_MATRIX_CHECKPOINT <- file.path(CHECKPOINT_DIR, "train_test_count_matrices_v9.rds")
INPUT_FILE <- file.path(QUARTZ_ROOT, "temr_Notes_202602141031_ner_redacted_cpu.csv")
if (!file.exists(INPUT_FILE)) stop("Required input file not found: ", INPUT_FILE)
input_info <- file.info(INPUT_FILE)
script_arg <- grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)
SCRIPT_FILE <- if (length(script_arg)) sub("^--file=", "", script_arg[1]) else
  file.path(QUARTZ_ROOT, "ehr_full_pipeline_v9.R")
if (!file.exists(SCRIPT_FILE)) stop("Could not identify the running R script: ", SCRIPT_FILE)
script_info <- file.info(SCRIPT_FILE)
CHECKPOINT_META <- list(schema=9L, input_path=normalizePath(INPUT_FILE),
  input_size=unname(input_info$size), input_mtime=as.numeric(input_info$mtime),
  script_path=normalizePath(SCRIPT_FILE), script_size=unname(script_info$size),
  script_md5=unname(tools::md5sum(SCRIPT_FILE)))
save_rds_atomic <- function(object, path) {
  tmp <- paste0(path, ".tmp-", Sys.getpid())
  saveRDS(object, tmp, compress="gzip")
  if (!file.rename(tmp, path)) {
    unlink(tmp)
    stop("Could not atomically replace checkpoint: ", path)
  }
}
validate_checkpoint_meta <- function(meta, label) {
  script_mismatch <- !is.list(meta) ||
    !identical(meta$script_size, CHECKPOINT_META$script_size) ||
    !identical(meta$script_md5, CHECKPOINT_META$script_md5)
  if (!is.list(meta) || !identical(meta$schema, CHECKPOINT_META$schema) ||
      !identical(meta$input_path, CHECKPOINT_META$input_path) ||
      !identical(meta$input_size, CHECKPOINT_META$input_size) ||
      !identical(meta$input_mtime, CHECKPOINT_META$input_mtime) ||
      !identical(meta$script_path, CHECKPOINT_META$script_path) ||
      (script_mismatch && !ALLOW_CHECKPOINT_CODE_MISMATCH)) {
    stop(label, " checkpoint is stale or belongs to a different input. ",
         "If only downstream reporting code changed, set EHR_ALLOW_CHECKPOINT_CODE_MISMATCH=1. ",
         "For changed input or preprocessing, use EHR_RESUME_PREPROCESSING=0 and ",
         "EHR_RESUME_COUNT_MATRICES=0 for a fresh run.")
  }
  if (script_mismatch) {
    message(label, " checkpoint accepted after script-hash mismatch; input identity and schema match.")
  }
}
RESUME_PREPROCESSING <- if (resume_preprocessing_override == "1") TRUE else
  if (resume_preprocessing_override == "0") FALSE else
    file.exists(PREPROCESSING_CHECKPOINT)
RESUME_COUNT_MATRICES <- if (resume_count_override == "1") TRUE else
  if (resume_count_override == "0") FALSE else
    file.exists(COUNT_MATRIX_CHECKPOINT)
cat(sprintf("Checkpoint mode: preprocessing=%s, count-matrices=%s\n",
  RESUME_PREPROCESSING, RESUME_COUNT_MATRICES))
Sys.setenv(
  OMP_NUM_THREADS      = nCores,
  MKL_NUM_THREADS      = nCores,
  OPENBLAS_NUM_THREADS = nCores
)
if (!RESUME_PREPROCESSING) {
  cl <- makeCluster(nCores)
  registerDoParallel(cl)
  cat("Parallel backend registered with", nCores, "cores.\n")
}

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
if (!RESUME_PREPROCESSING) {
df <- read_csv(INPUT_FILE)
initial_note_n <- nrow(df)
initial_patient_n <- dplyr::n_distinct(df$person_id_conceal)
if ("report_year" %in% names(df) && "year_of_birth" %in% names(df)) {
  df <- df %>% mutate(
    report_year_num = suppressWarnings(as.numeric(report_year)),
    year_of_birth_num = suppressWarnings(as.numeric(year_of_birth)),
    age_at_note = report_year_num - year_of_birth_num
  )
  study_years <- range(df$report_year_num, na.rm=TRUE)
  if (all(is.finite(study_years))) {
    study_period <- tibble(study_start_year=study_years[1],
                           study_end_year=study_years[2],
                           age_definition="report year minus year of birth")
    write_csv(study_period, "study_period_and_age_definition.csv")
    cat(sprintf("Study period by report_year: %.0f–%.0f; age is measured at note year.\n",
                study_years[1], study_years[2]))
  }
}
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
race_excluded_note_n <- nrow(df) - nrow(df_clean)
race_excluded_patient_n <- dplyr::n_distinct(df$person_id_conceal[is.na(df$race_clean)])
# The raw extract is not used after race eligibility is established.
rm(df)
gc(verbose=FALSE)
df_clean <- df_clean %>%
  mutate(multimedia_text_content =
           stringi::stri_replace_all_fixed(
             multimedia_text_content, "[NAME_REDACTED]", " "))
# Remove every known redaction placeholder before feature extraction. These
# strings are pipeline metadata, not clinical language, and must not become
# model features (including DEMO/PROVIDER markers).
redaction_marker_regex <- "(?i)(?<![A-Z0-9_])\\[?[A-Z0-9_]*REDACTED[A-Z0-9_]*\\]?(?![A-Z0-9_])"
df_clean <- df_clean %>%
  mutate(multimedia_text_content = stringi::stri_replace_all_regex(
    multimedia_text_content, redaction_marker_regex, " "))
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
# Create the held-out split before any provider suppression decisions. Provider
# skew and candidate surname rules are estimated from training patients only.
set.seed(GLOBAL_SEED)
patient_split <- patient_race_4class %>%
  initial_split(prop=0.80, strata=race_4class)
train_ids <- training(patient_split)$person_id_conceal
test_ids <- testing(patient_split)$person_id_conceal
train_race_reference <- patient_race_4class %>%
  filter(person_id_conceal %in% train_ids)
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
provider_override <- Sys.getenv("EHR_PROVIDER_COLUMN", unset="")
if (nzchar(provider_override)) {
  if (!provider_override %in% names(df_clean)) {
    stop("EHR_PROVIDER_COLUMN does not match a column in the source data: ",
         provider_override)
  }
  provider_col <- provider_override
} else {
  provider_col <- df_clean %>%
    select(matches("provider|author|attending|signer", ignore.case = TRUE)) %>%
    names() %>% first()
}

if (is.na(provider_col) || length(provider_col) == 0) {
  warning(paste(
    "No provider/author column detected in df_clean.",
    "Skipping STEP 6.5. Set provider_col manually if the column",
    "exists under a different name."
  ))
  provider_col    <- NULL
  skewed_surnames <- character(0)
  write_csv(tibble(status="skipped", reason="no matching provider/author column",
                   n_surnames_flagged=0L), "provider_analysis_status.csv")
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
    left_join(patient_race_4class, by = "person_id_conceal") %>%
    filter(person_id_conceal %in% train_ids)
  
  provider_race_tbl <- patient_provider %>%
    group_by(provider) %>%
    filter(n() >= 10) %>%
    ungroup() %>%
    count(provider, race_4class) %>%
    pivot_wider(names_from = race_4class, values_from = n, values_fill = 0)
  
  cat(sprintf("Providers with ≥10 patients: %d\n", nrow(provider_race_tbl)))
  if (nrow(provider_race_tbl) < 2L || ncol(provider_race_tbl) < 3L) {
    warning("Too few eligible providers or race groups for provider clustering; skipping this analysis.")
    skewed_surnames <- character(0)
    write_csv(tibble(status="skipped", reason="insufficient providers or race groups",
                     n_surnames_flagged=0L), "provider_analysis_status.csv")
  } else {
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
    filter(n() >= 20) %>%
    summarise(
      n_patients    = n(),
      dominant_race = names(which.max(table(race_4class))),
      dominant_n    = max(table(race_4class)),
      dominant_pct  = round(100 * max(table(race_4class)) / n(), 1),
      .groups = "drop"
    ) %>%
    mutate(cohort_dominant_pct = 100 * as.numeric(
      prop.table(table(train_race_reference$race_4class))[dominant_race]),
      enrichment_pct = dominant_pct - cohort_dominant_pct,
      race_counts_p = map2_dbl(provider, dominant_race, function(p, dr) {
        ct <- patient_provider %>% filter(provider == p) %>% count(race_4class)
        obs <- setNames(ct$n, ct$race_4class)
        expected <- as.numeric(prop.table(table(train_race_reference$race_4class))[
          names(table(train_race_reference$race_4class))])
        names(expected) <- names(table(train_race_reference$race_4class))
        observed <- setNames(rep(0, length(expected)), names(expected))
        observed[names(obs)] <- obs
        suppressWarnings(chisq.test(x=observed, p=expected, simulate.p.value=TRUE,
                                    B=2000)$p.value)
      })) %>%
    mutate(race_counts_q = p.adjust(race_counts_p, method="BH"),
           flagged_for_suppression = n_patients >= 20 &
             enrichment_pct >= 10 & race_counts_q < 0.05) %>%
    arrange(race_counts_q, desc(enrichment_pct))
  
  cat("\nTop 20 providers by racial skew (dominant race %):\n")
  print(head(provider_skew %>% select(-provider), 20))
  
  skewed_providers <- provider_skew %>%
    filter(flagged_for_suppression) %>%
    pull(provider)
  
  extract_surname <- function(name_vec) {
    surnames <- vapply(name_vec, function(nm) {
      nm <- stringr::str_trim(as.character(nm))
      if (is.na(nm) || !nzchar(nm)) return(NA_character_)
      # For "Surname, Given" use the pre-comma field; otherwise use the final
      # whitespace-delimited name component. This preserves single-token IDs.
      part <- if (stringr::str_detect(nm, ","))
        stringr::str_split_fixed(nm, ",", 2)[1] else
          tail(stringr::str_split(nm, "\\s+")[[1]], 1)
      stringr::str_to_upper(stringr::str_extract(part, "[A-Za-z'-]+$"))
    }, character(1))
    unique(surnames[!is.na(surnames) & nchar(surnames) >= 3])
  }
  
  skewed_surnames <- extract_surname(skewed_providers)
  cat(sprintf("\n%d provider surnames queued for scrubbing.\n",
              length(skewed_surnames)))
  if (length(skewed_surnames) > 0)
    cat("Provider surname candidates identified (names intentionally not printed).\n")
  
  write_csv(provider_skew %>% select(-provider), "provider_race_skew_summary.csv")
  cat("Provider summary saved without provider identifiers.\n")
  }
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
  "\\baam\\b", "\\baaf\\b", "spanish",
  "white", "caucasian",
  "hispanic", "latino", "latina", "latinx",
  "\\bh/l\\b", "\\bhl\\b", "non-hispanic", "non hispanic",
  "\\basian\\b", "asian american", "asian-american",
  "pacific islander", "\\bapi\\b",
  "american indian", "alaska native", "alaskan native",
  "native american", "\\bai/an\\b", "indigenous",
  "multiracial", "mixed race", "biracial",
  "non-white", "nonwhite",
  # Common abbreviated race/gender combinations called out in review.
  "\\baam\\b", "\\baaf\\b"
)
race_regex <- paste0(
  "(?i)\\b(", paste(race_scrub_terms, collapse = "|"), ")\\b"
)
.race_regex_opts <- stringi::stri_opts_regex(case_insensitive = TRUE)
scrub_race_terms_fn <- function(text_vec) {
  out <- stringi::stri_replace_all_regex(
    text_vec, race_regex, "[DEMO_REDACTED]",
    opts_regex = .race_regex_opts
  )
  # Scrub all bracketed redaction markers, including this replacement marker.
  stringi::stri_replace_all_regex(out, redaction_marker_regex, " ")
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
LEXICAL_COVERAGE_MIN_RATE <- 0.001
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
  "interpreter"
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
FORCED_SUPPRESS   <- c("shepard", "pryor", "lindsey", "sherman", "judd",
                       "freddie", "aam", "aaf", "redacted")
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
test_race_counts <- test_df %>% distinct(person_id_conceal, race_4class) %>%
  count(race_4class, name = "n_test_patients")
write_csv(test_race_counts, "test_patient_counts_by_race.csv")
other_composition <- df_clean %>%
  filter(race_4class == "Other") %>%
  distinct(person_id_conceal, race) %>%
  count(race, name = "n_patients")
write_csv(other_composition, "other_category_composition.csv")
test_note_category_race_counts <- test_df %>%
  distinct(person_id_conceal, note_category_20, race_4class) %>%
  count(note_category_20, race_4class, name="n_test_patients")
write_csv(test_note_category_race_counts,
          "test_patient_counts_by_note_category_and_race.csv")

cat(sprintf(
  "\n── STEP 9.6b complete (v2.6.0) ──────────────────────────────────────\n  df_clean : %d notes | %d patients\n  train_df : %d notes | %d patients\n  test_df  : %d notes | %d patients\n\n",
  nrow(df_clean),  n_distinct(df_clean$person_id_conceal),
  nrow(train_df),  n_distinct(train_df$person_id_conceal),
  nrow(test_df),   n_distinct(test_df$person_id_conceal)
))

if (exists("cl", inherits=FALSE) && inherits(cl, "cluster")) {
  try(stopCluster(cl), silent=TRUE)
  rm(cl)
}
registerDoSEQ()
cat("Preprocessing parallel backend stopped after STEP 9.6b.\n")
preprocessing_state_names <- ls(envir=.GlobalEnv)
preprocessing_state_names <- preprocessing_state_names[
  !preprocessing_state_names %in% c("df", "cl", "preprocessing_state_names",
    "RESUME_PREPROCESSING", "RESUME_COUNT_MATRICES", "CHECKPOINT_DIR",
    "PREPROCESSING_CHECKPOINT", "COUNT_MATRIX_CHECKPOINT") &
    !vapply(preprocessing_state_names, function(nm)
      is.function(get(nm, envir=.GlobalEnv)), logical(1))
]
save_rds_atomic(list(meta=CHECKPOINT_META,
  state=mget(preprocessing_state_names, envir=.GlobalEnv)), PREPROCESSING_CHECKPOINT)
cat("Preprocessing checkpoint saved:", PREPROCESSING_CHECKPOINT, "\n")
} else {
  if (!file.exists(PREPROCESSING_CHECKPOINT)) {
    stop("Preprocessing checkpoint not found. Run once with EHR_RESUME_PREPROCESSING=0.")
  }
  preprocessing_checkpoint <- readRDS(PREPROCESSING_CHECKPOINT)
  validate_checkpoint_meta(preprocessing_checkpoint$meta, "Preprocessing")
  list2env(preprocessing_checkpoint$state, envir=.GlobalEnv)
  rm(preprocessing_checkpoint)
  cat("Loaded preprocessing checkpoint:", PREPROCESSING_CHECKPOINT, "\n")
}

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

# Internal validation is grouped by patient so notes from a patient cannot
# appear in both the fitting and validation folds. Training weights give each
# patient equal total weight within class and balance the total class weights.
CV_FOLDS <- 5L
set.seed(GLOBAL_SEED + 10L)
train_patient_cv <- train_df %>%
  distinct(person_id_conceal, race_4class) %>%
  group_by(race_4class) %>%
  mutate(cv_fold = sample(rep(seq_len(CV_FOLDS), length.out = n()))) %>%
  ungroup()
cv_foldid <- train_patient_cv$cv_fold[
  match(train_df$person_id_conceal, train_patient_cv$person_id_conceal)
]
stopifnot(length(cv_foldid) == nrow(train_df), !anyNA(cv_foldid))
train_patient_note_n <- train_df %>%
  count(person_id_conceal, name = "patient_note_n")
train_class_patient_n <- train_df %>%
  distinct(person_id_conceal, race_4class) %>%
  count(race_4class, name = "class_patient_n")
train_note_weights <- train_df %>%
  select(person_id_conceal, race_4class) %>%
  left_join(train_patient_note_n, by = "person_id_conceal") %>%
  left_join(train_class_patient_n, by = "race_4class") %>%
  mutate(w = 1 / patient_note_n *
           n_distinct(train_df$person_id_conceal) /
           (length(race_levels) * class_patient_n)) %>%
  pull(w)
train_note_weights <- train_note_weights / mean(train_note_weights)
write_csv(train_patient_cv, "training_patient_cv_folds.csv")

options(text2vec_threads = nCores)
if (RESUME_COUNT_MATRICES && !file.exists(COUNT_MATRIX_CHECKPOINT)) {
  stop("Count-matrix checkpoint not found. Run once with EHR_RESUME_COUNT_MATRICES=0.")
}
if (RESUME_COUNT_MATRICES && file.exists(COUNT_MATRIX_CHECKPOINT)) {
  count_state <- readRDS(COUNT_MATRIX_CHECKPOINT)
  validate_checkpoint_meta(count_state$meta, "Count-matrix")
  vocab <- count_state$vocab
  vectorizer <- vocab_vectorizer(vocab)
  dtm_train <- count_state$dtm_train
  dtm_test <- count_state$dtm_test
  rm(count_state)
  cat("Loaded cached sparse count matrices.\n")
} else {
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
  save_rds_atomic(list(meta=CHECKPOINT_META, vocab=vocab,
               dtm_train=dtm_train, dtm_test=dtm_test), COUNT_MATRIX_CHECKPOINT)
  cat("Sparse count-matrix checkpoint saved:", COUNT_MATRIX_CHECKPOINT, "\n")
}
tfidf_transformer <- TfIdf$new()
dtm_train_tfidf   <- fit_transform(dtm_train, tfidf_transformer)
dtm_test_tfidf    <- transform(dtm_test,      tfidf_transformer)

# Full alternative-threshold refits. Rebuild each threshold-specific vocabulary
# from training notes before applying the 20,000-feature cap; then refit TF-IDF,
# LASSO, ridge, and XGBoost on the same patient split, folds, and weights.
# Each threshold re-derives the vocabulary and TF-IDF representation before refitting all models.
LEXICAL_REFIT_THRESHOLDS <- c(0.005, 0.010, 0.020)
THRESHOLD_VOCAB_MAX <- 20000L
threshold_refit_predictions <- list()
threshold_refit_feature_audit <- list()
if (length(LEXICAL_REFIT_THRESHOLDS)) {
  cat("\nBuilding untruncated training vocabulary for threshold-specific refits...\n")
  full_threshold_vocab <- create_vocabulary(
    itoken(train_text, progressbar=FALSE),
    stopwords=stopwords::stopwords("en"))
  full_threshold_vocab <- prune_vocabulary(
    full_threshold_vocab, term_count_min=150,
    doc_proportion_max=0.75)
  vocab_term_lower <- stringr::str_to_lower(full_threshold_vocab$term)
  vocab_cov_index <- match(vocab_term_lower, alpha_patient_freq$token_lower)
  vocab_cov_rate <- alpha_patient_freq$coverage_rate[vocab_cov_index]
  vocab_is_alpha <- stringr::str_detect(vocab_term_lower, "^[a-z]{3,}$")
  vocab_is_allowlisted <- vocab_term_lower %in% combined_allowlist_lower
  vocab_is_forced <- vocab_term_lower %in% FORCED_SUPPRESS
  registerDoParallel(cores=min(2L, nCores))
  for (threshold in LEXICAL_REFIT_THRESHOLDS) {
    keep <- !vocab_is_forced &
      (!vocab_is_alpha | vocab_is_allowlisted |
         (!is.na(vocab_cov_rate) & vocab_cov_rate >= threshold))
    threshold_vocab <- full_threshold_vocab[keep, , drop=FALSE]
    if (!nrow(threshold_vocab))
      stop("No vocabulary features remain at threshold ", threshold)
    ord <- order(-threshold_vocab$term_count, threshold_vocab$term)
    threshold_vocab <- threshold_vocab[ord, , drop=FALSE]
    if (nrow(threshold_vocab) > THRESHOLD_VOCAB_MAX)
      threshold_vocab <- threshold_vocab[seq_len(THRESHOLD_VOCAB_MAX), , drop=FALSE]
    threshold_vectorizer <- vocab_vectorizer(threshold_vocab)
    threshold_train_counts <- create_dtm(
      itoken(train_text, progressbar=FALSE), threshold_vectorizer)
    threshold_test_counts <- create_dtm(
      itoken(test_text, progressbar=FALSE), threshold_vectorizer)
    threshold_tfidf <- TfIdf$new()
    xtr_threshold <- fit_transform(threshold_train_counts, threshold_tfidf)
    xte_threshold <- transform(threshold_test_counts, threshold_tfidf)
    rm(threshold_train_counts, threshold_test_counts)
    gc(verbose=FALSE)

    threshold_seed <- GLOBAL_SEED + as.integer(round(threshold * 10000))
    set.seed(threshold_seed + 1L)
    threshold_lasso <- cv.glmnet(
      x=xtr_threshold, y=train_labels, family="multinomial", alpha=1,
      type.measure="class", foldid=cv_foldid, weights=train_note_weights,
      parallel=TRUE)
    set.seed(threshold_seed + 3L)
    threshold_ridge <- cv.glmnet(
      x=xtr_threshold, y=train_labels, family="multinomial", alpha=0,
      type.measure="class", foldid=cv_foldid, weights=train_note_weights,
      parallel=TRUE)

    threshold_feature_names <- colnames(xtr_threshold)
    threshold_feature_map <- tibble(
      original=threshold_feature_names,
      clean=make.names(gsub("[^a-zA-Z0-9_]", "_", threshold_feature_names),
                       unique=TRUE))
    colnames(xtr_threshold) <- threshold_feature_map$clean
    colnames(xte_threshold) <- threshold_feature_map$clean
    threshold_xgb_train <- xgboost::xgb.DMatrix(
      data=xtr_threshold, label=as.numeric(train_labels)-1,
      weight=train_note_weights)
    threshold_xgb_test <- xgboost::xgb.DMatrix(data=xte_threshold)
    threshold_xgb_params <- list(
      objective="multi:softprob", num_class=length(race_levels),
      eval_metric="mlogloss", tree_method="hist", max_depth=6L,
      eta=0.1, subsample=0.8, colsample_bytree=0.3,
      min_child_weight=5, nthread=nCores)
    set.seed(threshold_seed + 2L)
    threshold_xgb <- xgboost::xgb.train(
      params=threshold_xgb_params, data=threshold_xgb_train,
      nrounds=200L, verbose=1, print_every_n=50)

    lasso_raw <- predict(threshold_lasso, newx=xte_threshold,
                         s="lambda.min", type="response")
    lasso_note_prob <- as.matrix(lasso_raw[,,1L])
    colnames(lasso_note_prob) <- race_levels
    ridge_raw <- predict(threshold_ridge, newx=xte_threshold,
                         s="lambda.min", type="response")
    ridge_note_prob <- as.matrix(ridge_raw[,,1L])
    colnames(ridge_note_prob) <- race_levels
    xgb_note_prob <- matrix(
      predict(threshold_xgb, threshold_xgb_test),
      ncol=length(race_levels), byrow=TRUE)
    colnames(xgb_note_prob) <- race_levels

    aggregate_threshold_predictions <- function(prob) {
      ids <- as.character(test_df$person_id_conceal)
      unique_ids <- unique(ids)
      group_id <- match(ids, unique_ids)
      sums <- rowsum(prob, group=group_id, reorder=FALSE)
      denom <- tabulate(group_id, nbins=length(unique_ids))
      patient_prob <- sums / denom
      first_row <- match(unique_ids, ids)
      list(person_id_conceal=unique_ids,
           truth=as.character(test_df$race_4class[first_row]),
           prob=patient_prob)
    }
    threshold_refit_predictions[[sprintf("%.3f",threshold)]] <- list(
      feature_count=ncol(xtr_threshold),
      models=list(
        GLMNET_LASSO=aggregate_threshold_predictions(lasso_note_prob),
        LogReg_Ridge=aggregate_threshold_predictions(ridge_note_prob),
        XGBoost=aggregate_threshold_predictions(xgb_note_prob)))
    threshold_refit_feature_audit[[sprintf("%.3f",threshold)]] <- tibble(
      threshold_rate=threshold,
      threshold_percent=100*threshold,
      n_vocabulary_candidates=nrow(full_threshold_vocab),
      n_features_after_patient_coverage=nrow(full_threshold_vocab[keep,,drop=FALSE]),
      n_features_after_20000_cap=ncol(xtr_threshold),
      term_count_min=150L, document_prevalence_max=0.75,
      bootstrap_replicates=BOOTSTRAP_REPLICATES)

    threshold_xgb_file <- file.path(getwd(),sprintf(
      "threshold_%.1f_percent_xgb_model.json",100*threshold))
    xgboost::xgb.save(threshold_xgb,threshold_xgb_file)
    threshold_bundle <- list(
      schema_version=1L, threshold_rate=threshold,
      threshold_percent=100*threshold,
      vocabulary=threshold_vocab, vectorizer=threshold_vectorizer,
      tfidf_transformer=threshold_tfidf,
      feature_name_map=threshold_feature_map,
      models=list(GLMNET_LASSO=threshold_lasso,
                  LogReg_Ridge=threshold_ridge),
      xgboost_model_json=basename(threshold_xgb_file),
      fit_settings=list(seed=threshold_seed, cv_folds=CV_FOLDS,
        model_selection="5-fold patient-grouped CV; lambda.min",
        patient_balanced_note_weights=TRUE, xgboost_nrounds=200L,
        xgboost_parameters=threshold_xgb_params))
    threshold_file <- file.path(getwd(), sprintf(
      "threshold_%.1f_percent_model_bundle.rds", 100*threshold))
    save_rds_atomic(threshold_bundle, threshold_file)
    cat(sprintf("Refit %.1f%% threshold: %d features; saved bundle %s and XGBoost JSON %s\n",
                100*threshold, ncol(xtr_threshold), threshold_file,threshold_xgb_file))
    rm(xtr_threshold, xte_threshold, threshold_lasso, threshold_ridge,
       threshold_xgb, threshold_xgb_train, threshold_xgb_test,
       threshold_bundle, lasso_raw, ridge_raw, lasso_note_prob,
       ridge_note_prob, xgb_note_prob)
    gc(verbose=FALSE)
  }
  stopImplicitCluster()
  registerDoSEQ()
  threshold_refit_feature_audit <- dplyr::bind_rows(threshold_refit_feature_audit)
  write_csv(threshold_refit_feature_audit,
            "threshold_refit_vocabulary_audit.csv")
  rm(full_threshold_vocab, vocab_term_lower, vocab_cov_index,
     vocab_cov_rate, vocab_is_alpha, vocab_is_allowlisted, vocab_is_forced)
}
rm(dtm_train, dtm_test)
rm(list=intersect(c("train_text", "test_text", "it_train_vocab",
                    "it_train_dtm", "it_test_dtm"), ls(envir=.GlobalEnv)))
# Keep note text in the preprocessing checkpoint, not duplicated in live model
# objects or final note-level CSV exports.
df_clean[, multimedia_text_content := NULL]
train_df$multimedia_text_content <- NULL
test_df$multimedia_text_content <- NULL
gc(verbose=FALSE)
cat("Train DTM:", dim(dtm_train_tfidf), "\n")
cat("Test DTM: ", dim(dtm_test_tfidf),  "\n")

# ============================================================
# STEP 11: Model 1 — GLMNET LASSO
# ============================================================
registerDoParallel(cores = nCores)
set.seed(GLOBAL_SEED + 1)
cat("\nFitting GLMNET LASSO...\n")
glmnet_model <- cv.glmnet(
  x            = dtm_train_tfidf,
  y            = train_labels,
  family       = "multinomial",
  type.measure = "class",
  parallel     = TRUE,
  foldid       = cv_foldid,
  weights      = train_note_weights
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
  foldid       = cv_foldid,
  weights      = train_note_weights
)
cat("lambda.min:", logreg_model$lambda.min, "\n")
logreg_probs           <- predict(logreg_model, newx = dtm_test_tfidf,
                                  s = "lambda.min", type = "response")
logreg_probs           <- as.matrix(logreg_probs[,,1])
colnames(logreg_probs) <- race_levels
stopImplicitCluster()
gc()

# ============================================================
# STEP 12: Model 3 — XGBoost (fixed CPU configuration)
# ============================================================
set.seed(GLOBAL_SEED + 2)
train_numeric <- as.numeric(train_labels) - 1
test_numeric  <- as.numeric(test_labels)  - 1

 xgb_version <- as.numeric_version(packageVersion("xgboost"))
cat(sprintf("\nXGBoost %s | fixed CPU configuration\n",
            as.character(xgb_version)))

xgb_weights         <- train_note_weights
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

message("Using fixed CPU XGBoost configuration for reproducibility.")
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
    nthread          = nCores
)
nrounds_xgb <- 200L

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
# saves per-note contributions, aggregates across all classes (mean absolute
# SHAP), maps features back to original tokens, and exports tables + plots.
# Inserted here: AFTER xgb_probs is computed, BEFORE patient-level aggregation.
# ============================================================

cat("\n── STEP 15.X: SHAP Feature Attribution (XGBoost) ───────────────────\n")

# ── Step 1: Subset test data for speed (first 2,000 rows) ────────────────────
# Large datasets make predcontrib slow; the fixed 2,000-note sample keeps the
# existing aggregate SHAP calculation unchanged and adds row-level attribution.
SHAP_MAX_ROWS <- 2000L
shap_n_rows   <- min(SHAP_MAX_ROWS, nrow(dtm_test_tfidf))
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
shap_bias <- NULL

if (is.list(shap_raw)) {
  # Standard multi-class output: list of K matrices, each n × (p+1)
  n_classes_shap <- length(shap_raw)
  cat(sprintf("  SHAP output: list of %d class matrices (%d rows × %d cols each).\n",
              n_classes_shap, nrow(shap_raw[[1]]), ncol(shap_raw[[1]])))
  # Drop the BIAS column (last column) from each class matrix
  shap_list <- lapply(shap_raw, function(m) m[, seq_len(n_features_shap), drop = FALSE])
  shap_bias <- lapply(shap_raw, function(m) as.numeric(m[, n_features_shap + 1L]))

} else if (length(dim(shap_raw)) == 3L) {
  # Current XGBoost R APIs return multiclass predcontrib as
  # [rows, classes, features + bias]. Drop the final bias slice per class.
  shap_dims <- dim(shap_raw)
  if (shap_dims[3] != n_features_shap + 1L) {
    stop(sprintf("Unexpected 3D SHAP shape: %d × %d × %d; expected last dimension %d.",
      as.integer(shap_dims[1]), as.integer(shap_dims[2]),
      as.integer(shap_dims[3]), as.integer(n_features_shap + 1L)))
  }
  n_classes_shap <- as.integer(shap_dims[2])
  cat(sprintf("  SHAP output: 3D array (%d rows × %d classes × %d features + bias).\n",
    as.integer(shap_dims[1]), n_classes_shap, as.integer(n_features_shap)))
  shap_list <- lapply(seq_len(n_classes_shap), function(k) {
    matrix(shap_raw[, k, seq_len(n_features_shap), drop=FALSE],
           nrow=shap_dims[1], ncol=n_features_shap)
  })
  shap_bias <- lapply(seq_len(n_classes_shap), function(k) {
    as.numeric(shap_raw[, k, n_features_shap + 1L])
  })
  
} else {
  # Flat matrix output: n_rows × (K × (n_features + 1))
  # Reshape into a list of K matrices, excluding the BIAS column per class block
  n_cols_per_class <- n_features_shap + 1L
  if (ncol(shap_raw) %% n_cols_per_class != 0L) {
    stop(sprintf("Unexpected flat SHAP width: %d columns for %d features plus bias.",
                 as.integer(ncol(shap_raw)), as.integer(n_features_shap)))
  }
  n_classes_shap <- as.integer(ncol(shap_raw) %/% n_cols_per_class)
  cat(sprintf(
    "  SHAP output: flat matrix (%d rows × %d cols). Reshaping for %d classes.\n",
    as.integer(nrow(shap_raw)), as.integer(ncol(shap_raw)), n_classes_shap
  ))
  shap_list <- lapply(seq_len(n_classes_shap), function(k) {
    col_start <- (k - 1L) * n_cols_per_class + 1L
    col_end   <- col_start + n_features_shap - 1L   # exclude last (BIAS) col of each block
    shap_raw[, col_start:col_end, drop = FALSE]
  })
  shap_bias <- lapply(seq_len(n_classes_shap), function(k) {
    bias_col <- k * n_cols_per_class
    as.numeric(shap_raw[, bias_col])
  })
}

if (length(shap_list) != length(race_levels) || length(shap_bias) != length(race_levels)) {
  stop("SHAP class count does not match race_levels.")
}
for (k in seq_along(shap_list)) {
  if (nrow(shap_list[[k]]) != shap_n_rows || ncol(shap_list[[k]]) != n_features_shap ||
      length(shap_bias[[k]]) != shap_n_rows) {
    stop("SHAP row or feature dimensions do not match the sampled test matrix.")
  }
  colnames(shap_list[[k]]) <- colnames(dtm_test_shap)
}
names(shap_list) <- race_levels
names(shap_bias) <- race_levels

# ── Step 2b: Save note-level contributions before aggregation ────────────────
# Save all feature contributions for the sampled notes in a compact RDS file.
# The export contains no note text; row metadata allows alignment with the
# test-note order and patient-level split used by this pipeline.
if (nrow(test_df) != nrow(dtm_test_tfidf)) {
  stop("Cannot align note-level SHAP values: test_df and test matrix row counts differ.")
}
if (shap_n_rows > nrow(test_df) || length(shap_list) != length(race_levels) ||
    length(shap_bias) != length(race_levels)) {
  stop("Cannot save note-level SHAP values: sampled rows or class dimensions do not align.")
}
shap_note_metadata <- tibble(
  shap_row = seq_len(shap_n_rows),
  person_id_conceal = as.character(test_df$person_id_conceal[seq_len(shap_n_rows)]),
  truth = as.character(test_df$race_4class[seq_len(shap_n_rows)])
)
if ("note_category_20" %in% names(test_df)) {
  shap_note_metadata$note_category_20 <- as.character(
    test_df$note_category_20[seq_len(shap_n_rows)]
  )
}
shap_note_level_export <- list(
  schema_version = 1L,
  description = paste(
    "XGBoost per-note SHAP feature contributions for the first sampled test rows.",
    "Feature contributions exclude the per-class bias term, saved separately."
  ),
  row_selection = sprintf("First %d rows of test_df at STEP 15.X", shap_n_rows),
  class_names = race_levels,
  feature_names = colnames(dtm_test_shap),
  note_metadata = shap_note_metadata,
  contributions_by_class = shap_list,
  bias_by_class = shap_bias
)
shap_note_tmp <- "shap_note_level_contributions.rds.tmp"
saveRDS(shap_note_level_export, shap_note_tmp, compress = "gzip", version = 3)
if (!file.rename(shap_note_tmp, "shap_note_level_contributions.rds")) {
  if (file.exists(shap_note_tmp)) unlink(shap_note_tmp)
  stop("Could not finalize shap_note_level_contributions.rds.")
}
write_csv(shap_note_metadata, "shap_note_level_index.csv")
cat(sprintf(
  "Saved note-level SHAP contributions for %d test notes across %d classes and %d features.\n",
  shap_n_rows, length(race_levels), n_features_shap
))
rm(shap_note_level_export, shap_note_metadata)

# ── Step 3: Aggregate SHAP values across all classes ─────────────────────────
# Compute (1/K) * sum_k [ mean_i |phi_{i,k,j}| ] for each feature j.
# This gives one importance score per token that is class-agnostic, representing
# its average absolute influence on predictions regardless of which class it drives.
cat("  Aggregating mean absolute SHAP across classes...\n")
stopifnot(length(shap_list) == length(race_levels))
shap_abs_per_class <- lapply(shap_list, function(m) colMeans(abs(m)))
shap_mean_abs      <- Reduce("+", shap_abs_per_class) / length(shap_abs_per_class)
names(shap_mean_abs) <- colnames(dtm_test_shap)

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
shap_categorization <- shap_importance %>%
  mutate(token_lower = stringr::str_to_lower(label),
         feature_category = case_when(
           str_detect(token_lower, "redacted|\\[name|\\[demo|\\[provider") ~ "redaction_marker_or_residue",
           token_lower %in% c("aam", "aaf", "aa", "afr_am") ~ "race_or_ethnicity_abbreviation",
           str_detect(token_lower, "_|^x[.]|^diagnosis") ~ "template_or_structural_candidate",
           token_lower %in% c("pasture", "green", "north", "freddie") ~ "possible_name_or_location_review",
           token_lower == "spanish" ~ "race_field_value_or_language_ambiguous",
           TRUE ~ "clinical_or_unclassified_review"
         )) %>%
  select(rank, label, feature_category, mean_abs_shap)
write_csv(shap_categorization, "shap_feature_categorization.csv")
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
rm(shap_raw, shap_list, shap_bias, shap_abs_per_class,
   dtm_test_shap, dtest_shap, dtrain, dtest)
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

# A single deterministic, outcome-stratified patient bootstrap index bank is
# reused for paired model comparisons and every estimate on the same patients.
make_stratified_bootstrap_indices <- function(truth, lvls,
                                               n_boot=BOOTSTRAP_REPLICATES,
                                               seed=BOOTSTRAP_SEED) {
  truth <- as.character(truth)
  class_rows <- lapply(lvls, function(cls) which(truth == cls))
  if (any(lengths(class_rows) == 0L))
    stop("Cannot bootstrap: at least one outcome class is absent.")
  had_seed <- exists(".Random.seed", envir=.GlobalEnv, inherits=FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir=.GlobalEnv)
  on.exit({
    if (had_seed) assign(".Random.seed", old_seed, envir=.GlobalEnv)
    else if (exists(".Random.seed", envir=.GlobalEnv, inherits=FALSE))
      rm(".Random.seed", envir=.GlobalEnv)
  }, add=TRUE)
  set.seed(as.integer(seed))
  lapply(seq_len(n_boot), function(b) {
    unlist(lapply(class_rows, function(ix)
      ix[sample.int(length(ix),size=length(ix),replace=TRUE)]),
      use.names=FALSE)
  })
}

calc_multiclass_brier <- function(probs, truth, lvls) {
  probs <- as.matrix(probs)
  truth_index <- match(as.character(truth), lvls)
  if (anyNA(truth_index) || nrow(probs) != length(truth_index) ||
      ncol(probs) != length(lvls))
    stop("Brier inputs do not align with outcome classes.")
  y_onehot <- matrix(0, nrow=length(truth_index), ncol=length(lvls))
  y_onehot[cbind(seq_along(truth_index), truth_index)] <- 1
  mean(rowSums((probs - y_onehot)^2))
}

bootstrap_performance_draws <- function(probs, truth, lvls, index_list) {
  probs <- as.matrix(probs)
  truth <- as.character(truth)
  out <- lapply(seq_along(index_list), function(b) {
    ix <- index_list[[b]]
    list(macro_auc=calc_macro_auc(probs[ix, , drop=FALSE], truth[ix], lvls),
         brier=calc_multiclass_brier(probs[ix, , drop=FALSE], truth[ix], lvls))
  })
  tibble(
    replicate=seq_along(out),
    macro_auc=vapply(out, `[[`, numeric(1), "macro_auc"),
    brier=vapply(out, `[[`, numeric(1), "brier")
  )
}

bootstrap_interval <- function(x) {
  q <- stats::quantile(x, c(0.025, 0.975), na.rm=TRUE, names=FALSE, type=7)
  c(low=unname(q[1]), high=unname(q[2]))
}

# Metadata baselines use the same patient split and patient-grouped folds.
# Covariates: age at note year, sex, note volume, and note-category mix.
make_patient_metadata <- function(note_df) {
  demo <- note_df %>% group_by(person_id_conceal) %>%
    summarise(
      race_4class = first(race_4class),
      age_at_note = suppressWarnings(median(as.numeric(age_at_note), na.rm=TRUE)),
      gender = { z <- as.character(gender); z <- z[!is.na(z) & nzchar(z)];
                 if (length(z)) names(which.max(table(z)))[1] else "Missing" },
      n_notes = n(), .groups="drop") %>%
    mutate(age_at_note = ifelse(is.finite(age_at_note), age_at_note, NA_real_),
           log_note_volume = log1p(n_notes))
  cat_mix <- note_df %>% count(person_id_conceal, note_category_20, name="n_cat") %>%
    group_by(person_id_conceal) %>% mutate(prop=n_cat/sum(n_cat)) %>% ungroup() %>%
    select(person_id_conceal, note_category_20, prop) %>%
    tidyr::pivot_wider(names_from=note_category_20, values_from=prop,
                       values_fill=0, names_prefix="note_mix_")
  demo %>% left_join(cat_mix, by="person_id_conceal")
}
meta_train <- make_patient_metadata(train_df)
meta_test  <- make_patient_metadata(test_df)
age_median_train <- median(meta_train$age_at_note, na.rm=TRUE)
if (!is.finite(age_median_train)) age_median_train <- 0
AGE_FIXED_VALUE <- age_median_train
meta_train$age_at_note[!is.finite(meta_train$age_at_note)] <- AGE_FIXED_VALUE
meta_test$age_at_note[!is.finite(meta_test$age_at_note)] <- AGE_FIXED_VALUE
write_csv(tibble(age_imputation_value=AGE_FIXED_VALUE,
                 age_imputation_source="training-set patient median",
                 missing_age_rule="replace missing or nonfinite patient age"),
          "metadata_age_imputation.csv")
meta_all <- bind_rows(meta_train %>% mutate(.split="train"),
                      meta_test %>% mutate(.split="test"))
meta_all$gender <- factor(meta_all$gender)
meta_all <- meta_all %>%
  mutate(across(starts_with("note_mix_"), ~ tidyr::replace_na(.x, 0)),
         age_at_note=ifelse(is.finite(age_at_note), age_at_note, AGE_FIXED_VALUE))

# Patient-level univariate predictor summaries stratified by the harmonized
# outcome. Each displayed mean, median, SD, quartile, or proportion has a
# percentile 95% CI from 800 outcome-stratified patient bootstrap samples.
make_univariate_predictor_table <- function(dat, lvls,
                                             n_boot=BOOTSTRAP_REPLICATES,
                                             seed=GLOBAL_SEED + 401L) {
  out <- list()
  push <- function(race, predictor, level, statistic, estimate, ci,
                   unit, n_patients) {
    out[[length(out) + 1L]] <<- tibble(
      harmonized_race=race, predictor=predictor, level=level,
      statistic=statistic, estimate=estimate,
      ci95_low=ci[1], ci95_high=ci[2], unit=unit,
      n_patients=n_patients, bootstrap_replicates=n_boot,
      bootstrap_method="Patient bootstrap within harmonized race")
  }
  numeric_stats <- list(
    mean=mean,
    sd=function(x) stats::sd(x),
    median=stats::median,
    q1=function(x) unname(stats::quantile(x, .25, names=FALSE, type=7)),
    q3=function(x) unname(stats::quantile(x, .75, names=FALSE, type=7)))
  set.seed(seed)
  for (race in lvls) {
    d <- dat[as.character(dat$race_4class) == race, , drop=FALSE]
    n <- nrow(d)
    if (!n) next
    boot_ix <- replicate(n_boot, sample.int(n, size=n, replace=TRUE))
    continuous <- intersect(c("age_at_note","n_notes","log_note_volume"), names(d))
    for (v in continuous) {
      x <- as.numeric(d[[v]])
      for (stat_name in names(numeric_stats)) {
        fn <- numeric_stats[[stat_name]]
        point <- fn(x)
        draws <- apply(boot_ix, 2L, function(ix) fn(x[ix]))
        ci <- stats::quantile(draws, c(.025,.975), na.rm=TRUE, names=FALSE, type=7)
        push(race, v, "", stat_name, point, ci, "numeric", n)
      }
    }
    gender_values <- as.character(d$gender)
    gender_values[is.na(gender_values) | !nzchar(gender_values)] <- "Missing/unknown"
    gender_levels <- sort(unique(gender_values))
    for (g in gender_levels) {
      x <- as.numeric(gender_values == g)
      draws <- colMeans(matrix(x[boot_ix], nrow=n, ncol=n_boot))
      ci <- 100 * stats::quantile(draws, c(.025,.975), na.rm=TRUE, names=FALSE, type=7)
      push(race, "gender", g, "patient proportion", 100 * mean(x), ci, "percent", n)
    }
    mix_vars <- grep("^note_mix_", names(d), value=TRUE)
    for (v in mix_vars) {
      x <- as.numeric(d[[v]])
      draws <- apply(boot_ix, 2L, function(ix) mean(x[ix]))
      ci <- 100 * stats::quantile(draws, c(.025,.975), na.rm=TRUE, names=FALSE, type=7)
      push(race, "note-category composition",
           sub("^note_mix_", "", v), "mean patient note share",
           100 * mean(x), ci, "percent of notes", n)
    }
  }
  dplyr::bind_rows(out)
}
univariate_predictors_by_race <- make_univariate_predictor_table(meta_all, race_levels)
write_csv(univariate_predictors_by_race,
          "univariate_predictors_by_harmonized_race_95ci.csv")
cat("Saved race-stratified univariate predictor table with 800-bootstrap CIs.\n")

# Build a compact design matrix explicitly to keep categorical and numeric fields aligned.
meta_x <- cbind(Matrix::sparse.model.matrix(~0+gender, data=meta_all),
                  Matrix::Matrix(as.matrix(meta_all %>%
                  select(age_at_note, log_note_volume, starts_with("note_mix_"))), sparse=TRUE))
meta_n_train <- nrow(meta_train)
meta_x_train <- meta_x[seq_len(meta_n_train), , drop=FALSE]
meta_x_test  <- meta_x[meta_n_train + seq_len(nrow(meta_test)), , drop=FALSE]
meta_train_y <- factor(meta_train$race_4class, levels=race_levels)
meta_test_y  <- factor(meta_test$race_4class, levels=race_levels)
meta_folds <- train_patient_cv$cv_fold[match(meta_train$person_id_conceal,
                                               train_patient_cv$person_id_conceal)]
meta_class_n <- table(meta_train_y)
meta_weights <- as.numeric(nrow(meta_train) /
  (length(race_levels) * meta_class_n[as.character(meta_train_y)]))
meta_model <- cv.glmnet(meta_x_train, meta_train_y, family="multinomial",
  type.measure="class", foldid=meta_folds, weights=meta_weights, parallel=TRUE)
meta_probs_raw <- predict(meta_model, newx=meta_x_test, s="lambda.min", type="response")
meta_probs <- as.matrix(meta_probs_raw[,,1]); colnames(meta_probs) <- race_levels
meta_pp <- tibble(person_id_conceal=meta_test$person_id_conceal,
                  truth=meta_test_y, as.data.frame(meta_probs))
meta_pp$predicted <- get_predicted_class(meta_probs, race_levels)

# Combined text + metadata model: repeat patient-level metadata across that
# patient's notes, then evaluate aggregated predictions on the same test patients.
meta_train_rows <- meta_x_train[match(train_df$person_id_conceal,
  meta_train$person_id_conceal), , drop=FALSE]
meta_test_rows <- meta_x_test[match(test_df$person_id_conceal,
  meta_test$person_id_conceal), , drop=FALSE]
combined_train_x <- cbind(dtm_train_tfidf, meta_train_rows)
combined_test_x <- cbind(dtm_test_tfidf, meta_test_rows)
combined_model <- cv.glmnet(combined_train_x, train_labels, family="multinomial",
  type.measure="class", foldid=cv_foldid, weights=train_note_weights, parallel=TRUE)
combined_raw <- predict(combined_model, newx=combined_test_x, s="lambda.min", type="response")
combined_probs <- as.matrix(combined_raw[,,1]); colnames(combined_probs) <- race_levels
combined_pp <- aggregate_to_patient(combined_probs, test_df, test_labels, race_levels)
rm(dtm_train_tfidf)
gc(verbose=FALSE)
prevalence_probs <- matrix(rep(as.numeric(prop.table(table(train_labels))), each=nrow(meta_test)),
                           nrow=nrow(meta_test), dimnames=list(NULL, race_levels))
baseline_patient_ids <- as.character(meta_test$person_id_conceal)
baseline_truth <- as.character(meta_test$race_4class)
align_patient_probabilities <- function(prob, ids, reference_ids) {
  ix <- match(reference_ids, as.character(ids))
  if (anyNA(ix)) stop("Patient-level predictions do not align across baseline models.")
  as.matrix(prob[ix, , drop=FALSE])
}
baseline_probabilities <- list(
  `Training prevalence`=prevalence_probs,
  `Metadata only`=meta_probs,
  `Text only (LASSO)`=align_patient_probabilities(
    as.matrix(glmnet_pp[, race_levels]), glmnet_pp$person_id_conceal, baseline_patient_ids),
  `Text + metadata`=align_patient_probabilities(
    as.matrix(combined_pp[, race_levels]), combined_pp$person_id_conceal, baseline_patient_ids)
)
if (!identical(as.character(meta_test_y), baseline_truth))
  stop("Metadata test labels do not align with test-patient rows.")
baseline_boot_indices <- make_stratified_bootstrap_indices(
  baseline_truth, race_levels, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED + 1L)
baseline_boot_draws <- lapply(baseline_probabilities, bootstrap_performance_draws,
  truth=baseline_truth, lvls=race_levels, index_list=baseline_boot_indices)
baseline_comparison <- dplyr::bind_rows(lapply(names(baseline_probabilities), function(nm) {
  prob <- baseline_probabilities[[nm]]
  draws <- baseline_boot_draws[[nm]]
  auc_ci <- bootstrap_interval(draws$macro_auc)
  brier_ci <- bootstrap_interval(draws$brier)
  tibble(model=nm,
    macro_auc=calc_macro_auc(prob, baseline_truth, race_levels),
    macro_auc_95ci_low=auc_ci["low"], macro_auc_95ci_high=auc_ci["high"],
    brier=calc_multiclass_brier(prob, baseline_truth, race_levels),
    brier_95ci_low=brier_ci["low"], brier_95ci_high=brier_ci["high"],
    n_test_patients=length(baseline_truth),
    bootstrap_replicates=BOOTSTRAP_REPLICATES,
    bootstrap_method="Outcome-stratified patient bootstrap; paired resamples across models")
}))
write_csv(baseline_comparison, "baseline_model_comparison_95ci.csv")
baseline_delta_draws <- list(
  macro_auc=baseline_boot_draws[["Text + metadata"]]$macro_auc -
    baseline_boot_draws[["Text only (LASSO)"]]$macro_auc,
  brier=baseline_boot_draws[["Text + metadata"]]$brier -
    baseline_boot_draws[["Text only (LASSO)"]]$brier
)
baseline_paired_difference <- tibble(
  comparison="Text + metadata minus text-only LASSO",
  metric=c("macro_auc","brier"),
  estimate=c(
    baseline_comparison$macro_auc[baseline_comparison$model=="Text + metadata"] -
      baseline_comparison$macro_auc[baseline_comparison$model=="Text only (LASSO)"],
    baseline_comparison$brier[baseline_comparison$model=="Text + metadata"] -
      baseline_comparison$brier[baseline_comparison$model=="Text only (LASSO)"]),
  ci95_low=c(bootstrap_interval(baseline_delta_draws$macro_auc)["low"],
             bootstrap_interval(baseline_delta_draws$brier)["low"]),
  ci95_high=c(bootstrap_interval(baseline_delta_draws$macro_auc)["high"],
              bootstrap_interval(baseline_delta_draws$brier)["high"]),
  bootstrap_replicates=BOOTSTRAP_REPLICATES,
  bootstrap_method="Paired outcome-stratified patient bootstrap")
write_csv(baseline_paired_difference,
          "baseline_model_comparison_paired_differences_95ci.csv")
print(baseline_comparison)

# ============================================================
# STEP 15: Bootstrap all metrics
# ============================================================
boot_all_metrics <- function(patient_df, lvls, n_boot=BOOTSTRAP_REPLICATES,
                              boot_indices=NULL) {
  n <- nrow(patient_df)
  if (is.null(boot_indices))
    boot_indices <- make_stratified_bootstrap_indices(
      patient_df$truth, lvls, n_boot, BOOTSTRAP_SEED)
  if (length(boot_indices) != n_boot)
    stop("Bootstrap index bank does not match requested replicate count.")
  boot_workers <- min(nCores, 4L)
  iter_chunks <- split(seq_len(n_boot),
                       ceiling(seq_len(n_boot) / ceiling(n_boot / boot_workers)))
  prob_mat <- as.matrix(patient_df[, lvls, drop=FALSE])
  truth_vec <- as.character(patient_df$truth)
  chunk_results <- future.apply::future_lapply(
    iter_chunks,
    function(iter_chunk, prob_mat, truth_vec, lvls, boot_indices) {
      records <- vector("list", length(iter_chunk))
      for (j in seq_along(iter_chunk)) {
        b <- iter_chunk[j]
        idx <- boot_indices[[b]]
        pb <- prob_mat[idx, , drop=FALSE]
        tv <- truth_vec[idx]
        counts_b <- ovr_counts(get_predicted_class(pb, lvls), tv, lvls)
        auc_b <- calc_auc_ovr(pb, tv, lvls)
        records[[j]] <- dplyr::left_join(counts_b, auc_b, by="class") |>
          dplyr::mutate(
            sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
            ppv=tp/(tp+fp), npv=tn/(tn+fn),
            brier=calc_multiclass_brier(pb, tv, lvls), boot=b)
      }
      dplyr::bind_rows(records)
    },
    prob_mat=prob_mat, truth_vec=truth_vec, lvls=lvls,
    boot_indices=boot_indices, future.seed=FALSE
  )
  dplyr::bind_rows(chunk_results)
}

compute_point_estimates <- function(patient_df, lvls) {
  probs <- as.matrix(patient_df[, lvls, drop=FALSE])
  counts <- ovr_counts(patient_df$predicted, patient_df$truth, lvls)
  aucs <- calc_auc_ovr(probs, patient_df$truth, lvls)
  counts %>% left_join(aucs, by="class") %>%
    mutate(sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
           ppv=tp/(tp+fp), npv=tn/(tn+fn),
           macro_auc_pt=mean(auc, na.rm=TRUE),
           brier_pt=calc_multiclass_brier(probs, patient_df$truth, lvls))
}

summarise_boot <- function(boot_raw, point_df, lvls) {
  per_class_ci <- boot_raw %>% group_by(class) %>%
    summarise(
      auc_lo=quantile(auc,.025,na.rm=TRUE), auc_hi=quantile(auc,.975,na.rm=TRUE),
      sens_lo=quantile(sensitivity,.025,na.rm=TRUE), sens_hi=quantile(sensitivity,.975,na.rm=TRUE),
      spec_lo=quantile(specificity,.025,na.rm=TRUE), spec_hi=quantile(specificity,.975,na.rm=TRUE),
      ppv_lo=quantile(ppv,.025,na.rm=TRUE), ppv_hi=quantile(ppv,.975,na.rm=TRUE),
      npv_lo=quantile(npv,.025,na.rm=TRUE), npv_hi=quantile(npv,.975,na.rm=TRUE),
      n_valid=sum(!is.na(auc)), .groups="drop")
  by_boot <- boot_raw %>% group_by(boot) %>%
    summarise(macro_auc=mean(auc,na.rm=TRUE), brier=first(brier), .groups="drop")
  macro_ci <- bootstrap_interval(by_boot$macro_auc)
  brier_ci <- bootstrap_interval(by_boot$brier)
  final <- point_df %>% select(class,auc,sensitivity,specificity,ppv,npv,macro_auc_pt,brier_pt) %>%
    left_join(per_class_ci, by="class") %>%
    mutate(macro_auc=round(unique(macro_auc_pt),4),
           macro_auc_lo=round(macro_ci["low"],4),
           macro_auc_hi=round(macro_ci["high"],4),
           brier=unique(brier_pt),
           brier_lo=unname(brier_ci["low"]),
           brier_hi=unname(brier_ci["high"]),
           across(c(auc,sensitivity,specificity,ppv,npv),~round(.x,4)),
           across(ends_with("_lo")|ends_with("_hi"),~round(.x,4))) %>%
    select(-macro_auc_pt,-brier_pt)
  list(per_class=final, macro_auc=unique(final$macro_auc),
       macro_ci=c(unique(final$macro_auc_lo),unique(final$macro_auc_hi)),
       brier=unique(final$brier),
       brier_ci=c(unique(final$brier_lo),unique(final$brier_hi)))
}

rm(train_text, test_text)
gc()

options(future.fork.enable = TRUE)
BOOT_WORKERS <- min(nCores, 4L)
plan(multicore, workers = BOOT_WORKERS)
cat(sprintf("Bootstrap parallel workers: %d\n", BOOT_WORKERS))
if (!identical(as.character(glmnet_pp$truth), as.character(logreg_pp$truth)) ||
    !identical(as.character(glmnet_pp$truth), as.character(xgb_pp$truth)))
  stop("Primary-model test-patient order or outcomes differ.")
primary_boot_indices <- make_stratified_bootstrap_indices(
  glmnet_pp$truth, race_levels, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
cat("\nBootstrapping GLMNET (800 shared outcome-stratified patient resamples)...\n")
glmnet_boot_raw <- boot_all_metrics(glmnet_pp, race_levels,
                                    boot_indices=primary_boot_indices)
cat("Bootstrapping LogReg...\n")
logreg_boot_raw <- boot_all_metrics(logreg_pp, race_levels,
                                    boot_indices=primary_boot_indices)
cat("Bootstrapping XGBoost...\n")
xgb_boot_raw <- boot_all_metrics(xgb_pp, race_levels,
                                 boot_indices=primary_boot_indices)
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
              npv, npv_lo, npv_hi,
              brier, brier_lo, brier_hi,
              bootstrap_replicates=BOOTSTRAP_REPLICATES,
              bootstrap_method="Outcome-stratified patient bootstrap")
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
         population_mi_contribution_bits=round(per_race_mi,4),
         pct_of_population_mi=round(100*per_race_mi/total_mi,2),
         contribution_over_population_entropy=round(per_race_mi/H_Y,4),
         contribution_over_population_entropy_pct=round(100*per_race_mi/H_Y,2))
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
  select(model, race, population_mi_contribution_bits, pct_of_population_mi,
         contribution_over_population_entropy,
         contribution_over_population_entropy_pct)

compute_mi_components_raw <- function(truth,predicted,lvls) {
  joint <- table(factor(as.character(truth),levels=lvls),
                 factor(as.character(predicted),levels=lvls))
  p <- joint/sum(joint)
  py <- rowSums(p); phat <- colSums(p)
  h_y <- -sum(py[py>0]*log2(py[py>0]))
  h_yhat <- -sum(phat[phat>0]*log2(phat[phat>0]))
  h_joint <- -sum(p[p>0]*log2(p[p>0]))
  contrib <- numeric(length(lvls))
  for (i in seq_along(lvls)) for (j in seq_along(lvls))
    if (p[i,j]>0 && py[i]>0 && phat[j]>0)
      contrib[i] <- contrib[i] + p[i,j]*log2(p[i,j]/(py[i]*phat[j]))
  mi <- sum(contrib)
  list(global=c(H_Y=h_y,H_Yhat=h_yhat,H_joint=h_joint,
                info_gain_bits=mi,norm_leakage=mi/h_y,
                norm_leakage_pct=100*mi/h_y),
       per_race=tibble(race=lvls,
         population_mi_contribution_bits=contrib,
         pct_of_population_mi=if (mi!=0) 100*contrib/mi else NA_real_,
         contribution_over_population_entropy=contrib/h_y,
         contribution_over_population_entropy_pct=100*contrib/h_y))
}
mi_patient_models <- list(
  GLMNET_LASSO=glmnet_pp, LogReg_Ridge=logreg_pp, XGBoost=xgb_pp)
mi_global_boot_rows <- list()
mi_race_boot_rows <- list()
for (model_name in names(mi_patient_models)) {
  pd <- mi_patient_models[[model_name]]
  if (!identical(as.character(pd$truth),as.character(glmnet_pp$truth)))
    stop("MI model outcomes are not aligned for bootstrap.")
  for (b in seq_along(primary_boot_indices)) {
    ix <- primary_boot_indices[[b]]
    comp <- compute_mi_components_raw(pd$truth[ix],pd$predicted[ix],race_levels)
    mi_global_boot_rows[[length(mi_global_boot_rows)+1L]] <-
      tibble(model=model_name,replicate=b,
             !!!as.list(comp$global))
    mi_race_boot_rows[[length(mi_race_boot_rows)+1L]] <-
      comp$per_race %>% mutate(model=model_name,replicate=b)
  }
}
mi_global_boot <- bind_rows(mi_global_boot_rows)
mi_global_ci <- mi_global_boot %>% group_by(model) %>%
  summarise(
    across(c(H_Y,H_Yhat,H_joint,info_gain_bits,norm_leakage,norm_leakage_pct),
      list(ci95_low=~quantile(.x,.025,na.rm=TRUE,names=FALSE),
           ci95_high=~quantile(.x,.975,na.rm=TRUE,names=FALSE))),
    .groups="drop")
mi_table <- mi_table %>% left_join(mi_global_ci,by="model")
mi_race_boot <- bind_rows(mi_race_boot_rows)
mi_race_ci <- mi_race_boot %>% group_by(model,race) %>%
  summarise(
    across(c(population_mi_contribution_bits,pct_of_population_mi,
             contribution_over_population_entropy,
             contribution_over_population_entropy_pct),
      list(ci95_low=~quantile(.x,.025,na.rm=TRUE,names=FALSE),
           ci95_high=~quantile(.x,.975,na.rm=TRUE,names=FALSE))),
    .groups="drop")
per_race_mi_table <- per_race_mi_table %>%
  left_join(mi_race_ci,by=c("model","race"))
write_csv(mi_table,"shannon_global_mi_95ci.csv")
write_csv(per_race_mi_table,"shannon_per_race_mi_95ci.csv")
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
  auc_postcleaning_ci95_low=c(glmnet_metrics$macro_ci[1],
                              logreg_metrics$macro_ci[1],xgb_metrics$macro_ci[1]),
  auc_postcleaning_ci95_high=c(glmnet_metrics$macro_ci[2],
                               logreg_metrics$macro_ci[2],xgb_metrics$macro_ci[2]),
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
    aucs <- calc_auc_ovr(probs, sub$truth, lvls)
    boot_index <- make_stratified_bootstrap_indices(
      sub$truth,lvls,BOOTSTRAP_REPLICATES,BOOTSTRAP_SEED+300L)
    boot_draws <- bootstrap_performance_draws(probs,sub$truth,lvls,boot_index)
    auc_ci <- bootstrap_interval(boot_draws$macro_auc)
    brier_ci <- bootstrap_interval(boot_draws$brier)
    class_boot <- t(vapply(boot_index,function(ix)
      calc_auc_ovr(probs[ix,,drop=FALSE],sub$truth[ix],lvls)$auc,
      numeric(length(lvls))))
    class_low <- apply(class_boot,2,function(x)
      unname(quantile(x,.025,na.rm=TRUE,names=FALSE)))
    class_high <- apply(class_boot,2,function(x)
      unname(quantile(x,.975,na.rm=TRUE,names=FALSE)))
    class_auc_table <- tibble::as_tibble(c(
      setNames(as.list(aucs$auc),paste0("auc_",lvls)),
      setNames(as.list(class_low),paste0("auc_",lvls,"_ci95_low")),
      setNames(as.list(class_high),paste0("auc_",lvls,"_ci95_high"))))
    tibble(model=model_name,
           stratum=sprintf("Low-util (<=%d notes)",UTIL_THRESHOLD),
           n_patients=nrow(sub),
           macro_auc=calc_macro_auc(probs,sub$truth,lvls),
           macro_auc_ci95_low=auc_ci["low"],macro_auc_ci95_high=auc_ci["high"],
           brier=calc_multiclass_brier(probs,sub$truth,lvls),
           brier_ci95_low=brier_ci["low"],brier_ci95_high=brier_ci["high"],
           bootstrap_replicates=BOOTSTRAP_REPLICATES,
           bootstrap_method="Outcome-stratified patient bootstrap") %>%
      bind_cols(class_auc_table)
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
                   xgb_metrics$macro_auc),
    macro_auc_ci95_low=c(glmnet_metrics$macro_ci[1],
                         logreg_metrics$macro_ci[1],
                         xgb_metrics$macro_ci[1]),
    macro_auc_ci95_high=c(glmnet_metrics$macro_ci[2],
                          logreg_metrics$macro_ci[2],
                          xgb_metrics$macro_ci[2]),
    brier=c(glmnet_metrics$brier,logreg_metrics$brier,xgb_metrics$brier),
    brier_ci95_low=c(glmnet_metrics$brier_ci[1],
                     logreg_metrics$brier_ci[1],xgb_metrics$brier_ci[1]),
    brier_ci95_high=c(glmnet_metrics$brier_ci[2],
                      logreg_metrics$brier_ci[2],xgb_metrics$brier_ci[2]),
    bootstrap_replicates=BOOTSTRAP_REPLICATES
  )
  
  util_patient_models <- list(GLMNET_LASSO=glmnet_pp,
    LogReg_Ridge=logreg_pp,XGBoost=xgb_pp)
  util_difference_rows <- dplyr::bind_rows(lapply(names(util_patient_models),
    function(model_name) {
      patient_df <- util_patient_models[[model_name]]
      order_ix <- match(as.character(glmnet_pp$person_id_conceal),
                        as.character(patient_df$person_id_conceal))
      if (anyNA(order_ix)) stop("Utilization test patients are not aligned.")
      patient_df <- patient_df[order_ix,,drop=FALSE]
      truth <- as.character(patient_df$truth)
      ids <- as.character(patient_df$person_id_conceal)
      probs <- as.matrix(patient_df[,race_levels,drop=FALSE])
      if (!identical(truth,as.character(glmnet_pp$truth)))
        stop("Utilization outcomes are not aligned across models.")
      low_point <- util_results$macro_auc[util_results$model==model_name]
      if (length(low_point)!=1L) return(tibble(model=model_name,
        auc_drop=NA_real_,auc_drop_ci95_low=NA_real_,auc_drop_ci95_high=NA_real_,
        valid_bootstrap_replicates=0L,bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_method="Paired patient bootstrap; low-utilization patients nested within full test sample"))
      diff_draws <- vapply(primary_boot_indices,function(ix) {
        low_ix <- ix[ids[ix] %in% low_util_ids]
        if (length(unique(truth[low_ix]))<length(race_levels)) return(NA_real_)
        calc_macro_auc(probs[ix,,drop=FALSE],truth[ix],race_levels)-
          calc_macro_auc(probs[low_ix,,drop=FALSE],truth[low_ix],race_levels)
      },numeric(1))
      ci <- bootstrap_interval(diff_draws)
      tibble(model=model_name,
        auc_drop=calc_macro_auc(probs,truth,race_levels)-low_point,
        auc_drop_ci95_low=ci["low"],auc_drop_ci95_high=ci["high"],
        valid_bootstrap_replicates=sum(is.finite(diff_draws)),
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_method="Paired patient bootstrap; low-utilization patients nested within full test sample")
    }))
  util_comparison <- bind_rows(full_auc_ref,util_results) %>%
    left_join(util_difference_rows,by="model") %>% arrange(model,stratum)
  cat("\nMacro AUC — Full test set vs. low-utilization stratum:\n")
  print(util_comparison %>% select(model,stratum,n_patients,macro_auc,
    macro_auc_ci95_low,macro_auc_ci95_high,auc_drop,
    auc_drop_ci95_low,auc_drop_ci95_high))
  util_wide <- util_difference_rows %>%
    mutate(concern=case_when(
      is.na(auc_drop) ~ "Difference unavailable for this model",
      auc_drop > 0.05 ~ "AUC drops >0.05 in low-util patients — utilization amplification likely",
      TRUE ~ "AUC stable in low-util stratum"))
  for (i in seq_len(nrow(util_wide)))
    cat(sprintf("  %s: %s\n",util_wide$model[i],util_wide$concern[i]))
  write_csv(util_comparison, "utilization_stratified_auc_95ci.csv")
  write_csv(util_difference_rows, "utilization_auc_difference_95ci.csv")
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

compute_nvs_patient_predictions <- function(note_idx,
                                             glmnet_probs, logreg_probs, xgb_probs,
                                             typed_df, note_labels, lvls) {
  sub_df <- typed_df[note_idx,,drop=FALSE]
  sub_labels <- note_labels[note_idx]
  list(
    GLMNET_LASSO=aggregate_to_patient(
      glmnet_probs[note_idx,,drop=FALSE],sub_df,sub_labels,lvls),
    LogReg_Ridge=aggregate_to_patient(
      logreg_probs[note_idx,,drop=FALSE],sub_df,sub_labels,lvls),
    XGBoost=aggregate_to_patient(
      xgb_probs[note_idx,,drop=FALSE],sub_df,sub_labels,lvls))
}
nvs_1note <- compute_nvs_patient_predictions(test_1note_idx,glmnet_probs,
  logreg_probs,xgb_probs,test_df,test_labels,race_levels)
nvs_5note <- compute_nvs_patient_predictions(test_5note_idx,glmnet_probs,
  logreg_probs,xgb_probs,test_df,test_labels,race_levels)
nvs_all <- list(
  GLMNET_LASSO=glmnet_pp, LogReg_Ridge=logreg_pp, XGBoost=xgb_pp)
note_volume_sets <- list(
  "1_note_per_patient"=nvs_1note,
  "5_notes_per_patient"=nvs_5note,
  "all_notes"=nvs_all)
volume_patient_ids <- as.character(glmnet_pp$person_id_conceal)
volume_truth <- as.character(glmnet_pp$truth)
volume_boot_indices <- make_stratified_bootstrap_indices(
  volume_truth,race_levels,BOOTSTRAP_REPLICATES,BOOTSTRAP_SEED+400L)
volume_rows <- list()
volume_auc_draws <- list()
for (setting in names(note_volume_sets)) {
  for (model_name in names(nvs_all)) {
    patient_df <- note_volume_sets[[setting]][[model_name]]
    oi <- match(volume_patient_ids,as.character(patient_df$person_id_conceal))
    if (anyNA(oi)) stop("Note-volume setting lacks a held-out patient.")
    p_truth <- as.character(patient_df$truth[oi])
    if (!identical(p_truth,volume_truth))
      stop("Note-volume setting has discordant held-out outcomes.")
    prob <- as.matrix(patient_df[oi,race_levels,drop=FALSE])
    draws <- bootstrap_performance_draws(prob,volume_truth,race_levels,
                                         volume_boot_indices)
    auc_ci <- bootstrap_interval(draws$macro_auc)
    brier_ci <- bootstrap_interval(draws$brier)
    key <- paste(setting,model_name,sep="__")
    volume_auc_draws[[key]] <- draws$macro_auc
    volume_rows[[length(volume_rows)+1L]] <- tibble(
      setting=setting,model=model_name,n_patients=length(volume_truth),
      macro_auc=calc_macro_auc(prob,volume_truth,race_levels),
      macro_auc_ci95_low=auc_ci["low"],macro_auc_ci95_high=auc_ci["high"],
      brier=calc_multiclass_brier(prob,volume_truth,race_levels),
      brier_ci95_low=brier_ci["low"],brier_ci95_high=brier_ci["high"],
      bootstrap_replicates=BOOTSTRAP_REPLICATES,
      bootstrap_method="Outcome-stratified patient bootstrap")
  }
}
note_volume_sensitivity <- bind_rows(volume_rows)
delta_rows <- list()
for (model_name in names(nvs_all)) {
  base_key <- paste("1_note_per_patient",model_name,sep="__")
  all_key <- paste("all_notes",model_name,sep="__")
  delta_draws <- volume_auc_draws[[all_key]] - volume_auc_draws[[base_key]]
  point_delta <- note_volume_sensitivity$macro_auc[
    note_volume_sensitivity$setting=="all_notes" &
      note_volume_sensitivity$model==model_name] -
    note_volume_sensitivity$macro_auc[
      note_volume_sensitivity$setting=="1_note_per_patient" &
        note_volume_sensitivity$model==model_name]
  delta_ci <- bootstrap_interval(delta_draws)
  delta_rows[[model_name]] <- tibble(
    setting="all_notes_minus_1_note",model=model_name,n_patients=length(volume_truth),
    macro_auc=point_delta,macro_auc_ci95_low=delta_ci["low"],
    macro_auc_ci95_high=delta_ci["high"],brier=NA_real_,
    brier_ci95_low=NA_real_,brier_ci95_high=NA_real_,
    bootstrap_replicates=BOOTSTRAP_REPLICATES,
    bootstrap_method="Paired outcome-stratified patient bootstrap")
}
note_volume_sensitivity <- bind_rows(note_volume_sensitivity,
                                      bind_rows(delta_rows))
cat("\n── Note Volume Sensitivity Analysis (95% bootstrap CIs) ────────────\n")
print(note_volume_sensitivity,n=Inf)
write_csv(note_volume_sensitivity,"note_volume_sensitivity_95ci.csv")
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
all_note_strata <- note_cat_dist$note_category_20
cat(sprintf("\n  Note categories to screen: %d\n", length(all_note_strata)))
NOTE_STRAT_MIN_NOTES <- 10L
NOTE_STRAT_MIN_PATIENTS_PER_CLASS <- 10L

run_note_stratum_auc <- function(stratum, typed_df, gl_probs, lr_probs, xb_probs,
                                 note_labels, lvls) {
  idx <- which(typed_df$note_category_20 == stratum)
  n_notes <- length(idx)
  empty_row <- tibble(note_category=stratum,n_notes=n_notes,
    n_patients=NA_integer_,n_race_classes=NA_integer_,
    glmnet_macro_auc=NA_real_,glmnet_macro_auc_ci95_low=NA_real_,
    glmnet_macro_auc_ci95_high=NA_real_,logreg_macro_auc=NA_real_,
    logreg_macro_auc_ci95_low=NA_real_,logreg_macro_auc_ci95_high=NA_real_,
    xgb_macro_auc=NA_real_,xgb_macro_auc_ci95_low=NA_real_,
    xgb_macro_auc_ci95_high=NA_real_,bootstrap_replicates=BOOTSTRAP_REPLICATES,
    status=NA_character_)
  if (n_notes < NOTE_STRAT_MIN_NOTES)
    return(empty_row %>% mutate(status=sprintf(
      "skipped: %d notes < %d",n_notes,NOTE_STRAT_MIN_NOTES)))
  sub_df <- typed_df[idx,,drop=FALSE]
  sub_labels <- note_labels[idx]
  pp_gl <- aggregate_to_patient(gl_probs[idx,,drop=FALSE],sub_df,sub_labels,lvls)
  pp_lr <- aggregate_to_patient(lr_probs[idx,,drop=FALSE],sub_df,sub_labels,lvls)
  pp_xb <- aggregate_to_patient(xb_probs[idx,,drop=FALSE],sub_df,sub_labels,lvls)
  n_pts <- nrow(pp_gl)
  race_support <- table(factor(as.character(pp_gl$truth),levels=lvls))
  support_cols <- setNames(as.list(as.integer(race_support)),paste0("n_",lvls))
  support_tibble <- tibble::as_tibble(support_cols)
  n_race_found <- sum(race_support > 0L)
  if (n_pts < NOTE_STRAT_MIN_PATIENTS_PER_CLASS ||
      any(race_support < NOTE_STRAT_MIN_PATIENTS_PER_CLASS))
    return(empty_row %>% mutate(n_patients=n_pts,n_race_classes=n_race_found,
       status=sprintf("skipped: requires >=%d patients in every race class",
                      NOTE_STRAT_MIN_PATIENTS_PER_CLASS)) %>%
       bind_cols(support_tibble))
  align_category_prob <- function(pp) {
    oi <- match(as.character(pp_gl$person_id_conceal),
                as.character(pp$person_id_conceal))
    if (anyNA(oi) ||
        !identical(as.character(pp$truth[oi]),as.character(pp_gl$truth)))
      stop("Category predictions are not aligned for ",stratum)
    as.matrix(pp[oi,lvls,drop=FALSE])
  }
  probs_by_model <- list(
    GLMNET_LASSO=as.matrix(pp_gl[,lvls]),
    LogReg_Ridge=align_category_prob(pp_lr),
    XGBoost=align_category_prob(pp_xb))
  category_boot_indices <- make_stratified_bootstrap_indices(
    pp_gl$truth,lvls,BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED + 500L + match(stratum,all_note_strata))
  vals <- list()
  for (model_name in names(probs_by_model)) {
    pr <- probs_by_model[[model_name]]
    draws <- bootstrap_performance_draws(
      pr,pp_gl$truth,lvls,category_boot_indices)
    ci <- bootstrap_interval(draws$macro_auc)
    vals[[model_name]] <- list(
      point=calc_macro_auc(pr,pp_gl$truth,lvls),
      low=ci["low"],high=ci["high"])
  }
  out <- tibble(note_category=stratum,n_notes=n_notes,n_patients=n_pts,
    n_race_classes=n_race_found,
    glmnet_macro_auc=vals$GLMNET_LASSO$point,
    glmnet_macro_auc_ci95_low=vals$GLMNET_LASSO$low,
    glmnet_macro_auc_ci95_high=vals$GLMNET_LASSO$high,
    logreg_macro_auc=vals$LogReg_Ridge$point,
    logreg_macro_auc_ci95_low=vals$LogReg_Ridge$low,
    logreg_macro_auc_ci95_high=vals$LogReg_Ridge$high,
    xgb_macro_auc=vals$XGBoost$point,
    xgb_macro_auc_ci95_low=vals$XGBoost$low,
    xgb_macro_auc_ci95_high=vals$XGBoost$high,
    bootstrap_replicates=BOOTSTRAP_REPLICATES,status="evaluated")
  bind_cols(out,support_tibble)
}
note_type_results <- purrr::map_dfr(
  all_note_strata,
  ~run_note_stratum_auc(.x,test_df,glmnet_probs,logreg_probs,xgb_probs,
                        test_labels,race_levels)) %>%
  arrange(desc(n_notes))
evaluated <- note_type_results %>% filter(status=="evaluated")
skipped <- note_type_results %>% filter(status!="evaluated")
cat(sprintf("\n  Categories meeting >=%d patients per race: %d of %d; excluded: %d\n",
  NOTE_STRAT_MIN_PATIENTS_PER_CLASS,nrow(evaluated),nrow(note_type_results),nrow(skipped)))
if (nrow(skipped)) print(skipped %>% select(note_category,n_notes,n_patients,
    all_of(paste0("n_",race_levels)),status),n=Inf)
if (nrow(evaluated)) {
  cat("\nCategory macro-AUC ranges (estimates include 800-bootstrap CIs):\n")
  print(evaluated %>% summarise(
    lasso_min=min(glmnet_macro_auc),lasso_max=max(glmnet_macro_auc),
    ridge_min=min(logreg_macro_auc),ridge_max=max(logreg_macro_auc),
    xgb_min=min(xgb_macro_auc),xgb_max=max(xgb_macro_auc)))
  note_auc_plot <- bind_rows(
    evaluated %>% transmute(note_category,model="GLMNET_LASSO",
      macro_auc=glmnet_macro_auc,ci_low=glmnet_macro_auc_ci95_low,
      ci_high=glmnet_macro_auc_ci95_high),
    evaluated %>% transmute(note_category,model="LogReg_Ridge",
      macro_auc=logreg_macro_auc,ci_low=logreg_macro_auc_ci95_low,
      ci_high=logreg_macro_auc_ci95_high),
    evaluated %>% transmute(note_category,model="XGBoost",
      macro_auc=xgb_macro_auc,ci_low=xgb_macro_auc_ci95_low,
      ci_high=xgb_macro_auc_ci95_high))
  note_auc_plot$note_category <- factor(note_auc_plot$note_category,
    levels=evaluated %>% arrange(glmnet_macro_auc) %>% pull(note_category))
  p_note_strat <- ggplot(note_auc_plot,
    aes(x=macro_auc,y=note_category,colour=model,shape=model)) +
    geom_errorbarh(aes(xmin=ci_low,xmax=ci_high),
                   height=.18,position=position_dodge(width=.55)) +
    geom_point(size=2.7,alpha=.85,position=position_dodge(width=.55)) +
    geom_vline(xintercept=.5,linetype="dashed",colour="grey40",linewidth=.4) +
    scale_colour_viridis_d(option="D",begin=.1,end=.85) +
    scale_x_continuous(limits=c(.4,1),breaks=seq(.4,1,.1)) +
    labs(title="Note-Category Macro-AUC by Model",
      subtitle=sprintf("Categories require at least %d test patients in each race class; bars show 95%% CIs",
                       NOTE_STRAT_MIN_PATIENTS_PER_CLASS),
      x="Patient-level macro-AUC (one-versus-rest)",y="Note category",
      colour="Model",shape="Model") + pub_theme +
    theme(axis.text.y=element_text(size=9))
  ggsave("plot_note_type_stratified_auc_95ci.png",p_note_strat,
         width=11,height=7,dpi=300)
}
note_type_stratified_auc <- note_type_results %>% select(
  note_category,n_notes,n_patients,n_race_classes,
  all_of(paste0("n_",race_levels)),
  glmnet_macro_auc,glmnet_macro_auc_ci95_low,glmnet_macro_auc_ci95_high,
  logreg_macro_auc,logreg_macro_auc_ci95_low,logreg_macro_auc_ci95_high,
  xgb_macro_auc,xgb_macro_auc_ci95_low,xgb_macro_auc_ci95_high,
  bootstrap_replicates,status)
write_csv(note_type_stratified_auc,"note_type_stratified_auc_95ci.csv")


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
  glmnet_auc_ci95_low = c(NA_real_,NA_real_,glmnet_metrics$macro_ci[1]),
  glmnet_auc_ci95_high = c(NA_real_,NA_real_,glmnet_metrics$macro_ci[2]),
  logreg_auc = c(NA_real_,NA_real_,logreg_metrics$macro_auc),
  logreg_auc_ci95_low = c(NA_real_,NA_real_,logreg_metrics$macro_ci[1]),
  logreg_auc_ci95_high = c(NA_real_,NA_real_,logreg_metrics$macro_ci[2]),
  xgb_auc = c(PRECLEANING_AUC$XGBoost,NA_real_,xgb_metrics$macro_auc),
  xgb_auc_ci95_low = c(NA_real_,NA_real_,xgb_metrics$macro_ci[1]),
  xgb_auc_ci95_high = c(NA_real_,NA_real_,xgb_metrics$macro_ci[2])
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

# Summarize true refits. The primary 0.1% models are the main models above;
# the 0.5%, 1.0%, and 2.0% models were separately refit from threshold-specific
# vocabulary and training-derived TF-IDF representations at STEP 10.
base_test_ids <- as.character(glmnet_pp$person_id_conceal)
base_test_truth <- as.character(glmnet_pp$truth)
primary_prediction_objects <- list(
  GLMNET_LASSO=list(person_id_conceal=base_test_ids, truth=base_test_truth,
                    prob=as.matrix(glmnet_pp[,race_levels])),
  LogReg_Ridge=list(person_id_conceal=as.character(logreg_pp$person_id_conceal),
                    truth=as.character(logreg_pp$truth),
                    prob=as.matrix(logreg_pp[,race_levels])),
  XGBoost=list(person_id_conceal=as.character(xgb_pp$person_id_conceal),
               truth=as.character(xgb_pp$truth),
               prob=as.matrix(xgb_pp[,race_levels])))
threshold_refit_predictions[["0.001"]] <- list(
  feature_count=length(clean_feature_names), models=primary_prediction_objects)
threshold_refit_boot_indices <- make_stratified_bootstrap_indices(
  base_test_truth, race_levels, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED + 200L)
threshold_grid <- c(LEXICAL_COVERAGE_MIN_RATE, LEXICAL_REFIT_THRESHOLDS)
threshold_model_names <- c("GLMNET_LASSO","LogReg_Ridge","XGBoost")
threshold_rows <- list()
threshold_auc_draws <- list()
threshold_primary_draws <- list()

for (threshold in threshold_grid) {
  threshold_key <- sprintf("%.3f", threshold)
  if (is.null(threshold_refit_predictions[[threshold_key]]))
    stop("Missing threshold refit predictions for ", threshold_key)
  current <- threshold_refit_predictions[[threshold_key]]
  for (model_name in threshold_model_names) {
    pred <- current$models[[model_name]]
    order_index <- match(base_test_ids, pred$person_id_conceal)
    if (anyNA(order_index))
      stop("Threshold predictions do not contain the same held-out patients.")
    aligned_truth <- pred$truth[order_index]
    if (!identical(as.character(aligned_truth), base_test_truth))
      stop("Threshold predictions have discordant held-out race labels.")
    probability <- pred$prob[order_index,,drop=FALSE]
    draws <- bootstrap_performance_draws(
      probability, base_test_truth, race_levels, threshold_refit_boot_indices)
    auc_ci <- bootstrap_interval(draws$macro_auc)
    brier_ci <- bootstrap_interval(draws$brier)
    auc_key <- paste(threshold_key, model_name, sep="__")
    threshold_auc_draws[[auc_key]] <- draws$macro_auc
    if (threshold == LEXICAL_COVERAGE_MIN_RATE)
      threshold_primary_draws[[model_name]] <- draws$macro_auc
    threshold_rows[[length(threshold_rows)+1L]] <- tibble(
      threshold_rate=threshold, threshold_percent=100*threshold,
      model=model_name, n_training_features=current$feature_count,
      n_test_patients=length(base_test_truth),
      macro_auc=calc_macro_auc(probability, base_test_truth, race_levels),
      macro_auc_ci95_low=auc_ci["low"], macro_auc_ci95_high=auc_ci["high"],
      brier=calc_multiclass_brier(probability, base_test_truth, race_levels),
      brier_ci95_low=brier_ci["low"], brier_ci95_high=brier_ci["high"],
      bootstrap_replicates=BOOTSTRAP_REPLICATES,
      bootstrap_method="Outcome-stratified patient bootstrap")
  }
}
threshold_refit_sensitivity <- dplyr::bind_rows(threshold_rows)
delta_summary <- lapply(seq_len(nrow(threshold_refit_sensitivity)),function(i) {
  row <- threshold_refit_sensitivity[i,]
  model_name <- row$model
  base_draw <- threshold_primary_draws[[model_name]]
  current_draw <- threshold_auc_draws[[
    paste(sprintf("%.3f",row$threshold_rate),model_name,sep="__")]]
  base_point <- threshold_refit_sensitivity$macro_auc[
    threshold_refit_sensitivity$threshold_rate==LEXICAL_COVERAGE_MIN_RATE &
      threshold_refit_sensitivity$model==model_name]
  delta_point <- row$macro_auc-base_point
  ci <- if (row$threshold_rate==LEXICAL_COVERAGE_MIN_RATE) c(low=0,high=0) else
    bootstrap_interval(current_draw-base_draw)
  tibble(delta_macro_auc_vs_primary=delta_point,
         delta_ci95_low=ci["low"],delta_ci95_high=ci["high"])
})
threshold_refit_sensitivity <- bind_cols(threshold_refit_sensitivity,
                                         dplyr::bind_rows(delta_summary))
write_csv(threshold_refit_sensitivity, "refit_threshold_sensitivity_95ci.csv")
primary_audit_row <- tibble(
  threshold_rate=LEXICAL_COVERAGE_MIN_RATE,
  threshold_percent=100*LEXICAL_COVERAGE_MIN_RATE,
  n_vocabulary_candidates=NA_integer_,
  n_features_after_patient_coverage=nrow(vocab),
  n_features_after_20000_cap=length(clean_feature_names),
  term_count_min=150L, document_prevalence_max=0.75,
  bootstrap_replicates=BOOTSTRAP_REPLICATES)
threshold_refit_feature_audit <- bind_rows(primary_audit_row,
                                            threshold_refit_feature_audit)
write_csv(threshold_refit_feature_audit, "threshold_refit_vocabulary_audit.csv")
cat("\nTrue threshold-specific refits (all three models, with 800-bootstrap CIs):\n")
print(threshold_refit_sensitivity, n=Inf)

auc_range_by_model <- dplyr::bind_rows(lapply(threshold_model_names, function(model_name) {
  point_auc <- threshold_refit_sensitivity$macro_auc[
    threshold_refit_sensitivity$model == model_name]
  draw_matrix <- do.call(cbind,lapply(threshold_grid,function(threshold) {
    key <- paste(sprintf("%.3f",threshold),model_name,sep="__")
    threshold_auc_draws[[key]]
  }))
  range_draws <- apply(draw_matrix,1,function(x) diff(range(x,na.rm=TRUE)))
  range_ci <- bootstrap_interval(range_draws)
  tibble(model=model_name, auc_range=diff(range(point_auc,na.rm=TRUE)),
    auc_range_ci95_low=range_ci["low"], auc_range_ci95_high=range_ci["high"],
    bootstrap_replicates=BOOTSTRAP_REPLICATES,
    bootstrap_method="Paired outcome-stratified patient bootstrap across thresholds")
}))
write_csv(auc_range_by_model, "threshold_refit_auc_ranges_95ci.csv")

p_threshold_ablation <- threshold_refit_sensitivity %>%
  mutate(threshold_label=factor(sprintf("%.1f%%",threshold_percent),
    levels=sprintf("%.1f%%",100*threshold_grid))) %>%
  ggplot(aes(x=threshold_label,y=macro_auc,colour=model,group=model)) +
  geom_line(linewidth=0.8,position=position_dodge(width=0.15)) +
  geom_point(size=2.5,position=position_dodge(width=0.15)) +
  geom_errorbar(aes(ymin=macro_auc_ci95_low,ymax=macro_auc_ci95_high),
                width=0.12,position=position_dodge(width=0.15)) +
  geom_hline(yintercept=0.5,linetype="dashed",colour="grey40",linewidth=0.4) +
  scale_colour_viridis_d(option="D",begin=0.1,end=0.85) +
  scale_y_continuous(limits=c(0.4,1.0),breaks=seq(0.4,1.0,0.05)) +
  labs(title="Refit Sensitivity to Lexical Patient-Coverage Threshold",
       subtitle="Vocabulary, TF-IDF, and all three models refit at each threshold; bars show 95% CIs",
       x="Training-patient coverage threshold",
       y="Patient-level macro-AUC (one-versus-rest)",colour="Model") + pub_theme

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

ggsave("plot_lexical_threshold_refits_95ci.png", p_threshold_ablation, width=9, height=5, dpi=300)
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
result_model_names <- c("GLMNET_LASSO","LogReg_Ridge","XGBoost")
result_mi_index <- match(result_model_names,mi_table$model)
results_summary <- tibble(
  model            = result_model_names,
  macro_auc        = c(glmnet_metrics$macro_auc,   logreg_metrics$macro_auc,   xgb_metrics$macro_auc),
  macro_ci_lo      = c(glmnet_metrics$macro_ci[1], logreg_metrics$macro_ci[1], xgb_metrics$macro_ci[1]),
  macro_ci_hi      = c(glmnet_metrics$macro_ci[2], logreg_metrics$macro_ci[2], xgb_metrics$macro_ci[2]),
  brier            = c(glmnet_brier,logreg_brier,xgb_brier),
  brier_ci_lo=c(glmnet_metrics$brier_ci[1],logreg_metrics$brier_ci[1],
                xgb_metrics$brier_ci[1]),
  brier_ci_hi=c(glmnet_metrics$brier_ci[2],logreg_metrics$brier_ci[2],
                xgb_metrics$brier_ci[2]),
  H_Y=mi_table$H_Y[result_mi_index],
  H_Y_ci95_low=mi_table$H_Y_ci95_low[result_mi_index],
  H_Y_ci95_high=mi_table$H_Y_ci95_high[result_mi_index],
  H_Yhat=mi_table$H_Yhat[result_mi_index],
  H_Yhat_ci95_low=mi_table$H_Yhat_ci95_low[result_mi_index],
  H_Yhat_ci95_high=mi_table$H_Yhat_ci95_high[result_mi_index],
  H_joint=mi_table$H_joint[result_mi_index],
  H_joint_ci95_low=mi_table$H_joint_ci95_low[result_mi_index],
  H_joint_ci95_high=mi_table$H_joint_ci95_high[result_mi_index],
  info_gain_bits=mi_table$info_gain_bits[result_mi_index],
  info_gain_bits_ci95_low=mi_table$info_gain_bits_ci95_low[result_mi_index],
  info_gain_bits_ci95_high=mi_table$info_gain_bits_ci95_high[result_mi_index],
  norm_leakage=mi_table$norm_leakage[result_mi_index],
  norm_leakage_ci95_low=mi_table$norm_leakage_ci95_low[result_mi_index],
  norm_leakage_ci95_high=mi_table$norm_leakage_ci95_high[result_mi_index],
  norm_leakage_pct=mi_table$norm_leakage_pct[result_mi_index],
  norm_leakage_pct_ci95_low=mi_table$norm_leakage_pct_ci95_low[result_mi_index],
  norm_leakage_pct_ci95_high=mi_table$norm_leakage_pct_ci95_high[result_mi_index]
)
cat("\n── Model Comparison ─────────────────────────────────────────────────\n")
print(results_summary)
per_class_summary <- full_metrics_table %>%
  select(model, class, macro_auc, auc, auc_lo, auc_hi,
         sensitivity, sens_lo, sens_hi, specificity, spec_lo, spec_hi,
         ppv, ppv_lo, ppv_hi, npv, npv_lo, npv_hi,
         brier,brier_lo,brier_hi)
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

# Add patient-bootstrap percentile intervals to calibration coefficients and the LR statistic.
# The same 800 outcome-stratified patient resamples are used for each model.
calibration_boot_indices <- primary_boot_indices
calibration_boot_coef_rows <- list()
calibration_boot_lr_rows <- list()
set.seed(BOOTSTRAP_SEED + 600L)
calibration_fit_specs <- list(GLMNET_LASSO=cal_glmnet,
                              LogReg_Ridge=cal_logreg,
                              XGBoost=cal_xgb)
cal_reference_ids <- as.character(glmnet_pp$person_id_conceal)
for (model_name in names(calibration_fit_specs)) {
  cal_res <- calibration_fit_specs[[model_name]]
  cal_data <- cal_res$cal_data
  if (!identical(as.character(cal_data$person_id_conceal),cal_reference_ids) ||
      !identical(as.character(cal_data$truth),as.character(glmnet_pp$truth)))
    stop("Calibration rows do not align with primary patient bootstrap indices.")
  cal_formula <- as.formula(paste("truth ~",
                                   paste(cal_res$eta_names,collapse=" + ")))
  cat(sprintf("  Bootstrapping calibration coefficients for %s...\n",model_name))
  for (b in seq_along(calibration_boot_indices)) {
    ix <- calibration_boot_indices[[b]]
    boot_data <- cal_data[ix,,drop=FALSE]
    fit_b <- tryCatch(nnet::multinom(cal_formula,data=boot_data,trace=FALSE,
      MaxNWts=10000,maxit=500),error=function(e) NULL)
    if (is.null(fit_b) || !isTRUE(suppressWarnings(as.integer(fit_b$convergence))==0L)) next
    coef_b <- as.matrix(stats::coef(fit_b))
    calibration_boot_coef_rows[[length(calibration_boot_coef_rows)+1L]] <-
      tibble(model=model_name,replicate=b,
        class=rep(rownames(coef_b),each=ncol(coef_b)),
        term=rep(colnames(coef_b),times=nrow(coef_b)),
        estimate=as.vector(t(coef_b)))
    y_n <- table(factor(as.character(boot_data$truth),levels=race_levels))
    y_p <- y_n/sum(y_n)
    ll_null <- sum(y_n[y_n>0]*log(y_p[y_n>0]))
    calibration_boot_lr_rows[[length(calibration_boot_lr_rows)+1L]] <-
      tibble(model=model_name,replicate=b,
        lr_stat=2*(as.numeric(stats::logLik(fit_b))-ll_null))
  }
}
calibration_boot_coef <- dplyr::bind_rows(calibration_boot_coef_rows)
calibration_boot_lr <- dplyr::bind_rows(calibration_boot_lr_rows)
calibration_coef_ci <- calibration_boot_coef %>%
  group_by(model,class,term) %>%
  summarise(ci95_low=quantile(estimate,.025,na.rm=TRUE,names=FALSE),
            ci95_high=quantile(estimate,.975,na.rm=TRUE,names=FALSE),
            valid_bootstrap_replicates=n(),
            bootstrap_replicates=length(calibration_boot_indices),
            .groups="drop")
calibration_lr_ci <- calibration_boot_lr %>%
  group_by(model) %>%
  summarise(ci95_low=quantile(lr_stat,.025,na.rm=TRUE,names=FALSE),
            ci95_high=quantile(lr_stat,.975,na.rm=TRUE,names=FALSE),
            valid_bootstrap_replicates=n(),
            bootstrap_replicates=length(calibration_boot_indices),
            .groups="drop")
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

cal_coef_all <- bind_rows(cal_glmnet$coef_tbl, cal_logreg$coef_tbl, cal_xgb$coef_tbl) %>%
  left_join(calibration_coef_ci,by=c("model","class","term"))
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
) %>% mutate(model=c("GLMNET_LASSO","LogReg_Ridge","XGBoost")) %>%
  left_join(calibration_lr_ci,by="model")
cal_summary_export <- bind_rows(cal_coef_all, lr_rows)
write_csv(cal_summary_export, "multinomial_calibration_summary_95ci.csv")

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
write_csv(results_summary,           "model_comparison_macro_auc_95ci.csv")
write_csv(per_class_summary,         "per_class_auc_breakdown_95ci.csv")
write_csv(full_metrics_table,        "metrics_bootstrapped_95ci.csv")
write_csv(baseline_comparison,       "baseline_model_comparison_95ci.csv")
write_csv(baseline_paired_difference,"baseline_model_comparison_paired_differences_95ci.csv")
write_csv(cal_summary_export,        "multinomial_calibration_summary_95ci.csv")
write_csv(mi_table,                  "shannon_global_mi_95ci.csv")
write_csv(per_race_mi_table,         "shannon_per_race_mi_95ci.csv")
write_csv(diag_compare,              "artifact_cleaning_token_comparison.csv")
write_csv(sensitivity_auc,           "sensitivity_analysis_auc_95ci.csv")
write_csv(note_volume_sensitivity,   "note_volume_sensitivity_95ci.csv")
write_csv(note_category_20_table,    "note_category_distribution_20groups.csv")
write_csv(note_type_stratified_auc,  "note_type_stratified_auc_95ci.csv")
write_csv(threshold_refit_sensitivity, "refit_threshold_sensitivity_95ci.csv")
write_csv(threshold_refit_feature_audit, "threshold_refit_vocabulary_audit.csv")
write_csv(univariate_predictors_by_race, "univariate_predictors_by_harmonized_race_95ci.csv")
write_csv(alpha_patient_freq,        "alpha_token_coverage_rates.csv")
write_csv(spot_results_9b,           "lexical_suppression_spot_check.csv")
write_csv(version_ablation,          "ablation_version_comparison_95ci.csv")
write_csv(shap_export,               "shap_feature_importance.csv")

# Save the primary-threshold objects alongside the alternative-threshold bundles.
primary_threshold_bundle <- list(
  schema_version=1L,
  threshold_rate=LEXICAL_COVERAGE_MIN_RATE,
  threshold_percent=100*LEXICAL_COVERAGE_MIN_RATE,
  vocabulary=vocab,
  vectorizer=vectorizer,
  tfidf_transformer=tfidf_transformer,
  feature_name_map=feature_name_map,
  race_levels=race_levels,
  models=list(GLMNET_LASSO=glmnet_model,
              LogReg_Ridge=logreg_model),
  xgboost_model_json="xgb_model.json",
  age_imputation_value=AGE_FIXED_VALUE,
  fit_settings=list(global_seed=GLOBAL_SEED, cv_folds=CV_FOLDS,
    selection="5-fold patient-grouped CV; lambda.min",
    patient_balanced_note_weights=TRUE,
    xgboost_nrounds=nrounds_xgb,
    xgboost_parameters=xgb_params))
save_rds_atomic(primary_threshold_bundle, "threshold_0.1_percent_model_bundle.rds")

saveRDS(glmnet_model,      "glmnet_model.rds")
saveRDS(logreg_model,      "logreg_model.rds")
xgboost::xgb.save(xgb_model, "xgb_model.json")
saveRDS(tfidf_transformer, "tfidf_transformer.rds")
saveRDS(vectorizer,        "vectorizer.rds")
cat(sprintf("\nAll outputs saved to %s\n", RUN_DIR))
# ============================================================
# STEP 19: Session info
# ============================================================
session <- sessioninfo::session_info()
print(session)
capture.output(print(session), file="session_info.txt")
cat("Session info saved.\n")
cat("\nPipeline v9.0.0 complete.\n")
