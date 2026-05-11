"""
medspacy_deidentify_cpu.py
==========================
CPU-parallel PERSON name redaction using spaCy en_core_web_lg.

Usage
-----
  python medspacy_deidentify_cpu.py

Install
-------
  pip install spacy pandas
  python -m spacy download en_core_web_lg
"""

import csv
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import spacy

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("deid_cpu.log", mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_PATH  = Path("/N/u/natmaxey/Quartz/temr_Notes_202602141031.csv")
OUTPUT_PATH = Path("/N/u/natmaxey/Quartz/temr_Notes_202602141031_ner_redacted_cpu.csv")

# ── Settings ──────────────────────────────────────────────────────────────────
TEXT_COLUMN     = "multimedia_text_content"
REDACTION_TOKEN = "[NAME_REDACTED]"
CHUNK_SIZE      = 10_000
BATCH_SIZE      = 1024
N_PROCESS       = 8


# ── Model setup ───────────────────────────────────────────────────────────────
def load_nlp():
    try:
        nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer"])
        nlp.max_length = 2_000_000
        log.info("Loaded en_core_web_lg  |  n_process=%d  batch_size=%d",
                 N_PROCESS, BATCH_SIZE)
        return nlp
    except OSError:
        log.error("en_core_web_lg not found. Run: python -m spacy download en_core_web_lg")
        sys.exit(1)


# ── Redaction ─────────────────────────────────────────────────────────────────
def redact_chunk(texts: list, nlp) -> tuple[list, int]:
    idx_map, safe_texts = [], []
    for i, t in enumerate(texts):
        if isinstance(t, str) and t.strip():
            idx_map.append(i)
            safe_texts.append(t)

    result  = list(texts)
    n_found = 0

    if not safe_texts:
        return result, 0

    for list_pos, doc in zip(
        idx_map,
        nlp.pipe(safe_texts, batch_size=BATCH_SIZE, n_process=N_PROCESS),
    ):
        persons = [e for e in doc.ents if e.label_ == "PERSON"]
        n_found += len(persons)
        if not persons:
            continue
        text = texts[list_pos]
        for ent in sorted(persons, key=lambda e: e.start_char, reverse=True):
            text = text[: ent.start_char] + REDACTION_TOKEN + text[ent.end_char :]
        result[list_pos] = text

    return result, n_found


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("Input  : %s", INPUT_PATH)
    log.info("Output : %s", OUTPUT_PATH)

    if not INPUT_PATH.exists():
        log.error("Input file not found: %s", INPUT_PATH)
        sys.exit(1)

    nlp = load_nlp()

    total_rows, total_entities = 0, 0
    write_header = True
    t0 = time.perf_counter()

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as out_fh:
        for chunk_num, chunk in enumerate(
            pd.read_csv(
                INPUT_PATH,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
                on_bad_lines="warn",
                encoding_errors="replace",
            ),
            start=1,
        ):
            if chunk_num == 1 and TEXT_COLUMN not in chunk.columns:
                log.error("Column '%s' not found. Got: %s", TEXT_COLUMN, list(chunk.columns))
                sys.exit(1)

            redacted, n_ents = redact_chunk(chunk[TEXT_COLUMN].tolist(), nlp)
            chunk[TEXT_COLUMN] = redacted
            total_rows     += len(chunk)
            total_entities += n_ents

            chunk.to_csv(out_fh, index=False, header=write_header,
                         quoting=csv.QUOTE_NONNUMERIC)
            write_header = False

            elapsed = time.perf_counter() - t0
            log.info(
                "chunk %5d | rows %9d | entities %7d | %.0f rows/s",
                chunk_num, total_rows, total_entities,
                total_rows / elapsed if elapsed else 0,
            )

    elapsed = time.perf_counter() - t0
    log.info("─" * 55)
    log.info("Total rows      : %d", total_rows)
    log.info("Total entities  : %d", total_entities)
    log.info("Elapsed         : %.1f s  (%.0f rows/s)", elapsed, total_rows / elapsed)
    log.info("Output          : %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
