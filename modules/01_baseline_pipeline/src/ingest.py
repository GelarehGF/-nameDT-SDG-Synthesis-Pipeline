"""
Module 1: Corpus Ingestion

Recursively scans the corpus directory, identifies readable PDF/DOCX files,
extracts raw text and metadata, and builds df_corpus_index.

Outputs:
    outputs/01_corpus_index/df_corpus_index.parquet (and .csv)
    outputs/01_corpus_index/raw_text/<paper_id>.txt    (one file per paper)
    outputs/01_corpus_index/parsing_errors.csv

Robust to:
    - Corrupted PDFs (caught and logged)
    - Encrypted PDFs (caught and logged)
    - Empty or near-empty documents (flagged in min_word_count check)
    - Filename collisions (paper_id is hash-based)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import pandas as pd
from loguru import logger
from tqdm import tqdm


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def discover_files(corpus_dir: Path, allowed_extensions: list[str], recursive: bool) -> list[Path]:
    """
    Discover all readable corpus files. Returns a sorted list for deterministic ordering.
    """
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    extensions_lower = {ext.lower() for ext in allowed_extensions}
    pattern = "**/*" if recursive else "*"

    files = []
    for p in corpus_dir.glob(pattern):
        if p.is_file() and p.suffix.lower() in extensions_lower:
            files.append(p)

    files.sort()  # deterministic
    logger.info(f"Discovered {len(files)} candidate files in {corpus_dir}")
    return files


# ---------------------------------------------------------------------------
# Paper ID generation
# ---------------------------------------------------------------------------


def make_paper_id(filepath: Path, corpus_dir: Path) -> str:
    """
    Generate a stable, collision-resistant paper_id from the relative filepath.

    Uses a 12-character hex hash for compactness while remaining unique
    across 3,102 documents (collision probability ~ 10^-15).
    """
    relative = filepath.relative_to(corpus_dir).as_posix()
    h = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:12]
    return f"P{h}"


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------


def extract_pdf_text(filepath: Path) -> tuple[str, str | None]:
    """
    Extract text from a PDF.

    Returns
    -------
    (text, error)
        text: extracted text (empty string on failure)
        error: None if successful, else error message string
    """
    # Try pdfplumber first (better for academic PDFs with columns)
    try:
        import pdfplumber

        with pdfplumber.open(filepath) as pdf:
            pages = []
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
            text = "\n".join(pages)
            if text.strip():
                return text, None
    except Exception as e:
        logger.debug(f"pdfplumber failed for {filepath.name}: {e}")

    # Fallback to PyMuPDF (faster, sometimes recovers from pdfplumber failures)
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(filepath)
        pages = [page.get_text() for page in doc]
        doc.close()
        text = "\n".join(pages)
        if text.strip():
            return text, None
        return "", "Both extractors returned empty text"
    except Exception as e:
        return "", f"PDF extraction failed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# DOCX extraction
# ---------------------------------------------------------------------------


def extract_docx_text(filepath: Path) -> tuple[str, str | None]:
    """Extract text from a DOCX file."""
    try:
        from docx import Document

        doc = Document(filepath)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also include text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text)
        text = "\n".join(paragraphs)
        if text.strip():
            return text, None
        return "", "DOCX returned empty text"
    except Exception as e:
        return "", f"DOCX extraction failed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def extract_text(filepath: Path) -> tuple[str, str | None]:
    """Route to the appropriate extractor based on file extension."""
    ext = filepath.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_text(filepath)
    if ext == ".docx":
        return extract_docx_text(filepath)
    return "", f"Unsupported extension: {ext}"


# ---------------------------------------------------------------------------
# Main ingestion routine
# ---------------------------------------------------------------------------


def ingest_corpus(cfg: dict, paths) -> pd.DataFrame:
    """
    Run Module 1 end-to-end.

    Returns the corpus index DataFrame and writes outputs to disk.
    """
    ingest_cfg = cfg["ingestion"]
    out_dir = paths.outputs_dir / "01_corpus_index"
    raw_text_dir = out_dir / "raw_text"
    raw_text_dir.mkdir(parents=True, exist_ok=True)

    files = discover_files(
        corpus_dir=paths.corpus_dir,
        allowed_extensions=ingest_cfg["allowed_extensions"],
        recursive=ingest_cfg["recursive"],
    )

    if not files:
        logger.warning(f"No files found in {paths.corpus_dir}. Nothing to ingest.")
        return pd.DataFrame()

    records = []
    parsing_errors = []

    for filepath in tqdm(files, desc="Ingesting", unit="file"):
        paper_id = make_paper_id(filepath, paths.corpus_dir)
        relative_path = filepath.relative_to(paths.corpus_dir).as_posix()

        text, error = extract_text(filepath)
        word_count = len(text.split()) if text else 0
        char_count = len(text)

        # Quality flags
        readable = error is None and word_count >= ingest_cfg["min_word_count"]
        if word_count > ingest_cfg["max_word_count"]:
            quality_note = "outlier_long"
        elif word_count < ingest_cfg["min_word_count"]:
            quality_note = "below_min_wc"
        else:
            quality_note = "ok"

        # Save raw text for downstream modules
        if text:
            raw_text_path = raw_text_dir / f"{paper_id}.txt"
            raw_text_path.write_text(text, encoding="utf-8")

        records.append(
            {
                "paper_id": paper_id,
                "filename": filepath.name,
                "filepath": relative_path,
                "extension": filepath.suffix.lower(),
                "readable": readable,
                "word_count": word_count,
                "char_count": char_count,
                "parsing_status": "ok" if error is None else "error",
                "quality_note": quality_note,
            }
        )

        if error:
            parsing_errors.append(
                {
                    "paper_id": paper_id,
                    "filepath": relative_path,
                    "error": error,
                }
            )

    df_corpus_index = pd.DataFrame(records)
    df_errors = pd.DataFrame(parsing_errors)

    # Summary statistics
    n_total = len(df_corpus_index)
    n_readable = df_corpus_index["readable"].sum()
    n_errors = (df_corpus_index["parsing_status"] == "error").sum()
    n_below_min = (df_corpus_index["quality_note"] == "below_min_wc").sum()
    n_outliers = (df_corpus_index["quality_note"] == "outlier_long").sum()

    logger.info(f"Total files scanned:    {n_total}")
    logger.info(f"Readable papers:        {n_readable}")
    logger.info(f"Parsing errors:         {n_errors}")
    logger.info(f"Below min word count:   {n_below_min}")
    logger.info(f"Outlier long documents: {n_outliers}")

    # Save outputs
    from .utils import save_dataframe

    save_dataframe(df_corpus_index, out_dir / "df_corpus_index")
    if not df_errors.empty:
        df_errors.to_csv(out_dir / "parsing_errors.csv", index=False)
        logger.warning(f"Wrote parsing errors to {out_dir / 'parsing_errors.csv'}")

    return df_corpus_index
