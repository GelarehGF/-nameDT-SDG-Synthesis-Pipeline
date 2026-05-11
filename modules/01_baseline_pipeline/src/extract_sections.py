"""
Module 2 (v3): Structured Text Extraction — V7 PATCHED

This module replicates the section detection logic validated in the
SDG 6-7 paper's V7 PATCHED pipeline.

Key V7 features:
  1. Three termination forms per heading:
        Heading\\n            (block)
        Heading: text...     (inline with colon)
        Heading. text...     (inline with period)
  2. Decimal section numbering: "1.0 Introduction", "3.1. Methodology",
     "1.1.Introduction" (no space)
  3. Roman numeral numbering: "I. INTRODUCTION", "IV. RESULTS"
  4. Compound headings: "Results and Discussion", "RESEARCH METHODOLOGY",
     "Conclusion and recommendations/implications/suggestions"
  5. Positional boundary slicing: find ALL boundaries, sort, slice text
     between consecutive boundaries
  6. Structured-abstract filtering: drop "Findings:", "Conclusion:" sub-labels
     that appear inside the abstract block before the introduction starts
  7. Last-write-wins for duplicate section names (rare but real)

Six-section schema:
   abstract, introduction, methodology, results, discussion, conclusion

Output: outputs/02_extracted_text/df_documents.parquet (and .csv)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm

from .utils import save_dataframe


SECTION_KEYS = ["abstract", "introduction", "methodology", "results", "discussion", "conclusion"]


# ---------------------------------------------------------------------------
# V7 PATCHED Section patterns
# ---------------------------------------------------------------------------
# Termination forms allowed:
#   (1) ":" + space  (inline colon-style heading)
#   (2) "." + space  (inline period-style heading)
#   (3) "\n"          (block heading on its own line)
#
# Numbering allowed (optional prefix):
#   - Decimal:        \d+(\.\d+)*\.?    matches "1", "1.", "1.0", "3.1.", "1.1.1"
#   - Roman numeral:  [IVX]+\.           matches "I.", "IV.", "VIII."
# ---------------------------------------------------------------------------

_NUM_PREFIX = r"(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s*)?"
_TERMINATOR = r"(?:\s*[:\.]\s|\s*\n)"

SECTION_PATTERNS = {
    "abstract": re.compile(
        r"(?:^|\n)\s*abstract" + _TERMINATOR,
        re.IGNORECASE,
    ),
    "introduction": re.compile(
        r"(?:^|\n)\s*" + _NUM_PREFIX +
        r"(?:introduction(?:\s+and\s+literature\s+review)?|background)" + _TERMINATOR,
        re.IGNORECASE,
    ),
    "methodology": re.compile(
        r"(?:^|\n)\s*" + _NUM_PREFIX +
        r"(?:research\s+)?"
        r"(?:method(?:s|ology)?|materials?\s+and\s+methods?|"
        r"research\s+design|research\s+methods?|methodological\s+approach|"
        r"data\s+and\s+method(?:s|ology)?)"
        + _TERMINATOR,
        re.IGNORECASE,
    ),
    "results": re.compile(
        r"(?:^|\n)\s*" + _NUM_PREFIX +
        r"(?:results?(?:\s+and\s+discussion)?|"
        r"findings?(?:\s+and\s+discussion)?|"
        r"empirical\s+results?|"
        r"empirical\s+(?:analysis|findings?)|"
        r"research\s+findings?|"
        r"data\s+analysis)"
        + _TERMINATOR,
        re.IGNORECASE,
    ),
    "discussion": re.compile(
        r"(?:^|\n)\s*" + _NUM_PREFIX +
        r"(?:discussions?(?:\s+and\s+implications?)?|"
        r"analysis|interpretation|"
        r"theoretical\s+(?:discussion|implications?|contributions?)|"
        r"practical\s+implications?|"
        r"general\s+discussion)"
        + _TERMINATOR,
        re.IGNORECASE,
    ),
    "conclusion": re.compile(
        r"(?:^|\n)\s*" + _NUM_PREFIX +
        r"(?:conclusions?"
        r"(?:\s+and\s+(?:recommendations?|implications?|suggestions?|future\s+(?:research|work)))?|"
        r"concluding\s+remarks|"
        r"summary\s+and\s+conclusion(?:s)?)"
        + _TERMINATOR,
        re.IGNORECASE,
    ),
    "references": re.compile(
        r"(?:^|\n)\s*(?:references|bibliography|works\s+cited)\s*\n",
        re.IGNORECASE,
    ),
}


# ---------------------------------------------------------------------------
# V7 boundary-aware section extractor
# ---------------------------------------------------------------------------

def extract_sections_positional(text: str) -> dict[str, str]:
    """
    Apply V7 boundary slicing to a normalized text.

    Boundaries appearing before the introduction are NOT treated as
    section breaks (protects the abstract from structured-abstract
    sub-labels like "Findings:", "Conclusion:" inside the abstract block).

    Last-write-wins: if a section name appears twice, the later real
    occurrence overwrites the earlier (potentially spurious) one
    because we re-assign sections[name] = ... on each iteration.
    """
    # Find all boundaries
    boundaries: list[tuple[int, int, str]] = []
    for name, pat in SECTION_PATTERNS.items():
        for m in pat.finditer(text):
            boundaries.append((m.start(), m.end(), name))
    boundaries.sort()

    # Find the position of the FIRST introduction boundary
    intro_pos = None
    for start, _, name in boundaries:
        if name == "introduction":
            intro_pos = start
            break

    # Filter out structured-abstract sub-labels:
    # Always keep abstract; drop other boundaries that appear before
    # the introduction once abstract has been seen (they are sub-labels).
    if intro_pos is not None:
        filtered = []
        seen_abstract = False
        for start, end, name in boundaries:
            if name == "abstract":
                filtered.append((start, end, name))
                seen_abstract = True
            elif start < intro_pos and seen_abstract:
                continue
            else:
                filtered.append((start, end, name))
        boundaries = filtered

    # Slice text between consecutive boundaries
    sections = {k: "" for k in SECTION_KEYS}
    for i, (start, end, name) in enumerate(boundaries):
        if name == "references":
            continue
        next_start = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        # Last-write-wins: overwrite previous content for this section name
        sections[name] = text[end:next_start].strip()

    return sections


# ---------------------------------------------------------------------------
# Light normalization (preserved from v2)
# ---------------------------------------------------------------------------

_RE_BROKEN_HYPHEN = re.compile(r"(\w+)-\n(\w+)")
_RE_PAGE_NUM = re.compile(r"^\s*\d+\s*$", re.MULTILINE)


def light_normalize(text: str) -> str:
    """
    Repair OCR hyphenation and strip standalone page numbers.

    IMPORTANT: This does NOT lowercase or collapse whitespace yet. We need
    newlines preserved so the V7 patterns can match \\n-terminated headings.
    Lowercasing happens AFTER section extraction.
    """
    if not text:
        return ""
    text = _RE_BROKEN_HYPHEN.sub(r"\1\2", text)
    text = _RE_PAGE_NUM.sub("", text)
    return text


_RE_MULTI_WS = re.compile(r"\s+")


def final_normalize(section_text: str) -> str:
    """Apply final whitespace collapse + lowercase to extracted section text."""
    if not section_text:
        return ""
    text = _RE_MULTI_WS.sub(" ", section_text)
    return text.strip().lower()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def extract_sections(cfg: dict, paths) -> pd.DataFrame:
    """
    Module 2 (v3) entry point.

    Reads raw text files produced by Module 1, applies V7 PATCHED extraction,
    and writes df_documents with 6 sections.
    """
    out_dir = paths.outputs_dir / "02_extracted_text"
    out_dir.mkdir(parents=True, exist_ok=True)

    from .utils import load_dataframe

    corpus_index_path = paths.outputs_dir / "01_corpus_index" / "df_corpus_index"
    df_corpus = load_dataframe(corpus_index_path)
    df_corpus_readable = df_corpus[df_corpus["readable"]].copy()
    logger.info(f"Processing {len(df_corpus_readable)} readable papers (V7 PATCHED extraction)")

    raw_text_dir = paths.outputs_dir / "01_corpus_index" / "raw_text"

    records = []
    for _, row in tqdm(
        df_corpus_readable.iterrows(),
        total=len(df_corpus_readable),
        desc="Extracting (V7)",
    ):
        paper_id = row["paper_id"]
        raw_text_path = raw_text_dir / f"{paper_id}.txt"
        if not raw_text_path.exists():
            logger.warning(f"Raw text missing for {paper_id}; skipping")
            continue

        raw_text = raw_text_path.read_text(encoding="utf-8")
        # Light normalize (preserve newlines for boundary detection)
        normalized = light_normalize(raw_text)

        # Apply V7 boundary-aware extraction
        sections = extract_sections_positional(normalized)

        # Apply final normalize per section (lowercase + collapse whitespace)
        sections_final = {k: final_normalize(v) for k, v in sections.items()}

        # Build full_clean_text from all 6 sections (analytical concatenation)
        analytical_parts = [sections_final[k] for k in SECTION_KEYS if sections_final[k]]
        n_sections = sum(1 for p in analytical_parts if p)

        # Sentinel: if NO sections detected, fall back to full normalized text
        if not analytical_parts:
            full_clean_text = final_normalize(raw_text)
            section_detection_status = "fallback_full_text"
        else:
            full_clean_text = " ".join(analytical_parts)
            section_detection_status = "ok"

        records.append({
            "paper_id": paper_id,
            "abstract": sections_final["abstract"],
            "introduction": sections_final["introduction"],
            "methodology": sections_final["methodology"],
            "results": sections_final["results"],
            "discussion": sections_final["discussion"],
            "conclusion": sections_final["conclusion"],
            "full_clean_text": full_clean_text,
            "n_sections_detected": n_sections,
            "section_detection_status": section_detection_status,
            "clean_word_count": len(full_clean_text.split()),
        })

    df_documents = pd.DataFrame(records)

    # Reporting
    n_ok = (df_documents["section_detection_status"] == "ok").sum()
    n_fallback = (df_documents["section_detection_status"] == "fallback_full_text").sum()
    logger.info(f"Sections detected cleanly: {n_ok}")
    logger.info(f"Fallback to full text:     {n_fallback}")
    logger.info(f"Mean sections per paper:   {df_documents['n_sections_detected'].mean():.2f}")

    # Per-section coverage report
    logger.info("Section coverage (% papers with content > 50 chars):")
    for col in SECTION_KEYS:
        pct = 100 * (df_documents[col].str.len() > 50).mean()
        bar = "#" * int(pct / 2)
        logger.info(f"  {col:14s} {pct:5.1f}%  {bar}")

    save_dataframe(df_documents, out_dir / "df_documents")
    return df_documents
