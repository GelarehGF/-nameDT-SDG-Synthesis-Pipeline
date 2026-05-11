"""
Master pipeline runner: executes Modules 1-8 in sequence.

Each module is invoked as a function, not a subprocess, so failures
abort the pipeline cleanly. Run with:

    python pipeline/scripts/run_all.py

Or skip already-completed modules:

    python pipeline/scripts/run_all.py --skip 1 2 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from loguru import logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DT-SDG pipeline Modules 1-8")
    parser.add_argument(
        "--skip",
        type=int,
        nargs="+",
        default=[],
        help="Module numbers to skip (e.g., --skip 1 2 if already run)",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        default=None,
        help="Only run these modules (e.g., --only 7 8)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="run_all")
    set_seeds(cfg["reproducibility"]["random_seed"])

    # Lazy imports so logger is configured first
    from src.ingest import ingest_corpus
    from src.extract_sections import extract_sections
    from src.embed import embed_corpus_per_section as embed_corpus
    from src.classify import (
        classify_outcomes_technologies,
        classify_sdgs,
        classify_theories,
    )
    from src.networks import build_networks
    from src.metrics import compute_all_metrics

    modules = [
        (1, "Ingestion", lambda: ingest_corpus(cfg, paths)),
        (2, "Section extraction", lambda: extract_sections(cfg, paths)),
        (3, "Embeddings", lambda: embed_corpus(cfg, paths)),
        (4, "Theory classification", lambda: classify_theories(cfg, paths)),
        (5, "SDG classification", lambda: classify_sdgs(cfg, paths)),
        (6, "Outcome+Tech classification", lambda: classify_outcomes_technologies(cfg, paths)),
        (7, "Network construction", lambda: build_networks(cfg, paths)),
        (8, "Structural metrics", lambda: compute_all_metrics(cfg, paths)),
    ]

    skip = set(args.skip)
    only = set(args.only) if args.only else None

    overall_start = time.time()
    for num, name, fn in modules:
        if num in skip:
            logger.info(f"[Module {num}: {name}] SKIPPED")
            continue
        if only is not None and num not in only:
            continue

        logger.info(f"========== Module {num}: {name} ==========")
        t0 = time.time()
        try:
            fn()
        except Exception as e:
            logger.exception(f"Module {num} ({name}) failed: {e}")
            return 1
        dt = time.time() - t0
        logger.info(f"Module {num} completed in {dt:.1f}s")

    total = time.time() - overall_start
    logger.info(f"========== Pipeline complete in {total:.1f}s ==========")
    return 0


if __name__ == "__main__":
    sys.exit(main())
