"""
Module 1 runner: Corpus Ingestion.

Run from the project root (or any directory):
    python pipeline/scripts/01_ingest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.ingest import ingest_corpus


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="01_ingest")
    set_seeds(cfg["reproducibility"]["random_seed"])
    df = ingest_corpus(cfg, paths)
    return 0 if not df.empty else 1


if __name__ == "__main__":
    sys.exit(main())
