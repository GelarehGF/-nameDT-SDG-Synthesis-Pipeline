"""Module 2 runner: Structured Text Extraction."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.extract_sections import extract_sections


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="02_extract_sections")
    set_seeds(cfg["reproducibility"]["random_seed"])
    df = extract_sections(cfg, paths)
    return 0 if not df.empty else 1


if __name__ == "__main__":
    sys.exit(main())
