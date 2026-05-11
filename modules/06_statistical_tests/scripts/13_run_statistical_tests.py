"""Module 13 runner: Statistical inference on impact findings.

Usage:
    python pipeline/scripts/13_run_statistical_tests.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.statistical_tests import run_module13


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="13_statistical_tests")
    set_seeds(cfg["reproducibility"]["random_seed"])

    run_module13(cfg, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
