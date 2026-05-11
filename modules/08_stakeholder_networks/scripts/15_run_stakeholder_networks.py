"""Module 15 runner: stakeholder network analysis.

Usage:
    python pipeline/scripts/15_run_stakeholder_networks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.stakeholder_networks import run_module15


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="15_stakeholder_networks")
    set_seeds(cfg["reproducibility"]["random_seed"])

    run_module15(cfg, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
