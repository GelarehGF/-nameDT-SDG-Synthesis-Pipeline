"""Module 12.5 runner: Stakeholder Theory subset analysis.

Usage:
    python pipeline/scripts/12_5_run_stakeholder_proxy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.stakeholder_proxy import run_module12_5


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="12_5_stakeholder_proxy")
    set_seeds(cfg["reproducibility"]["random_seed"])

    run_module12_5(cfg, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
