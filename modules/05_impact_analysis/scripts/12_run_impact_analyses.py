"""Module 12 runner: DT Impact on SDGs analysis suite.

Usage:
    python pipeline/scripts/12_run_impact_analyses.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.impact_analyses import run_module12


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="12_impact_analyses")
    set_seeds(cfg["reproducibility"]["random_seed"])

    run_module12(cfg, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
