"""Module 17 runner: government network analyses (ego + tripartite).

Usage:
    python pipeline/scripts/17_run_government_networks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.government_networks import run_module17


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="17_government_networks")
    set_seeds(cfg["reproducibility"]["random_seed"])

    run_module17(cfg, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
