"""Module 9c runner: Publication Figures Suite."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.figures_suite import run_figure_suite


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="09c_figure_suite")
    set_seeds(cfg["reproducibility"]["random_seed"])
    run_figure_suite(cfg, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
