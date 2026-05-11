"""Module 7 runner: Network Construction."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.networks import build_networks


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="07_build_networks")
    set_seeds(cfg["reproducibility"]["random_seed"])
    result = build_networks(cfg, paths)
    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(main())
