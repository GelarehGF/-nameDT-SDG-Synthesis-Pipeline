"""Module 5 runner: SDG Classification (v2 — three modes)."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.classify import classify_sdgs


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="05_classify_sdg")
    set_seeds(cfg["reproducibility"]["random_seed"])
    dfs = classify_sdgs(cfg, paths)
    return 0 if any(not df.empty for df in dfs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
