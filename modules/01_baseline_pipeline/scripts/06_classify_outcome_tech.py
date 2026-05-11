"""Module 6 runner: Outcome and Technology Classification (v2 — three modes)."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.classify import classify_outcomes_technologies


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="06_classify_outcome_tech")
    set_seeds(cfg["reproducibility"]["random_seed"])
    dfs_o, dfs_t = classify_outcomes_technologies(cfg, paths)
    ok_o = any(not df.empty for df in dfs_o.values())
    ok_t = any(not df.empty for df in dfs_t.values())
    return 0 if (ok_o and ok_t) else 1


if __name__ == "__main__":
    sys.exit(main())
