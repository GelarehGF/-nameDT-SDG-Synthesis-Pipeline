"""Module 6.5 runner: Impact Claim Extraction.

Run after Modules 1-7 are complete (requires df_master_global).

Usage:
    python pipeline/scripts/06_5_extract_impact_claims.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.impact import extract_impact_claims


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="06_5_extract_impact_claims")
    set_seeds(cfg["reproducibility"]["random_seed"])
    results = extract_impact_claims(cfg, paths)
    return 0 if not results.get("claims", None) is None and not results["claims"].empty else 1


if __name__ == "__main__":
    sys.exit(main())
