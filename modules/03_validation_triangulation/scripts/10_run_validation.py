"""Module 10 v2 runner: Validation Pipeline (PATCHED).

PATCH NOTES:
  - V1 abstract preview now uses fallback chain (abstract -> intro -> full text)
    achieving 100% coverage on the V1 sample.
  - V3 claim sample now includes all 5 direction classes (null was missing in v1).

Usage:
    python pipeline/scripts/10_run_validation.py --phase=sample
        Generates all sampling templates (Phase 1, run once at start)

    python pipeline/scripts/10_run_validation.py --phase=score
        Scores completed coding (Phase 3, run after human coding done)

    python pipeline/scripts/10_run_validation.py
        Default = sample
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.validation import run_phase1_sampling, run_phase3_scoring


def main() -> int:
    parser = argparse.ArgumentParser(description="DT-SDG validation pipeline v2")
    parser.add_argument(
        "--phase", type=str, default="sample", choices=["sample", "score"],
        help="Phase to run: 'sample' to generate templates, 'score' to compute kappa/Spearman/PR",
    )
    args = parser.parse_args()

    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="10_validation_v2")
    set_seeds(cfg["reproducibility"]["random_seed"])

    if args.phase == "sample":
        run_phase1_sampling(cfg, paths)
    elif args.phase == "score":
        run_phase3_scoring(cfg, paths)

    return 0


if __name__ == "__main__":
    sys.exit(main())
