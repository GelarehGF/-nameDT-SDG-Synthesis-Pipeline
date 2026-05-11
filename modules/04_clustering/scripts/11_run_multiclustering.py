"""Module 11 runner: Multi-Clustering Discovery Analysis.

Usage:
    # Run all 4 strategies (default)
    python pipeline/scripts/11_run_multiclustering.py

    # Run only Strategies A + D (fast)
    python pipeline/scripts/11_run_multiclustering.py --strategies AD

    # Run with BERTopic sub-sample for testing (e.g. 500 papers)
    python pipeline/scripts/11_run_multiclustering.py --bertopic-sample 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.multiclustering import run_module11


def main() -> int:
    parser = argparse.ArgumentParser(description="DT-SDG Module 11: Multi-Clustering Analysis")
    parser.add_argument(
        "--strategies", type=str, default="ABDE",
        help="Strategies to run as a string of letters: A=Louvain, B=Multi-attribute, D=Hierarchical, E=BERTopic. Default: ABDE",
    )
    parser.add_argument(
        "--bertopic-sample", type=int, default=None,
        help="Subsample size for BERTopic (faster but less complete). Default: full corpus",
    )
    args = parser.parse_args()

    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="11_multiclustering")
    set_seeds(cfg["reproducibility"]["random_seed"])

    selected = tuple(args.strategies.upper())
    valid = {"A", "B", "D", "E"}
    if not all(s in valid for s in selected):
        print(f"Error: invalid strategy letters. Use any combination of A, B, D, E. Got: {args.strategies}")
        return 1

    run_module11(cfg, paths, strategies=selected, bertopic_sample=args.bertopic_sample)
    return 0


if __name__ == "__main__":
    sys.exit(main())
