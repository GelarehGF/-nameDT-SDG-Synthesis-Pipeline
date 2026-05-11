"""Module 11.5 runner: Multi-Clustering Investigation & Visualization.

Usage:
    python pipeline/scripts/11_5_run_investigation.py
        Runs all 3 investigations in order (hierarchical -> louvain -> visualization)

    python pipeline/scripts/11_5_run_investigation.py --skip hierarchical
    python pipeline/scripts/11_5_run_investigation.py --only visualization
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.multiclustering_investigation import run_module11_5


def main() -> int:
    parser = argparse.ArgumentParser(description="DT-SDG Module 11.5: Investigation & Visualization")
    parser.add_argument(
        "--only", type=str, default=None,
        help="Run only one investigation: 'hierarchical', 'louvain_sensitivity', or 'visualization'",
    )
    parser.add_argument(
        "--skip", type=str, default=None,
        help="Skip one investigation (same names as --only)",
    )
    args = parser.parse_args()

    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="11_5_investigation")
    set_seeds(cfg["reproducibility"]["random_seed"])

    all_investigations = ("hierarchical", "louvain_sensitivity", "visualization")

    if args.only:
        if args.only not in all_investigations:
            print(f"Error: --only must be one of {all_investigations}")
            return 1
        investigations = (args.only,)
    elif args.skip:
        if args.skip not in all_investigations:
            print(f"Error: --skip must be one of {all_investigations}")
            return 1
        investigations = tuple(i for i in all_investigations if i != args.skip)
    else:
        investigations = all_investigations

    run_module11_5(cfg, paths, investigations=investigations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
