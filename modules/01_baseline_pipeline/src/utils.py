"""
Shared utilities for the DT-SDG pipeline.

This module is imported by every script. Centralizing path resolution,
config loading, logging, and random seeding ensures deterministic behavior
across the pipeline.
"""
from __future__ import annotations

import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from loguru import logger


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# This file lives at: <pipeline_root>/src/utils.py
# So pipeline_root is two levels up.
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PIPELINE_ROOT / "configs" / "config.yaml"
ANCHORS_DIR = PIPELINE_ROOT / "configs" / "anchors"


@dataclass(frozen=True)
class Paths:
    """Resolved absolute paths for the project."""

    project_root: Path
    corpus_dir: Path
    outputs_dir: Path
    logs_dir: Path
    pipeline_root: Path

    @classmethod
    def from_config(cls, cfg: dict) -> "Paths":
        root = Path(cfg["paths"]["project_root"]).expanduser().resolve()
        return cls(
            project_root=root,
            corpus_dir=root / cfg["paths"]["corpus_dir"],
            outputs_dir=root / cfg["paths"]["outputs_dir"],
            logs_dir=root / cfg["paths"]["logs_dir"],
            pipeline_root=PIPELINE_ROOT,
        )

    def ensure_output_dirs(self) -> None:
        """Create all required output subdirectories."""
        subdirs = [
            "01_corpus_index",
            "02_extracted_text",
            "03_embeddings",
            "04_theory_classification",
            "05_sdg_classification",
            "06_outcome_tech",
            "07_networks",
            "08_metrics",
            "master",
        ]
        for sd in subdirs:
            (self.outputs_dir / sd).mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config() -> dict[str, Any]:
    """Load the master config.yaml."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Config file not found at {CONFIG_PATH}. "
            f"Verify the pipeline is installed at the expected location."
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_anchors(name: str) -> dict[str, Any]:
    """
    Load an anchor file from configs/anchors/.

    Parameters
    ----------
    name : str
        One of "theories", "sdgs", "outcomes_technologies".
    """
    path = ANCHORS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Anchor file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def setup_logger(paths: Paths, cfg: dict, module_name: str) -> None:
    """
    Configure loguru for a pipeline module.

    Each module gets its own log file in the logs/ directory.
    Console output is also enabled at the configured level.
    """
    logger.remove()  # remove default handler

    level = cfg["logging"]["level"]
    rotation = cfg["logging"]["rotation"]
    retention = cfg["logging"]["retention"]

    # Console handler
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan> - <level>{message}</level>",
    )

    # File handler
    log_file = paths.logs_dir / f"{module_name}.log"
    logger.add(
        log_file,
        level=level,
        rotation=rotation,
        retention=retention,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} | {message}",
        enqueue=True,
    )

    logger.info(f"Logger initialized for module: {module_name}")
    logger.info(f"Log file: {log_file}")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seeds(seed: int = 42) -> None:
    """
    Fix random seeds across all libraries used by the pipeline.

    Call this at the top of every script's main() function.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Torch is optional; only set if installed
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Standardized DataFrame I/O
# ---------------------------------------------------------------------------


def save_dataframe(df, path: Path, also_csv: bool = True) -> None:
    """
    Save a DataFrame to Parquet (canonical) and optionally CSV (human-readable).

    Parquet preserves dtypes and is faster to load.
    CSV is for inspection in Excel or text editors.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    parquet_path = path.with_suffix(".parquet")
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Saved Parquet: {parquet_path} ({len(df)} rows)")

    if also_csv:
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved CSV: {csv_path}")


def load_dataframe(path: Path):
    """Load a DataFrame from Parquet (preferred) or CSV (fallback)."""
    import pandas as pd

    path = Path(path)
    parquet_path = path.with_suffix(".parquet")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"No Parquet or CSV found at {path.with_suffix('')}")
