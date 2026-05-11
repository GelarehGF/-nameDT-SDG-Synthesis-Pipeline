"""Module 3 runner: Per-Section Semantic Embeddings (v2)."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config, set_seeds, setup_logger
from src.embed import embed_corpus_per_section


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    paths.ensure_output_dirs()
    setup_logger(paths, cfg, module_name="03_embed")
    set_seeds(cfg["reproducibility"]["random_seed"])
    section_data, df_meta = embed_corpus_per_section(cfg, paths)
    return 0 if len(df_meta) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
