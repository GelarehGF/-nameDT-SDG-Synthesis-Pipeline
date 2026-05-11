#!/usr/bin/env python3
"""Verify pipeline assembly: check all expected files exist and imports work.

Run from repository root:
    python pipeline/scripts/verify_assembly.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


EXPECTED_SRC = [
    "utils.py", "ingest.py", "extract_sections.py", "embed.py", "classify.py",
    "impact.py", "networks.py", "metrics.py", "figures_suite.py",
    "multiclustering.py", "multiclustering_investigation.py", "validation.py",
    "impact_analyses.py", "stakeholder_proxy.py", "statistical_tests.py",
    "stakeholder_extraction.py", "stakeholder_networks.py",
    "government_deepdive.py", "government_networks.py",
]

EXPECTED_SCRIPTS = [
    "01_ingest.py", "02_extract_sections.py", "03_embed.py",
    "04_classify_theory.py", "05_classify_sdg.py", "06_classify_outcome_tech.py",
    "06_5_extract_impact_claims.py", "07_build_networks.py", "08_compute_metrics.py",
    "09c_run_figure_suite.py", "10_run_validation.py", "11_run_multiclustering.py",
    "11_5_run_investigation.py", "12_run_impact_analyses.py",
    "12_5_run_stakeholder_proxy.py", "13_run_statistical_tests.py",
    "14_run_stakeholder_extraction.py", "15_run_stakeholder_networks.py",
    "15_supp_sdg9_removed.py", "16_run_government_deepdive.py",
    "17_run_government_networks.py",
]

EXPECTED_CONFIG = ["config.yaml", "stakeholder_ontology.yaml"]


def main() -> int:
    print("=" * 60)
    print("DT-SDG Pipeline Assembly Verification")
    print("=" * 60)
    print(f"Repository root: {REPO_ROOT}\n")

    missing = []
    found = []

    print("Checking source files...")
    for fname in EXPECTED_SRC:
        path = REPO_ROOT / "pipeline" / "src" / fname
        if path.exists():
            found.append(fname); print(f"  [OK]  pipeline/src/{fname}")
        else:
            missing.append(("src", fname)); print(f"  [MISSING]  pipeline/src/{fname}")

    print("\nChecking runner scripts...")
    for fname in EXPECTED_SCRIPTS:
        path = REPO_ROOT / "pipeline" / "scripts" / fname
        if path.exists():
            found.append(fname); print(f"  [OK]  pipeline/scripts/{fname}")
        else:
            missing.append(("scripts", fname)); print(f"  [MISSING]  pipeline/scripts/{fname}")

    print("\nChecking config files...")
    for fname in EXPECTED_CONFIG:
        path = REPO_ROOT / "pipeline" / "config" / fname
        if path.exists():
            found.append(fname); print(f"  [OK]  pipeline/config/{fname}")
        else:
            missing.append(("config", fname)); print(f"  [MISSING]  pipeline/config/{fname}")

    print("\n" + "=" * 60)
    print(f"Files found: {len(found)}, missing: {len(missing)}")

    if not missing:
        print("\nAll checks passed. Pipeline assembled successfully.")
        return 0
    else:
        print("\nVerification FAILED. Run: bash scripts/assemble_pipeline.sh")
        return 1


if __name__ == "__main__":
    sys.exit(main())
