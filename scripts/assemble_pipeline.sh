#!/usr/bin/env bash
# DT-SDG Pipeline Assembly Script
#
# Copies all module source files into the integrated pipeline/ directory.
# Run from repository root after `pip install -r requirements.txt`.
#
# Usage:
#   bash scripts/assemble_pipeline.sh
#
# Or for dry-run (show what would be copied without copying):
#   bash scripts/assemble_pipeline.sh --dry-run

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    echo "DRY-RUN MODE: showing what would be copied without copying."
    echo ""
fi

cp_or_show() {
    local src="$1"
    local dst="$2"
    if [[ $DRY_RUN -eq 1 ]]; then
        echo "WOULD COPY: $src -> $dst"
    else
        cp "$src" "$dst"
        echo "  copied: $(basename "$src")"
    fi
}

echo "=================================================="
echo "DT-SDG Pipeline Assembly"
echo "=================================================="
echo ""
echo "Repository root: $REPO_ROOT"
echo ""

# Ensure pipeline directory structure exists
mkdir -p pipeline/src pipeline/scripts pipeline/config

ASSEMBLED_SRC=0
ASSEMBLED_SCRIPTS=0
ASSEMBLED_CONFIG=0

# Iterate through all module directories in order
for mod_dir in modules/01_baseline_pipeline \
               modules/02_bipartite_impact \
               modules/03_validation_triangulation \
               modules/04_clustering \
               modules/05_impact_analysis \
               modules/06_statistical_tests \
               modules/07_stakeholder_extraction \
               modules/08_stakeholder_networks \
               modules/09_government_analysis; do

    if [[ ! -d "$mod_dir" ]]; then
        echo "WARNING: $mod_dir not found, skipping"
        continue
    fi

    echo ""
    echo "[$mod_dir]"

    # Copy source files
    if [[ -d "$mod_dir/src" ]]; then
        for f in "$mod_dir/src"/*.py; do
            if [[ -f "$f" ]]; then
                cp_or_show "$f" "pipeline/src/"
                ((ASSEMBLED_SRC++)) || true
            fi
        done
    fi

    # Copy scripts
    if [[ -d "$mod_dir/scripts" ]]; then
        for f in "$mod_dir/scripts"/*.py; do
            if [[ -f "$f" ]]; then
                cp_or_show "$f" "pipeline/scripts/"
                ((ASSEMBLED_SCRIPTS++)) || true
            fi
        done
    fi

    # Copy config files
    if [[ -d "$mod_dir/config" ]]; then
        for f in "$mod_dir/config"/*.yaml; do
            if [[ -f "$f" ]]; then
                cp_or_show "$f" "pipeline/config/"
                ((ASSEMBLED_CONFIG++)) || true
            fi
        done
    fi
done

echo ""
echo "=================================================="
echo "Assembly summary"
echo "=================================================="
echo "  Source files copied:  $ASSEMBLED_SRC"
echo "  Runner scripts copied: $ASSEMBLED_SCRIPTS"
echo "  Config files copied:   $ASSEMBLED_CONFIG"
echo ""

if [[ $DRY_RUN -eq 0 ]]; then
    echo "Next steps:"
    echo "  1. Place corpus data in data/ (see data/README/DATA_FORMAT.md)"
    echo "  2. Run smoke test: python pipeline/scripts/verify_assembly.py"
    echo "  3. Run pipeline modules in order (see docs/INSTALLATION.md)"
else
    echo "DRY-RUN complete. Re-run without --dry-run to actually copy files."
fi
