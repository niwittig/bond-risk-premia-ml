#!/usr/bin/env bash
# One command: download -> build -> tests -> forecast -> evaluate/report.
# Usage: bash run_all.sh          (full specification, as reported)
#        bash run_all.sh --fast   (fast_mode: ~10-30 min on a CPU; writes to results_fast/)
set -euo pipefail
cd "$(dirname "$0")"
FAST=""
if [[ "${1:-}" == "--fast" ]]; then FAST="--fast"; export BRP_FAST_MODE=1; fi
python -m src.data.download
python -m src.data.build
python -m pytest -q
python -m src.pipeline --stages A B C D E F H I $FAST
python -m src.report $FAST
echo "Done. See results${FAST:+_fast}/RESULTS_SUMMARY.md"
