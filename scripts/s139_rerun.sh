#!/usr/bin/env bash
# Section 139 re-run chain (laptop): repair the report cells, rebuild v5-ext / v5-hist, re-run the affected sections.
# Old outputs are kept as output/<name>_pre139.txt. Usage: bash scripts/s139_rerun.sh SITE_MAP_DIR
set -u
cd "$(dirname "$0")/.."
SITE="$1"
PY=.venv/Scripts/python.exe
for f in s125_scorecard_v5 s127_mdt_tune_v5 s133_d45 s134_csu s136_highend_trace s137_highsep s137b_highsep s137_v5ext; do
  [ -f output/$f.txt ] && [ ! -f output/${f}_pre139.txt ] && cp output/$f.txt output/${f}_pre139.txt
done
run() { echo "== $(date -u +%H:%MZ) $*"; "$@" 2>&1 | grep -v -i "warning" | tail -60; }
run $PY -m scripts.s139_repair
run $PY -m scripts.s137_v5ext
run $PY -m scripts.s138_hist build
run $PY -m scripts.s137_highsep run_hist
run $PY -m scripts.s125_scorecard "$SITE"
run $PY -m scripts.s127_mdt_tune
run $PY -m scripts.s133_d45 "$SITE"
run $PY -m scripts.s134_csu
run $PY -m scripts.s136_highend_trace "$SITE"
run $PY -m scripts.s137_highsep run
run $PY -m scripts.s137_highsep run_b
echo "== $(date -u +%H:%MZ) done"
