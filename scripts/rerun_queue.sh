#!/bin/sh
# Sequential reruns after the 2026-10-16 groupby-position fix (memory allows one at a time). Logs: output/<name>_rerun.log
cd "$(dirname "$0")/.."
for f in d45_fixes doctrine_gate; do until grep -qE "VERDICT|Traceback" output/${f}_rerun.log; do sleep 30; done; done
for spec in "d45_base" "d45_slgt" "early_detect score" "impact_gate" "lowimpact_cap" "habit_layer"; do
  set -- $spec; name=$1; shift
  [ -f output/early_detect.txt ] && [ "$name" = early_detect ] && cp output/early_detect.txt output/early_detect_sevbug.txt
  echo "== start $name $(date +%H:%M)" >> output/rerun_queue.log
  V2A_TAG=2run .venv/Scripts/python.exe -u -m scripts.rerun_guarded scripts.$name "$@" > output/${name}_rerun.log 2>&1
  echo "== end $name $(date +%H:%M) exit $?" >> output/rerun_queue.log
done
echo "== QUEUE DONE $(date +%H:%M)" >> output/rerun_queue.log
