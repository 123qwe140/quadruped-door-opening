#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
app=IADC-MuJoCo-1.0
python="$PWD/.venv/bin/python"
if [[ "${1:-demo}" == demo || "${1:-demo}" == ui ]]; then
  if [[ "${IADC_GL:-mesa}" == mesa ]]; then
    export LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa
  fi
  if [[ -z "${DISPLAY:-}" ]]; then
    echo "请在 Spark 桌面启动，或使用 DISPLAY=:2 bash run-spark.sh ${1:-demo}" >&2
    exit 1
  fi
fi
case "${1:-demo}" in
 demo) exec "$python" -B "$app/start.py" ;;
 check) exec "$python" -B "$app/start.py" --check ;;
 ui) exec "$python" -B "$app/start.py" --check-ui "$PWD/results/ui" ;;
 all)
   mkdir -p results
   declare -A jobs
   "$python" -B "$app/start.py" --check >results/unit.log 2>&1 & jobs[unit]=$!
   "$python" -B "$app/IADC/check_vision.py" >results/vision.csv 2>results/vision.log & jobs[vision]=$!
   "$python" -B "$app/IADC/check_angles.py" >results/angles.csv 2>results/angles.log & jobs[angles]=$!
   "$python" -B check_bias.py >results/bias.log 2>&1 & jobs[bias]=$!
   rc=0
   for key in unit bias vision angles; do
      if wait "${jobs[$key]}"; then echo "$key OK"; else echo "$key failed"; rc=1; fi
      tail -n 12 "results/$key.log"
   done
   exit "$rc" ;;
 *) echo 'usage: bash run-spark.sh [demo|check|ui|all]' >&2; exit 1 ;;
esac
