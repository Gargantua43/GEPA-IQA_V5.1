#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=run_formal/research_001/.state
P=/root/miniconda3/envs/gepa/bin/python
mkdir -p "$D"
case ${1:-baseline} in
 monitor) exec bash monitor.sh "$D";;
 pause) exec "$P" run_research.py --run-dir "$D" --pause-at-checkpoint;;
 baseline|autonomous|local) ;;
 *) echo 'bash formal.sh baseline|autonomous|local|monitor|pause'; exit 2;;
esac
"$P" -u run_research.py --mode "${1:-baseline}" --run-dir "$D" --device cuda --epochs 30 \
 --max-proposals "${PROPOSALS:-20}" --max-metric-calls 100 --max-repairs "${REPAIRS:-2}" \
 --codex-model gpt-6.2-sol --codex-effort "${EFFORT:-medium}" \
 --max-5h-used-percent 80 --max-weekly-used-percent 85 \
 --session-hours 12 --shutdown-at 18:00 --timezone Asia/Shanghai --shutdown-buffer-minutes 30 \
 --runtime-safety-factor 1.25 --max-experiment-hours 5 --cache-gb "${CACHE_GB:-8}" --resume auto 2>&1 | tee -a "$D/console.log"
