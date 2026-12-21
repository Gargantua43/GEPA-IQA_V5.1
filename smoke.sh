#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=/root/miniconda3/envs/gepa/bin/python
D=${1:-runs/demo}
"$P" -u run_research.py --mode mock --run-dir "$D" --max-proposals 1
"$P" -u run_research.py --mode mock --run-dir "$D" --max-proposals 2
"$P" - "$D" <<'PY'
import json,sys,pathlib
d=pathlib.Path(sys.argv[1])
h=json.loads((d/'history.json').read_text())
assert len(h)==3 and 'diagnostic' in h[1]['result'] and isinstance(h[2]['result'],list), h[-1]['result']
assert (d/'trial-002/42/oof.svg').exists()
print('PASS: baseline, diagnostic, GEPA resume, new model, reports')
PY
