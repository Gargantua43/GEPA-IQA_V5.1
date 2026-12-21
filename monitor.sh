#!/bin/bash
set -eu
cd "$(dirname "$0")"
D=${1:-runs/real_demo}
date
for file in "$D"/console.log "$D"/base/training.log "$D"/trial-*/training.log "$D"/trial-*/repair-*/training.log; do
    if test -f "$file"; then echo "--- $file"; tail -4 "$file"; fi
done
if test -f "$D/research_state.json"; then head -10 "$D/research_state.json"; fi
if test -f "$D/pending.json"; then echo "Pending"; grep -E '"(id|plan|hypothesis|prediction)"' "$D/pending.json"; fi
