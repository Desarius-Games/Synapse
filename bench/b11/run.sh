#!/usr/bin/env bash
# Called by scripts/benchmark.sh after selecting a clean, offline environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONOPTIMIZE
py=${SYNAPSE_REFERENCE_PYTHON:-$PWD/.tools/reference/bin/python}
export SYNAPSE_HOME=${SYNAPSE_HOME:-$PWD/.synapse}
export SYNAPSE_REFERENCE_PYTHON=$py
mkdir -p runs
dest=$(mktemp -d runs/B11-XXXXXX)
echo "Evidence $dest"
cp bench/b11/{prepare.py,reference.py,qwen7_fp32.py,trace.sh,parity.py,measure.py,summarize.py,checked-versions.json} "$dest/"
"$py" - "$dest/checked-versions.json" <<'PY'
from importlib.metadata import version
import json,sys
for name, expected in json.load(open(sys.argv[1])).items():
    assert version(name) == expected, (name, version(name), expected)
PY
python3 scripts/stage-qwen7.py > "$dest/weights.sha256"
checkpoint=$(bash scripts/checkpoint.sh 7b-fp32)
python3 "$dest/prepare.py" "$checkpoint"
sha256sum "$dest/protocol.json" > "$dest/protocol.sha256"
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
bash "$dest/trace.sh" "$work/probe" |& tee "$dest/trace.log"
"$py" -u "$dest/reference.py" trace "$work/probe" > "$dest/hf-check.jsonl" 2> "$dest/hf-check.log"
"$py" "$dest/parity.py" "$work/probe"
mkdir "$dest/traces"
mv "$work/probe/"{native,hf}.f32 "$dest/traces/"
sha256sum "$dest/"*.py "$dest/trace.sh" "$dest/parity.json" > "$dest/measurement.sha256"
python3 -u "$dest/measure.py" |& tee "$dest/measurement.log"
sha256sum --quiet -c "$dest/measurement.sha256"
python3 "$dest/summarize.py"
echo "Verified results in $dest/summary.json"
