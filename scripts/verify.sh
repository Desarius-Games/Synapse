#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:-cpu}
py=${SYNAPSE_REFERENCE_PYTHON:-.tools/reference/bin/python}
bin=build/synapse
if [[ "$device" == cuda ]]; then bin+=-cuda; fi
log=$(mktemp "$PWD/build/check-$device-XXXXXX")
tests/regress.sh "$device" | tee "$log"
dir=$(sed -n '1s/^Evidence //p' "$log")
"$py" bench/adapters/reference.py --binary "$bin" "$dir"/tiny-{gpt,qwen-lora}-{1,4,10}
if [[ "$device" == cpu ]]; then "$py" tests/gradcheck.py "$dir"; fi
