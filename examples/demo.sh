#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
dir=$(mktemp -d runs/demo-XXXXXX)
./synapse doctor --profile local-cpu
./synapse train --profile tiny-gpt-cpu --steps 100 --seed 42 --overfit --out "$dir/first"
./synapse resume --from "$dir/first/latest" --additional-steps 4 --out "$dir/second"
./synapse generate --from "$dir/second/latest" --prompt "int tick" --max-new-tokens 30 --greedy
echo "Checkpoint in $PWD/$dir/second"
