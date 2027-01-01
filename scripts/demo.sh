#!/usr/bin/env bash
# Offline only. Input text is passed to the executable as data.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() { echo 'Usage: scripts/demo.sh [cpu|cuda|lora|qlora|7b] [--interactive]' >&2; exit 2; }
profile=${1:-cpu}
[[ $# -le 1 || ( $# == 2 && $2 == --interactive ) ]] || usage
if [[ $profile == cpu || $profile == cuda ]]; then
    [[ $# -le 1 ]] || usage
    bin=build/synapse
    target=cpu
    if [[ $profile == cuda ]]; then bin=build/synapse-cuda-session; target=cuda-session; fi
    if [[ ! -x $bin ]]; then
        [[ -x .tools/blood/blood ]] || { echo 'Run bash scripts/bootstrap.sh first or use the Linux release.' >&2; exit 1; }
        bash scripts/build.sh "$target"
    fi
    mkdir -p runs
    dir=$(mktemp -d runs/demo-XXXXXX)
    "$bin" doctor --profile "local-$profile"
    "$bin" train --profile "tiny-gpt-$profile" --steps 100 --seed 42 --overfit --out "$dir/first"
    "$bin" resume --from "$dir/first/latest" --additional-steps 4 --out "$dir/second"
    "$bin" generate --from "$dir/second/latest" --prompt "int tick" --max-new-tokens 30 --greedy
    echo "Checkpoint in $PWD/$dir/second"
    exit 0
fi
case $profile in
    lora) count=20; prompt='Complete this C# function. Return the next tick. Output only the code.' ;;
    qlora|7b) count=48; prompt='Write a C# method with signature static bool Cast(int mana, int cost). Return true if the caster has enough mana to pay the cost, including an exact payment. Output only the method, no markdown.' ;;
    *) usage ;;
esac
path=$(bash scripts/checkpoint.sh "$profile")
echo "Checkpoint $path"
echo "$prompt"
mode=--text
if [[ $# == 2 ]]; then mode=--interactive; fi
exec build/synapse-cuda-session generate --from "$path" --max-new-tokens "$count" --greedy --kv-cache "$mode" --prompt "$prompt"
