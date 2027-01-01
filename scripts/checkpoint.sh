#!/usr/bin/env bash
# Print only the verified checkpoint path on stdout. All progress goes to stderr.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 ]] || { echo "Expected lora, qlora, 7b or 7b-fp32" >&2; exit 2; }
profile=$1
home=${SYNAPSE_HOME:-$PWD/.synapse}
bin=build/synapse-cuda-session
data=fixtures/game-code.jsonl
model=qwen05
config=()
steps=20
case $profile in
    lora)  train=qwen05-lora-cuda; weights=model.safetensors ;;
    qlora) train=qwen05-qlora-cuda; weights=nf4-v1.safetensors
           data=fixtures/game-static.jsonl; config=(--context 128) ;;
    7b|7b-fp32)
        train=qwen7-qlora-cuda; model=qwen7; weights=nf4/parts.json
        steps=4; config=(--context 128)
        if [[ $profile == 7b ]]; then config+=(--bf16); fi ;;
    *) echo "Invalid checkpoint profile" >&2; exit 2 ;;
esac
for file in config.json tokenizer.json "$weights"; do
    if [[ ! -s "$home/$model/$file" ]]; then
        echo "Missing $model/$file. From the source tree, run bash scripts/prepare.sh ${profile%-fp32} --download" >&2
        exit 1
    fi
done
if [[ ! -x $bin ]]; then
    [[ -x .tools/blood/blood ]] || { echo 'Run scripts/bootstrap.sh first or use the CUDA release.' >&2; exit 1; }
    bash scripts/build.sh cuda-session >&2
fi
# Invalidate the cached run whenever the training recipe or binary changes.
key=$( { sha256sum "$bin" "$data" "$0" fixtures/qwen05-batches.json; echo "$profile"; } | sha256sum | cut -d' ' -f1)
base=runs/demos
mkdir -p "$base"
dest="$base/$profile-$key"
exec 9>"$dest.lock"
flock 9
if [[ ! -d $dest ]]; then
    job=$(mktemp -d "$base/work-XXXXXX")
    echo "Preparing $profile from the example data ($steps updates, seed 42)." >&2
    "$bin" train --profile "$train" --data "$data" --seed 42 --steps "$steps" "${config[@]}" --out "$job/model" >&2
    (cd "$job/model" && sha256sum latest state.safetensors batches.json adapter/* > SHA256SUMS)
    mv -T "$job/model" "$dest"
    rmdir "$job"
fi
(cd "$dest" && sha256sum --quiet -c SHA256SUMS) || {
    echo "Demo cache failed validation. Move $dest aside before rebuilding." >&2; exit 1;
}
echo "$dest/latest"
