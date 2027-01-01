#!/usr/bin/env bash
# Explicit network-only staging. No remote code, pickle or mutable references
set -euo pipefail
cd "$(dirname "$0")/.."
rev=ea3f2471cf1b1f0db85067f1ef93848e38e88c25
url="https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/$rev"
folder="${SYNAPSE_HOME:-$PWD/.synapse}/qwen05"
mkdir -p "$folder"
[[ $(df -Pk "$folder" | awk 'END{print $4}') -gt 2200000 ]] || { echo "Insufficient staging space" >&2; exit 1; }
fetch() {
    local file=$1 digest=$2
    if [[ -f "$folder/$file" ]]; then
        echo "$digest  $folder/$file" | sha256sum -c -
        return
    fi
    curl -fsSL --retry 2 --max-time 300 --proto '=https' "$url/$file" -o "$folder/$file.part"
    echo "$digest  $folder/$file.part" | sha256sum -c -
    mv "$folder/$file.part" "$folder/$file"
}
fetch LICENSE 832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e
fetch config.json b1e58593cd31852f7da5c2fc31ddf6135b9c066c0fd9177a4bbe95717083adff
fetch tokenizer.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539
fetch tokenizer_config.json 959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4
fetch generation_config.json fdaccbcb02f3e1e7914ccb0f69ebe899071ffd27cf825166d823163e156870f2
fetch model.safetensors f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44
