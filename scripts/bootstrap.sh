#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Expected Linux x86_64" >&2; exit 2; }
pin=0.0.28
digest=6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b
mkdir -p .tools/blood
if [[ ! -f .tools/blood.tar.gz ]]; then
    curl -fsSL --retry 2 -o .tools/blood.tar.gz.part "https://github.com/anomalyco/blood/releases/download/v$pin/blood-$pin-linux-x86_64.tar.gz"
    mv .tools/blood.tar.gz.part .tools/blood.tar.gz
fi
echo "$digest  .tools/blood.tar.gz" | sha256sum -c -
tar -xzf .tools/blood.tar.gz -C .tools/blood
.tools/blood/blood --version | grep -F "blood $pin "
