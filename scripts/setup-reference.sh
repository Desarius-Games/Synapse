#!/usr/bin/env bash
# Explicit network setup of an isolated environment for verification and NF4 conversion.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=.tools/reference
if [[ -e $dest ]]; then
    echo "$dest already exists. Set SYNAPSE_REFERENCE_PYTHON to use another interpreter." >&2
    exit 1
fi
python3 -m venv "$dest"
py=$dest/bin/python
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$py" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128
"$py" -m pip install --only-binary=:all: -r configs/references.txt
"$py" -m pip install --only-binary=:all: --no-deps --require-hashes -r configs/nf4-reference.txt
"$py" -m pip check
