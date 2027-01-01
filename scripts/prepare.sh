#!/usr/bin/env bash
# Stage a pinned public base separately from generation and training.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() { echo "Usage: scripts/prepare.sh {lora|qlora|7b} [--download]" >&2; exit 2; }
[[ $# == 1 || ( $# == 2 && $2 == --download ) ]] || usage
profile=$1
export SYNAPSE_HOME=${SYNAPSE_HOME:-$PWD/.synapse}
py=${SYNAPSE_REFERENCE_PYTHON:-$PWD/.tools/reference/bin/python}
unset PYTHONOPTIMIZE
case $profile in
    lora|qlora)
        if [[ $# == 2 ]]; then
            bash scripts/stage-qwen05.sh
        else
            # Reuse the SHA256 pins without invoking a downloader.
            while read -r _ name hash; do
                echo "$hash  $SYNAPSE_HOME/qwen05/$name"
            done < <(grep '^fetch ' scripts/stage-qwen05.sh) | sha256sum -c -
        fi
        if [[ $profile == lora ]]; then exit 0; fi
        convert=scripts/stage-nf4.py ;;
    7b)
        python3 scripts/stage-qwen7.py "${@:2}"
        convert=scripts/convert-qwen7.py ;;
    *) usage ;;
esac
[[ -x $py ]] || { echo "Install the pinned reference environment as described in README.md first." >&2; exit 1; }
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
"$py" "$convert"
