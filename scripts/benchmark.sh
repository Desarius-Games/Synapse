#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
usage() { echo 'Usage: scripts/benchmark.sh {B03|B06} [smoke|local] or scripts/benchmark.sh B11' >&2; exit 2; }
[[ $# == 1 || $# == 2 ]] || usage
suite=${2-local}
[[ $suite == smoke || $suite == local ]] || usage
case $1 in
    B03) target=cpu; binary=build/synapse; engines=synapse,torch-eager,torch-compile,synapse-scalar ;;
    B06) target=cuda; binary=build/synapse-cuda; engines=synapse,hf-peft ;;
    B11) [[ $# == 1 ]] || usage; target=cuda-session; binary=build/synapse-cuda-session ;;
    *) usage ;;
esac
export SYNAPSE_REFERENCE_PYTHON=${SYNAPSE_REFERENCE_PYTHON:-$PWD/.tools/reference/bin/python}
[[ -x $SYNAPSE_REFERENCE_PYTHON ]] || { echo 'Prepare the reference Python environment first. See BENCHMARKS.md.' >&2; exit 1; }
unset PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 == B06 ]]; then bash scripts/prepare.sh lora; fi
if [[ ! -x $binary ]]; then bash scripts/build.sh "$target"; fi
if [[ $1 == B11 ]]; then exec bash bench/b11/run.sh; fi
if [[ $1 == B03 && "$PWD:$SYNAPSE_REFERENCE_PYTHON" == *[[:space:]]* ]]; then
    # Inductor 2.10 splits compiler flags containing spaces. Use short paths for
    # the virtual environment and compiler cache, retaining the real run folder.
    work=$(mktemp -d /tmp/synapse-b03-XXXXXX)
    trap 'rm -r -- "$work"' EXIT
    mkdir -p runs "$work/bench"
    cp bench/run.py "$work/bench/"
    ln -s "$PWD"/{configs,build,runs} "$work/"
    ln -s "$PWD"/bench/{adapters,workloads} "$work/bench/"
    pybin=$(cd "$(dirname "$SYNAPSE_REFERENCE_PYTHON")" && pwd)
    ln -s "$(dirname "$pybin")" "$work/env"
    "$work/env/bin/$(basename "$SYNAPSE_REFERENCE_PYTHON")" "$work/bench/run.py" --workload B03 --suite "$suite" --engines "$engines" |
        sed -u "s#^Evidence $work/runs/#Evidence runs/#"
    exit 0
fi
exec "$SYNAPSE_REFERENCE_PYTHON" bench/run.py --workload "$1" --suite "$suite" --engines "$engines"
