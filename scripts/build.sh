#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
export PATH="$root/.tools/blood:$PATH" BLOOD_TOOLCHAIN_AUTO=0 BLOOD_OFFLINE=1
blood --version | grep -F 'blood 0.0.28 '
mkdir -p build
case ${1:-cpu} in
    cpu) blood --frozen build --release --offline -o build/synapse ;;
    lib) blood --frozen build synapse --release --offline --emit cdylib --emit-header build/synapse.h -o build/libsynapse.so ;;
    cuda|cuda-eager|cuda-session)
        # Keep the new executable alongside the pinned revision 3 binary
        output="synapse-$1"
        toolkit=${CUDA_HOME:-/usr/local/cuda-12.8}
        export LIBRARY_PATH="$toolkit/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
        target=$(mktemp -d "$root/build/cuda-XXXXXX")
        trap 'rm -rf -- "$target"' EXIT
        mkdir "$target/src" "$target/vendor"
        cp cuda/package.blood package.lock "$target"
        cp src/*.blood "$target/src/"
        cp cuda/src/*.blood "$target/src/"
        "$toolkit/bin/nvcc" -std=c++17 -arch="${CUDA_ARCH:-sm_120}" -Xcompiler -fPIC -O3 --fmad=false -lib kernels/*.cu -o "$target/vendor/libsynapse_gpu.a"
        cd "$target"
        blood --frozen build --release --offline -o "$root/build/$output"
        ;;
    *) echo "Usage: $0 [cpu|cuda|cuda-eager|cuda-session|lib]" >&2; exit 2 ;;
esac
