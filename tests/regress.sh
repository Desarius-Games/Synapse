#!/usr/bin/env bash
# CPU checks run inside a mount and network namespace containing only glibc and the release
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:-cpu}
bin="$PWD/build/synapse"
mkdir -p runs
out=$(mktemp -d "$PWD/runs/regress-$device-XXXXXX")
echo "Evidence $out"
if [[ "$device" == cpu ]]; then
    ldd "$bin" > "$out/ldd.txt"
    grep 'libc.so' "$out/ldd.txt"
    if grep -E 'not found|python|libtorch|cuda|libblood' "$out/ldd.txt"; then exit 1; fi
    case ${SYNAPSE_CPU_ISOLATION:-bwrap} in
        bwrap)
            command=(bwrap --unshare-all --die-with-parent --clearenv --setenv PATH /empty
                     --ro-bind /lib/x86_64-linux-gnu/libc.so.6 /lib/x86_64-linux-gnu/libc.so.6
                     --ro-bind /lib64/ld-linux-x86-64.so.2 /lib64/ld-linux-x86-64.so.2
                     --ro-bind "$bin" /synapse --bind "$out" /work --chdir /work /synapse) ;;
        docker)
            # Hosted runners restrict unprivileged user namespaces. Build a local
            # scratch image with the same three files as the Bubblewrap sandbox.
            ctx=$(mktemp -d "$PWD/build/isolation-XXXXXX")
            cp -L "$bin" /lib/x86_64-linux-gnu/libc.so.6 /lib64/ld-linux-x86-64.so.2 "$ctx/"
            image="synapse-cpu-test:${ctx##*/}"
            docker build --quiet --network=none -t "$image" -f - "$ctx" <<'DOCKER'
FROM scratch
COPY libc.so.6 /lib/x86_64-linux-gnu/libc.so.6
COPY ld-linux-x86-64.so.2 /lib64/ld-linux-x86-64.so.2
COPY synapse /synapse
ENTRYPOINT ["/synapse"]
DOCKER
            trap 'docker image rm "$image" >/dev/null' EXIT
            command=(docker run --rm --network=none --read-only --cap-drop=ALL
                     --security-opt=no-new-privileges --user "$(id -u):$(id -g)"
                     --mount "type=bind,source=$out,target=/work" --workdir /work "$image") ;;
        *) echo "Unsupported CPU isolation mode" >&2; exit 2 ;;
    esac
    gcc -std=c17 -Wall -Wextra -Werror -Ibuild examples/step.c -Lbuild -lsynapse -Wl,-rpath,'$ORIGIN' -o build/step
    build/step "$out/client.safetensors"
elif [[ "$device" == cuda ]]; then
    bin="$bin-cuda"
    command=("$bin")
else
    exit 2
fi
cd "$out"
run() { "${command[@]}" "$@"; }
reject() { if run "$@" > unexpected.log 2>&1; then echo "Incorrect acceptance $*" >&2; exit 1; fi; }
run doctor --profile "local-$device"
run selftest --suite analytic --device "$device"
reject train --profile qwen32-5090 --out unsupported --steps 1
reject train --profile "tiny-gpt-$device" --out bad --steps 0
reject train --profile "tiny-gpt-$device" --out bad --steps 5 --steps 1
run train --profile "tiny-gpt-$device" --out "memorize example" --steps 20 --seed 42 --overfit | tee overfit.json
run generate --from "memorize example/latest" --prompt "int tick" --greedy
for model in tiny-gpt tiny-qwen-lora; do
    profile="$model-$device"
    for steps in 1 4 10; do
        run train --profile "$profile" --steps "$steps" --seed 42 --trace --out "$model-$steps"
    done
    run train --profile "$profile" --steps 2 --seed 42 --out "$model-first"
    run resume --from "$model-first/latest" --additional-steps 2 --out "$model-second"
    for what in state.safetensors latest; do cmp "$model-4/$what" "$model-second/$what"; done
    if [[ "$model" == tiny-qwen-lora ]]; then
        cmp "$model-4/adapter/adapter_model.safetensors" "$model-second/adapter/adapter_model.safetensors"
        if [[ "$device" == cpu ]]; then
            run generate --from "$model-first/latest" --adapter "$model-second/adapter" --prompt "int tick" --greedy > loaded.json
            run generate --from "$model-second/latest" --prompt "int tick" --greedy > direct.json
            cmp loaded.json direct.json
        fi
    fi
    run generate --from "$model-second/latest" --prompt "int tick" --greedy > "$model-gen.json"
    run train --profile "$profile" --steps 100 --seed 42 --out "$model-100"
    run train --profile "$profile" --steps 37 --seed 42 --out "$model-37"
    run resume --from "$model-37/latest" --additional-steps 63 --out "$model-63"
    cmp "$model-100/state.safetensors" "$model-63/state.safetensors"
    reject train --profile "$profile" --steps 1 --out "$model-100"
    cp -r "$model-1" "damaged-$model"
    truncate -s 256 "damaged-$model/state.safetensors"
    reject resume --from "damaged-$model/latest" --additional-steps 1 --out bad-state
    cp "$model-1/state.safetensors" "damaged-$model/"
    printf x >> "damaged-$model/batches.json"
    reject resume --from "damaged-$model/latest" --additional-steps 1 --out bad-batch
    cp "$model-1/batches.json" "damaged-$model/"
    truncate -s 50 "damaged-$model/latest"
    reject resume --from "damaged-$model/latest" --additional-steps 1 --out bad-meta
    echo "PASS $profile process restart 2+2, 37+63, corrupted data, archive and manifest"
done
if [[ "$device" == cpu ]]; then
    cmp client.safetensors tiny-gpt-1/state.safetensors
    run train --profile tiny-gpt-cpu --steps 1000 --out endurance
    run verify --suite checkpoint --from endurance/latest
fi
initial=$(sed -E 's/^.*"initial":([^,]+),.*/\1/' overfit.json)
final=$(sed -E 's/^.*"final_same_batch":([^,]+),.*/\1/' overfit.json)
awk -v a="$initial" -v b="$final" 'BEGIN {exit !(b+0<a+0)}'
sha256sum "$bin" tiny-*/state.safetensors > hashes.txt
echo "PASS $device $out"
