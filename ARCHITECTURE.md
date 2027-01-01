# How Synapse runs a Transformer

Synapse uses a graph of tensor operations to describe a decoder. Blood constructs the graph, controls training and writes checkpoints. The CPU implementation evaluates the graph directly. The CUDA implementation plans device memory and dispatches operations through a native interface.

```mermaid
flowchart TD
    inputs["Token IDs and labels"] --> model["Decoder graph in Blood"]
    model --> cpu["CPU operators"]
    model --> plan["CUDA memory plan"]
    plan --> gpu["CUDA kernels and cuBLASLt"]
    cpu --> step["Loss, backward pass and AdamW update"]
    gpu --> step
    step --> save["Checkpoint on disk"]
    save --> resume["Resume at the next batch"]
    save --> generate["Generate text"]
```

## Follow one training step

Run the [CPU demo](scripts/demo.sh) with `bash scripts/demo.sh cpu` after [setup](README.md). The demo repeats one example. For a changing batch sequence, use the four-step experiment below.

1. [The command parser](src/cli.blood) selects a profile and a seed. [The model builder](src/model.blood) assembles the decoder from parameter and operator nodes. Tiny GPT trains its base weights. The Qwen LoRA path keeps the base frozen and trains small pairs of matrices on selected projections.
2. [The example builder](src/data.blood) shifts labels by one token. A label of `-100` excludes a position from the loss. [The CPU loop](src/training.blood) selects the next batch using the completed step count modulo the number of batches.
3. [The graph executor](src/graph.blood) evaluates the nodes in order. The backward pass visits them in reverse and accumulates gradients when several branches use the same tensor. AdamW updates trainable parameters and their first and second moments.
4. [The checkpoint writer](src/checkpoint.blood) writes `state.safetensors`, reads it back to verify its checksum, then publishes `latest` atomically. This final file contains the manifest and its checksum. Keep it together with the state and `batches.json`. A pretrained run also needs its matching base model.

## Verify recovery in four steps

After building the CPU CLI with `bash scripts/build.sh`, run this from the repository root in Bash. The two paths use the same seed, data and executable. Each output directory is new.

```bash
set -e
mkdir -p runs
out=$(mktemp -d runs/restart-XXXXXX)
build/synapse train --profile tiny-gpt-cpu --steps 4 --seed 42 --out "$out/full"
build/synapse train --profile tiny-gpt-cpu --steps 2 --seed 42 --out "$out/first"
build/synapse resume --from "$out/first/latest" --additional-steps 2 --out "$out/resumed"
cmp "$out/full/state.safetensors" "$out/resumed/state.safetensors"
cmp "$out/full/latest" "$out/resumed/latest"
echo "The state and manifest match after four steps."
```

The comparison covers model state and optimizer history. The [regression suite](tests/regress.sh) also checks 37 + 63 updates against 100 continuous updates and verifies rejection of damaged files. These checks cover fixed profiles. Changing the hardware, compute precision or execution order can change floating-point results.

## What changes on a GPU?

| Component | Responsibility |
| --- | --- |
| [CUDA entry point](cuda/src/main.blood) | Select the training or generation path, load data and schedule the work on a single GPU. |
| [Device execution](cuda/src/device.blood) | Assign tensor offsets in a reserved memory arena, execute the graph and replay layers when activation checkpointing is enabled. |
| [CUDA kernels](kernels/device.cu) | Perform device operations and call cuBLASLt for matrix multiplication. Driver and library allocations sit outside the arena. |
| [0.5B loader](cuda/src/qwen05.blood) and [7B loader](cuda/src/qwen7.blood) | Check model data and set up frozen base weights for the selected profile. The 7B path reads NF4 weights in parts. |
| [Tokenizer](cuda/src/tokenizer.blood) and [generation loop](cuda/src/inference.blood) | Encode a prompt, process the prefix and decode tokens. The KV cache reuses attention keys and values within one response. |

Two forms of checkpointing serve different purposes. **Activation checkpointing** recomputes part of a forward pass during backpropagation to save device memory. **Saving a checkpoint** writes persistent state so a later process can resume. See the [measurements](RESULTS.md) for the separate tests.

The CUDA demo keeps the model loaded for interactive use. Each new line starts an independent request. The 7B demo can use BF16 projection multiplies. The [B11 comparison](BENCHMARKS.md) uses FP32 compute on both engines and a separate adapter.

## Calling the CPU engine from C

Run `bash scripts/build.sh lib` to produce `build/libsynapse.so` and `build/synapse.h`. The [C example](examples/step.c) demonstrates the [thread-affine handle API](src/abi.blood). Keep each handle on its creating thread.

| Call | Contract |
| --- | --- |
| `synapse_v1_open` | Select profile 0 for Tiny GPT or 1 for Tiny Qwen LoRA. Zero indicates failure. |
| `synapse_v1_step` | Perform one training update and write the loss to the caller's output argument. Success returns zero. |
| `synapse_v1_snapshot` | Query the required byte count with a zero-length buffer. Allocate that many bytes and call again to copy the tensor archive. The CLI writes the other files required for restart separately. |
| `synapse_v1_close` | Release the handle. Further steps using the closed handle fail. |

Check `blood_last_trap_code()` as well as each return value. The C interface covers the two small CPU profiles. CUDA uses a separate internal interface. Native code runs with the caller's privileges. See [SECURITY.md](SECURITY.md) before exchanging checkpoints or embedding the library.

[Research questions](RESEARCH.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)
