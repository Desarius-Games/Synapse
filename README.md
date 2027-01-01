# Desarius.Synapse

A native engine for training, resuming and running autoregressive Transformers, written in **Blood and CUDA**.

Created by [Dario Visaggio](https://github.com/Desarius) at Desarius Games S.r.l. · [Apache 2.0](LICENSE) · [Cite this software](CITATION.cff)

**[0.1.0-alpha.1](https://github.com/Desarius-Games/Synapse/releases/tag/v0.1.0-alpha.1)** · Experimental · [Results and trade-offs](RESULTS.md) · [Reproduce the benchmarks](BENCHMARKS.md)

| [Download Windows x64](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.1/Desarius.Synapse-0.1.0-alpha.1-windows-x64.zip) | [Download Linux x64](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.1/Desarius.Synapse-0.1.0-alpha.1-linux-x64.tar.gz) | [Download CUDA sm_120](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.1/Desarius.Synapse-0.1.0-alpha.1-cuda-sm120.tar.gz) |
| --- | --- | --- |
| Double-click `demo.cmd` | Run `./demo.sh` | Run `bash scripts/demo.sh cuda` |

All three demos run offline without external weights. [Requirements](RELEASE.md) · [SHA-256 checksums](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.1/SHA256SUMS)

Synapse runs the forward pass, backpropagation, AdamW, checkpointing and generation in a native executable. The CPU example needs no external model. The largest configuration tested so far is QLoRA on Qwen2.5-Coder-7B-Instruct at a context of 4,096 on a single RTX 5090. That was a two-update capacity and restart check on synthetic data.

## Try a checkpoint in five minutes

Extract the entire archive into a writable directory and run the command above. Both CPU examples target x86-64-v3.

From a source checkout on Ubuntu 24.04 x86-64 with Bash, curl, tar and Clang 18, run

```bash
bash scripts/bootstrap.sh
bash scripts/demo.sh cpu
```

The first command downloads and verifies [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28). The second builds the CLI on first use, trains a tiny GPT on a single example for 100 steps, exits, resumes for four more updates and completes `int tick`. Look for step 104 and this continuation in the output.

```csharp
(int t) { return t + 1; }
```

This is a memorization and restart test. Each invocation gets a fresh directory under `runs/`. For a stronger check, `tests/regress.sh cpu` compares the actual state bytes after 100 continuous updates and after a 37 + 63 restart. Build the library first using the instructions below.

## What runs today

| Path | Example | Scope |
| --- | --- | --- |
| CPU | Tiny GPT and Tiny Qwen LoRA | FP32, deterministic restart checks, shared library with a C ABI |
| CUDA | Tiny GPT and Tiny Qwen LoRA | Small training and restart examples without external weights |
| CUDA | Qwen2.5-Coder 0.5B | FP32 LoRA or NF4 QLoRA, PEFT adapter export |
| CUDA | Qwen2.5-Coder 7B | NF4 QLoRA, optional BF16 projection multiplies, KV-cached generation |

The runtime has no Python dependency. The optional NF4 conversion and comparisons against PyTorch use a separate Python environment. Model quality, larger models, multi-GPU scaling and production reliability remain open questions.

## Reproduce a Qwen demo

The tested GPU environment is Ubuntu 24.04 on WSL2, an RTX 5090, CUDA 12.8 with cuBLASLt, ICU 74 and PCRE2-8. Install the ICU and PCRE2 development headers for compilation. The default compiler path is `/usr/local/cuda-12.8/bin/nvcc` and the target is `sm_120`. From the source tree, bootstrap Blood once and choose one row.

| Profile | Online preparation | Offline demo |
| --- | --- | --- |
| 0.5B LoRA | `bash scripts/prepare.sh lora --download` | `bash scripts/demo.sh lora` |
| 0.5B QLoRA | `bash scripts/prepare.sh qlora --download` | `bash scripts/demo.sh qlora` |
| 7B QLoRA | `bash scripts/prepare.sh 7b --download` | `bash scripts/demo.sh 7b` |

For either QLoRA profile **first run** `bash scripts/setup-reference.sh` with Python 3.12 and venv support. It installs the pinned comparison and conversion packages under `.tools/reference` (about 7.3 GiB installed on the test machine, plus temporary downloads). You can instead set `SYNAPSE_REFERENCE_PYTHON` to an existing compatible interpreter. Plain LoRA skips this step.

- Downloads are opt-in. The scripts verify the pinned model revision and digests. Allow roughly 1 GB for the 0.5B base, or 15.3 GB for the 7B base plus at least 7 GiB for its NF4 conversion. Reserve additional space for Python, checkpoints and runs.
- The model cache defaults to `.synapse/`. Set `SYNAPSE_HOME` to an absolute directory to share the cache between checkouts. Running the preparation command without `--download` uses existing files only.
- The first demo builds the session executable if needed and creates an example adapter from the included fixtures. Subsequent runs validate the cached checkpoint. Use `--interactive` for independent requests, `/base` and `/lora` to switch modes, and an empty line to exit. Demo contexts are 64 tokens for LoRA and 128 for QLoRA, including the prompt template.
- On Windows, run GPU setup inside Ubuntu WSL2 and use `Demo.cmd 7b`, `Demo.cmd qlora` or `Demo.cmd lora` in the same source tree. The launchers display generated code without executing it.

## Measure the engine

![Synapse relative throughput against PyTorch and Transformers with PEFT on two short series](bench/results/comparison.svg)

In a separate comparison within Synapse, KV caching raised 7B decode speed from 14.22 to 29.86 tokens/s with all 199 generated tokens preserved. Activation checkpointing reduced the native allocation by 60.27% on the 0.5B QLoRA fixture. [Read the measurements and limitations](RESULTS.md).

```bash
python3 bench/results.py
```

This checks the published numerical summaries, sample counts, checksums and paired speed ratios with just Python 3.12. Each column below is the median of three paired process ratios on the same machine. Values above 1 favor Synapse.

| Short FP32 workload | Reference | Original | Clean rebuild |
| --- | --- | ---: | ---: |
| Tiny GPT, one CPU thread | PyTorch with torch.compile | 0.691× | 0.629× |
| 0.5B LoRA, synchronized training steps | Transformers + PEFT, eager | 2.091× | 1.996× |
| 7B NF4, 16-token responses with KV cache | Transformers + PEFT, eager | 1.355× | 1.662× |

These are exploratory results. The 7B reference slowed down in the second series while Synapse stayed near 22–23 generated tokens/s. The timings exclude loading. See [BENCHMARKS.md](BENCHMARKS.md) for all comparisons, precision settings, numerical checks and reproduction commands.

## Help reproduce the results

Our GPU time is limited to short trials on a single RTX 5090. Longer runs and independent measurements on other compatible GPUs would help. Synapse currently uses one GPU per process. Multi-GPU training is future work. For independent replicas, isolate one device per environment, including the monitoring tools.

[Share a result or a failed run](https://github.com/Desarius-Games/Synapse/issues/new?template=measurement.yml). Please include hardware, software versions and all pairs. Keep private prompts, credentials, weights and raw logs off the issue tracker.

## Build and test

After bootstrapping Blood, use the commands below from the project root. The CPU regression suite requires GCC and Bubblewrap with user namespaces enabled.

```bash
.tools/blood/blood --frozen test --release
bash scripts/build.sh
bash scripts/build.sh lib
bash tests/regress.sh cpu
```

The C client in [examples/step.c](examples/step.c) uses the generated header and `libsynapse.so`. For the same restart demo on CUDA without downloading Qwen, run `bash scripts/demo.sh cuda`. To test the GPU training profiles, run

```bash
bash scripts/build.sh cuda
bash tests/regress.sh cuda
```

For native Windows builds use a Visual Studio x64 development environment, Windows SDK and Clang with LLD. Set `BLOOD_CC` to the full path of `clang.exe` if needed. Run `scripts\windows.ps1 -Bootstrap -Test` where local PowerShell scripts are permitted, then `Demo.cmd`. The prebuilt Windows demo requires the Visual C++ x64 runtime.

## Data, licensing and citation

The included fixtures are small original examples. Checkpoints include reversible token data. Keep runs, prompts and model files private. Model weights and adapters are excluded from the releases. Consult the license in the downloaded model directory for its terms.

Copyright 2026–2027 Desarius Games S.r.l. Synapse is distributed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [Blood third-party notices](licenses/blood/THIRD-PARTY-NOTICES.md). If you publish results, please cite [Dario Visaggio, Desarius.Synapse](CITATION.cff) and include the version, workload, hardware and precision.
