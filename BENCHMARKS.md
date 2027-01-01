# Reproducing the Synapse benchmarks

Dario Visaggio · Desarius Games S.r.l. · [Software citation](CITATION.cff) · 0.1.0-alpha.2

These are short, single-machine experiments on Ubuntu 24.04 under WSL2, an Intel Core Ultra 9 285K and a GeForce RTX 5090. The second series starts from a separate build and regenerated examples using verified local model files on the same machine. Both series are exploratory. Alpha 2 carries forward the alpha 1 measurements and engine binaries.

## Inspect the data without a GPU

Run `python3 bench/results.py` from the root with Python 3.12. It uses only the standard library. It validates the workload hashes, recorded parity flags, sample counts, positive timings, equal work, response hashes for inference, and the published ratios. To independently check the actual tensors, run the workloads below.

| Workload and reference | Initial ratio | Reproduction | What was timed |
| --- | ---: | ---: | --- |
| [B03](bench/workloads/B03.json) · PyTorch eager | 0.772× | 0.804× | One-thread Tiny GPT training |
| B03 · torch.compile | 0.691× | 0.629× | Same CPU training after compilation |
| [B06](bench/workloads/B06.json) · PyTorch eager with Transformers + PEFT | 2.091× | 1.996× | 0.5B LoRA synchronized updates |
| [B11 short](bench/workloads/B11.json) · PyTorch eager with Transformers + PEFT | 1.355× | 1.662× | 7B generation, one request at a time |

The ratio is Synapse throughput divided by reference throughput. Values above 1 favor Synapse. Each row uses the median **of three paired process ratios**. A ratio of 1.355× means 35.5% higher throughput or about 26.2% less time for equal work. Dividing the two independently reported medians can give a different value. Each pair starts fresh processes and alternates the order. Repeated steps within one process are correlated.

The larger B11 ratio in the second series primarily reflects changes in reference speed. Synapse measured 22.22 and 22.73 generated tokens/s, while the reference measured 16.40 and 13.67. Both 7B runs used the same native binary and adapter hashes. GPU occupancy by other applications was not controlled. Treat the observed spread as a reason to repeat the measurement on your hardware.

[Initial samples](bench/results) · [Reproduction samples](bench/results/reproduction)

## Run a fresh comparison

Use a clean checkout. Install the build dependencies in the [README](README.md). Run the following from the root. The first two commands use the network. Skip setup if Blood and a compatible Python environment are already available.

```bash
bash scripts/bootstrap.sh
bash scripts/setup-reference.sh
bash scripts/benchmark.sh B03 local
```

The Python comparison stack uses PyTorch 2.10.0+cu128, Transformers 4.57.3, PEFT 0.18.0 and bitsandbytes 0.48.2. See [the environment pins](configs/references.txt) and [the NF4 wheel hash](configs/nf4-reference.txt). Use a single visible GPU for the CUDA workloads. Close other GPU applications for timing runs. Use an empty build directory when changing source revision, compiler or GPU target.

```bash
bash scripts/prepare.sh lora --download
bash scripts/benchmark.sh B06 local

bash scripts/prepare.sh 7b --download
bash scripts/benchmark.sh B11
```

The benchmark commands run offline and create new directories under `runs/`. For a quicker functional check, replace `local` with `smoke` for B03 or B06. Smoke results use one process pair and are excluded from the published tables. B11 always runs the short three-pair protocol. Allow several minutes and space for the staged models, Python wheels, checkpoints and traces.

### B03 and B06

Each process takes five warmup updates followed by 20 timed updates on the same trajectory. The unit is supervised target tokens per second. Inspect `report.json`, `environment.json` and the per-process `samples.jsonl` and `parity.json`. B03 also records a scalar Synapse control.

- B03 uses batch 1, FP32 and one CPU thread. Inputs are ready before the timed window. Setup, compilation and serialization are excluded. Compare loss trajectories, final weights and gradients against the reference.
- B06 uses Qwen2.5-Coder-0.5B-Instruct at context 64, batch 1, rank 8 and FP32. The reference uses eager attention, fused AdamW and disabled TF32. Timings include host input transfer, loss readback, backward, optimizer update and device synchronization. The gate checks every loss, final logits, gradients, weights, deltas and optimizer states. Model loading, checkpoint writing and generation are excluded.

### B11 short

The script recreates a four-step FP32 adapter from the included training examples. Both engines use Qwen2.5-Coder-7B-Instruct, double-quantized NF4 weights, FP32 computation, rank 16, context 128, greedy decoding and a KV cache. The interactive 7B example uses mixed precision, so its checkpoint is kept separate.

A temporary instrumented build and the reference emit untimed logits for all 128 generated positions. The check compares all 19,464,192 values under the predeclared limit `0.0005 + 0.0002 × abs(reference)`, validates finite values and argmax IDs, and injects one bad logit to verify rejection. The timed native binary is uninstrumented.

Each process receives five warmups and 24 timed requests. Eight fixed prompts of 50–60 tokens each produce 16 tokens per response. The clock starts on sending the prompt and stops on receipt of the complete JSON response. This includes tokenization, prefill and generation. Every measured response must match the verified text and token IDs. Count generated tokens only. Model loading and tracing are excluded. The initial comparison had one incomplete setup attempt before the three complete pairs. All completed pairs in each series are retained.

Inspect `protocol.json`, `parity.json`, `measurement.log`, the six process JSON files and `summary.json`. The latter reports paired ratios and exploratory bootstrap bounds. At three pairs these bounds are sensitive to individual runs. The driver samples total GPU usage, which includes unrelated processes. The table makes no claim about memory savings.

## Reporting your run

Use the directory printed after `Evidence` as the input below. The exporter checks the local result format and selects numbers and hashes. Review the output before sharing. Raw checkpoints, machine logs and prompts can contain personal or sensitive data.

```bash
python3 bench/results.py --export B06 --from-run runs/B06-EXAMPLE --out my-b06.json
```

A speed ratio is meaningful only after the numerical checks pass. These measurements do not establish model quality, 7B training speed, performance against optimized BF16 stacks or Unsloth, full-job cost, or scaling across devices. Please cite the exact version, hardware and workload when referring to these results.
