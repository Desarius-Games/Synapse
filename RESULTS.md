# Synapse benchmark results

Dario Visaggio · Desarius Games S.r.l. · [0.1.0-alpha.2](CITATION.cff) · 1 January 2027

Two questions matter for a native Transformer engine. Does a specific optimization help on the same inputs? How does the resulting engine compare with a widely used implementation? We ran both kinds of tests on a Core Ultra 9 285K and one RTX 5090 under Ubuntu 24.04 on WSL2. A second series used rebuilt binaries and freshly generated example checkpoints on the same machine.

## Time to finish the same work

Each cell gives the median of three measured totals. For each process, we summed the time for all 20 training steps or 24 generation requests after warmup. The GPU reference was PyTorch eager with Transformers and PEFT. Both engines used the same inputs and FP32 compute. Timings exclude setup, compilation and model loading.

### First series

| Same work, lower time wins | PyTorch | Synapse | Time with Synapse |
| --- | ---: | ---: | ---: |
| GPU · Qwen 0.5B LoRA, 20 training steps | 2.26 s | **1.09 s** | **52% less** |
| GPU · Qwen 7B, 24 replies of 16 tokens | 23.42 s | **17.28 s** | **26% less** |
| CPU · Tiny GPT, 20 steps vs eager | **44.4 ms** | 57.0 ms | 28% more |
| CPU · Tiny GPT, 20 steps vs `torch.compile` | **39.9 ms** | 57.0 ms | 43% more |

### Clean rebuild

| Same work, lower time wins | PyTorch | Synapse | Time with Synapse |
| --- | ---: | ---: | ---: |
| GPU · Qwen 0.5B LoRA, 20 training steps | 2.02 s | **1.05 s** | **48% less** |
| GPU · Qwen 7B, 24 replies of 16 tokens | 28.08 s | **16.89 s** | **40% less** |
| CPU · Tiny GPT, 20 steps vs eager | **47.6 ms** | 58.2 ms | 22% more |
| CPU · Tiny GPT, 20 steps vs `torch.compile` | **36.6 ms** | 58.2 ms | 59% more |

The last column compares the unrounded median times relative to PyTorch. For example, the first 20 LoRA steps saved about 1.17 seconds. Completing the same work in half the time means roughly twice the throughput. The chart below computes throughput ratios within each process pair before taking the median, so those ratios can differ slightly from a conversion of these times.

The 7B reference took 4.66 seconds longer in the second series. Synapse took 0.39 seconds less. Repeat the test before assuming a particular gain on other hardware. [First samples](bench/results) · [Rebuild samples](bench/results/reproduction) · [Protocol](BENCHMARKS.md)

## One change at a time

| Experiment | Conventional path | Alternative | What stayed the same |
| --- | ---: | ---: | --- |
| 7B decode, original | 14.22 tokens/s | **29.86 tokens/s** with KV cache | 199 token IDs across eight answers |
| 7B decode, rebuild | 14.34 tokens/s | **30.17 tokens/s** with KV cache | 199 token IDs across eight answers |
| 0.5B QLoRA training, both runs | 2,689,762,048 bytes | **1,068,655,360 bytes** with activation checkpointing | Final state after four updates |
| 7B QLoRA at 4,096 positions, both runs | Two continuous updates | One update, save, reload, one update | Identical final state |

### Reusing attention keys and values

The original decoder recomputes the growing prefix. With the cache enabled it reuses earlier keys and values. We tested the same greedy prompts on Qwen2.5-Coder-7B-Instruct with a rank-16 adapter, NF4 weights and BF16 projection multiplies. We divided the 191 tokens after the first token of each response by total decode time. The 2.10× result concerns this part of inference. The B11 comparison below includes tokenization and prefill and uses FP32 computation.

**There is a trade-off.** In a separate synthetic test with a 4,018-token prompt, the first token took 1.11 seconds with prefix recomputation and 1.19 seconds with caching. After a short request, repeating the long input took 0.72 and 0.83 seconds respectively. A faster decoder can still take longer to start a response. These are individual observations on a single GPU.

### Trading compute for memory

Activation checkpointing saves block boundaries and recomputes intermediate activations during backward. For rank-8 0.5B QLoRA at context 128 and batch 1, the native allocation fell by **60.27%**. The measurement covers the engine's reserved arena. CUDA context, driver, library workspaces and other processes are outside it. This experiment establishes the allocation change and checks state equality. It does not measure total VRAM savings or a training speedup.

### Testing recovery

The 7B test uses a synthetic repetitive fixture at context 4,096 and rank 16. The native training arena was 23.19 GiB. We verified a 1 + 1 restart against the state from two continuous updates. The trial is a short test of capacity and recovery. Long-run stability, generalization and validation quality remain unmeasured.

[Original observations](bench/results/modes.json) · [Rebuild observations](bench/results/reproduction/modes.json) · [Long-prompt timings](bench/results/prefill.json)

## Synapse vs PyTorch

![Paired throughput relative to the reference. Both CPU comparisons favor PyTorch. The two GPU comparisons favor Synapse for these specific profiles.](bench/results/comparison.svg)

| Reference and unit | Synapse, original → rebuild | Reference, original → rebuild |
| --- | ---: | ---: |
| Tiny GPT, PyTorch eager, supervised tokens/s | 14,304 → 14,012 | 18,350 → 17,118 |
| Tiny GPT, torch.compile, supervised tokens/s | 14,304 → 14,012 | 20,417 → 22,279 |
| 0.5B LoRA, PyTorch with Transformers + PEFT, supervised tokens/s | 248.47 → 256.01 | 119.53 → 133.43 |
| 7B generation, PyTorch with Transformers + PEFT, generated tokens/s | 22.22 → 22.73 | 16.40 → 13.67 |

Each plotted point is a median of three paired throughput ratios. The table shows medians per engine. CPU performance is a clear area for improvement, especially against torch.compile. The GPU results compare specific eager FP32 workloads. The larger ratio in the second 7B series came mostly from a slower reference. Neither series is a general ranking of inference servers or optimized training frameworks.

A separate 7B mixed-precision training comparison with standard BF16 Transformers and Unsloth did not meet the numerical tolerances. We report no speed ratio for those configurations. A discrepancy alone cannot identify a bug in another framework.

## Repeat the checks

Run the first two commands using Python 3.12 without a GPU. For live runs, first follow [the preparation guide](README.md) for the corresponding model. Use a single visible GPU. The 4,096-position experiment needs substantial free device memory and disk space.

```bash
python3 bench/modes.py
python3 bench/plot.py --check

# Requires the 0.5B QLoRA base
python3 bench/modes.py --run memory

# Requires the 7B NF4 base
python3 bench/modes.py --run cache
python3 bench/modes.py --run restart
```

[External benchmark protocol](BENCHMARKS.md) · [Share an independent measurement](https://github.com/Desarius-Games/Synapse/issues/new?template=measurement.yml)

## Where independent GPU time helps

Our GPU budget is limited. The published runs come from one RTX 5090, with short, sequential trials. Useful contributions include independent repetitions, longer runs, multiple seeds and measurements on other compatible hardware. Please report failures and out-of-memory cases too. A single slower or faster observation is useful when the conditions are clear.

The engine currently runs one GPU per process. For replication on a larger cluster, use separate jobs with one device visible to both CUDA and the monitoring tools. The current benchmark scripts assume GPU 0 and a single visible device. Assigning several GPUs to one job will not distribute the model or synchronize gradients. Distributed training and scaling efficiency are future work.
