# Synapse roadmap

The current priority is to establish where Synapse saves time and memory while preserving correct training and inference. These are proposed experiments. Their order can change as new measurements arrive.

## Next experiments

| Priority | Question | What we would publish |
| --- | --- | --- |
| 1. Independent replication | Do the measured GPU gains persist outside the original workstation? | Hardware and software versions, raw numerical samples for each pair, parity results, failed runs and any changes needed to build for another GPU. |
| 2. Longer runs | Does recovery stay reliable beyond short training examples? | Multiple seeds, loss trajectories, restart checks at several steps, peak memory and elapsed time including checkpoint I/O. |
| 3. CPU performance | Where does Tiny GPT lose time against eager and compiled PyTorch? | A breakdown by operation and before/after B03 results with the same thread count and numerical checks. |
| 4. Inference latency | When does faster decoding offset the time spent processing the prompt? | Time to first token, subsequent tokens per second and total latency across prompt and response lengths, with matching token IDs. |

## Work that needs separate validation

- **Mixed precision.** Compare like-for-like compute settings and explain numerical differences before publishing speed ratios against optimized training stacks.
- **Model quality.** Evaluate on held-out examples with a documented scoring procedure. The tiny demo tests memorization and recovery.
- **Multiple GPUs.** Independent jobs can run in separate environments with one GPU visible in each. A distributed training run would need coordinated updates, synchronized recovery and a measured scaling curve. The current engine uses one GPU per process.

## How to help now

Start with the [reproduction guide](BENCHMARKS.md) or [a four-step restart experiment](ARCHITECTURE.md). We welcome [measurements and failed runs](https://github.com/Desarius-Games/Synapse/issues/new?template=measurement.yml), especially on hardware outside the current test environment.

[Current results](RESULTS.md) · [Release history](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
