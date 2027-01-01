# Research questions

Synapse is an open-source research project by [Dario Visaggio](https://github.com/Desarius) at Desarius Games S.r.l., Italy. We study how a native Transformer engine can reduce the time and memory needed for training and generation while preserving the numerical behavior of a reference implementation.

The unit of comparison is a specific workload. A faster update is useful only if it performs the same work and passes the correctness checks. Model quality, convergence on unseen data and operational reliability require separate experiments.

## What evidence would support each claim?

| Question | Check | Evidence so far |
| --- | --- | --- |
| Can a run survive a process restart? | Compare the final state of an uninterrupted run with one resumed from disk. | The [CPU and CUDA regression tests](tests/regress.sh) exercise two tiny profiles. The [7B test](bench/results/modes.json) checks two updates at context 4,096 against a 1 + 1 restart. |
| Is a training step faster at comparable precision? | Fix the batch trajectory and optimizer settings. Check the losses, gradients and updated parameters before comparing synchronized timings. | [B06](bench/workloads/B06.json) favors Synapse on 0.5B LoRA. [B03](bench/workloads/B03.json) favors eager and compiled PyTorch on one CPU thread. |
| Does generation produce the same output? | Compare logits against a declared tolerance, then require identical token IDs and text in the timed requests. | [B11](bench/workloads/B11.json) checked eight prompts, 16 generated tokens each, including a negative control that introduced a bad logit. |
| What does an optimization cost? | Change one setting in Synapse and hold the inputs fixed. Check state or token equality. | [Internal comparisons](RESULTS.md) show less reserved memory with activation checkpointing and faster decoding with a KV cache. The long-prompt test recorded a slower first token with caching. |

## Interpreting a result

The [first series](bench/results) and [clean rebuild](bench/results/reproduction) used the same computer, an Intel Core Ultra 9 285K and one RTX 5090 under Ubuntu 24.04 on WSL2. Each series has three pairs of processes per comparison. Repeated steps inside one process share state. Counting every step as an independent experiment would overstate the evidence.

The 7B result illustrates why we report both engines' times. Synapse took 17.28 seconds for 24 replies in the first series and 16.89 in the second. The reference changed from 23.42 to 28.08 seconds. Most of the increase in relative speed came from the reference slowing down. The [published samples](bench/results/B11.json) let readers inspect each pair.

The GPU comparisons used eager PyTorch with Transformers and PEFT in FP32 compute. A separate mixed-precision training comparison failed the numerical checks. We exclude that timing from speed claims. We have limited GPU time, and independent repetitions on other hardware are still needed.

## Reproduce or challenge a finding

1. Pick a workload in the [benchmark protocol](BENCHMARKS.md). Record the commit, model revision, hardware, driver and software versions.
2. Run the stated configuration first. Keep one GPU visible to CUDA and the monitoring tools. Report any modifications as a separate experiment.
3. Keep the warmups separate. Save every completed pair and record failures, including failed parity checks or insufficient memory. Report a speed comparison only for a valid run.
4. [Share the result](https://github.com/Desarius-Games/Synapse/issues/new?template=measurement.yml) using numerical summaries and sanitized diagnostics. Keep prompts, weights, checkpoints and raw logs private.

With just Python 3.12, `python3 bench/results.py` recomputes the timings and ratios, and `python3 bench/modes.py` checks the internal comparisons. Reproducing the numerical checks on the actual tensors requires running the workloads.

[Next experiments](ROADMAP.md) · [Engine design](ARCHITECTURE.md) · [How to cite a result](CITATION.md)
