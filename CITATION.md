# Citing Synapse

Please credit [Dario Visaggio](https://github.com/Desarius) as the creator of Synapse and Desarius Games S.r.l. as the organization. The repository provides [machine-readable citation metadata](CITATION.cff) and an [attribution notice](NOTICE).

## Suggested software citation

Visaggio, D. (2027). *Synapse* (Version 0.1.0-alpha.2) [Computer software]. Desarius Games S.r.l. [GitHub release](https://github.com/Desarius-Games/Synapse/releases/tag/v0.1.0-alpha.2).

## BibTeX

```bibtex
@misc{visaggio2027synapse,
  author       = {Visaggio, Dario},
  title        = {{Synapse}},
  year         = {2027},
  howpublished = {Desarius Games S.r.l.},
  note         = {Computer software, version 0.1.0-alpha.2},
  url          = {https://github.com/Desarius-Games/Synapse/releases/tag/v0.1.0-alpha.2}
}
```

For another release, substitute the version and URL from the [release history](CHANGELOG.md). For an unreleased checkout, cite the full commit hash and link to that revision.

## Citing a measurement

Use the [versioned results](https://github.com/Desarius-Games/Synapse/blob/v0.1.0-alpha.2/RESULTS.md) and [protocol](https://github.com/Desarius-Games/Synapse/blob/v0.1.0-alpha.2/BENCHMARKS.md) for the published experiments. Name the workload, series, hardware, precision, baseline, unit and aggregation method.

> In Synapse 0.1.0-alpha.2, Visaggio (2027) reports a median of 1.09 seconds for 20 Qwen2.5-Coder 0.5B LoRA steps, compared with 2.26 seconds for PyTorch eager with Transformers and PEFT. The first B06 series used FP32 compute on one RTX 5090, with three runs per engine after warmup.

If you repeat the experiment, label your results separately and document changes to the protocol. Cite any models, datasets and reference implementations you used in their own right.
