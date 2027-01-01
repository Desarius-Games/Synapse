# Synapse changelog

The [release guide](RELEASE.md) covers the current downloads. For reproducible experiments, record the tag or exact commit you ran.

## Unreleased

- Added [architecture](ARCHITECTURE.md), [research goals](RESEARCH.md), [roadmap](ROADMAP.md), [citation examples](CITATION.md) and an [Italian introduction](README.it.md).
- Added the [contribution guide](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), bug form, pull request template and [Blood resource manifest](blood-resource.json).
- Added [private security reporting](SECURITY.md), pinned the GitHub Actions dependencies and enabled a scan of the public tree.
- Recorded the package version in both Blood manifests and excluded local Blood stores from Git.

## [0.1.0-alpha.2](https://github.com/Desarius-Games/Synapse/releases/tag/v0.1.0-alpha.2) · 1 January 2027

- Adopted the name Synapse for the downloads, citation and documentation.
- Added elapsed times for PyTorch and Synapse alongside throughput ratios, with tests that recalculate the tables from the published samples.
- Kept the engine binaries and benchmark samples from alpha 1.

[Compare the two releases](https://github.com/Desarius-Games/Synapse/compare/v0.1.0-alpha.1...v0.1.0-alpha.2)

## [0.1.0-alpha.1](https://github.com/Desarius-Games/Synapse/releases/tag/v0.1.0-alpha.1) · 1 January 2027

- Published the first source release and offline training and restart demos for Windows x64, Linux x64 and Linux CUDA sm_120.
- Included a CPU shared library with a C API, plus optional Qwen2.5-Coder LoRA and QLoRA workflows with explicit model preparation.
- Published the B03, B06 and B11 comparisons, numerical checks and sample data from the original build and a clean rebuild.
