# Contributing to Synapse

The most useful contribution right now is an independent measurement. You can also improve the CPU implementation, test a checkpoint, report a portability problem or clarify a command that was hard to follow.

| I want to… | Start here |
| --- | --- |
| Reproduce a result | Read [BENCHMARKS.md](BENCHMARKS.md) and [share a measurement](https://github.com/Desarius-Games/Synapse/issues/new?template=measurement.yml), including failures. |
| Report an ordinary bug | [Open a bug report](https://github.com/Desarius-Games/Synapse/issues/new?template=bug.yml) with the smallest example that shows the problem. |
| Report a security issue | Follow the [private reporting instructions](SECURITY.md). |
| Change the engine | Follow a training step in [ARCHITECTURE.md](ARCHITECTURE.md) and check the [roadmap](ROADMAP.md). |

Please follow our [code of conduct](CODE_OF_CONDUCT.md). Keep weights, checkpoints, raw logs, credentials and private prompts out of issues and patches. A small synthetic fixture is usually enough to show a problem.

## Check a documentation or benchmark change

From the [public repository](https://github.com/Desarius-Games/Synapse), run these commands with Python 3.12 and Bash. They use the checked-in samples and require no model download.

```bash
python3 tests/public.py
python3 bench/results.py
python3 bench/modes.py
python3 bench/plot.py --check
```

The [source archive](RELEASE.md) uses [an explicit file list](release-files.txt). Include new distributable files there in alphabetical order. To inspect what a reader would receive, run `python3 scripts/package.py --out dist/preview` and review `dist/preview/repository/`. Use a fresh output directory for each export.

## Test a native change

On Ubuntu 24.04 x86-64, install the [build prerequisites](README.md), GCC and Bubblewrap. The first command downloads and verifies Blood 0.0.28. The remaining commands run offline.

```bash
bash scripts/bootstrap.sh
.tools/blood/blood --frozen test --release
bash scripts/build.sh
bash scripts/build.sh lib
bash tests/regress.sh cpu
```

If unprivileged user namespaces are disabled and you have Docker, run `SYNAPSE_CPU_ISOLATION=docker bash tests/regress.sh cpu` for the last step. On a compatible CUDA machine, also run `bash scripts/build.sh cuda` and `bash tests/regress.sh cuda` for GPU changes. The tiny regressions use built-in examples. State which platforms you tested and which were unavailable.

## Send a pull request

1. Fork the public repository and create a branch from `main`. Describe the observed behavior and what your change should do.
2. Keep the patch focused. For a bug fix, include a regression test when possible. For checkpoint or C API changes, describe compatibility with existing clients and saved runs.
3. For a performance claim, compare the same inputs and precision on the same hardware. Include the reference, the timings of both implementations and the numerical checks. Separate new configurations from the existing series.
4. Open a pull request against [Desarius-Games/Synapse](https://github.com/Desarius-Games/Synapse/pulls) with the commands and results. Mention any relevant failures.

Synapse uses the [Apache License 2.0](LICENSE). Submit only code and data you have the right to contribute. Preserve attribution and include any required third-party notices.
