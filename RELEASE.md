# Synapse 0.1.0-alpha.2

Created by [Dario Visaggio](https://github.com/Desarius) at Desarius Games S.r.l.

This experimental release runs small CPU training and restart examples offline. The CUDA build also supports Qwen2.5-Coder 0.5B LoRA and QLoRA, 7B QLoRA and text generation with a KV cache. The GPU tests used a single RTX 5090 under Ubuntu 24.04 on WSL2. Synapse uses one GPU per process. Distributed training is future work.

Alpha 2 updates the documentation, citation and archive names. The engine binaries and benchmark samples are unchanged from alpha 1.

## Pick an archive

Extract the entire archive into a writable directory. Each one includes a checksum list, attribution, citation metadata and license notices.

| Archive suffix | Start here | Requirements |
| --- | --- | --- |
| `windows-x64.zip` | Double-click `demo.cmd` | x86-64-v3 CPU, Microsoft Visual C++ x64 runtime |
| `linux-x64.tar.gz` | Run `./demo.sh` | x86-64-v3 CPU, glibc, tested on Ubuntu 24.04 |
| `cuda-sm120.tar.gz` | Run `bash scripts/demo.sh cuda` | Linux, RTX 5090, CUDA 12.8 with cuBLASLt 12, ICU 74 and PCRE2-8 |
| `source.tar.gz` | Open README.md | Blood 0.0.28 for builds, Python 3.12 for benchmark tooling |

The CPU demo fits a single line of code, restarts in a new process and generates the continuation of `int tick`. The expected ending is `(int t) { return t + 1; }`. No model download is needed. The Linux archive also includes the shared library, C header and a minimal C client.

## CUDA example

From the CUDA archive directory, run the same 104-step restart example entirely on the GPU. It uses no external model.

```bash
bash scripts/demo.sh cuda
```

For pretrained Qwen examples, first prepare the desired base in the source tree as described in README.md. Set `SYNAPSE_HOME` to the absolute path of the directory containing `qwen05` or `qwen7`. In the CUDA archive, run `bash scripts/demo.sh 7b`, `bash scripts/demo.sh qlora` or `bash scripts/demo.sh lora`. These commands create and reuse a local example checkpoint. The CPU demo is in the separate CPU archives.

## Checks and limitations

Run `sha256sum -c SHA256SUMS` in the download directory to check the release assets, then inside each extracted archive to verify its contents. On Windows, compare `Get-FileHash -Algorithm SHA256` with the matching entry. Verify the origin of the checksum list independently.

Model weights, local experiments, Python environments and toolchains are excluded. Checkpoints include reversible token data. Keep them private. Generated code is displayed for inspection only. The training fixtures are small and do not establish model quality. For timings and reproduction instructions see BENCHMARKS.md in the source archive.

## Rebuild the release

The source checkout includes an explicit file list in `release-files.txt`. With Python 3.12, `python3 scripts/package.py` exports the clean repository and source archive without using Git or the network. A fresh directory is required. To add all three native archives, first build the CLI, library, CUDA session executable and Windows executable from the same revision. Then run

```bash
python3 scripts/package.py --bin-dir build --out dist/preview
python3 tests/archives.py dist/preview/assets --windows --cuda
```

The Windows check uses WSL2 from a writable Windows drive. Omit `--windows` or `--cuda` on hosts without those runtimes. The archive test always checks file lists and hashes and runs the Linux CPU demo. The `repository/` directory is the clean source tree. Only files from `assets/` are intended for release downloads.
