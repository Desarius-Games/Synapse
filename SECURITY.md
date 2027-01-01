# Reporting a security issue in Synapse

Email [info@desarius.games](mailto:info@desarius.games?subject=Synapse%20security) with the subject **Synapse security**. Please keep the details private while we investigate. If the report is sensitive, start with a short summary so we can arrange a suitable way to exchange details.

Include the affected release or commit, operating system, CPU or GPU, relevant tool versions, expected behavior, observed behavior and impact. A small example using synthetic data helps. Omit credentials, private prompts, model weights, checkpoints and raw logs.

We focus fixes on the current alpha. Reports about older releases are welcome. Please say which version you tested.

## What to consider when testing

- The native C interface lets a host program call the CPU engine. The GPU path calls CUDA kernels and native libraries. These run with the privileges of the calling process. Blood capability declarations do not sandbox native code.
- The engine uses Blood's unaudited SHA-256 implementation for file checksums and data fingerprints. A checksum stored next to a checkpoint cannot authenticate its origin. Use files from trusted sources and verify release checksums independently.
- Checkpoints can contain recoverable input text. Keep them out of public issues. Inspect generated code before running it.

## Segnalazioni in italiano

Scrivi a [info@desarius.games](mailto:info@desarius.games?subject=Synapse%20security) con oggetto **Synapse security**. Indica versione, ambiente, comportamento osservato e impatto. Usa dati sintetici e tieni riservati i dettagli tecnici. Se il materiale è sensibile, invia prima una sintesi per concordare come condividerlo.
