# Synapse

[![Built with Blood](assets/built-with-blood.svg)](https://github.com/anomalyco/blood) · [English](README.md) · [Ricerca](RESEARCH.md) · [Architettura](ARCHITECTURE.md) · [Sviluppi previsti](ROADMAP.md)

Synapse è un motore nativo per addestrare modelli Transformer, riprendere il lavoro da un checkpoint e generare testo. È scritto in **Blood e CUDA** e può essere eseguito senza Python.

Ideato in Italia da [Dario Visaggio](https://github.com/Desarius) presso [Desarius Games S.r.l.](https://desarius.games/) · [Licenza Apache 2.0](LICENSE) · [Come citare Synapse](CITATION.md)

**Su una RTX 5090, Synapse ha completato 20 passi di addestramento LoRA in circa metà tempo.** Sulla CPU, PyTorch è stato più veloce.

| Prova | PyTorch | Synapse | Tempo con Synapse |
| --- | ---: | ---: | ---: |
| GPU · Qwen 0,5B LoRA, 20 passi | 2,26 s | **1,09 s** | **52% in meno** |
| GPU · Qwen 7B, 24 risposte da 16 token | 23,42 s | **17,28 s** | **26% in meno** |
| CPU · Tiny GPT, 20 passi con PyTorch eager | **44,4 ms** | 57,0 ms | 28% in più |
| CPU · Tiny GPT, 20 passi con `torch.compile` | **39,9 ms** | 57,0 ms | 43% in più |

La tabella riporta la mediana dei tempi totali di tre esecuzioni per motore nella prima serie, esclusi caricamento e riscaldamento. Su GPU abbiamo confrontato Synapse con PyTorch in modalità eager, Transformers e PEFT, con calcoli in FP32. Sul 7B le risposte erano identiche. Le prove su CPU utilizzavano un solo thread.

Dopo aver ricompilato il motore e rigenerato gli esempi sulla stessa macchina, i 20 passi LoRA hanno richiesto **2,02 s con PyTorch e 1,05 s con Synapse**. Sul 7B il divario è aumentato soprattutto perché il riferimento ha rallentato. [Consulta entrambe le serie](RESULTS.md) e il [protocollo](BENCHMARKS.md).

## Prova la versione 0.1.0-alpha.2

Scarica un archivio ed estrailo per intero in una cartella in cui puoi scrivere. Le tre demo funzionano offline, senza scaricare i pesi di un modello.

| Archivio | Avvio dalla cartella estratta |
| --- | --- |
| [Windows x64](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.2/Synapse-0.1.0-alpha.2-windows-x64.zip) | Doppio clic su `demo.cmd` |
| [Linux x64](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.2/Synapse-0.1.0-alpha.2-linux-x64.tar.gz) | `./demo.sh` |
| [Linux CUDA sm_120](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.2/Synapse-0.1.0-alpha.2-cuda-sm120.tar.gz) | `bash scripts/demo.sh cuda` |

Le versioni CPU richiedono un processore x86-64-v3. Su Windows serve il runtime Visual C++ x64. La versione CUDA è stata provata su Ubuntu 24.04 in WSL2 con una RTX 5090 e CUDA 12.8. [Requisiti completi](RELEASE.md) · [Impronte SHA-256](https://github.com/Desarius-Games/Synapse/releases/download/v0.1.0-alpha.2/SHA256SUMS) · [Cronologia](CHANGELOG.md)

La demo addestra un piccolo GPT su una riga di codice per 100 passi, salva lo stato e riavvia il processo. Dopo altri quattro aggiornamenti, cerca il passo 104 e il completamento di `int tick`.

```csharp
(int t) { return t + 1; }
```

Il test verifica la memorizzazione di un esempio e la ripresa del lavoro. Per controllare se lo stato salvato coincide con quello di un'esecuzione continua, prova [l'esperimento in quattro passi](ARCHITECTURE.md).

## Compilare e provare i modelli Qwen

Su Ubuntu 24.04 x86-64 con Bash, curl, tar e Clang 18, esegui questi comandi dalla radice dei sorgenti. Il primo scarica e verifica Blood 0.0.28. Il secondo compila la demo CPU al primo avvio.

```bash
bash scripts/bootstrap.sh
bash scripts/demo.sh cpu
```

Per Qwen2.5-Coder servono una GPU compatibile, cuBLASLt, ICU 74 e PCRE2-8 con i relativi file di sviluppo. Per le due configurazioni QLoRA esegui prima `bash scripts/setup-reference.sh` con Python 3.12 e il supporto per `venv`. La conversione NF4 e i confronti con PyTorch usano un ambiente Python separato.

| Profilo | Preparazione con download | Demo offline |
| --- | --- | --- |
| LoRA 0,5B | `bash scripts/prepare.sh lora --download` | `bash scripts/demo.sh lora` |
| QLoRA 0,5B | `bash scripts/prepare.sh qlora --download` | `bash scripts/demo.sh qlora` |
| QLoRA 7B | `bash scripts/prepare.sh 7b --download` | `bash scripts/demo.sh 7b` |

Per il 7B prevedi circa 15,3 GB per il modello di base e almeno 7 GiB per la conversione, oltre allo spazio per ambiente, checkpoint e prove. I pesi rimangono in locale. Leggi la licenza del modello scaricato. Aggiungi `--interactive` al comando della demo Qwen per inviare richieste indipendenti. I comandi `/base` e `/lora` disattivano e riattivano l'adattatore.

## Ripetere le misure

Con Python 3.12 puoi ricalcolare i tempi e controllare i dati pubblicati senza una GPU.

```bash
python3 bench/results.py
python3 bench/modes.py
```

Abbiamo avuto a disposizione una sola RTX 5090 per prove brevi. Il test QLoRA 7B a 4.096 token riguarda due aggiornamenti su dati sintetici. Restano da verificare la qualità su dati nuovi e la stabilità su periodi più lunghi. Synapse usa una GPU per processo. Per repliche indipendenti, isola una GPU anche negli strumenti di monitoraggio.

Puoi [condividere una misura o un tentativo fallito](https://github.com/Desarius-Games/Synapse/issues/new?template=measurement.yml), [segnalare un problema](https://github.com/Desarius-Games/Synapse/issues/new?template=bug.yml) o [contribuire al codice](CONTRIBUTING.md). Rispetta il [codice di condotta](CODE_OF_CONDUCT.md).

Il [manifest di Blood](blood-resource.json) descrive i pacchetti CPU e CUDA e i permessi disponibili. Tieni privati prompt, log e checkpoint, che possono contenere dati recuperabili. Per segnalare una vulnerabilità segui le [istruzioni riservate](SECURITY.md).
