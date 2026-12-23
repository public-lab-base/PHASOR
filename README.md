# PHASOR
**PHASOR: Phase-Aware Out-of-Core MoE Serving on Unified-Memory Edge Devices (Submitted ATC'27)**

## Introduction
PHASOR is an out-of-core Mixture-of-Experts (MoE) serving system that co-designs expert residency and NVMe delivery within one expert-memory budget on unified-memory edge devices.
Its key idea is to separate expert execution from resident admission by computing nonresident experts directly from bounded, GPU-addressable staging without intermediate delivery copies.
Prefill admits experts only into free capacity, while decoding selects replacements based on recency, decoding history, and prompt routing.
PHASOR sustains SSD bandwidth through continuous `io_uring` and `O_DIRECT` reads and overlaps routed expert reads with computation through within-layer chunk pipelining.

PHASOR manages expert memory through three components:
- **Residency Arena** holds resident layer-expert units in one global pool of equal-sized slots without fixed per-layer allocations, so layers with higher decoding reuse retain more experts.
- **Mapped Slot Ring** is a bounded window of GPU-addressable slots, each serving as the destination of an SSD read and as the input of the expert computation.
- **Decode-Use Estimator** ranks resident units by their expected use in decoding from Recency, Decode History, and Prompt Routing.

PHASOR is implemented in PyTorch with a C++/CUDA extension and serves Qwen3-30B-A3B, Qwen3-Next-80B-A3B, and Mixtral-8x7B from their Hugging Face checkpoints.

## Key Features
- Phase-separated admission places the experts of a prefill only into free slots of Residency Arena and replaces residents only during decoding.
- Decode-Use Estimator combines Recency, which halves every eight decoding steps, Decode History across requests, and Prompt Routing of the current prompt.
- Direct staging reads each missed expert with `O_DIRECT` through `io_uring` into a slot of Mapped Slot Ring, and the expert computes from that slot without host or bounce buffers.
- Ticket Queue groups the reads of missed experts into tickets and submits a later ticket before waiting for an earlier one, with up to four tickets in flight.
- Chunk Pipeline computes each staged expert of a layer once its read completes, while the reads of the remaining experts proceed, and computes the resident experts of the layer first.
- One memory limit covers the whole serving process of every system: a cgroup caps the page cache, and a monitor stops any run whose non-reclaimable memory, including CUDA allocations, exceeds the limit.
- The baselines run on the same model code, workloads, and limits: FlashMoE, DuoServe-MoE, and MoE-APEX reconstructed from their papers, and FineMoE and ZipMoE from their released code.

## Core Components
- `phasor_code/phasor.py` — MoE layer of PHASOR (`PhasorMoE`), which routes the tokens of a layer, computes resident experts from Residency Arena and staged experts from Mapped Slot Ring, and selects the policy variants of the ablation.
- `phasor_code/engine/phasor_ext.cpp` — C++ engine with Residency Arena, Admission Controller, Decode-Use Estimator, Ticket Queue, and the read submission and completion of Chunk Pipeline.
- `phasor_code/engine/staging.cu` / `staging.h` — Expert reads into Mapped Slot Ring with `io_uring` and `O_DIRECT`, and the `pread`+copy, cuFile, UVM, and mmap paths of the comparison.
- `phasor_code/engine/admit_copy.cu` / `dequant_gptq.cu` — Copy of a staged expert into an arena slot at admission, and dequantization of 4-bit GPTQ experts.
- `phasor_code/common.py` — Checkpoint layout, model construction for Qwen3, Qwen3-Next, and Mixtral, and the build of the engine extension.
- `phasor_code/serve.py` / `serve_fast.py` / `serve_large.py` — Serving driver of PHASOR and the baselines, which runs a workload under a cache size and a memory limit and records TTFT, TPOT, request latency, and SSD reads per request.
- `phasor_code/batchgen.py` — Batched generation for the batch-size experiments.
- `phasor_code/memcap.py` / `memwatch.py` — Memory limit of a run with a cgroup and a monitor of non-reclaimable memory, the record of peak memory and CPU use, and the memory watcher of the serving driver.
- `phasor_code/baseline_systems/` — FlashMoE, DuoServe-MoE, and MoE-APEX (`baselines.py`, `fast_victims.py`), FineMoE (`finemoe.py`), the serving driver of ZipMoE (`zipmoe_serve.py`), and the changes to ZipMoE (`zipmoe.patch`).
- `phasor_code/paths.py` — Data root (`PHASOR_ROOT`) and the directories of the models, datasets, workloads, external systems, and results.

## Installation

### Requirements
- NVIDIA Jetson AGX Thor in the MAXN power mode, with 122.8 GiB of memory shared by the CPU and the GPU and no swap space
- Linux 6.8.12-tegra with the open GPU kernel modules 595.78
- CUDA 13.0, GCC, CMake, `liburing`, cuFile, `nvme-cli`, and Python 3.12
- An NVMe SSD with about 800 GiB of free space for the models, their aligned copies, and the compressed experts of ZipMoE, and about 240 GiB more for the GGUF files of `04_llamacpp`
- Passwordless `sudo` for page cache drops, cgroup creation, and the power states of the NVMe SSD

### Set Up Environment
```bash
git clone https://github.com/<organization>/PHASOR.git
cd PHASOR

source setup_env.sh
bash script_example/00_setup/setup_envs.sh
```

`setup_env.sh` adds `phasor_code/` and the experiment directories to `PYTHONPATH`, sets the data root `PHASOR_ROOT`, which defaults to the repository root, and sets the two Python environments.
`setup_envs.sh` creates `ext/venv-hf4` with transformers 4.56.2 for Qwen3-30B-A3B, Mixtral-8x7B, and ZipMoE, and `ext/venv-hf5` with transformers 5.17.0 for Qwen3-Next-80B-A3B, each with PyTorch 2.11.0 for CUDA 13.0 and the packages in `requirements.txt`.

### Verify Installation
```bash
python3 -c "import paths; print(paths.ROOT)"
python3 script_example/01_serving_campaign/campaign.py list
```

The first command prints the data root. The second command prints the model, workload, memory limit, and system of each serving run without a GPU run, and the number of runs, 392 before `00_setup` and 405 after it.

## Usage

### Data Layout
PHASOR reads the models, the workloads, and the external systems from the data root and writes one directory per run under `results/`.

| Directory | Content |
|---|---|
| `models/` | Hugging Face checkpoints, their copies with 16-byte aligned tensors (`*_aligned/`), and the BF16 GGUF files of Qwen3-30B-A3B (`gguf/`) |
| `datasets/` | ShareGPT, LongBench, and MMLU |
| `workloads/` | 24 MMLU, 24 ShareGPT, and 21 LongBench requests, and the 93-request stream that switches between them (`mixed.json`) |
| `ext/` | Python environments, FineMoE, ZipMoE with its patch, lz4, and llama.cpp |
| `bin/` | data path benchmarks |
| `results/` | reference outputs, routing traces, trained networks, expert maps, and the log, memory record, and summary of each run |

### Preparing Models and Inputs
```bash
bash script_example/00_setup/run.sh
```

`run.sh` runs the five steps below.
`setup_envs.sh` creates the two Python environments.
`prepare_models.sh` downloads Qwen3-30B-A3B, Qwen3-Next-80B-A3B-Instruct, and Mixtral-8x7B-Instruct-v0.1 at fixed revisions and the BF16 GGUF files of Qwen3-30B-A3B with their sha256 values, and writes an aligned copy of each checkpoint.
`setup_baselines.sh` checks out FineMoE (`416bdf5`), ZipMoE (`1d0a56a`) with `zipmoe.patch`, lz4 (`v1.10.0`), and llama.cpp (`6f767fe96`), and builds ZipMoE and `llama-server`.
`prepare_workloads.sh` downloads the datasets and writes the workloads.
`prepare_inputs.sh` records the outputs of the unmodified models, collects the routing traces and the expert maps of FineMoE, trains the predictors of DuoServe-MoE, writes the traces of ZipMoE, and measures the memory of each model outside its experts.
Every trained input of a workload uses the traces of the other workloads only.

### Reproducing Paper Results
[script_example/](script_example/) holds one directory per group of experiments, each with the runners, the summary scripts, and a `run.sh`.
Each runner records the log, the memory record, and the summary of a run under `results/`.
See [script_example/README.md](script_example/README.md).

## Repository Structure
```
PHASOR/
├── phasor_code/
│   ├── paths.py
│   ├── phasor.py
│   ├── common.py
│   ├── serve.py
│   ├── serve_fast.py
│   ├── serve_large.py
│   ├── batchgen.py
│   ├── memcap.py
│   ├── memwatch.py
│   ├── engine/
│   │   ├── phasor_ext.cpp
│   │   ├── staging.cu
│   │   ├── staging.h
│   │   ├── admit_copy.cu
│   │   └── dequant_gptq.cu
│   └── baseline_systems/
│       ├── baselines.py
│       ├── fast_victims.py
│       ├── finemoe.py
│       ├── zipmoe_serve.py
│       └── zipmoe.patch
├── script_example/
│   ├── 00_setup/
│   ├── 01_serving_campaign/
│   ├── 02_residency_replay/
│   ├── 03_staging/
│   ├── 04_llamacpp/
│   └── README.md
├── requirements.txt
└── setup_env.sh
```
