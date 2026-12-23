# PHASOR — Example Scripts

Scripts for reproducing the PHASOR results. One directory per group of
experiments, each with the runners, the summary scripts, and a `run.sh` that runs
PHASOR and the baselines with the parameters of the paper.

## Layout

| Directory | What it measures |
|---|---|
| `00_setup/` | Python environments, models and their aligned copies, baselines, workloads, reference outputs, routing traces, trained networks, expert maps, and the memory of each model outside its experts |
| `01_serving_campaign/` | request latency, TTFT, TPOT, SSD reads, CPU use, and peak memory of every system under each memory limit, the ablation of PHASOR, batch sizes, responses up to 512 tokens, staging window sizes, SSD power states, and a stream that switches workloads |
| `02_residency_replay/` | decoding reads from the SSD under cache policies and under each signal of Decode-Use Estimator, replayed on the routing traces |
| `03_staging/` | bandwidth, footprint, and CPU cost of the data paths for expert reads, their bandwidth under cgroup memory limits, and the bandwidth of each staging window size |
| `04_llamacpp/` | llama.cpp with the BF16 GGUF files of Qwen3-Next-80B-A3B, Qwen3-30B-A3B, and Mixtral-8x7B under the same memory limits |

## Environment

Set before running.

```
export PHASOR_ROOT=/path/to/data
source setup_env.sh
```

Every `run.sh` reads `models/`, `workloads/`, and `ext/` under `${PHASOR_ROOT}`
and writes `results/`. `setup_env.sh` adds `phasor_code/` and each directory
here to `PYTHONPATH`.

The runners drop the page cache, create cgroups under `/sys/fs/cgroup`, and set
the power state of the NVMe SSD (`PHASOR_NVME`, default `/dev/nvme0`) through
`sudo -n`. Before each run, the serving campaign checks that a direct read of the model
files reaches 2.5 GB/s, and after a failed run it stops unless the GPU responds. A run requires that no
other process uses the GPU, the SSD, or a large part of the memory.

## Data

`00_setup/` writes every input under `${PHASOR_ROOT}`. The workloads hold 24
MMLU requests with five-shot prompts from six subjects, 24 ShareGPT
conversations, and 21 LongBench requests, with prompts of up to 8K tokens and 32
generated tokens per request. `mixed.json` serves MMLU, ShareGPT, LongBench, and
MMLU again as one stream of 93 requests. The eviction networks of FlashMoE, the
predictors of DuoServe-MoE, the expert maps of FineMoE, and the traces of ZipMoE
for a workload come from the routing traces of the other two workloads.

## Running

```
bash 00_setup/run.sh

bash 01_serving_campaign/run.sh
bash 02_residency_replay/run.sh
bash 03_staging/run.sh
bash 04_llamacpp/run.sh
```

`01_serving_campaign/run.sh` runs `campaign.py` in five modes. `size` measures
the memory of each system outside its expert cache, `nets` trains the eviction
networks of FlashMoE for the cache size of each limit, `smoke` serves four
requests of selected conditions, `run` serves every condition, and `table`
prints the request latency of each system and condition. Each system runs with
the largest cache whose peak memory fits under the limit, which is a fraction of
the model size plus the memory of the model outside its experts. A run that
exceeds its limit is recorded as `OOM`. `campaign.py run` skips completed runs
and continues after an interruption, and a file `results/PAUSE` holds the
campaign before its next run. `02_residency_replay/run.sh` replays the routing
traces of `00_setup` over a sweep of cache sizes and at the caches of PHASOR at
the 5%, 20%, and 40% limits of Qwen3-Next-80B-A3B, so it runs after
`01_serving_campaign/run.sh`. `04_llamacpp/run.sh` downloads the BF16 GGUF files of
Qwen3-Next-80B-A3B, converts Mixtral-8x7B to a BF16 GGUF file with llama.cpp,
and serves every workload with `llama-server` at the limits of
`01_serving_campaign`, computing every expert on the CPU from the
memory-mapped file (`--cpu-moe`) with its page cache as the expert cache.

| Experiment | Model | Content |
|---|---|---|
| 1 | Qwen3-Next-80B-A3B | every system at limits of 5-60% |
| 3 | Qwen3-30B-A3B | every system at limits of 5-60% and Full |
| 4, 5 | both | FlashMoE-B, FlashMoE Policy, and the cumulative build-up of PHASOR |
| 6 | both | ablation of PHASOR |
| 7 | Qwen3-Next-80B-A3B | repeated runs at the 40% limit |
| 8 | Qwen3-Next-80B-A3B | time breakdown, staging window sizes, SSD power states, and batch sizes of 4 and 8 |
| 9 | Qwen3-Next-80B-A3B | responses of up to 512 tokens that stop at the end-of-sequence token |
| 12 | Mixtral-8x7B | every system on MMLU at the 40% limit |
| 13 | Qwen3-Next-80B-A3B | stream of MMLU, ShareGPT, LongBench, and MMLU at the 20% limit |

## Systems

| name | system in the scripts | what it is |
|---|---|---|
| PHASOR | `phasor` | phase-separated admission into Residency Arena with Decode-Use Estimator, direct reads into Mapped Slot Ring through Ticket Queue, and Chunk Pipeline |
| FlashMoE-A | `flashmoe` | FlashMoE reconstructed from its paper, with a trained eviction network, which reads the missed experts of a layer in groups of up to sixteen, one by one, and computes a group after its last read |
| FlashMoE-B | `flashmoeB` | FlashMoE-A with all experts of a group read at once by sixteen threads |
| DuoServe-MoE | `duoserve` | DuoServe-MoE reconstructed from its paper, with prefill and decoding prefetches from a trained predictor |
| MoE-APEX | `apex` | MoE-APEX reconstructed from its paper, with BF16 experts |
| FineMoE | `finemoe` | released expert maps, prefetching, and eviction of FineMoE on the same expert cache |
| ZipMoE | `zipmoe` | released code of ZipMoE, which decompresses LZ4-compressed experts on CPU threads |
| llama.cpp | `04_llamacpp` | `llama-server` with the BF16 GGUF files |

| variant | system in the scripts | what it is |
|---|---|---|
| Base | `cum0` | misses copied from eight `pread` threads through pinned host buffers, each layer computed after all its reads, and every accessed expert admitted into an LRU cache |
| + Mapped Slot Ring | `cum1` | Base with direct reads into Mapped Slot Ring through Ticket Queue |
| + Chunk Pipeline, LRU Admission | `lru` | `cum1` with Chunk Pipeline, which is PHASOR with every miss admitted into an LRU cache |
| Prefill Evicts | `pfall` | PHASOR with prefill also replacing residents |
| No Pipeline | `nopipe` | PHASOR without Chunk Pipeline |
| Two Tickets, Three Tickets | `n2`, `n3` | PHASOR with two or three tickets in place of four |
| pread+Copy | `pread` | PHASOR with `pread`+copy in place of Mapped Slot Ring |
| Extra Copy | `copy` | PHASOR with an extra copy of each staged expert |
| FlashMoE Policy | `flashpolicy` | PHASOR with the eviction network of FlashMoE and a fixed number of slots per layer |
| LRU Estimator | `lrupfree` | PHASOR with phase-separated admission and LRU in place of Decode-Use Estimator |
| No Prompt Routing | `noprompt` | PHASOR without Prompt Routing in Decode-Use Estimator |
| No Resident First | `norf` | PHASOR without computing the resident experts of a layer first |
