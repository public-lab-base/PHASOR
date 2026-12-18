import argparse, json, os, sys, time
import paths
sys.path.insert(0, paths.ZIPMOE)
_cwd0 = os.getcwd()
os.chdir(paths.ZIPMOE)
ap = argparse.ArgumentParser()
ap.add_argument("--model-type", default="qwen3")
ap.add_argument("--workload", required=True)
ap.add_argument("--budget-gib", type=float, required=True)
ap.add_argument("--trace", required=True)
ap.add_argument("--max-prompt", type=int, default=8192)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=1, help="E3: serve requests in groups of this size")
ap.add_argument("--natural", type=int, default=0); ap.add_argument("--requests"); ap.add_argument("--limit-gib", type=float, default=0); ap.add_argument("--full", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
for k in ("workload", "out", "trace"):
    v = getattr(a, k, None)
    if v and not os.path.isabs(v): setattr(a, k, os.path.join(_cwd0, v))
def _die(t, v, tb):
    import traceback; traceback.print_exception(t, v, tb); sys.stderr.flush(); os._exit(1)
sys.excepthook = _die

import torch
from transformers import AutoTokenizer
from entry.llm_modeling import MoE
from memwatch import MemWatch
_mw = MemWatch()
from utils.constants import (List_expert_topk, List_num_elements_per_expert,
    List_num_tensors_per_expert, List_num_expert_layers, List_num_experts,
    List_first_k_dense_replace)

def mem_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"): return int(line.split()[1]) / 2**20
    return 0.0

class Clock:
    def __init__(self): self.t = []
    def put(self, v): self.t.append(time.time())
    def end(self): pass

mt = a.model_type
ckpt = f"{paths.ZIPMOE}/models/{mt}/"
total = torch.cuda.get_device_properties(0).total_memory / 2**30
cfg = {
    "offload_path": f"{paths.ZIPMOE}/offload/{mt}/",
    "caching_algorithm": "ZipMoE", "prefetcher_topk": 4,
    "device_memory_ratio": min(0.95, a.budget_gib / total),
    "gpu_pool_ratio": 0.95, "batch_size": a.batch, "code_type": "LZ4HC",
    "hyperparam_state_margin": 0.1, "num_file_chunks": 3, "num_compute_threads": 6,
    "trace_path": a.trace,
    "expert_topk": List_expert_topk[mt],
    "num_elements_per_expert": List_num_elements_per_expert[mt],
    "num_tensors_per_expert": List_num_tensors_per_expert[mt],
    "num_expert_layers": List_num_expert_layers[mt],
    "num_experts": List_num_experts[mt],
    "first_k_dense_replace": List_first_k_dense_replace[mt],
}
m0 = mem_avail_gib(); t0 = time.time()
model = MoE(ckpt, cfg)
tok = AutoTokenizer.from_pretrained(ckpt)
load_s = time.time() - t0
for _m in model.model.modules():
    if getattr(_m, "config", None) is not None: _m.config._attn_implementation = "sdpa"
assert model.model.config._attn_implementation == "sdpa"
from experts.expert_executor import ExpertExecutor
_dispatch = ExpertExecutor.dispatch_local
ExpertExecutor.dispatch_local = lambda self, *k: sorted(_dispatch(self, *k), key=lambda r: int(r[2]))
other = m0 - mem_avail_gib() - torch.cuda.memory_reserved() / 2**30; built = m0 - mem_avail_gib(); cap = None
def _oom(e): print("TORCH_OOM " + str(e).split("\n")[0][:400], flush=True); os._exit(42)
if a.limit_gib:
    cap = a.limit_gib - other - 0.25
    if cap <= torch.cuda.memory_allocated() / 2**30: _oom(f"nothing left under {a.limit_gib:.2f} GiB after the build")
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
print(f"BUILT zipmoe load_s={load_s:.1f} used_gib={built:.2f} torch_gib={torch.cuda.memory_reserved()/2**30:.2f} torch_cap_gib={cap}", flush=True)
work = json.load(open(a.workload))
if a.requests: work = [work[int(i)] for i in a.requests.split(",")]
if a.limit: work = work[:a.limit]
def serve(work):
    rows = []
    if a.batch > 1:
        global batchgen; import batchgen
        rows = batchgen.serve(model.generate, tok, work, a.batch, a.max_prompt, a.max_new)
        work = []
    for w in work:
        ids = tok(w["prompt"], return_tensors="pt").input_ids[:, :a.max_prompt].to("cuda:0")
        new = a.natural or min(a.max_new, int(w.get("max_new", a.max_new)))
        clk = Clock(); torch.cuda.synchronize(); ts = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=new, min_new_tokens=None if a.natural else new, do_sample=False,
                                 attention_mask=torch.ones_like(ids),
                                 pad_token_id=tok.eos_token_id, streamer=clk)
        torch.cuda.synchronize(); te = time.time()
        gen = clk.t[1:]
        ttft = (gen[0] - ts) if gen else te - ts
        tpot = ((gen[-1] - gen[0]) / (len(gen) - 1)) if len(gen) > 1 else 0.0
        rows.append({"name": w["name"], "prompt_tok": int(ids.shape[1]),
                     "new_tok": int(out.shape[1] - ids.shape[1]),
                     "ttft_s": ttft, "tpot_ms": tpot * 1e3, "request_s": te - ts, "out_ids": out[0, ids.shape[1]:].tolist()})
        print("REQ " + json.dumps(rows[-1]), flush=True)
    return rows
try:
    warm = serve(work) if a.full else None
    rows = serve(work)
except torch.cuda.OutOfMemoryError as e: _oom(e)
n = len(rows)
res = {"system": "ZipMoE", "budget_gib": a.budget_gib, "load_s": load_s,
       "footprint_gib": m0 - mem_avail_gib(), "requests": n,
       "ttft_s": sum(r["ttft_s"] for r in rows) / n,
       "tpot_ms": sum(r["tpot_ms"] for r in rows) / n,
       "request_s": sum(r["request_s"] for r in rows) / n, "rows": rows}
res["peak_gib"] = _mw.peak_gib()
res["batch"] = a.batch
if a.batch > 1: res.update(batchgen.summary(rows))
res.update(args=vars(a), status="ok", built_gib=built, other_gib=other, torch_cap_gib=cap, cache_gib=a.budget_gib, torch_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
if warm is not None: res["warm_rows"] = warm
json.dump(res, open(a.out, "w"), indent=1)
print(f"RESULT policy=zipmoe budget={a.budget_gib:.2f} requests={n} ttft_s={res['ttft_s']:.4f} "
      f"tpot_ms={res['tpot_ms']:.3f} request_s={res['request_s']:.4f} "
      f"footprint_gib={res['footprint_gib']:.2f} peak_gib={_mw.peak_gib():.2f} compute=measured")
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
