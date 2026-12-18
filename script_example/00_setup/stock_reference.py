import argparse, json, os, sys, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import paths
from memwatch import MemWatch, mem_avail_gib
ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("outdir"); ap.add_argument("--tag", default="qwen30b")
ap.add_argument("--workloads", nargs="+", default=["mmlu", "sharegpt", "longbench"])
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-prompt", type=int, default=8192)
a = ap.parse_args()
base = mem_avail_gib()
tok = AutoTokenizer.from_pretrained(a.ckpt)
model = AutoModelForCausalLM.from_pretrained(a.ckpt, torch_dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
cfg = model.config; L = cfg.num_hidden_layers
E = getattr(cfg, "num_experts", None) or cfg.num_local_experts; K = cfg.num_experts_per_tok
expert_gib = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if ".experts." in n) / 2**30
total_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
print(f"loaded experts_gib={expert_gib:.3f} total_gib={total_gib:.3f} avail_drop={base-mem_avail_gib():.2f}", flush=True)
rec, st = [], {"tag": "", "pos": 0}
def hook(l):
    def f(_m, _i, out):
        idx = torch.topk(out.reshape(-1, out.shape[-1]).float(), K, dim=-1).indices.to(torch.int16).cpu().numpy()
        rec.append((st["tag"], l, st["pos"], idx))
    return f
for l, layer in enumerate(model.model.layers):
    layer.mlp.gate.register_forward_hook(hook(l))
def pre(_m, args, kw):
    ids = kw.get("input_ids", args[0] if args else None)
    if ids.shape[1] > 1 or st["n"] == 0: st["tag"], st["pos"] = st["name"] + "/prefill", 0
    else: st["tag"], st["pos"] = st["name"] + "/decode", st["n"] - 1
    st["n"] += 1
model.register_forward_pre_hook(pre, with_kwargs=True)
for w in a.workloads:
    work = json.load(open(f"{paths.WORKLOADS}/{w}.json"))
    if a.limit: work = work[:a.limit]
    rec.clear(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); mw = MemWatch(); rows = []; t0 = time.time()
    for r in work:
        ids = tok(r["prompt"], return_tensors="pt").input_ids[:, :a.max_prompt].to("cuda")
        new = int(r["max_new"]); st.update(name=r["name"], n=0); ts = time.time()
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=new, min_new_tokens=new, do_sample=False,
                               attention_mask=torch.ones_like(ids), pad_token_id=tok.eos_token_id)
        rows.append(dict(name=r["name"], prompt_tok=int(ids.shape[1]), new_tok=new, request_s=time.time() - ts,
                         out_ids=o[0, ids.shape[1]:].tolist()))
    low = mw.low; mw.close()
    res = dict(system="stock", tag=a.tag, workload=w, expert_gib=expert_gib, total_gib=total_gib,
               peak_drop_gib=base - low, beyond_experts_gib=base - low - expert_gib,
               cuda_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, rows=rows)
    json.dump(res, open(f"{a.outdir}/stock_{a.tag}_{w}.json", "w"), indent=1)
    tags = sorted({x[0] for x in rec}); tid = {t: i for i, t in enumerate(tags)}
    n = [x[3].shape[0] for x in rec]
    np.savez_compressed(f"{a.outdir}/rt_{a.tag}_{w}.npz",
        tag=np.repeat(np.array([tid[x[0]] for x in rec], np.int16), n), layer=np.repeat(np.array([x[1] for x in rec], np.int16), n),
        pos=np.concatenate([np.arange(x[2], x[2] + k) for x, k in zip(rec, n)]).astype(np.int32),
        expert=np.concatenate([x[3] for x in rec]), tags=np.array(tags), n_experts=E, topk=K, n_layers=L,
        family=np.array([next(r.get("family", "") for r in work if r["name"] == t.rsplit("/", 1)[0]) for t in tags]))
    print(f"{w}: {len(rows)} requests {time.time()-t0:.0f}s peak_drop={base-low:.2f} beyond_experts={base-low-expert_gib:.2f}", flush=True)
