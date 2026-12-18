import argparse, json, os, sys, time
import paths
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("tag"); ap.add_argument("--cache-gib", type=float, required=True)
ap.add_argument("--outdir", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--dump", help="folder for every decode step's embedding and router probabilities (FineMoE's replay)"); ap.add_argument("--requests"); ap.add_argument("--no-maps", action="store_true")
ap.add_argument("--workloads", nargs="+", default=["mmlu", "sharegpt", "longbench"]); ap.add_argument("--max-prompt", type=int, default=8192); ap.add_argument("--slot-mib", type=int, default=4); ap.add_argument("--window-gib", type=float, default=0.5)
a = ap.parse_args()
import torch, torch.nn.functional as F
import phasor
import baselines
from finemoe import EM
model, tok, eng, lay = phasor.build(a.ckpt, a.cache_gib, window_gib=a.window_gib, slot_mib=a.slot_mib); L, E, K = lay.L, lay.E, lay.K
stores = {} if a.no_maps else {w: EM.ExpertMapStore(1000, L, E, lay.cfg.hidden_size, 6) for w in a.workloads}
rec, st, dump = [], {}, []


def gate_hook(l):
    def f(_m, _i, out):
        p = F.softmax((out[0] if isinstance(out, tuple) else out).reshape(-1, E), dim=1, dtype=torch.float)
        rec.append((st["tag"], l, st["pos"], torch.topk(p, K, dim=-1).indices.to(torch.int16).cpu().numpy()))
        if stores or a.dump: st["probs"][:, l] = p.detach().cpu()
        if a.dump and l == L - 1 and st["tag"].endswith("/decode"): dump.append((st["i"], st["emb"][0].numpy().astype(np.float16), st["probs"][0].numpy().astype(np.float16)))
        if stores and l == L - 1:
            for w, s in stores.items():
                if w != st["w"]: s.add(st["emb"], st["probs"])
    return f


n = 0
for m in model.modules():
    if isinstance(m, phasor.PhasorMoE): m.gate.register_forward_hook(gate_hook(m.layer)); n += 1
assert n == L


def embed_hook(_m, _i, out):
    S = out.shape[1]; pre = st["n"] == 0
    st.update(tag=st["name"] + ("/prefill" if pre else "/decode"), pos=0 if pre else st["n"] - 1, n=st["n"] + 1)
    if stores or a.dump: st.update(emb=out[0].detach().float().cpu(), probs=torch.zeros(S, L, E))


model.model.embed_tokens.register_forward_hook(embed_hook)
for w in a.workloads:
    work = json.load(open(f"{paths.WORKLOADS}/{w}.json")); rec.clear(); dump.clear(); rows = []; t0 = time.time()
    if a.requests: work = [work[int(i)] for i in a.requests.split(",")]
    for r in work:
        ids = tok(r["prompt"], return_tensors="pt").input_ids[:, :a.max_prompt].cuda(); new = int(r["max_new"])
        st.update(name=r["name"], n=0, w=w, i=len(rows)); eng.begin_request(); ts = time.time()
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=new, min_new_tokens=new, do_sample=False, attention_mask=torch.ones_like(ids), pad_token_id=tok.eos_token_id)
        rows.append(dict(name=r["name"], prompt_tok=int(ids.shape[1]), new_tok=new, request_s=time.time() - ts, out_ids=o[0, ids.shape[1]:].tolist()))
        print(w, r["name"], ids.shape[1], f"{rows[-1]['request_s']:.1f}s", flush=True)
    json.dump(dict(system="phasor-collect", tag=a.tag, workload=w, cache_gib=a.cache_gib, rows=rows), open(f"{a.outdir}/collect_{a.tag}_{w}.json", "w"), indent=1)
    tags = sorted({x[0] for x in rec}); tid = {t: i for i, t in enumerate(tags)}; c = [x[3].shape[0] for x in rec]
    np.savez_compressed(f"{a.outdir}/rt_{a.tag}_{w}.npz", tag=np.repeat(np.array([tid[x[0]] for x in rec], np.int16), c), layer=np.repeat(np.array([x[1] for x in rec], np.int16), c),
                        pos=np.concatenate([np.arange(x[2], x[2] + k) for x, k in zip(rec, c)]).astype(np.int32), expert=np.concatenate([x[3] for x in rec]),
                        tags=np.array(tags), n_experts=E, topk=K, n_layers=L)
    if a.dump: np.savez_compressed(f"{a.dump}/{a.tag}_{w}.decode.npz", req=np.array([d[0] for d in dump], np.int32), emb=np.stack([d[1] for d in dump]), probs=np.stack([d[2] for d in dump]), names=np.array([r["name"] for r in rows]))
    print(f"{w}: {len(rows)} requests {time.time() - t0:.0f}s", flush=True)
for w, s in stores.items(): print("maps", w, s.export_store_data(f"{a.maps}/{a.tag}_{w}"), s.data_size, flush=True)
sys.stdout.flush(); os._exit(0)
