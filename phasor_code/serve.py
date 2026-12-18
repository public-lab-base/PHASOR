import argparse, gc, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True); ap.add_argument("--checkpoint", required=True)
ap.add_argument("--workload", required=True); ap.add_argument("--cache-gib", type=float, default=0)
ap.add_argument("--limit-gib", type=float, default=0)
ap.add_argument("--policy", default="phasor"); ap.add_argument("--no-pipeline", action="store_true"); ap.add_argument("--no-resident-first", action="store_true"); ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--window-gib", type=float, default=0.5); ap.add_argument("--slot-mib", type=int, default=4)
ap.add_argument("--mix", type=float, default=0.5)
ap.add_argument("--loader", default="A"); ap.add_argument("--weights"); ap.add_argument("--predictor")
ap.add_argument("--trace", nargs="*", default=[]); ap.add_argument("--maps")
ap.add_argument("--max-prompt", type=int, default=8192); ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--requests", help="comma-separated indices"); ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--natural", type=int, default=0, help="stop at EOS, at most this many tokens")
ap.add_argument("--full", action="store_true"); ap.add_argument("--profile", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()


def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) / 2**20


m0, t0 = avail(), time.time()
import torch
G = 1 << 30


class Clock:
    def __init__(self): self.t = []
    def put(self, v): self.t.append(time.time())
    def end(self): pass


def main():
    if a.system == "phasor":
        import phasor
        model, tok, eng, lay = phasor.build(a.checkpoint, a.cache_gib, window_gib=a.window_gib, slot_mib=a.slot_mib,
                                            policy=a.policy, mix=a.mix, pipeline=not a.no_pipeline, resident_first=not a.no_resident_first, depth=a.depth)
        begin = eng.begin_request
        def stats():
            s = eng.stats(); return dict(hits=s[0], misses=s[1], read_gib=s[2] / G)
        cache_bytes = eng.stats()[4] * eng.stats()[5]
        if a.profile: phasor.PROFILE = {}
    elif a.system == "accelerate":
        from types import SimpleNamespace
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from common import Layout
        lay = Layout(a.checkpoint, AutoConfig.from_pretrained(a.checkpoint)); off = a.out + ".offload"; os.makedirs(off, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(a.checkpoint)
        model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16, device_map="auto", offload_folder=off,
                                                     max_memory={0: f"{a.cache_gib}GiB", "cpu": "0GiB"}).eval()
        begin = lambda: None; cache_bytes = a.cache_gib * G
        io = lambda: int(next(l for l in open("/proc/self/io") if l.startswith("read_bytes")).split()[1]) / G
        stats = lambda: dict(read_gib=io())
        print("devices", {str(v): list(model.hf_device_map.values()).count(v) for v in set(model.hf_device_map.values())}, flush=True)
    else:
        import baselines
        model, tok, s, lay = baselines.build(a.checkpoint, a.system, a.cache_gib, a.loader, a.weights, a.predictor, a.trace, a.maps)
        begin = lambda: None
        stats = lambda: dict(hits=s.hits, misses=s.misses, decode_hits=s.dec_hits, decode_misses=s.dec_misses, read_gib=s.r.bytes_read / G)
        cache_bytes = s.cap * s.r.span if a.system == "duoserve" else s.S * lay.L * lay.unit_bytes if a.system == "flashmoe" else getattr(s, "cap", 0) * lay.unit_bytes
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    load_s = time.time() - t0; built = m0 - avail()
    other = built - torch.cuda.memory_reserved() / G
    cap = None
    if a.limit_gib:
        cap = a.limit_gib - other - 0.25
        total = torch.cuda.get_device_properties(0).total_memory / G
        if cap <= torch.cuda.memory_allocated() / G: raise torch.cuda.OutOfMemoryError(f"nothing left under {a.limit_gib:.2f} GiB after the build")
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
    print(f"BUILT {a.system} load_s={load_s:.1f} used_gib={built:.2f} torch_gib={torch.cuda.memory_reserved()/G:.2f} cache_gib={cache_bytes/G:.2f} torch_cap_gib={cap}", flush=True)
    work = json.load(open(a.workload))
    if a.requests: work = [work[int(i)] for i in a.requests.split(",")]
    torch.cuda.reset_peak_memory_stats()

    def one(w):
        ids = tok(w["prompt"], return_tensors="pt").input_ids[:, :a.max_prompt].cuda()
        new = a.natural or min(a.max_new, int(w.get("max_new", a.max_new)))
        begin(); s0 = stats(); clk = Clock(); torch.cuda.synchronize(); ts = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=new, min_new_tokens=None if a.natural else new, do_sample=False,
                                 attention_mask=torch.ones_like(ids), pad_token_id=tok.eos_token_id, streamer=clk)
        torch.cuda.synchronize(); te = time.time(); s1 = stats(); g = clk.t[1:]
        r = dict(name=w["name"], prompt_tok=int(ids.shape[1]), new_tok=int(out.shape[1] - ids.shape[1]), start_s=ts - t0,
                 ttft_s=g[0] - ts, tpot_ms=(g[-1] - g[0]) / (len(g) - 1) * 1e3 if len(g) > 1 else 0.0, request_s=te - ts,
                 **{k: s1[k] - s0[k] for k in s1}, out_ids=out[0, ids.shape[1]:].tolist())
        print("REQ " + json.dumps(r), flush=True); return r

    def serve():
        if a.batch == 1:
            rows = []
            for w in work:
                rows.append(one(w))
                if len(rows) == 1 and a.profile and a.system == "phasor": phasor.PROFILE.clear()
            return rows
        import batchgen
        def gen(**k): begin(); return model.generate(**k)
        return batchgen.serve(gen, tok, work, a.batch, a.max_prompt, a.max_new, stats)
    warm = serve() if a.full else None
    if a.profile and a.system == "phasor": phasor.PROFILE.clear()
    rows = serve(); n = len(rows)
    res = dict(args=vars(a), system=a.system, status="ok", load_s=load_s, built_gib=built, other_gib=other, torch_cap_gib=cap,
               cache_gib=cache_bytes / G, unit_bytes=lay.unit_bytes, model_gib=lay.model_bytes / G, expert_gib=lay.expert_bytes / G,
               torch_peak_allocated_gib=torch.cuda.max_memory_allocated() / G, torch_peak_reserved_gib=torch.cuda.max_memory_reserved() / G,
               torch=torch.__version__, requests=n, **{k: sum(r[k] for r in rows) / n for k in ("ttft_s", "tpot_ms", "request_s", "read_gib")}, rows=rows)
    if warm is not None: res["warm_rows"] = warm
    if a.batch > 1: res["tok_per_s"] = sum(r["batch"] * r["new_tok"] for r in rows) / sum(r["request_s"] for r in rows)
    if a.profile and a.system == "phasor": res["profile_s"] = phasor.PROFILE
    json.dump(res, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    print(f"RESULT {a.system} requests={n} ttft_s={res['ttft_s']:.3f} tpot_ms={res['tpot_ms']:.1f} request_s={res['request_s']:.3f} "
          f"cache_gib={res['cache_gib']:.2f} torch_peak_gib={res['torch_peak_reserved_gib']:.2f}", flush=True)


try: main(); rc = 0
except torch.cuda.OutOfMemoryError as e: print("TORCH_OOM " + str(e).split("\n")[0][:400], flush=True); rc = 42
except SystemExit as e: print("STOP", e, flush=True); rc = 43 if "smaller" in str(e) else 1
except BaseException: import traceback; traceback.print_exc(); rc = 1
sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
