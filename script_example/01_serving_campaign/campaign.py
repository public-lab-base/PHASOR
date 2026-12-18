import fcntl, glob, hashlib, json, os, shutil, subprocess, sys, time
import paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import ABL, CODE, MODELS, OUT, PHASOR_WIN, R, SETUP, WL, ZPY, command, fast, flash_net, slots, trace
EXP = {"qwen30b": 54.0, "qnext": 144.0, "mixtral8x7b": 84.0}
SIZE = {"qwen30b": 56.871, "qnext": 148.4, "mixtral8x7b": 87.0}
PCT = {"qwen30b": (5, 20, 40, 60, 100), "qnext": (5, 20, 40, 60), "mixtral8x7b": (40,)}
WIN = float(PHASOR_WIN)
MARGIN = 0.5
load = lambda p, d=None: json.load(open(p)) if os.path.exists(p) else d
ALLOW = load(f"{OUT}/prep/allowance.json", {}); OVER_F = f"{OUT}/prep/overhead.json"; OVER = load(OVER_F, {})
if ALLOW: SIZE.update(ALLOW.get("model_gib", {}))
MIXED = "mixed"
for _m, _a in (ALLOW.get("allowance_gib") or {}).items():
    if all(w in _a for w in WL): _a.setdefault(MIXED, max(_a[w] for w in WL))
for _k in [k for k in OVER if k.split("/")[1] == WL[0]]:
    _p = _k.split("/"); _ks = ["/".join(_p[:1] + [w] + _p[2:]) for w in WL]
    if all(k in OVER for k in _ks):
        OVER.setdefault("/".join(_p[:1] + [MIXED] + _p[2:]), dict(max((OVER[k] for k in _ks), key=lambda v: v["overhead"]), mixed_of=_ks))


def say(*x):
    t = time.strftime("%m-%d %H:%M:%S ") + " ".join(map(str, x)); print(t, flush=True)
    open(f"{OUT}/campaign.log", "a").write(t + "\n")


def cells():
    out = []
    def add(exp, m, w, p, s, tag=None, opts=()):
        c = dict(exp=exp, model=m, workload=w, pct=p, system=s, tag=tag or s, opts=list(opts) + (["--full"] if p == 100 else []))
        if not any((x["model"], x["workload"], x["pct"], x["tag"]) == (m, w, p, c["tag"]) for x in out): out.append(c)
    for w in WL:
        for p in PCT["qwen30b"]:
            for s in ("phasor", "flashmoe", "duoserve", "apex", "finemoe", "zipmoe"): add(3, "qwen30b", w, p, s)
            if p <= 60: add(4, "qwen30b", w, p, "flashmoeB")
            if p in (5, 20, 40):
                for s in ("flashpolicy", "lru", "cum0", "cum1"): add(4, "qwen30b", w, p, s)
                for s in ("lrupfree", "pfall", "noprompt", "nopipe", "norf", "pread", "copy", "n2", "n3"): add(6, "qwen30b", w, p, s)
    for r in (2, 3):
        for w in WL:
            for p in (20, 40):
                for s in ("phasor", "flashmoe", "zipmoe"): add(7, "qwen30b", w, p, s, f"{s}_r{r}")
    for w in WL:
        for p in PCT["qnext"]:
            for s in ("phasor", "flashmoe", "flashmoeB", "duoserve", "apex", "finemoe"): add(1, "qnext", w, p, s)
            if p in (20, 40, 60): add(5, "qnext", w, p, "flashpolicy")
            if p == 40:
                for s in ("lru", "pfall"): add(6, "qnext", w, p, s)
                for s in ("cum0", "cum1", "lrupfree", "nopipe", "pread", "n2"): add(6, "qnext", w, p, s)
            if p in (5, 20): add(6, "qnext", w, p, "lrupfree")
    for w in WL:
        for p in (5, 40): add(8, "qnext", w, p, "phasor", "phasor_profile", ["--profile"])
        for g in ("0.25", "0.5", "1", "2"): add(8, "qnext", w, 40, "phasor", f"phasor_win{g}", ["--window-gib", g])
        for r in (2, 3):
            for s in ("phasor", "flashmoe", "flashmoeB"): add(7, "qnext", w, 40, s, f"{s}_r{r}")
    for s in ("phasor", "flashmoe", "flashmoeB", "duoserve"):
        for ps in (1, 2): add(8, "qnext", "mmlu", 40, s, f"{s}_ps{ps}")
    for s in ("phasor", "flashmoe", "flashmoeB", "duoserve", "apex", "finemoe"):
        for b in (4, 8): add(8, "qnext", "sharegpt", 40, s, f"{s}_b{b}", ["--batch", str(b)])
        add(9, "qnext", "sharegpt", 40, s, f"{s}_natural", ["--natural", "512"])
    for w in ("mmlu", "sharegpt"):
        for s in ("phasor", "flashmoe", "flashmoeB", "zipmoe", "duoserve", "apex", "finemoe"):
            for b in (4, 8): add(8, "qwen30b", w, 40, s, f"{s}_b{b}", ["--batch", str(b)])
            if s in ("apex", "finemoe"): continue
            for ps in (1, 2): add(8, "qwen30b", w, 40, s, f"{s}_ps{ps}")
    for w in WL:
        for g in ("0.25", "0.5", "1", "2"): add(8, "qwen30b", w, 40, "phasor", f"phasor_win{g}", ["--window-gib", g])
        for p in (5, 40): add(8, "qwen30b", w, p, "phasor", "phasor_profile", ["--profile"])
    for p in (20, 40):
        for s in ("phasor", "flashmoe", "duoserve", "finemoe", "zipmoe"): add(9, "qwen30b", "sharegpt", p, s, f"{s}_natural", ["--natural", "512"])
    for w in ("mmlu", "sharegpt"):
        for p in (20, 40): add(10, "qwen30b", w, p, "accelerate", "accelerate", ["--requests", "0,1,2,3,4,5,6,7"])
    if os.path.exists(f"{paths.WORKLOADS}/{MIXED}.json") and os.path.exists(f"{OUT}/nets/duo_qnext_{MIXED}.pt"):
        for s in ("phasor", "flashmoe", "flashmoeB", "duoserve", "apex", "finemoe"): add(13, "qnext", MIXED, 20, s)
    if os.path.exists(f"{OUT}/prep/stock_mixtral8x7b_mmlu.json") and "mixtral8x7b" in ALLOW.get("allowance_gib", {}):
        for p in PCT["mixtral8x7b"]:
            for s in ("phasor", "flashmoe", "flashmoeB", "duoserve", "apex", "finemoe", "zipmoe"): add(12, "mixtral8x7b", "mmlu", p, s)
    out = [c for c in out if not (c["model"] == "qwen30b" and c["exp"] in (7, 8, 9, 10))]
    return out


def path(c, root="runs"): return f"{OUT}/{root}/{c['model']}/{c['workload']}/{c['pct']:03d}/{c['tag']}"
def base(c): return c["system"]
SAME = {"flashmoeB": "flashmoe", "flashpolicy": "phasor", **dict.fromkeys(ABL, "phasor")}
def opt(c, o, d=None): return c["opts"][c["opts"].index(o) + 1] if o in c["opts"] else d
def key(c): return f"{c['model']}/{c['workload']}/{SAME.get(base(c), base(c))}" + (f"/b{opt(c, '--batch')}" if opt(c, "--batch") else "")
def limit(c):
    return c["pct"] / 100 * SIZE[c["model"]] + ALLOW["allowance_gib"][c["model"]][c["workload"]] + (WIN if base(c) == "copy" else 0)
def smallest(c):
    M = MODELS[c["model"]]; u = M["unit"] / 2**30
    return {"flashmoe": M["L"] * u, "flashmoeB": M["L"] * u, "flashpolicy": M["L"] * u, "finemoe": (M["K"] + 2) * u, "zipmoe": 1.0}.get(base(c), u) * 1.001


def longest(m, w, n=1):
    assert w != MIXED, "the mixed stream takes its sizes from the three workloads"
    r = load(f"{OUT}/prep/stock_qwen30b_{w}.json")["rows"]; o = sorted(range(len(r)), key=lambda i: -r[i]["prompt_tok"]); return o[0] if n == 1 else o[:n]


def ssd_ok(c):
    orig = {"mixtral8x7b": paths.MODELS + "/mixtral_8x7b", "qnext": paths.MODELS + "/qwen3_next_80b_a3b", "qwen30b": paths.MODELS + "/qwen3_30b_a3b"}
    f = (sorted(glob.glob(MODELS[c["model"]]["ck"] + "/*.safetensors")) or sorted(glob.glob(orig.get(c["model"], "") + "/*.safetensors")))[-1]
    for _ in range(5):
        t = time.time(); subprocess.run(["dd", f"if={f}", "of=/dev/null", "bs=16M", "count=96", "iflag=direct"], stderr=subprocess.DEVNULL)
        v = 1.5 / (time.time() - t)
        if v > 2.5: return round(v, 2)
        time.sleep(20)
    return None


def execute(c, cache, lim, out, requests=None, timeout=14400, cap=True):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for p in (out + ".json",):
        if os.path.exists(p): os.remove(p)
    ps = c["tag"][-1] if c["tag"][-4:-1] == "_ps" else None
    nvme = lambda v: subprocess.run(["sudo", "-n", "nvme", "set-feature", paths.NVME, "--feature-id=2", f"--value={v}"], stdout=subprocess.DEVNULL)
    if ps: nvme(ps)
    cmd = command(c, cache, out + ".json", lim if cap else None, requests)
    subprocess.run([sys.executable, f"{CODE}/memcap.py", "final", f"{lim:.4f}", out + ".mem", "--timeout", str(timeout), "--log", out + ".log", "--", *cmd], stdout=subprocess.DEVNULL)
    if ps: nvme(0)
    shutil.rmtree(out + ".json.offload", ignore_errors=True)
    return load(out + ".mem"), load(out + ".json")


def zip_store(c):
    mt = "mixtral" if c["model"] == "mixtral8x7b" else "qwen3"; zs = f"{paths.ZIPMOE}/offload/{mt}"
    if os.path.exists(f"{zs}/name_id_map.json"): return True
    free = lambda: shutil.disk_usage("/").free / 2**30
    def clear():
        for p in glob.glob(zs + "/*"): shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    if glob.glob(zs + "/*"):
        open(f"{OUT}/DELETIONS.log", "a").write(time.strftime("%m-%d %H:%M") + f" removed a partial ZipMoE {mt} store before its build\n"); clear()
    out = f"{OUT}/prep/zip_store_{mt}"; cc = dict(c, pct=20, opts=[])
    cmd = command(cc, 4.0, out + ".json", None, [longest(c["model"], c["workload"])] if c["model"] == "qwen30b" else [0])
    say("ZipMoE store:", mt, f"building uncapped on one request (disk free {free():.0f} GiB)"); t0 = time.time()
    p = subprocess.Popen([sys.executable, f"{CODE}/memcap.py", "final", "95", out + ".mem", "--timeout", "14400", "--log", out + ".log", "--", *cmd], stdout=subprocess.DEVNULL)
    while p.poll() is None:
        if free() < 4:
            p.terminate(); p.wait(); time.sleep(20); clear()
            open(f"{OUT}/DELETIONS.log", "a").write(time.strftime("%m-%d %H:%M") + f" disk under 4 GiB during the ZipMoE {mt} store build: stopped, partial store removed\n")
            say("ZipMoE store:", mt, "disk under 4 GiB free: stopped, partial store removed"); return False
        time.sleep(10)
    ok = os.path.exists(f"{zs}/name_id_map.json") and p.returncode == 0
    du = subprocess.run(["du", "-sh", zs], capture_output=True, text=True).stdout.split("\t")[0]
    say("ZipMoE store:", mt, "built" if ok else f"FAILED (memcap exit {p.returncode})", f"{du} in {(time.time() - t0) / 60:.0f} min, disk free {free():.0f} GiB")
    return ok


def gpu_ok():
    return subprocess.run([ZPY, "-c", "import torch;x=torch.ones(1<<20,device='cuda');assert x.sum().item()==1<<20"], timeout=120).returncode == 0


def size(flt=""):
    seen = set()
    for c in cells():
        k = key(c)
        if k in OVER or k in seen or flt not in k: continue
        seen.add(k); m = c["model"]; n = int(opt(c, "--batch", 1)); s0 = SAME.get(base(c), base(c))
        cc = dict(c, pct=20, system=s0, tag=s0, opts=["--batch", str(n)] if n > 1 else [])
        cache = 0.2 * SIZE[m]
        if base(c) in ("flashmoe", "flashmoeB", "flashpolicy"):
            S = slots(m, cache); have = sorted((abs(int(p.rsplit("_s", 1)[1][:-4]) - S), p) for p in glob.glob(f"{OUT}/nets/flash_{m}_{c['workload']}_s*.txt"))
            if not have: net_for(cc, cache); have = [(0, flash_net(m, c["workload"], S))]
            cc["weights"] = have[0][1]; S = int(have[0][1].rsplit("_s", 1)[1][:-4]); cache = S * MODELS[m]["L"] * MODELS[m]["unit"] / 2**30 * 1.0001
        out = f"{OUT}/size/{k.replace('/', '_')}"
        mem, res = execute(cc, cache, 95, out, longest(m, c["workload"], n) if n > 1 else [longest(m, c["workload"])], cap=False)
        if not res: say("SIZE FAILED", k, mem and mem["status"]); continue
        other = max(res["other_gib"], mem["peak_gib"]["unreclaimable"] - res["torch_peak_reserved_gib"])
        need = other + res.get("torch_peak_allocated_gib", res["torch_peak_reserved_gib"])
        OVER[k] = dict(overhead=need - res["cache_gib"], other=other, torch_alloc=res.get("torch_peak_allocated_gib"), torch_reserved=res["torch_peak_reserved_gib"], cache=res["cache_gib"])
        json.dump(OVER, open(OVER_F, "w"), indent=1); say("size", k, f"besides the cache {OVER[k]['overhead']:.2f} GiB (reserved {mem['peak_gib']['unreclaimable'] - res['cache_gib']:.2f})")


def cache_for(c):
    lim = limit(c); b = lim - OVER[key(c)]["overhead"] - MARGIN - (WIN if base(c) == "copy" else 0)
    if SAME.get(base(c), base(c)) == "phasor": b -= float(opt(c, "--window-gib", WIN)) - (0.5 if c["model"] in ("qwen30b", "qnext") else WIN)
    return lim, min(b, EXP[c["model"]] * 1.0002)


def nets():
    need = {}
    for c in cells():
        if base(c) in ("flashmoe", "flashmoeB", "flashpolicy") and key(c) in OVER:
            S = slots(c["model"], cache_for(c)[1])
            for s in (S, S - 1):
                p = flash_net(c["model"], c["workload"], s)
                if s >= 1 and not os.path.exists(p): need[p] = (c["model"], c["workload"], s)
    say("networks to train:", len(need)); procs = []
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for p, (m, w, s) in sorted(need.items(), reverse=True):
        while len([q for q in procs if q.poll() is None]) >= 8: time.sleep(1)
        tr = [trace(m, x) for x in WL if x != w]
        procs.append(subprocess.Popen(["nice", "-n", "19", ZPY, f"{SETUP}/train_flashmoe_gpu.py", p + ".part", str(s), *tr], stderr=open(p + ".log", "w"), env=env)); procs[-1].dst = p
    for q in procs:
        if q.wait() == 0: os.replace(q.dst + ".part", q.dst)
        else: say("NET FAILED", q.dst)


SRC = {"common": ("common.py", "serve.py", "batchgen.py", "memcap.py"), "phasor": ("phasor.py", "engine/phasor_ext.cpp", "engine/staging.cu", "engine/admit_copy.cu", "engine/dequant_gptq.cu"),
       "large": ("serve_large.py",), "finemoe": ("baseline_systems/baselines.py", "baseline_systems/finemoe.py"), "zipmoe": ("baseline_systems/zipmoe_serve.py",), "accelerate": ("serve.py",),
       "fast": ("baseline_systems/baselines.py", "baseline_systems/fast_victims.py", "serve_fast.py")}
def code_hash(c=None):
    s = "common" if c is None else SAME.get(base(c), base(c)); h = hashlib.sha256()
    extra = SRC["large"] if c and "serve" in MODELS[c["model"]] and s not in ("phasor", "zipmoe") else ()
    if c and fast(c["model"], base(c)): s = "fast"
    for f in SRC.get(s, ("baseline_systems/baselines.py",)) + extra: h.update(open(f"{CODE}/{f}", "rb").read())
    return h.hexdigest()[:12]


KEEP_OLD = set()
def kept(c): return (c["model"], c["tag"], c["pct"]) in KEEP_OLD


def supersede(c, root, old):
    src = path(c, root); dst = path(c, f"{root}_superseded/{old}"); os.makedirs(os.path.dirname(dst), exist_ok=True)
    for x in (".json", ".mem", ".log", ".status"):
        if os.path.exists(src + x): os.replace(src + x, dst + x)


def net_for(c, cache):
    S = slots(c["model"], cache); p = flash_net(c["model"], c["workload"], S)
    if os.path.exists(p): return
    tr = [trace(c["model"], x) for x in WL if x != c["workload"]]
    if subprocess.run([ZPY, f"{SETUP}/train_flashmoe_gpu.py", p + ".part", str(S), *tr], stderr=open(p + ".log", "w"), env=dict(os.environ, OMP_NUM_THREADS="1")).returncode == 0: os.replace(p + ".part", p)
    else: say("NET FAILED", p)


def variant(c): return c["exp"] in (4, 5, 6) and SAME.get(base(c)) == "phasor"
def ok_cache(c, root="runs"):
    d = load(path(c, root) + ".status"); ok = [t["cache"] for t in (d or {}).get("tries", []) if t["status"] == "ok"]
    return ok[-1] if d and d["status"] == "ok" and ok else None
def phasor_of(c): return dict(c, system="phasor", tag="phasor", opts=[o for o in c["opts"] if o == "--full"])


def phasor_at(c, root="runs"):
    p, v = ok_cache(phasor_of(c), root), ok_cache(c, root)
    if p is None or v is None or v >= p - 0.02: return
    for s in glob.glob(path(dict(c, tag="phasor_at*"), root) + ".status"):
        if abs((ok_cache(dict(c, tag=os.path.basename(s)[:-7]), root) or -9) - v) <= 0.02: return
    r = dict(phasor_of(c), exp=c["exp"], tag=f"phasor_at{v:.2f}", pin=v); say("same cache:", c["tag"], f"{v:.2f} below PHASOR's {p:.2f}; PHASOR at {v:.2f}")
    run_cell(r, root)


def run_cell(c, root, requests=None, timeout=14400):
    out = path(c, root); done = load(out + ".status")
    if done and done["code"]["system"] != code_hash(c) and not kept(c): say("superseded", path(c, root).split(root + "/")[1], done["code"]["system"], "->", code_hash(c)); supersede(c, root, done["code"]["system"]); done = None
    ph = ok_cache(phasor_of(c), root) if variant(c) else None
    if done and done["status"] == "ok" and ph is not None and (ok_cache(c, root) or 0) > ph + 0.02:
        say("same cache:", path(c, root).split(root + "/")[1], f"{ok_cache(c, root):.2f} above PHASOR's {ph:.2f}; measured again"); supersede(c, root, "cache_above_phasor"); done = None
    if done and done["status"] in ("ok", "OOM"): return done["status"], False
    code = dict(system=code_hash(c), common=code_hash()); t0 = time.time()
    lim, cache = cache_for(c); tries = []; lo = smallest(c); v = ssd_ok(c)
    if c.get("pin"): cache = c["pin"]
    elif ph is not None: cache = min(cache, ph)
    if c["workload"] == MIXED and not c.get("pin"):
        al = [ok_cache(dict(c, workload=w), root) for w in WL]
        if all(al): cache = min(cache, min(al))
    if v is None: say("SSD below 2.5 GB/s; stopping"); sys.exit(3)
    up = False
    for _ in range(16):
        cache = max(cache, lo)
        if base(c).startswith("flash"): net_for(c, cache)
        mem, res = execute(c, cache, lim, out, requests, timeout)
        tries.append(dict(cache=cache, status=mem["status"], peak=mem["peak_gib"]["use"]))
        if base(c) == "zipmoe" and mem["status"] == "failed" and "No victim found" in open(out + ".log", errors="ignore").read(): tries[-1]["status"] = mem["status"] = "cache_too_small"; up = True; cache += 0.25; continue
        if mem["status"] == "ok" and res and res.get("read_gib", 0) > 0 and not opt(c, "--batch"):
            own = sum(r["read_gib"] for r in res["rows"] + res.get("warm_rows", []))
            if mem["cgroup_io_read_gib"] - own > 12 + 0.01 * own and cache > lo * 1.0001: tries[-1]["status"] = mem["status"] = "too_tight"
        if up or mem["status"] not in ("over_limit", "cache_too_small", "host_guard", "too_tight"): break
        if cache <= lo * 1.0001: break
        if base(c).startswith("flash"): cache -= max(0.5, MODELS[c["model"]]["L"] * MODELS[c["model"]]["unit"] / 2**30)
        elif base(c) == "zipmoe": cache -= max(0.5, 0.05 * cache)
        else: cache -= min(0.5, 0.1 * cache)
    st = "ok" if mem["status"] == "ok" and res else "OOM" if mem["status"] in ("over_limit", "cache_too_small") and (up or cache <= lo * 1.0001) else "failed:" + mem["status"]
    if mem["status"] != "ok" and not gpu_ok(): say("the GPU does not answer after", out, "- stopping"); sys.exit(4)
    json.dump(dict(cell=c, status=st, code=code, started=t0, ended=time.time(), limit_gib=lim, tries=tries, ssd_gbps=v), open(out + ".status", "w"), indent=1)
    say(f"exp{c['exp']}", c["model"], c["workload"], f"{c['pct']}%", c["tag"], st, f"limit {lim:.2f} use {mem['peak_gib']['use']:.2f} cache {cache:.2f}",
        *( [f"ttft {res['ttft_s']:.2f} tpot {res['tpot_ms']:.0f} request {res['request_s']:.2f} read {res.get('read_gib', mem['cgroup_io_read_gib'] / max(res['requests'], 1)):.1f}"] if res else []), f"tries {len(tries)}", f"other_cpu {mem['other_cpu_cores']:.2f}")
    return st, True


def tokens(c, root):
    d = load(path(c, root) + ".json")
    if not d or not {"name", "out_ids"} <= set(d["rows"][0]) or "--natural" in c["opts"]: return None
    s = load(f"{OUT}/prep/stock_{c['model']}_{c['workload']}.json")
    if s: ref = {r["name"]: r["out_ids"] for r in s["rows"]}
    else:
        o = sorted(p for p in glob.glob(f"{OUT}/{root}/{c['model']}/{c['workload']}/*/phasor.json"))
        if not o: return None
        ref = {r["name"]: r["out_ids"] for r in load(o[0])["rows"]}
    return sum(r["out_ids"] != ref.get(r["name"], r["out_ids"]) for r in d["rows"]), len(d["rows"])


def rank(c):
    main_ = c["exp"] in (1, 3) or c["tag"] == "flashmoeB"; m = c["model"] == "qnext"; p = c["pct"]
    if c["exp"] == 12: return 12, (40, 10, 20).index(p), 0
    if c["exp"] == 13: return 12.5, 0, 0
    old = load(path(c) + ".status")
    if main_ and old and old["status"] == "ok" and old["code"]["system"] != code_hash(c) and not kept(c): return 3.5, (40, 5, 100, 20, 10, 60, 80).index(p), WL.index(c["workload"])
    if main_: return (0 if not m and p in (40, 5, 100) else 1 if m and p in (40, 5) else 2 + m), (40, 5, 100, 20, 10, 60, 80).index(p), WL.index(c["workload"])
    if m and c["exp"] in (6, 7, 8, 9): return 5.5, {6: 0, 8: 1, 7: 2, 9: 3}[c["exp"]], 0
    return {4: 4, 5: 5, 6: 6, 8: 7, 9: 8, 10: 9, 7: 10}[c["exp"]], 0, 0


def steady(state):
    ref = [r for r in (("qwen30b", "mmlu", 40, "phasor"), ("mixtral8x7b", "mmlu", 40, "phasor")) if os.path.isdir(MODELS[r[0]]["ck"])]
    c = next((c for c in cells() if ref and (c["model"], c["workload"], c["pct"], c["tag"]) == ref[0]), None)
    d = c and load(path(c) + ".json")
    if not d: return
    last = max([os.path.getmtime(path(c) + ".json")] + [os.path.getmtime(x) for x in glob.glob(path(dict(c, tag="phasor_check*"), "check_runs") + ".json")])
    if not d or time.time() - state.get("t", last) < 12 * 3600: return
    state["t"] = time.time(); f = lambda r: sum(x["request_s"] for x in r["rows"][1:]) / (len(r["rows"]) - 1); off = []
    for k in (1, 2):
        tag = time.strftime(f"phasor_check%m%d%H_{k}"); run_cell(dict(c, exp=7, tag=tag), "check_runs"); r = load(path(dict(c, tag=tag), "check_runs") + ".json")
        off.append(f(r) / f(d) - 1 if r else 9); say(f"steady check: {off[-1] * 100:+.1f}% against the first run")
        if abs(off[-1]) <= 0.05: return
    say("DRIFT - stopping"); sys.exit(5)


def smoke_cells():
    out, seen = [], set()
    for c in cells():
        main_ = c["exp"] in (1, 3) or c["tag"] == "flashmoeB"
        if main_ and c["pct"] in (5, 40, 100): out.append(c)
        elif not main_ and c["exp"] != 7 and (c["model"], c["tag"]) not in seen: seen.add((c["model"], c["tag"])); out.append(c)
    return sorted(out, key=lambda c: (c["exp"] not in (1, 3, 4), c["model"] != "qwen30b"))


def table(root="smoke", skip=1):
    rows = {}
    for p in glob.glob(f"{OUT}/{root}/*/*/*/*.status"):
        d = load(p); c = d["cell"]; r = load(p[:-7] + ".json")
        if d["code"]["system"] != code_hash(c) and not kept(c): continue
        v = "OOM" if d["status"] == "OOM" else "-" if not r else sum(x["request_s"] for x in r["rows"][0 if c["pct"] == 100 else skip:]) / len(r["rows"][0 if c["pct"] == 100 else skip:])
        rows.setdefault((c["model"], c["workload"], c["pct"]), {})[c["tag"]] = v
    cols = ["phasor", "flashmoe", "flashmoeB", "duoserve", "apex", "finemoe", "zipmoe"]
    print(f"{'condition':26}" + "".join(f"{x:>11}" for x in cols) + "   fastest other / PHASOR")
    for k in sorted(rows):
        v = rows[k]; f = lambda x: "" if x is None else f"{x:.2f}" if isinstance(x, float) else x
        oth = [v[x] for x in cols[1:] if isinstance(v.get(x), float)]; ph = v.get("phasor")
        print(f"{k[0]} {k[1]} {k[2]}%".ljust(26) + "".join(f"{f(v.get(x)):>11}" for x in cols) + (f"   {min(oth) / ph:.2f}x" if oth and isinstance(ph, float) else ""))


def main():
    mode, flt = (sys.argv + ["", ""])[1:3]
    cs = [c for c in cells() if flt in f"exp{c['exp']}/{c['model']}/{c['workload']}/{c['pct']:03d}/{c['tag']}"]
    if mode == "table": table(flt or "smoke"); return
    if mode == "smoke": cs = [c for c in smoke_cells() if flt in f"exp{c['exp']}/{c['model']}/{c['workload']}/{c['pct']:03d}/{c['tag']}"]
    if mode == "list":
        for c in cs: print(c["exp"], path(c).split("/runs/")[1], " ".join(c["opts"]))
        print(len(cs), "runs"); return
    lock = open("/tmp/phasor_pipeline.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if mode == "size": size(flt)
    elif mode == "nets": nets()
    elif mode in ("smoke", "run"):
        if mode == "run": cs = sorted(cs, key=rank); say("run:", len(cs), "conditions, shared code", code_hash()); state = {}
        for c in cs:
            if os.path.exists(f"{OUT}/PAUSE"):
                say("PAUSED before", path(c).split("/runs/")[1])
                while os.path.exists(f"{OUT}/PAUSE"): time.sleep(2)
                say("resumed")
            if f"{c['model']}/{c['tag']}" in os.environ.get("DEFER", "").split(","): continue
            if base(c) == "zipmoe" and not zip_store(c): say("SKIPPED, no ZipMoE store:", key(c), c["tag"]); continue
            if key(c) not in OVER: size(key(c))
            if key(c) not in OVER: say("SKIPPED, no memory measurement:", key(c), c["tag"]); continue
            if mode == "run": steady(state)
            if mode == "smoke": c = dict(c, opts=[o for o in c["opts"]]); rq = [0, 1, 2, 3]
            else: rq = None
            st, new = run_cell(c, "smoke" if mode == "smoke" else "runs", rq)
            t = tokens(c, "smoke" if mode == "smoke" else "runs")
            if new and t and t[0]: say("  TOKENS differ in", t[0], "of", t[1])
            if mode == "run" and variant(c) and st == "ok": phasor_at(c, "runs")


if __name__ == "__main__": main()
