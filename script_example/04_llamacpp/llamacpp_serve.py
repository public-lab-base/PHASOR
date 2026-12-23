import argparse, json, os, subprocess, sys, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True)
ap.add_argument("--gguf", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--workload", required=True)
ap.add_argument("--mem-cap-gib", type=float, default=0.0, help="cgroup memory.max (anon + page cache); 0 = leave")
ap.add_argument("--budget-gib", type=float, default=None, help="alias of --mem-cap-gib (memcal's knob)")
ap.add_argument("--max-prompt", type=int, default=8192)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--port", type=int, default=18080)
ap.add_argument("--out", required=True)
ap.add_argument("--cache-ram", type=int, default=0, help="llama-server -cram MiB; 0 turns off its host-RAM prompt cache, which cache_prompt=False never reads")
ap.add_argument("--no-op-offload", type=int, default=1, help="1 adds --no-op-offload; with op offload the GPU reads "
                "the mapped expert pages for long prompts, and those pages are cached outside the run's cgroup (whole GGUF resident)")
ap.add_argument("--ubatch", type=int, default=4096, help="-b and -ub; with the default 512, every 512 prompt tokens read every expert again")
ap.add_argument("--n-cpu-moe", type=int, default=-1, help="experts of the first N layers on the CPU (-1: --cpu-moe, all layers)")
a = ap.parse_args()
if a.budget_gib is not None: a.mem_cap_gib = a.budget_gib

GIB = 1 << 30
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) * 1024
    return 0
def cgroup_dir():
    for l in open("/proc/self/cgroup"):
        if l.startswith("0::"): return "/sys/fs/cgroup" + l.strip()[3:]
    return None
CG = cgroup_dir()
def cg_file():
    try:
        for l in open(f"{CG}/memory.stat"):
            if l.startswith("file "): return int(l.split()[1])
    except Exception: pass
    return 0

if a.mem_cap_gib > 0 and CG and "phasor_bench" in CG:
    cur = open(f"{CG}/memory.max").read().strip()
    want = int(a.mem_cap_gib * GIB)
    if cur == "max" or want < int(cur):
        subprocess.run(["sudo", "-n", "tee", f"{CG}/memory.max"], input=str(want).encode(),
                       stdout=subprocess.DEVNULL, check=True)

import glob as _glob
for _p in _glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.gguf)), "*.gguf")):
    try:
        _fd = os.open(_p, os.O_RDONLY); os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(_fd)
    except OSError: pass
a0 = avail(); peak = {"total": 0, "drop": 0, "file": 0}; stop = False
def sampler():
    while not stop:
        d, f = a0 - avail(), cg_file()
        peak["total"] = max(peak["total"], d + f); peak["drop"] = max(peak["drop"], d); peak["file"] = max(peak["file"], f)
        time.sleep(0.2)
threading.Thread(target=sampler, daemon=True).start()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tokenizer)
work = json.load(open(a.workload))
if a.limit: work = work[:a.limit]
ctx = a.batch * (a.max_prompt + a.max_new + 64)
cmd = [a.server, "-m", a.gguf, "--load-mode", "mmap"] + (["--cpu-moe"] if a.n_cpu_moe < 0 else ["--n-cpu-moe", str(a.n_cpu_moe)]) + ["-ngl", "999", "-c", str(ctx), "-np", str(a.batch),
       "-cram", str(a.cache_ram)] + (["--no-op-offload"] if a.no_op_offload else []) + ["-b", str(a.ubatch), "-ub", str(a.ubatch),  "-t", str(a.threads), "--host", "127.0.0.1", "--port", str(a.port)]
print("SERVER " + " ".join(cmd), flush=True)
t0 = time.time()
srv = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
URL = f"http://127.0.0.1:{a.port}"
def die(msg, code=1):
    print(msg, file=sys.stderr, flush=True); srv.kill(); os._exit(code)
while True:
    if srv.poll() is not None: die(f"llama-server exited rc={srv.returncode}")
    try:
        if json.load(urllib.request.urlopen(URL + "/health", timeout=2)).get("status") == "ok": break
    except Exception: pass
    if time.time() - t0 > 3600: die("llama-server not ready in 1 h")
    time.sleep(1)
load_s = time.time() - t0


def one(ids, new):
    body = json.dumps({"prompt": ids, "n_predict": new, "temperature": 0.0, "top_k": 1, "ignore_eos": True,
                       "cache_prompt": False, "stream": True, "return_tokens": True, "samplers": ["top_k"]}).encode()
    req = urllib.request.Request(URL + "/completion", data=body, headers={"Content-Type": "application/json"})
    ts = time.time(); times, out = [], []
    with urllib.request.urlopen(req, timeout=21600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            ev = json.loads(line[5:])
            toks = ev.get("tokens") or ([-1] if ev.get("content") and not ev.get("stop") else [])
            if toks:
                out += toks; times += [time.time()] * len(toks)
            if ev.get("stop"): break
    te = time.time()
    return ((times[0] - ts) if times else te - ts,
            ((times[-1] - times[0]) / (len(times) - 1) * 1e3) if len(times) > 1 else 0.0, te - ts, out)


GGUFS = sorted(_glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.gguf)), "*.gguf")))
def cg_read():
    try: return sum(int(f.split("=")[1]) for l in open(f"{CG}/io.stat") for f in l.split() if f.startswith("rbytes="))
    except Exception: return 0
def gguf_res():
    try:
        o = subprocess.run(["fincore", "--bytes", "--noheadings", "--raw", "--output", "RES"] + GGUFS, capture_output=True, text=True).stdout
        return sum(int(x) for x in o.split()) / GIB
    except Exception: return None
def cached():
    for l in open("/proc/meminfo"):
        if l.startswith("Cached:"): return int(l.split()[1]) * 1024 / GIB
def proc_read():
    try: return next(int(l.split()[1]) for l in open(f"/proc/{srv.pid}/io") if l.startswith("read_bytes:"))
    except Exception: return None
P0 = [proc_read()]
def proc_delta():
    p, P0[0] = P0[0], proc_read()
    return None if p is None or P0[0] is None else (P0[0] - p) / GIB
def diag(r0):
    return {"read_gib": (cg_read() - r0) / GIB, "read_proc_gib": proc_delta(), "cg_file_gib": cg_file() / GIB, "gguf_res_gib": gguf_res(), "host_cached_gib": cached()}

rows = []
items = []
for w in work:
    ids = tok(w["prompt"]).input_ids[:a.max_prompt]
    items.append((w["name"], ids, min(a.max_new, int(w.get("max_new", a.max_new)))))
if a.batch == 1:
    for name, ids, new in items:
        r0 = cg_read()
        ttft, tpot, rs, out = one(ids, new)
        rows.append({"name": name, "prompt_tok": len(ids), "new_tok": len(out), "ttft_s": ttft, "tpot_ms": tpot,
                     "request_s": rs, "out_ids": out, **diag(r0)})
        print("REQ " + json.dumps({k: v for k, v in rows[-1].items() if k != "out_ids"}), flush=True)
else:
    for g in range(0, len(items), a.batch):
        grp = items[g:g + a.batch]; res = [None] * len(grp)
        def go(i, it): res[i] = one(it[1], it[2])
        r0 = cg_read()
        th = [threading.Thread(target=go, args=(i, it)) for i, it in enumerate(grp)]
        ts = time.time(); [t.start() for t in th]; [t.join() for t in th]; te = time.time()
        rows.append({"names": [it[0] for it in grp], "batch": len(grp), "prompt_tok": [len(it[1]) for it in grp],
                     "new_tok": min(len(r[3]) for r in res), "ttft_s": max(r[0] for r in res),
                     "tpot_ms": max(r[1] for r in res), "request_s": te - ts})
        rows[-1]["tok_per_s"] = sum(len(r[3]) for r in res) / (te - ts); rows[-1].update(diag(r0))
        print("REQ " + json.dumps(rows[-1]), flush=True)
stop = True; time.sleep(0.3)
srv.terminate()
try: srv.wait(timeout=30)
except Exception: srv.kill()
n = len(rows)
res = {"system": "llamacpp", "budget_gib": a.mem_cap_gib, "load_s": load_s, "requests": n, "batch": a.batch,
       "ttft_s": sum(r["ttft_s"] for r in rows) / n, "tpot_ms": sum(r["tpot_ms"] for r in rows) / n,
       "request_s": sum(r["request_s"] for r in rows) / n, "peak_gib": peak["total"] / GIB,
       "peak_drop_gib": peak["drop"] / GIB, "peak_cgroup_file_gib": peak["file"] / GIB, "rows": rows}
if a.batch > 1:
    res["tok_per_s"] = sum(r["batch"] * r["new_tok"] for r in rows) / sum(r["request_s"] for r in rows)
json.dump(res, open(a.out, "w"), indent=1)
print(f"RESULT policy=llamacpp budget={a.mem_cap_gib:.2f} requests={n} ttft_s={res['ttft_s']:.4f} "
      f"tpot_ms={res['tpot_ms']:.3f} request_s={res['request_s']:.4f} peak_gib={res['peak_gib']:.2f} compute=measured", flush=True)
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
