import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import paths

SRC = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(paths.RESULTS, "replay")
os.makedirs(HERE, exist_ok=True)
TRACE = paths.RESULTS + "/prep/rt_qnext_%s.npz"
SIM_LAYER = os.path.join(SRC, "sim_layer.cpp")
SIM_CACHE = os.path.join(SRC, "sim_cache.py")
RUNS = paths.RESULTS + "/runs/qnext"
SWEEP = ["0.05", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"]
KINDS = {"phasor": "1:.5:.5:8", "phasor_histall": "1:.5:.5:8:a", "reconly": "1:0:0:8", "promonly": "0:1:0:0",
         "histonly": "0:0:1:0", "no_prompt": "1:0:1:8", "lfu_all": "lfu_all", "lfu_decode": "lfu_decode", "lru_layer": "lru_layer"}
PARAMS = {"phasor:%g:%d" % (a, h): "1:%g:%g:%d" % (a, 1 - a, h) for h in (2, 8, 32) for a in (0, .25, .5, .75, 1)}
CACHE_KINDS = "lru,lfu,wtinylfu,s3fifo,sieve,lru_pfree,lfu_pfree,wtinylfu_pfree,s3fifo_pfree,sieve_pfree"


def run_fracs(w):
    out = {}
    for p in (5, 20, 40):
        st = json.load(open(f"{RUNS}/{w}/{p:03d}/phasor.status"))
        c = [t["cache"] for t in st["tries"] if t["status"] == "ok"][-1]
        out[p] = "%.4f" % (c / 144.0)
    return out


def export(w, path):
    d = np.load(TRACE % w, allow_pickle=True)
    L, E = int(d["n_layers"]), int(d["n_experts"])
    tag, lay, pos, ex = d["tag"], d["layer"].astype(int), d["pos"], d["expert"].astype(int)
    reqs = {}
    for i, t in enumerate(d["tags"]):
        n, ph = t.rsplit("/", 1); reqs.setdefault(n, {})[ph] = i
    R = [p for p in reqs.values() if "prefill" in p and "decode" in p]
    v = [L, E, len(R)]
    for p in R:
        pm, dm = tag == p["prefill"], tag == p["decode"]
        v += np.bincount((lay[pm][:, None] * E + ex[pm]).ravel(), minlength=L * E).tolist()
        ids, dp = lay[dm][:, None] * E + ex[dm], pos[dm]
        steps = [np.unique(ids[dp == q].ravel()) for q in np.unique(dp)]
        v.append(len(steps))
        for s in steps:
            v.append(len(s)); v += s.tolist()
    np.array(v, np.int32).tofile(path)


def build():
    for src, exe in ((SIM_LAYER, "sim_layer"), (os.path.join(SRC, "belady.cpp"), "belady")):
        subprocess.run(["g++", "-O2", "-o", os.path.join(HERE, exe), src], check=True)


def layer_replay(w):
    trace = os.path.join(HERE, w + ".bin")
    if not os.path.exists(trace):
        export(w, trace)
    rf = run_fracs(w); fracs = sorted(set(SWEEP) | set(rf.values()), key=float)
    pts = {f: {"frac": float(f)} for f in fracs}

    jobs = [(n, k, fracs) for n, k in KINDS.items()] + [(n, k, sorted(set(rf.values()), key=float)) for n, k in PARAMS.items()]

    def one(job):
        name, k, fr = job
        out = subprocess.run([os.path.join(HERE, "sim_layer"), trace, "0", "2", k, *fr], check=True, capture_output=True, text=True).stdout
        return name, fr, out
    with ThreadPoolExecutor(3) as ex:
        for name, fr, out in ex.map(one, jobs):
            for f, l in zip(fr, out.splitlines()):
                m, p = map(float, l.split())
                pts[f][name] = {"decode_miss": round(m / 100, 5), "prefill_nonresident": round(p / 100, 5)}
    out = subprocess.run([os.path.join(HERE, "belady"), trace, "2", *fracs], check=True, capture_output=True, text=True).stdout
    for f, l in zip(fracs, out.splitlines()):
        _, lru, bel = l.split()[:3]
        pts[f]["lru_decode_only"] = {"decode_miss": round(float(lru) / 100, 5)}
        pts[f]["belady"] = {"decode_miss": round(float(bel) / 100, 5)}
    json.dump({"trace": TRACE % w, "run_fracs": rf, "points": list(pts.values())}, open(os.path.join(HERE, f"qnext_{w}.json"), "w"), indent=1)
    print(w, "layer replay done", flush=True)


def cache_replay(w):
    rf = run_fracs(w)
    out = subprocess.run([sys.executable, "-I", SIM_CACHE, TRACE % w, ",".join(sorted(set(rf.values()), key=float)), CACHE_KINDS],
                         check=True, capture_output=True, text=True).stdout
    open(os.path.join(HERE, f"cache_qnext_{w}.json"), "w").write(out)
    print(w, "cache replay done", flush=True)


if __name__ == "__main__":
    ws = sys.argv[1:] or ["mmlu", "sharegpt", "longbench"]
    build()
    with ThreadPoolExecutor(len(ws) * 2) as ex:
        fs = [ex.submit(layer_replay, w) for w in ws] + [ex.submit(cache_replay, w) for w in ws]
        for f in fs:
            f.result()
