import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
TRACE = paths.RESULTS + "/prep/rt_qwen30b_%s.npz"
SWEEP = "0.05 0.1 0.14 0.2 0.25 0.3 0.4 0.465 0.5 0.6 0.8".split()
KINDS = {"phasor": "1:.5:.5:8", "phasor_histall": "1:.5:.5:8:a", "reconly": "1:0:0:8", "promonly": "0:1:0:0",
         "histonly": "0:0:1:0", "no_prompt": "1:0:1:8", "no_prefill_signals": "1:0:1:8:n",
         "no_prefill_recency": "1:.5:.5:8:n", "lfu_all": "lfu_all", "lfu_decode": "lfu_decode", "lru_layer": "lru_layer"}
PARAMS = {"phasor:%g:%d" % (a, h): "1:%g:%g:%d" % (a, 1 - a, h) for h in (2, 8, 32) for a in (0, .25, .5, .75, 1)}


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


with tempfile.TemporaryDirectory() as tmp:
    exe = os.path.join(tmp, "sim_layer")
    subprocess.run(["g++", "-O2", "-o", exe, os.path.join(HERE, "sim_layer.cpp")], check=True)
    for w in sys.argv[1:] or ("mmlu", "sharegpt", "longbench"):
        trace = os.path.join(tmp, w + ".bin"); export(w, trace)
        pts = {f: {"frac": float(f)} for f in SWEEP}
        for kinds, fracs in ((KINDS, SWEEP), (PARAMS, ["0.14", "0.465"])):
            for name, k in kinds.items():
                out = subprocess.run([exe, trace, "0", "2", k, *fracs], check=True, capture_output=True, text=True).stdout
                for f, l in zip(fracs, out.splitlines()):
                    m, p = map(float, l.split())
                    pts[f][name] = {"decode_miss": round(m / 100, 5)}
                    if name in ("phasor", "lru_layer"):
                        pts[f][name]["prefill_nonresident"] = round(p / 100, 5)
        os.makedirs(paths.RESULTS + "/replay", exist_ok=True)
        json.dump({"trace": "rt_qwen30b_%s" % w, "points": list(pts.values())},
                  open(paths.RESULTS + "/replay/qwen30b_%s.json" % w, "w"), indent=1)
        print(w, "done", flush=True)
