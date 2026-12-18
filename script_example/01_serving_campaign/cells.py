import glob, json, os
import paths
R = paths.ROOT; OUT = paths.RESULTS; NETS = OUT + "/nets"; CODE = paths.CODE; SETUP = paths.SETUP
ZPY, TPY = paths.PY_HF4, paths.PY_HF5
WL = ("mmlu", "sharegpt", "longbench")
def fast(m, s):
    return s == "apex" and m != "mixtral8x7b" or s in ("flashmoe", "flashmoeB") and m == "qnext"
PHASOR_WIN = "0.125"
MODELS = {"qwen30b": dict(ck=paths.MODELS + "/qwen3_30b_a3b_aligned", py=ZPY, L=48, E=128, K=8, unit=9437184),
          "qnext": dict(ck=paths.MODELS + "/qwen3_next_80b_a3b_aligned", py=TPY, L=48, E=512, K=10, unit=6291456),
          "mixtral8x7b": dict(ck=paths.MODELS + "/mixtral_8x7b_aligned", py=ZPY, L=32, E=8, K=2, unit=352321536, slot=128, win=1.5, serve="serve_large.py")}
ABL = {"lru": ["--policy", "lru"], "lrupfree": ["--policy", "lru+pfree"], "pfall": ["--policy", "phasor+pfall"],
       "noprompt": ["--mix", "0"], "nopipe": ["--no-pipeline"], "norf": ["--no-resident-first"],
       "pread": ["--policy", "phasor+pread"], "copy": ["--policy", "phasor+copy"],
       "cum0": ["--policy", "lru+pread", "--no-pipeline"], "cum1": ["--policy", "lru", "--no-pipeline"],
       "n2": ["--depth", "1"], "n3": ["--depth", "2"]}


def trace(m, w):
    return f"{OUT}/prep/rt_{m}_{w}.npz"


def flash_net(m, w, S):
    if S >= MODELS[m]["E"]:
        S = MODELS[m]["E"] // 2
    return f"{NETS}/flash_{m}_{w}_s{S}.txt"


def slots(m, cache_gib):
    return int(cache_gib * 2**30 // MODELS[m]["unit"]) // MODELS[m]["L"]


def command(c, cache, out, limit=None, requests=None):
    m, w, s = c["model"], c["workload"], c["system"]; M = MODELS[m]
    held = [x for x in WL if x != w]
    if s == "zipmoe":
        a = [ZPY, f"{CODE}/baseline_systems/zipmoe_serve.py", "--budget-gib", f"{cache:.4f}", "--trace", f"{paths.ZIPMOE}/trace/{'mixtral' if m == 'mixtral8x7b' else 'qwen3'}_{w}_heldout.pt"] + (["--model-type", "mixtral"] if m == "mixtral8x7b" else [])
    else:
        a = [M["py"], f"{CODE}/{'serve_fast.py' if fast(m, s) else M.get('serve', 'serve.py')}", "--checkpoint", M["ck"], "--cache-gib", f"{cache:.4f}"]
        if s in ("flashmoe", "flashmoeB"): a += ["--system", "flashmoe", "--loader", "B" if s[-1] == "B" else "A", "--weights", c.get("weights") or flash_net(m, w, slots(m, cache))]
        elif s == "flashpolicy": a += ["--system", "phasor", "--policy", "flashmoe:" + flash_net(m, w, slots(m, cache))]
        elif s == "duoserve": a += ["--system", s, "--predictor", f"{NETS}/duo_{m}_{w}.pt", "--trace"] + [trace(m, x) for x in held]
        elif s == "finemoe": a += ["--system", s, "--maps", f"{OUT}/maps/{m}_{w}"]
        elif s in ("apex", "dummy", "phasor", "accelerate"): a += ["--system", s]
        elif s in ABL: a += ["--system", "phasor"] + ABL[s]
        else: raise ValueError(s)
    if "--system" in a and a[a.index("--system") + 1] == "phasor": a += ["--window-gib", PHASOR_WIN]
    if "slot" in M and "--system" in a and a[a.index("--system") + 1] == "phasor": a += ["--slot-mib", str(M["slot"])] + (["--window-gib", str(M["win"])] if "win" in M else [])
    a += ["--workload", f"{paths.WORKLOADS}/{w}.json", "--out", out] + c.get("opts", [])
    if limit: a += ["--limit-gib", f"{limit:.4f}"]
    if requests is not None: a += ["--requests", ",".join(map(str, requests))]
    return a
