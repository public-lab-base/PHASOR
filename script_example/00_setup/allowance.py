import json, sys
import campaign as C
from cells import OUT, WL
F = f"{OUT}/prep/allowance.json"; A = C.load(F, dict(allowance_gib={}, model_gib={}, detail={}))
for m, s in (("qwen30b", "accelerate"), ("qwen30b", "dummy"), ("qnext", "dummy")) + (tuple(tuple(x.split("/")) for x in sys.argv[1:])):
    for w in WL:
        k = f"{m}/{w}/{s}"
        if k in A["detail"]: continue
        mem, r = C.execute(dict(model=m, workload=w, system=s, tag=s, opts=[]), 80 if s == "accelerate" else 0, 100, f"{OUT}/size/allow_{k.replace('/', '_')}", [C.longest(m, w)], cap=False)
        if not r: print("FAILED", k, mem["status"]); continue
        ex = r["expert_gib"] if s == "accelerate" else r["unit_bytes"] / 2**30
        other = max(r["other_gib"], mem["peak_gib"]["unreclaimable"] - r["torch_peak_reserved_gib"])
        A["detail"][k] = dict(gib=other + r["torch_peak_allocated_gib"] - ex, reserved_gib=mem["peak_gib"]["unreclaimable"] - ex, other=other, host=mem["peak_gib"]["host"], tokens=r["rows"][0]["prompt_tok"])
        A["model_gib"][m] = r["model_gib"]
        if s == "dummy": A["allowance_gib"].setdefault(m, {})[w] = A["detail"][k]["gib"]
        json.dump(A, open(F, "w"), indent=1); print(k, {a: round(b, 2) for a, b in A["detail"][k].items()}, flush=True)
