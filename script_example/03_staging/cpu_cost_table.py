import re, collections
import paths
R = paths.RESULTS + "/staging"
NAME = {"phasor": "phasor", "cufile": "cufile", "pread+copy": "pread+copy",
        "mmap-cpu": "mmap-cpu", "uvm": "uvm", "mmap-gpu": "mmap-gpu"}
ORDER = list(NAME)
NOTES = []
EXCLUDE = {}


def parse(path):
    rows = collections.defaultdict(list); fails = []; base = 0.0; run = ""
    for ln in open(path):
        if ln.startswith("NOTE"): NOTES.append(ln[5:].strip())
        elif ln.startswith("RUN"): run = ln.strip()
        elif ln.startswith("BASE"): base = float(ln.split("=")[1])
        elif ln.startswith("FAILED"): fails.append(f"{run} {ln.strip()}")
        elif ln.startswith("CPU ") and run in EXCLUDE.get(path.rsplit("/", 1)[-1], ()):
            NOTES.append(f"excluded (disturbed by a drop_caches during the run): {path.rsplit('/', 1)[-1]} {run}")
        elif ln.startswith("CPU "):
            kv = dict(x.split("=", 1) for x in ln.split()[1:])
            d = {k: float(v) for k, v in kv.items() if k != "backend"}
            d["net_cores"] = max(0.0, d["machine_cores"] - base)
            d["machine_s_per_gib"] = d["net_cores"] * d["wall_s"] / d["gib"]
            rows[(kv["backend"], int(kv["item"]))].append(d)
    return rows, fails


def size(b):
    return f"{b >> 20} MiB" if b >= 1 << 20 else f"{b >> 10} KiB"


def table(rows, sizes):
    out = ["| backend | read size | GiB/s | user s/GiB | sys s/GiB | avg cores | machine s/GiB | machine cores |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for it in sizes:
        for b in ORDER:
            v = rows.get((b, it))
            if not v: continue
            m = lambda k: sum(x[k] for x in v) / len(v)
            out.append(f"| {NAME[b]} | {size(it)} | {m('gibps'):.3f} | {m('user_s_per_gib'):.3f} | "
                       f"{m('sys_s_per_gib'):.3f} | {m('avg_cores'):.2f} | {m('machine_s_per_gib'):.3f} | "
                       f"{m('net_cores'):.2f} |")
    return out


micro, mf = parse(f"{R}/CPU_COST/micro.log")
real, rf = parse(f"{R}/CPU_COST/real.log")
doc = ["# CPU cost of each data path", "",
       "Logs: `CPU_COST/micro.log` (run_data_paths.sh) and `CPU_COST/real.log` (run_expert_reads.sh).", "",
       "- **user / sys s/GiB**: `getrusage(RUSAGE_SELF)` over the timed region divided by GiB read, all threads of the process.",
       "- **avg cores**: (user + sys) / wall.",
       "- **machine s/GiB, machine cores**: busy time of the whole machine from `/proc/stat` minus the idle baseline measured",
       "  for 3 s before each run. GPU fault handling and completion interrupts run outside the process and appear only here.",
       "",
       "## Read-size sweep (4 GiB per run over a 16 GiB span)", ""] + table(micro, sorted({k[1] for k in micro}))
import os
if os.path.exists(f"{R}/CPU_COST/micro_iters128.log"):
    m2, f2 = parse(f"{R}/CPU_COST/micro_iters128.log"); mf += f2
    doc += ["", "## Read-size sweep (512 MiB per run)", ""] + table(m2, sorted({k[1] for k in m2}))
doc += ["", "## Expert reads (Qwen3-30B-A3B BF16, 8 of 128 experts, skew 0.8, batch 8, 2 GiB window = 512 x 4 MiB slots, 8 GiB cgroup)", ""]
doc += table(real, sorted({k[1] for k in real}))
if NOTES:
    doc += ["", "## Notes", ""] + [f"- {x}" for x in NOTES]
if mf or rf:
    doc += ["", "## Failed runs", ""] + [f"- `{x}`" for x in mf + rf]
open(f"{R}/CPU_COST.md", "w").write("\n".join(doc) + "\n")
print("\n".join(doc))
