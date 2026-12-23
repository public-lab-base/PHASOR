import hashlib, json, os, subprocess, sys
import paths
import campaign as C
from cells import WL, ZPY

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = paths.LLAMACPP + "/build/bin/llama-server"
GG = paths.MODELS + "/gguf"
OUT = paths.RESULTS + "/llamacpp"
NEXT_URL = "https://huggingface.co/unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF/resolve/6688872b7a4e5eb8a121ceea08009530a024ba1d/BF16/"
NEXT_FILES = [("Qwen3-Next-80B-A3B-Instruct-BF16-00001-of-00004.gguf", "22e94460fe5f5ec6ae2f69647dfeb077bd38556e0d11de5997726f9cb95da265"),
              ("Qwen3-Next-80B-A3B-Instruct-BF16-00002-of-00004.gguf", "ef9b90614a3296c558f22616fbdb6461122634cca3f197607420dc7b0a3ca876"),
              ("Qwen3-Next-80B-A3B-Instruct-BF16-00003-of-00004.gguf", "f22722d3d220c371603f4fa29fd9cc1dd4e2a3e269821cad4e6905dd6e848969"),
              ("Qwen3-Next-80B-A3B-Instruct-BF16-00004-of-00004.gguf", "8ccd8d6621de86a81e145004dfc4d3648de9c0c9645798bbedc4fada2e25a59d")]
MODELS = {
    "qnext": dict(gguf=f"{GG}/{NEXT_FILES[0][0]}", tok=paths.MODELS + "/qwen3_next_80b_a3b", pcts=(5, 20, 40, 60), wls=WL),
    "qwen30b": dict(gguf=f"{GG}/Qwen3-30B-A3B-BF16-00001-of-00002.gguf", tok=paths.MODELS + "/qwen3_30b_a3b", pcts=(5, 20, 40, 60, 100), wls=WL),
    "mixtral8x7b": dict(gguf=f"{GG}/mixtral_8x7b_bf16.gguf", tok=paths.MODELS + "/mixtral_8x7b", pcts=(40,), wls=("mmlu",)),
}
BATCHES = [("qnext", "sharegpt", 40, b) for b in (4, 8)]


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def prepare():
    os.makedirs(GG, exist_ok=True)
    for f, digest in NEXT_FILES:
        p = f"{GG}/{f}"
        if not os.path.exists(p):
            subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "20", "-C", "-", "-sS", "-o", p + ".part", NEXT_URL + f], check=True)
            os.replace(p + ".part", p)
        if sha256(p) != digest: raise SystemExit(f"checksum mismatch: {p}")
    g = MODELS["mixtral8x7b"]["gguf"]
    if not os.path.exists(g):
        subprocess.run([ZPY, paths.LLAMACPP + "/convert_hf_to_gguf.py", MODELS["mixtral8x7b"]["tok"], "--outtype", "bf16", "--outfile", g + ".part"], check=True)
        os.replace(g + ".part", g)
    for m, d in MODELS.items():
        print(m, d["gguf"], "ok" if os.path.exists(d["gguf"]) else "missing")


def limit(m, w, p): return p / 100 * C.SIZE[m] + C.ALLOW["allowance_gib"][m][w]
def path(m, w, p, tag=""): return f"{OUT}/{m}/{w}/{p:03d}{tag}"


def one(m, w, p, tag="", batch=1, n=0):
    out = path(m, w, p, tag)
    if (C.load(out + ".status") or {}).get("status"): return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lim = limit(m, w, p)
    cmd = [ZPY, HERE + "/llamacpp_serve.py", "--ubatch", "4096", "--no-op-offload", "1", "--cache-ram", "0", "--n-cpu-moe", "-1",
           "--server", BIN, "--gguf", MODELS[m]["gguf"], "--tokenizer", MODELS[m]["tok"], "--workload", f"{paths.WORKLOADS}/{w}.json",
           "--out", out + ".json"] + (["--limit", str(n)] if n else []) + (["--batch", str(batch)] if batch > 1 else [])
    if os.path.exists(out + ".json"): os.remove(out + ".json")
    subprocess.run([sys.executable, paths.CODE + "/memcap.py", "final", f"{lim:.4f}", out + ".mem", "--timeout", "43200",
                    "--log", out + ".log", "--", *cmd], stdout=subprocess.DEVNULL)
    mem, res = C.load(out + ".mem"), C.load(out + ".json")
    st = mem["status"] if mem else "failed"
    if st == "ok" and not res: st = "failed"
    if st == "over_limit": st = "OOM"
    json.dump(dict(status=st, limit=lim, batch=batch, mem=mem), open(out + ".status", "w"), indent=1)
    print(m, w, f"{p}%{tag}", st, flush=True)


def summary(m, w, p, tag=""):
    st = (C.load(path(m, w, p, tag) + ".status") or {}).get("status")
    res = C.load(path(m, w, p, tag) + ".json")
    if st != "ok" or not res: return st or "-"
    rs = res["rows"] if p == 100 else res["rows"][1:]
    mean = lambda k: sum(r[k] for r in rs) / len(rs)
    reads = mean("read_proc_gib") if rs and rs[0].get("read_proc_gib") is not None else float("nan")
    return f"request {1000 * mean('request_s'):,.0f} ms  TTFT {1000 * mean('ttft_s'):,.0f} ms  TPOT {mean('tpot_ms'):,.0f} ms  reads {reads:.1f} GiB"


def conditions():
    for m, d in MODELS.items():
        for p in d["pcts"]:
            for w in d["wls"]: yield m, w, p, "", 1
    for m, w, p, b in BATCHES: yield m, w, p, f"_b{b}", b


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "prepare": prepare(); return
    if mode == "smoke": one("qwen30b", "mmlu", 40, "_smoke", n=4); print(summary("qwen30b", "mmlu", 40, "_smoke")); return
    if mode == "run":
        for m, w, p, tag, b in conditions(): one(m, w, p, tag, b)
    for m, w, p, tag, b in conditions():
        if b > 1:
            res = C.load(path(m, w, p, tag) + ".json") or {}
            print(f"{m:12s} {w:10s} {p:3d}%{tag:4s} {res.get('tok_per_s', float('nan')):.2f} tokens/s")
        else:
            print(f"{m:12s} {w:10s} {p:3d}%{tag:4s} {summary(m, w, p, tag)}")


if __name__ == "__main__":
    main()
