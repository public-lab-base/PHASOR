import json, os, struct
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "engine")
CUDA = os.environ.get("CUDA_TARGET", "/usr/local/cuda-13.0/targets/sbsa-linux")
_ext = None
DT = {"BF16": 0, "I32": 1, "F16": 2}
TORCH_DT = {0: torch.bfloat16, 1: torch.int32, 2: torch.float16}


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        e = os.path.join(HERE, "engine")
        _ext = load(name="phasor_ext", sources=[os.path.join(e, f) for f in ("phasor_ext.cpp", "staging.cu", "admit_copy.cu", "dequant_gptq.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_110,code=sm_110"], extra_include_paths=[LIB, CUDA + "/include"],
                    extra_cflags=["-O3", "-std=c++17"],
                    extra_ldflags=[f"-L{CUDA}/lib", f"-Wl,-rpath,{CUDA}/lib", "-lcudart", "-luring", "-lcufile"],
                    build_directory=os.path.join(e, "build"), verbose=False)
    return _ext


def safetensors_index(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n))
    return {k: (8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["shape"], v["dtype"])
            for k, v in hdr.items() if k != "__metadata__"}


def arch_of(cfg):
    a = cfg.architectures[0].lower()
    if "qwen3moe" in a or "qwen3next" in a:
        if cfg.decoder_sparse_step != 1 or cfg.mlp_only_layers: raise RuntimeError("dense layers are not supported")
        return (cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok, cfg.norm_topk_prob, "mlp",
                ("gate_proj", "up_proj", "down_proj"), False, "qwen3next" in a)
    if "mixtral" in a:
        return cfg.num_hidden_layers, cfg.num_local_experts, cfg.num_experts_per_tok, True, "block_sparse_moe", ("w1", "w3", "w2"), True, False
    raise RuntimeError("unsupported architecture " + a)


class Layout:

    def __init__(self, ckpt, cfg):
        self.ckpt, self.cfg = ckpt, cfg
        self.L, self.E, self.K, self.norm, self.attr, names, self.returns_logits, self.shared = arch_of(cfg)
        self.files = sorted(os.path.join(ckpt, f) for f in os.listdir(ckpt) if f.endswith(".safetensors"))
        self.idx = {k: (i, *v) for i, p in enumerate(self.files) for k, v in safetensors_index(p).items()}
        self.gptq = any(k.endswith(".qweight") for k in self.idx)
        self.reads, self.parts = {}, {}
        for l in range(self.L):
            for e in range(self.E):
                pre = f"model.layers.{l}.{self.attr}.experts.{e}."
                if not self.gptq:
                    self.reads[l, e] = [[f, o, n, s[0], s[1], DT[d]] for f, o, n, s, d in (self.idx[pre + m + ".weight"] for m in names)]
                    continue
                rd, part = [], [None] * 3
                for m in names:
                    f, o, n, s, d = self.idx[pre + m + ".qweight"]; assert d == "I32" and o % 4 == 0
                    rd.append([f, o, n, s[0], s[1], 1])
                for m in sorted(names, key=lambda m: self.idx[pre + m + ".scales"][:2]):
                    f, o, n, s, d = self.idx[pre + m + ".scales"]; assert d == "F16" and o % 2 == 0
                    if rd[-1][5] == 2 and rd[-1][0] == f and rd[-1][1] + rd[-1][2] == o: rd[-1][2] += n
                    else: rd.append([f, o, n, 1, 0, 2])
                    r = len(rd) - 1; rd[r][4] = rd[r][2] // 2
                    i = names.index(m); part[i] = (i, r, (rd[r][2] - n) // 2, n // 2)
                self.reads[l, e] = rd; self.parts[l, e] = part
        self.unit_bytes = max(sum(r[2] for r in v) for v in self.reads.values())
        self.model_bytes = sum(os.path.getsize(p) for p in self.files)
        self.expert_bytes = sum(r[2] for v in self.reads.values() for r in v)

    def weights(self, l, e, ws):
        if not self.gptq: return ws
        f = ext().dequant_gptq; out = []
        for i, r, a, n in self.parts[l, e]:
            q = ws[i]; out.append(f(q, ws[r].view(-1)[a:a + n], q.shape[0] * 8, q.shape[1]))
        return out


def route(sel, K):
    v, perm = torch.sort(sel.reshape(-1), stable=True)
    ids, cnt = torch.unique_consecutive(v, return_counts=True)
    ids, cnt = torch.stack((ids, cnt)).tolist()
    tok, kk = torch.div(perm, K, rounding_mode="floor").split(cnt), torch.remainder(perm, K).split(cnt)
    return ids, cnt, {e: (t, k) for e, t, k in zip(ids, tok, kk)}


class QuantLinear(nn.Module):
    def __init__(self, q, s):
        super().__init__(); self.register_buffer("q", q); self.register_buffer("s", s)

    def forward(self, x):
        return F.linear(x, ext().dequant_gptq(self.q, self.s, self.q.shape[0] * 8, self.q.shape[1]))


def build_model(layout, block):
    import transformers
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = layout.cfg
    if hasattr(cfg, "quantization_config"): del cfg.quantization_config
    dt = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa", **{dt: torch.bfloat16})
    for l, layer in enumerate(model.model.layers):
        old = getattr(layer, layout.attr)
        gate = nn.Linear(getattr(old.gate, "in_features", cfg.hidden_size), getattr(old.gate, "out_features", layout.E),
                         bias=False, device="cuda", dtype=torch.bfloat16)
        sx = (old.shared_expert, old.shared_expert_gate) if layout.shared else (None, None)
        setattr(layer, layout.attr, block(l, gate, *sx))
    for p in layout.files:
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".experts." in k or k.startswith("mtp.") or k.endswith((".qzeros", ".g_idx", ".scales")): continue
                if k.endswith(".qweight"):
                    name = k[:-8]; q = f.get_tensor(k).cuda(); fi, *_ = layout.idx[name + ".scales"]
                    with safe_open(layout.files[fi], framework="pt", device="cpu") as g: s = g.get_tensor(name + ".scales").cuda()
                    parent, leaf = name.rsplit(".", 1); setattr(model.get_submodule(parent), leaf, QuantLinear(q, s)); continue
                set_module_tensor_to_device(model, k, "cuda", value=f.get_tensor(k), dtype=torch.bfloat16)
    for name, buf in list(model.named_buffers()):
        mod = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        mod._buffers[name.rsplit(".", 1)[-1]] = buf.to("cuda")
    if hasattr(model, "tie_weights"): model.tie_weights()
    left = [n for n, p in model.named_parameters() if p.device.type != "cuda"]
    if left: raise RuntimeError(f"parameters not loaded: {left[:5]}")
    return model.eval(), AutoTokenizer.from_pretrained(layout.ckpt)
