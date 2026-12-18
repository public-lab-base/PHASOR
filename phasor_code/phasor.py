import time
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import Layout, build_model, ext, route

PROFILE = None


def _pf(phase, part, dt):
    d = PROFILE.setdefault(phase, {})
    d[part] = d.get(part, 0.0) + dt


class PhasorMoE(nn.Module):

    def __init__(self, gate, layer, n_experts, top_k, norm_topk, engine, ranges, returns_logits, pipeline=True,
                 shared_expert=None, shared_expert_gate=None, layout=None, resident_first=True, depth=3):
        super().__init__()
        self.gate = gate
        self.layer, self.E, self.k, self.norm = layer, n_experts, top_k, norm_topk
        self.engine, self.ranges, self.returns_logits = engine, ranges, returns_logits
        self.pipeline = pipeline
        self.layout = layout
        self.resident_first, self.depth = resident_first, depth
        self.shared_expert, self.shared_expert_gate = shared_expert, shared_expert_gate

    def forward(self, hidden_states):
        b, s, h = hidden_states.shape
        x = hidden_states.view(-1, h)
        logits = self.gate(x)
        w = F.softmax(logits, dim=1, dtype=torch.float)
        w, sel = torch.topk(w, self.k, dim=-1)
        if self.norm:
            w = w / w.sum(dim=-1, keepdim=True)
        w = w.to(x.dtype)
        prefill = self.engine.is_prefill()
        prof = PROFILE is not None
        if prof:
            torch.cuda.synchronize(); t_blk = time.perf_counter(); phase = "prefill" if prefill else "decode"
        experts, counts, where = route(sel, self.k)
        if prefill:
            self.engine.note_prefill(self.layer, experts, counts)
        out = torch.zeros_like(x)
        rf = self.pipeline and self.resident_first
        if rf:
            mask = self.engine.resident(self.layer, experts)
            hit = [e for e, m in zip(experts, mask) if m]
            miss = [e for e, m in zip(experts, mask) if not m]
        else:
            hit, miss = [], experts
        chunks, n, most = [], self.ranges, len(miss)
        if self.pipeline: most = -(-most // self.depth)
        for e in miss:
            r = len(self.layout.reads[self.layer, e])
            if n + r > self.ranges or len(chunks[-1]) >= most: chunks.append([]); n = 0
            chunks[-1].append(e); n += r
        ys, order = {}, experts[::-1]

        def run(ch, ws):
            for e, raw in zip(ch, ws):
                g, u, d = self.layout.weights(self.layer, e, raw)
                tok, kk = where[e]
                xe = x[tok]
                y = F.linear(F.silu(F.linear(xe, g)) * F.linear(xe, u), d)
                if rf:
                    ys[e] = (tok, y * w[tok, kk, None])
                    while order and order[-1] in ys:
                        tok, y = ys.pop(order.pop())
                        out.index_add_(0, tok, y)
                else:
                    out.index_add_(0, tok, y * w[tok, kk, None])

        def take(h):
            if prof:
                torch.cuda.synchronize(); t1 = time.perf_counter()
                st0 = self.engine.stats()
            ws = self.engine.collect(h, prefill)
            if prof:
                t2 = time.perf_counter(); _pf(phase, "wait", t2 - t1)
                st1 = self.engine.stats()
                _pf(phase, "hits", st1[0] - st0[0]); _pf(phase, "misses", st1[1] - st0[1])
                _pf(phase, "read_gib", (st1[2] - st0[2]) / 2**30)
                return ws, t2
            return ws, None

        flying, todo = deque(), deque(chunks)

        def feed():
            while todo and len(flying) < self.depth:
                flying.append(self.engine.submit(self.layer, todo.popleft()))
        if self.pipeline: feed()
        sh = None
        if self.shared_expert is not None:
            sh = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        if hit:
            ws, t2 = take(self.engine.submit(self.layer, hit))
            run(hit, ws)
            if prof:
                torch.cuda.synchronize(); _pf(phase, "expert", time.perf_counter() - t2)
        for ch in chunks:
            if self.pipeline:
                h1 = flying.popleft()
            else:
                torch.cuda.synchronize(); h1 = self.engine.submit(self.layer, ch)
            ws, t2 = take(h1)
            run(ch, ws); self.engine.computed(h1)
            if self.pipeline: feed()
            if prof:
                torch.cuda.synchronize(); _pf(phase, "expert", time.perf_counter() - t2)
        if sh is not None:
            out = out + sh
        if prof:
            torch.cuda.synchronize(); _pf(phase, "moe", time.perf_counter() - t_blk); _pf(phase, "layers", 1)
        out = out.view(b, s, h)
        return (out, logits) if self.returns_logits else out


def build(ckpt, cache_gib, window_gib=0.5, slot_mib=4, policy="phasor", mix=0.5, rec_half=8.0, w_rec=1.0,
          pipeline=True, resident_first=True, depth=3):
    from transformers import AutoConfig
    lay = Layout(ckpt, AutoConfig.from_pretrained(ckpt))
    if "+pread" in policy: cache_gib = max(0.0, cache_gib - window_gib)
    eng = ext().Engine(lay.files, lay.L, lay.E, window_gib, slot_mib, cache_gib, policy, mix, rec_half, w_rec)
    for (l, e), reads in lay.reads.items():
        eng.add_unit(l, e, reads)
    eng.finalize()
    ranges = max(4, int(window_gib * 1024 / slot_mib) // 4)
    model, tok = build_model(lay, lambda l, gate, sx, sg: PhasorMoE(
        gate, l, lay.E, lay.K, lay.norm, eng, ranges, lay.returns_logits, pipeline, sx, sg, lay, resident_first, depth))
    model.register_forward_pre_hook(lambda m, a: eng.step())
    return model, tok, eng, lay
