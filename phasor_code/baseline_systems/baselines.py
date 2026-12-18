import os, threading
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import TORCH_DT, Layout, build_model, ext, route

PAGE, PIECE, GROUP = 4096, 1 << 20, 16


def expert_ffn(x, g, u, d):
    return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)


class Slots:

    def __init__(self, lay, n):
        self.lay, self.n, self.unit = lay, n, lay.unit_bytes
        self.buf = torch.empty(n * self.unit, dtype=torch.uint8, device="cuda")
        self.free = deque((i, None) for i in range(n))

    def take(self, stream=None):
        i, ev = self.free.popleft()
        if ev is not None and stream is not None: stream.wait_event(ev)
        return i

    def give(self, i, ev=None): self.free.append((i, ev))

    def parts(self, i, l, e):
        out, p = [], i * self.unit
        for _, _, n, r, c, dt in self.lay.reads[l, e]:
            out.append(self.buf[p:p + n].view(TORCH_DT[dt]).view(r, c)); p += n
        return out


class Reader:
    def __init__(self, lay, kind="A", stages=GROUP):
        self.lay, self.kind = lay, kind
        self.fds = [os.open(p, os.O_RDONLY | os.O_DIRECT) for p in lay.files]
        self.threads = {"A": 8, "B": 16}[kind]
        self.pool = ThreadPoolExecutor(self.threads)
        self.span = max(sum((r[1] + r[2] + PAGE - 1) // PAGE * PAGE - r[1] // PAGE * PAGE for r in v) for v in lay.reads.values())
        self.host = ext().pinned(stages * self.span) if stages else None
        self.stage = deque((i, None) for i in range(stages)); self.cv = threading.Condition()
        self.bytes_read = 0; self.lock = threading.Lock()

    def _work(self, pieces):
        for fd, mv, off, need in pieces:
            done = 0
            while done < need:
                got = os.preadv(fd, [mv[done:]], off + done)
                if got <= 0 or (got % PAGE and done + got < need): raise IOError(f"short O_DIRECT read: {got} at {off + done}")
                done += got

    def _pieces(self, buf, l, e):
        pieces, views, q, total = [], [], 0, 0
        mv = memoryview(buf.numpy())
        for f, off, n, r, c, dt in self.lay.reads[l, e]:
            a, b = off // PAGE * PAGE, (off + n + PAGE - 1) // PAGE * PAGE
            for p in range(0, b - a, PIECE):
                k = min(PIECE, b - a - p)
                pieces.append((self.fds[f], mv[q + p:q + p + k], a + p, min(k, off + n - a - p)))
            views.append(buf[q + off - a:q + off - a + n]); q += b - a; total += n
        with self.lock: self.bytes_read += total
        return pieces, views

    def read_host(self, items):
        pieces, out = [], []
        for buf, l, e in items:
            p, v = self._pieces(buf, l, e); pieces += p; out.append(v)
        jobs = [self.pool.submit(self._work, pieces[t::self.threads]) for t in range(min(self.threads, len(pieces)))]
        for j in jobs: j.result()
        return out

    def _acquire(self):
        with self.cv:
            while not self.stage: self.cv.wait()
            i, ev = self.stage.popleft()
        if ev is not None: ev.synchronize()
        return i

    def _release(self, i, ev):
        with self.cv: self.stage.append((i, ev)); self.cv.notify()

    def _copy(self, views, dst, stream):
        ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(torch.cuda.current_stream())
        with ctx:
            for s, d in zip(views, dst): d.view(torch.uint8).view(-1).copy_(s, non_blocking=True)
            ev = torch.cuda.Event(); ev.record()
        return ev

    def load(self, items, stream=None):
        evs = []
        groups = [items] if self.kind == "B" else [[x] for x in items]
        for g in groups:
            st = [self._acquire() for _ in g]
            views = self.read_host([(self.host[s * self.span:(s + 1) * self.span], l, e) for s, (l, e, _) in zip(st, g)])
            for s, v, (_, _, dst) in zip(st, views, g):
                ev = self._copy(v, dst, stream); self._release(s, ev); evs.append(ev)
        return evs


class Counters:
    hits = misses = dec_hits = dec_misses = 0
    def count(self, hit, decode):
        if hit: self.hits += 1; self.dec_hits += decode
        else: self.misses += 1; self.dec_misses += decode


class FlashMoE(Counters):
    def __init__(self, lay, cache_bytes, weights, kind="A"):
        self.lay, self.r = lay, Reader(lay, kind)
        self.S = int(cache_bytes // lay.unit_bytes) // lay.L
        if self.S < 1: raise SystemExit("cache smaller than one slot per layer")
        self.slots = Slots(lay, self.S * lay.L + GROUP)
        self.cache = [OrderedDict() for _ in range(lay.L)]
        self.last = np.full((lay.L, lay.E), -1e9); self.freq = np.zeros((lay.L, lay.E)); self.step = 0
        lines = open(weights).read().split("\n"); k = 1; self.net = []
        for _ in range(int(lines[0])):
            r, c = map(int, lines[k].split())
            self.net.append((np.array(lines[k + 1].split(), float).reshape(r, c), np.array(lines[k + 2].split(), float))); k += 3

    def tick(self): self.step += 1

    def _score(self, X):
        for i, (W, b) in enumerate(self.net):
            X = X @ W.T + b
            if i < len(self.net) - 1: X = X / (1 + np.exp(-X))
        return X[:, 0]

    def _slot(self, l, e, experts, prefill):
        c = self.cache[l]
        if len(c) < self.S: s = self.slots.take()
        elif prefill: return self.slots.take(), False
        else:
            cand = [x for x in c if x not in experts]
            if not cand: return self.slots.take(), False
            fm = max(self.freq[l].max(), 1)
            X = np.array([[1.0 / (self.step - self.last[l, x] + 1), self.freq[l, x] / fm] for x in cand])
            s = c.pop(cand[int(np.argmax(self._score(X)))])
        c[e] = s
        return s, True

    def run(self, l, experts, prefill, compute):
        for e in experts: self.last[l, e] = self.step; self.freq[l, e] += 1
        c, k, inset = self.cache[l], 0, set(experts)
        while k < len(experts):
            grp, miss, temp = [], [], []
            while k < len(experts) and len(miss) < GROUP:
                e = experts[k]; k += 1; hit = e in c; self.count(hit, not prefill)
                if hit: s = c[e]
                else:
                    s, stays = self._slot(l, e, inset, prefill); miss.append((l, e, self.slots.parts(s, l, e)))
                    if not stays: temp.append(s)
                grp.append((e, s))
            if miss: self.r.load(miss)
            for e, s in grp: compute(e, self.slots.parts(s, l, e))
            if k < len(experts): torch.cuda.synchronize()
            for s in temp: self.slots.give(s)


class DuoPredictor(nn.Module):
    def __init__(self, E, hidden=256, depth=7):
        super().__init__(); layers, d = [], 3 * E
        for _ in range(depth - 1): layers += [nn.Linear(d, hidden), nn.ReLU()]; d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, E))
    def forward(self, x): return self.net(x)


def trace_stats(L, E, traces):
    pop = np.zeros((L, E)); aff = np.zeros((max(L - 1, 1), E, E))
    for p in traces:
        d = np.load(p, allow_pickle=True); dec = [i for i, t in enumerate(d["tags"]) if t.endswith("/decode")]
        m = np.isin(d["tag"], dec); lay, ex = d["layer"][m].astype(int), d["expert"][m].astype(int)
        key = d["tag"][m].astype(np.int64) << 32 | d["pos"][m].astype(np.int64)
        np.add.at(pop, (np.repeat(lay, ex.shape[1]), ex.reshape(-1)), 1)
        _, inv = np.unique(key, return_inverse=True); T = inv.max() + 1
        tab = np.full((T, L, ex.shape[1]), -1); tab[inv, lay] = ex
        for l in range(L - 1):
            ok = (tab[:, l, 0] >= 0) & (tab[:, l + 1, 0] >= 0); a, b = tab[ok, l], tab[ok, l + 1]
            np.add.at(aff[l], (np.repeat(a, b.shape[1], 1).reshape(-1), np.tile(b, (1, a.shape[1])).reshape(-1)), 1)
    return pop, aff


class DuoServe(Counters):
    def __init__(self, lay, cache_bytes, predictor, traces):
        self.lay = lay; self.r = Reader(lay, "A", 0)
        self.cap = int(cache_bytes // self.r.span)
        if self.cap < 1: raise SystemExit("cache smaller than one expert")
        self.host = ext().pinned(self.cap * self.r.span); self.lru = OrderedDict(); self.hfree = list(range(self.cap)); self.hev = [None] * self.cap
        self.slots = Slots(lay, 3 * lay.K + 4); self.copy = torch.cuda.Stream(); self.pre = {}
        ck = torch.load(predictor, map_location="cuda"); self.pred = DuoPredictor(lay.E, ck["hidden"]).cuda().eval(); self.pred.load_state_dict(ck["state"])
        self.pop, self.aff = trace_stats(lay.L, lay.E, traces); self.chosen = np.zeros(lay.E)

    def tick(self): self.chosen[:] = 0

    def _fetch(self, l, e, decode):
        k = (l, e)
        self.count(k in self.lru, decode)
        if k in self.lru: self.lru.move_to_end(k)
        else:
            h = self.hfree.pop() if self.hfree else self.lru.popitem(last=False)[1][0]
            if self.hev[h] is not None: self.hev[h].synchronize()
            self.lru[k] = (h, self.r.read_host([(self.host[h * self.r.span:(h + 1) * self.r.span], l, e)])[0])
        h, views = self.lru[k]; s = self.slots.take(self.copy)
        self.hev[h] = ev = self.r._copy(views, self.slots.parts(s, l, e), self.copy)
        return s, ev

    def run(self, l, experts, prefill, compute):
        for e in experts:
            s, ev = self.pre.pop((l, e)) if (l, e) in self.pre else self._fetch(l, e, not prefill)
            torch.cuda.current_stream().wait_event(ev)
            compute(e, self.slots.parts(s, l, e))
            done = torch.cuda.Event(); done.record(); self.slots.give(s, done)
        for k in [k for k in self.pre if k[0] <= l]: self.slots.give(*self.pre.pop(k))
        if prefill or l + 1 >= self.lay.L:
            if not prefill:
                for e in experts: self.chosen[e] += 1
            return
        for e in experts: self.chosen[e] += 1
        with torch.no_grad():
            a = self.aff[l][experts].sum(0)
            x = np.concatenate([self.chosen / max(self.chosen.max(), 1), self.pop[l + 1] / max(self.pop[l + 1].max(), 1), a / max(a.max(), 1)])
            top = torch.topk(self.pred(torch.tensor(x, dtype=torch.float32, device="cuda")[None])[0], self.lay.K).indices.tolist()
        for e in top:
            if (l + 1, e) not in self.pre: self.pre[l + 1, e] = self._fetch(l + 1, e, True)


class Apex(Counters):
    P = 2
    def __init__(self, lay, cache_bytes):
        self.lay, self.r = lay, Reader(lay, "A", 8)
        self.cap = int(cache_bytes // lay.unit_bytes)
        if self.cap < 1: raise SystemExit("cache smaller than one expert")
        self.slots = Slots(lay, self.cap + GROUP + 2 * self.P * lay.K); self.copy = torch.cuda.Stream()
        self.cache, self.pending, self.mask, self.gates = {}, {}, set(), []
        self.pool = ThreadPoolExecutor(4); self.reset()

    def reset(self): self.T = 0; self.C = {}; self.prev = set(); self.cur = set()
    def tick(self): self.T += 1; self.prev = self.cur; self.cur = set()

    def _prio(self, k, l):
        return self.C.get(k, 0) / max(self.T, 1) + (1.0 / ((k[0] - l + self.lay.L) % self.lay.L + 0.1) if k in self.prev else 0)

    def _start(self, l, e):
        s = self.slots.take(self.copy); return s, self.pool.submit(lambda: self.r.load([(l, e, self.slots.parts(s, l, e))], self.copy)[0])

    def run(self, l, experts, prefill, compute, x=None, single=False):
        if prefill and l == 0: self.reset()
        used = {(l, e) for e in experts}
        for i in range(0, len(experts), GROUP):
            got, temp = [], []
            for e in experts[i:i + GROUP]:
                k = (l, e); self.cur.add(k); self.C[k] = self.C.get(k, 0) + 1; hit = k in self.cache; self.count(hit, not prefill)
                if hit: got.append((e, self.cache[k])); continue
                s, fut = self.pending.pop(k) if k in self.pending else self._start(l, e)
                torch.cuda.current_stream().wait_event(fut.result()); got.append((e, s))
                if len(self.cache) >= self.cap:
                    cand = [c for c in self.cache if c not in used and c not in self.mask]
                    if not cand: temp.append(s); continue
                    self.slots.give(self.cache.pop(min(cand, key=lambda c: self._prio(c, l))))
                self.cache[k] = s
            for e, s in got: compute(e, self.slots.parts(s, l, e))
            if temp:
                done = torch.cuda.Event(); done.record()
                for s in temp: self.slots.give(s, done)
            if i + GROUP < len(experts): torch.cuda.synchronize()
        if not prefill and single: self._prefetch(l, x)

    def _prefetch(self, l, x):
        self.mask = set()
        for n in range(l + 1, min(l + self.P, self.lay.L - 1) + 1):
            with torch.no_grad(): sel = torch.topk(self.gates[n](x).float(), self.lay.K, -1).indices[0].tolist()
            miss = False
            for e in sel:
                k = (n, e); self.mask.add(k)
                if k in self.cache: continue
                miss = True
                if k not in self.pending: self.pending[k] = self._start(n, e)
            if miss: break
        for k in [k for k in self.pending if k[0] <= l]:
            s, f = self.pending.pop(k); self.slots.give(s, f.result())


class Block(nn.Module):
    def __init__(self, sysm, lay, l, gate, sx, sg):
        super().__init__(); self.gate, self.sys, self.lay, self.l = gate, sysm, lay, l
        self.shared_expert, self.shared_expert_gate = sx, sg
        if isinstance(sysm, Apex): sysm.gates.append(gate)

    def forward(self, h):
        b, s, d = h.shape; x = h.view(-1, d); lay, l = self.lay, self.l
        logits = self.gate(x); w = F.softmax(logits, dim=1, dtype=torch.float)
        if isinstance(self.sys, FineMoE): self.sys.advance(l); p = w
        w, sel = torch.topk(w, lay.K, dim=-1)
        if lay.norm: w = w / w.sum(dim=-1, keepdim=True)
        w = w.to(x.dtype); experts, _, where = route(sel, lay.K); out = torch.zeros_like(x)
        if isinstance(self.sys, FineMoE): self.sys.observe(l, p)

        def compute(e, raw):
            tok, kk = where[e]
            out.index_add_(0, tok, expert_ffn(x[tok], *lay.weights(l, e, raw)) * w[tok, kk, None])
        kw = dict(x=x, single=b == 1) if isinstance(self.sys, Apex) else {}
        self.sys.run(l, experts, s > 1, compute, **kw)
        if self.shared_expert is not None:
            out = out + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        out = out.view(b, s, d)
        return (out, logits) if lay.returns_logits else out


class Dummy(Counters):
    def __init__(self, lay):
        self.lay, self.r = lay, Reader(lay, "A", 1); self.slots = Slots(lay, 1)
        if lay.gptq: lay.parts = dict.fromkeys(lay.parts, lay.parts[0, 0])
        self.r.load([(0, 0, self.slots.parts(0, 0, 0))])
    def tick(self): pass
    def run(self, l, experts, prefill, compute):
        for e in experts: compute(e, self.slots.parts(0, 0, 0))


def build(ckpt, system, cache_gib, loader="A", weights=None, predictor=None, traces=(), maps=None, distance=None):
    from transformers import AutoConfig
    lay = Layout(ckpt, AutoConfig.from_pretrained(ckpt)); n = cache_gib * (1 << 30)
    if system == "flashmoe": s = FlashMoE(lay, n, weights, loader)
    elif system == "duoserve": s = DuoServe(lay, n, predictor, traces)
    elif system == "apex": s = Apex(lay, n)
    elif system == "finemoe": s = FineMoE(lay, n, maps, distance)
    elif system == "dummy": s = Dummy(lay)
    else: raise SystemExit(system)
    model, tok = build_model(lay, lambda l, g, sx, sg: Block(s, lay, l, g, sx, sg))
    if system == "finemoe": model.get_input_embeddings().register_forward_hook(lambda m, a, o: s.begin(o))
    else: model.register_forward_pre_hook(lambda m, a: s.tick())
    return model, tok, s, lay


from finemoe import FineMoE
