import numpy as np
import torch
import baselines as B


class Apex(B.Apex):

    def __init__(self, lay, cache_bytes):
        N = lay.L * lay.E
        self.inc = np.zeros(N, bool); self.seq = np.zeros(N, np.int64); self.nseq = 0
        super().__init__(lay, cache_bytes)

    def reset(self):
        N = self.lay.L * self.lay.E; self.T = 0
        self.cnt = np.zeros(N); self.pm = np.zeros(N, bool); self.cm = np.zeros(N, bool)

    def tick(self): self.T += 1; self.pm, self.cm = self.cm, self.pm; self.cm[:] = False

    def _rank(self, l, experts, m):
        L, E = self.lay.L, self.lay.E; ok = self.inc.copy(); ok[[l * E + e for e in experts]] = False
        if self.mask: ok[[k[0] * E + k[1] for k in self.mask]] = False
        c = np.flatnonzero(ok)
        if not len(c): return []
        p = self.cnt[c] / max(self.T, 1) + np.where(self.pm[c], 1.0 / ((c // E - l + L) % L + 0.1), 0)
        if m < len(c):
            keep = p <= np.partition(p, m - 1)[m - 1]; c, p = c[keep], p[keep]
        return c[np.lexsort((self.seq[c], p))[:m]].tolist()

    def run(self, l, experts, prefill, compute, x=None, single=False):
        if prefill and l == 0: self.reset()
        E, G, rank, at = self.lay.E, B.GROUP, None, 0
        for i in range(0, len(experts), G):
            got, temp = [], []
            for j, e in enumerate(experts[i:i + G], i):
                k = (l, e); u = l * E + e; self.cm[u] = True; self.cnt[u] += 1; hit = k in self.cache; self.count(hit, not prefill)
                if hit: got.append((e, self.cache[k])); continue
                s, fut = self.pending.pop(k) if k in self.pending else self._start(l, e)
                torch.cuda.current_stream().wait_event(fut.result()); got.append((e, s))
                if len(self.cache) >= self.cap:
                    if rank is None: rank, at = self._rank(l, experts, len(experts) - j), 0
                    if at >= len(rank): temp.append(s); continue
                    v = rank[at]; at += 1; self.inc[v] = False
                    self.slots.give(self.cache.pop(divmod(v, E)))
                self.cache[k] = s; self.inc[u] = True; self.nseq += 1; self.seq[u] = self.nseq
            for e, s in got: compute(e, self.slots.parts(s, l, e))
            if temp:
                done = torch.cuda.Event(); done.record()
                for s in temp: self.slots.give(s, done)
            if i + G < len(experts): torch.cuda.synchronize()
        if not prefill and single: self._prefetch(l, x)


class FlashMoE(B.FlashMoE):
    def _slot(self, l, e, experts, prefill):
        c = self.cache[l]
        if len(c) < self.S: s = self.slots.take()
        elif prefill: return self.slots.take(), False
        else:
            cand = np.fromiter(c, np.int64, len(c)); used = np.zeros(self.lay.E, bool); used[list(experts)] = True; cand = cand[~used[cand]]
            if not len(cand): return self.slots.take(), False
            X = np.empty((len(cand), 2)); X[:, 0] = 1.0 / (self.step - self.last[l, cand] + 1); X[:, 1] = self.freq[l, cand] / max(self.freq[l].max(), 1)
            s = c.pop(int(cand[int(np.argmax(self._score(X)))]))
        c[e] = s
        return s, True
