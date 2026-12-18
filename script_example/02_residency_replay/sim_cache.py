import json
import sys
from collections import OrderedDict, deque

import numpy as np

d = np.load(sys.argv[1], allow_pickle=True)
fracs = [float(x) for x in sys.argv[2].split(",")]
tags = list(d["tags"]); L = int(d["n_layers"]); E = int(d["n_experts"])
tag, lay, pos, ex = d["tag"], d["layer"].astype(int), d["pos"], d["expert"].astype(int)
N = L * E

reqs = {}
for i, t in enumerate(tags):
    n, ph = t.rsplit("/", 1); reqs.setdefault(n, {})[ph] = i
R = []
for n, ph in reqs.items():
    if "prefill" not in ph or "decode" not in ph:
        continue
    pm = tag == ph["prefill"]; dm = tag == ph["decode"]
    ids = (lay[pm][:, None] * E + ex[pm]).ravel()
    pf = np.bincount(ids, minlength=N)
    union = np.flatnonzero(pf)
    dp = pos[dm]; toks = []
    for p in np.unique(dp):
        m = dp == p
        toks.append(np.unique((lay[dm][m][:, None] * E + ex[dm][m]).ravel()).tolist())
    R.append((union.tolist(), pf[union].tolist(), toks))
R2 = R * 2
union_frac = float(np.mean([len(u) / N for (u, _, _) in R]))


class LRU:
    def __init__(self, C):
        self.C = C; self.q = OrderedDict()

    def __contains__(self, x):
        return x in self.q

    def __len__(self):
        return len(self.q)

    def access(self, x):
        if x in self.q:
            self.q.move_to_end(x); return True
        if len(self.q) >= self.C:
            self.q.popitem(last=False)
        self.q[x] = True
        return False


class LFU:

    def __init__(self, C):
        self.C = C; self.cnt = np.zeros(N); self.last = np.zeros(N)
        self.res = np.zeros(N, bool); self.n = 0; self.t = 0

    def __contains__(self, x):
        return bool(self.res[x])

    def __len__(self):
        return self.n

    def access(self, x):
        self.t += 1; self.cnt[x] += 1; self.last[x] = self.t
        if self.res[x]:
            return True
        if self.n < self.C:
            self.res[x] = True; self.n += 1
            return False
        key = np.where(self.res, self.cnt + self.last * 1e-9, np.inf)
        v = int(np.argmin(key))
        if self.cnt[x] >= self.cnt[v]:
            self.res[v] = False; self.res[x] = True
        return False


class WTinyLFU:

    def __init__(self, C):
        self.C = C; self.w_cap = max(1, int(0.01 * C)); self.m_cap = C - self.w_cap
        self.p_cap = int(0.8 * self.m_cap)
        self.W = OrderedDict(); self.prob = OrderedDict(); self.prot = OrderedDict()
        self.freq = np.zeros(N, np.int64); self.adds = 0; self.sample = 10 * C

    def __contains__(self, x):
        return x in self.W or x in self.prob or x in self.prot

    def __len__(self):
        return len(self.W) + len(self.prob) + len(self.prot)

    def _count(self, x):
        if self.freq[x] < 15:
            self.freq[x] += 1
        self.adds += 1
        if self.adds >= self.sample:
            self.freq >>= 1; self.adds = 0

    def access(self, x):
        self._count(x)
        if x in self.W:
            self.W.move_to_end(x); return True
        if x in self.prot:
            self.prot.move_to_end(x); return True
        if x in self.prob:
            del self.prob[x]; self.prot[x] = True
            if len(self.prot) > self.p_cap:
                d, _ = self.prot.popitem(last=False); self.prob[d] = True
            return True
        self.W[x] = True
        if len(self.W) > self.w_cap:
            c, _ = self.W.popitem(last=False)
            if len(self.prob) + len(self.prot) < self.m_cap:
                self.prob[c] = True
            else:
                v = next(iter(self.prob)) if self.prob else next(iter(self.prot))
                if self.freq[c] > self.freq[v]:
                    if v in self.prob:
                        del self.prob[v]
                    else:
                        del self.prot[v]
                    self.prob[c] = True
        return False


class S3FIFO:

    def __init__(self, C):
        self.C = C; self.s_cap = max(1, int(0.1 * C)); self.m_cap = C - self.s_cap
        self.S = deque(); self.M = deque(); self.G = OrderedDict()
        self.where = {}
        self.freq = {}

    def __contains__(self, x):
        return x in self.where

    def __len__(self):
        return len(self.where)

    def access(self, x):
        if x in self.where:
            f = self.freq[x]
            if f < 3:
                self.freq[x] = f + 1
            return True
        while len(self.where) >= self.C:
            self._evict()
        if x in self.G:
            del self.G[x]; self.M.append(x); self.where[x] = "M"
        else:
            self.S.append(x); self.where[x] = "S"
        self.freq[x] = 0
        return False

    def _evict(self):
        if len(self.S) >= self.s_cap:
            self._evict_s()
        else:
            self._evict_m()

    def _evict_s(self):
        evicted = False
        while not evicted and self.S:
            t = self.S.popleft()
            if self.freq[t] > 1:
                self.M.append(t); self.where[t] = "M"
                if len(self.M) > self.m_cap:
                    self._evict_m()
            else:
                del self.where[t]; del self.freq[t]
                self.G[t] = True
                if len(self.G) > self.m_cap:
                    self.G.popitem(last=False)
                evicted = True

    def _evict_m(self):
        evicted = False
        while not evicted and self.M:
            t = self.M.popleft()
            if self.freq[t] > 0:
                self.freq[t] -= 1; self.M.append(t)
            else:
                del self.where[t]; del self.freq[t]
                evicted = True


class SIEVE:

    def __init__(self, C):
        self.C = C; self.prev = {}; self.next = {}; self.vis = {}
        self.head = self.tail = self.hand = None

    def __contains__(self, x):
        return x in self.vis

    def __len__(self):
        return len(self.vis)

    def access(self, x):
        if x in self.vis:
            self.vis[x] = True; return True
        if len(self.vis) >= self.C:
            o = self.hand if self.hand is not None else self.tail
            while self.vis[o]:
                self.vis[o] = False
                o = self.prev[o] if self.prev[o] is not None else self.tail
            self.hand = self.prev[o]
            self._remove(o)
        self.prev[x] = None; self.next[x] = self.head
        if self.head is not None:
            self.prev[self.head] = x
        self.head = x
        if self.tail is None:
            self.tail = x
        self.vis[x] = False
        return False

    def _remove(self, o):
        p, n = self.prev.pop(o), self.next.pop(o)
        del self.vis[o]
        if p is not None:
            self.next[p] = n
        else:
            self.head = n
        if n is not None:
            self.prev[n] = p
        else:
            self.tail = p


POLICY = {"lru": LRU, "lfu": LFU, "wtinylfu": WTinyLFU, "s3fifo": S3FIFO, "sieve": SIEVE}


def run(kind, C):
    base, *mode = kind.split("_")
    mode = mode[0] if mode else ""
    assert mode != "tok" or base in ("s3fifo", "sieve"), kind
    c = POLICY[base](C)
    hit = tot = 0; pre = []
    for (union, pf, toks) in R2:
        pre.append(sum(1 for x in union if x not in c) / max(len(union), 1))
        if mode == "pfree":
            free = C - len(c)
            if free > 0:
                cand = [x for x in union if x not in c]
                for x in cand[:free]:
                    c.access(x)
        elif mode == "tok":
            for x, n in zip(union, pf):
                for _ in range(min(n, 4)):
                    c.access(x)
        else:
            for x in union:
                c.access(x)
        for t in toks:
            for x in t:
                hit += c.access(x)
            tot += len(t)
    return {"decode_miss": round(1 - hit / tot, 4), "prefill_nonresident": round(float(np.mean(pre)), 4)}


KINDS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["lru", "lfu", "wtinylfu", "s3fifo", "sieve"]
out = {"trace": sys.argv[1], "union_frac": round(union_frac, 4), "points": []}
for f in fracs:
    C = max(1, int(f * N))
    pt = {"frac": f}
    for k in KINDS:
        pt[k] = run(k, C)
    out["points"].append(pt)
    print(json.dumps(pt), file=sys.stderr, flush=True)
print(json.dumps(out))
