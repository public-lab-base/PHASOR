import importlib.util
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from baselines import Counters, Reader, Slots

import paths
RELEASE_MAPS = paths.FINEMOE + "/finemoe/memory/expert_map.py"


def release_maps():
    spec = importlib.util.spec_from_file_location("finemoe_release_expert_map", RELEASE_MAPS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EM = release_maps()


class MapBank:

    def __init__(self, store, device="cuda"):
        n = self.n = store.data_size
        if not n:
            return
        traj = store.store_traj[:n].float()
        self.emb = F.normalize(store.store_embed[:n].float(), dim=-1).to(device)
        self.maps = traj.transpose(0, 1).contiguous().to(device)
        self.pn = traj.square().sum(-1).cumsum(1).sqrt().to(device)
        self.arr = traj.numpy()
        self.order = np.argsort(-self.arr, axis=-1, kind="stable")
        self.mass = np.take_along_axis(self.arr, self.order, -1).cumsum(-1, dtype=np.float64).astype(np.float32)


class Entry:
    __slots__ = ("fut", "ev", "spec", "used", "s", "done")

    def __init__(self, fut, spec, s):
        self.fut, self.ev, self.spec, self.used, self.s, self.done = fut, None, spec, False, s, None

    def ready(self):
        if self.ev is None:
            if not self.fut.done(): return False
            self.ev = self.fut.result()
        return self.ev.query()

    def wait(self):
        if self.ev is None: self.ev = self.fut.result()
        torch.cuda.current_stream().wait_event(self.ev)


class FineMoE(Counters):
    def __init__(self, lay, cache_bytes, maps, distance=None, store_capacity=1000):
        L, E, K = lay.L, lay.E, lay.K
        self.d = distance or (3 if "mixtral" in lay.cfg.architectures[0].lower() else 6)
        self.lay, self.r, self.L, self.E, self.K = lay, Reader(lay, "A", 4), L, E, K
        self.cap = min(int(cache_bytes // lay.unit_bytes), L * E)
        if self.cap < K + 2: raise SystemExit("cache smaller than one token's experts")
        store = EM.ExpertMapStore(store_capacity, L, E, lay.cfg.hidden_size, self.d); store.import_store_data(maps)
        self.store, self.collect = store, collect = store, False
        self.slots = Slots(lay, self.cap)
        self.bank = None if collect else MapBank(store)
        N = L * E
        self.slot = {}
        self.res = np.zeros(N, bool); self.leased = np.zeros(N, bool); self.prot = np.zeros(N, bool)
        self.prob = np.ones(N); self.freq = np.zeros(N); self.n_res = 0
        self.pool = ThreadPoolExecutor(1)
        self.copy = torch.cuda.Stream()
        self.spec = None
        self.forecasts = {}
        self.decode, self.batch, self.layer = False, 1, -1
        self.dots = self.qn = None
        self.spec_issued = self.spec_used = self.lookaheads = self.plans = 0
        self._col = self._sem = None
        self.dump, self.req = None, -1

    def _read(self, l, e, s, after):
        if after is not None: self.copy.wait_event(after)
        return self.r.load([(l, e, self.slots.parts(s, l, e))], self.copy)[0]

    def _victim(self, speculative):
        s = self.prob * self.freq
        bad = ~self.res | self.leased
        if speculative:
            bad = bad | self.prot
        s = np.where(bad, np.inf, s)
        v = int(np.argmin(s))
        return v if np.isfinite(s[v]) else -1

    def _load(self, idx, speculative):
        if self.res[idx]:
            return self.slot[idx]
        if self.n_res >= self.cap:
            v = self._victim(speculative)
            if v < 0:
                return None
            old = self.slot.pop(v); self.res[v] = False; self.prot[v] = False; self.n_res -= 1
            s, after = old.s, old.done
        else: s, after = self.slots.free.popleft()
        ent = Entry(self.pool.submit(self._read, *divmod(idx, self.E), s, after), speculative, s)
        self.slot[idx] = ent; self.res[idx] = True; self.n_res += 1
        return ent

    def acquire(self, l, e, nxt):
        idx = l * self.E + e
        ent = self.slot[idx] if self.res[idx] else None
        if ent is not None and ent.ready():
            self.hits += 1; self.dec_hits += self.decode
        else:
            self.misses += 1; self.dec_misses += self.decode
            if ent is None:
                ent = self._load(idx, False)
                if ent is None:
                    raise RuntimeError("all expert slots are leased")
        if ent.spec and not ent.used:
            self.spec_used += 1
        ent.used = True
        self.leased[idx] = True; self.prot[idx] = False; self.freq[idx] += 1
        if nxt is not None:
            j = l * self.E + nxt
            if not self.res[j] and self._load(j, False) is not None:
                self.prot[j] = True; self.lookaheads += 1
        ent.wait()
        return ent

    def release(self, l, e):
        self.leased[l * self.E + e] = False
        ent = self.slot[l * self.E + e]; ent.done = torch.cuda.Event(); ent.done.record()
        if self.decode and self.batch > 1:
            self._issue()

    def _issue(self):
        if self.spec is not None and not self.spec.ready():
            return
        self.spec = None
        best, pri = None, -1.0
        for t, fc in self.forecasts.items():
            lst = fc[0]
            while fc[1] < len(lst) and self.res[t * self.E + lst[fc[1]][0]]:
                fc[1] += 1
            if fc[1] == len(lst):
                continue
            u = lst[fc[1]][1] / (t - self.layer)
            if u > pri:
                best, pri = (t, fc), u
        if best is None:
            return
        t, fc = best
        idx = t * self.E + fc[0][fc[1]][0]
        ent = self._load(idx, True)
        if ent is None:
            return
        self.spec = ent; self.prot[idx] = True; fc[1] += 1; self.spec_issued += 1

    def advance(self, layer):
        self.layer = layer
        self.prot[:(layer + 1) * self.E] = False
        for t in [t for t in self.forecasts if t <= layer]:
            del self.forecasts[t]
        if self.decode:
            self._issue()

    def _plan(self, row, score, layers):
        thr = min(1.0, max(0.0, 1.0 - score))
        b = self.bank
        for t in layers:
            if not self.layer < t < self.L:
                continue
            probs = b.arr[row, t]
            cnt = max(self.K, int(np.searchsorted(b.mass[row, t], thr, side="left")) + 1)
            self.prob[t * self.E:(t + 1) * self.E] = probs
            self.forecasts[t] = [[(int(e), float(probs[e])) for e in b.order[row, t, :cnt]], 0]
            self.plans += 1

    def _plan_rows(self, rows, scores, layers):
        layers = [t for t in layers if self.layer < t < self.L]
        if not layers:
            return
        maps = torch.from_numpy(self.bank.arr[rows])
        probs, sel = EM.prefetch_rows(maps, torch.tensor(scores), layers, self.K)
        for t, row, mask in zip(layers, probs, sel):
            self.prob[t * self.E:(t + 1) * self.E] = row
            cand = sorted(np.flatnonzero(mask).tolist(), key=lambda e: (-row[e], e))
            self.forecasts[t] = [[(e, float(row[e])) for e in cand], 0]
            self.plans += 1

    def _match(self, rows_scores, layers):
        idx, val = rows_scores
        if self.batch == 1:
            self._plan(idx[0], val[0], layers)
        else:
            self._plan_rows(idx, val, layers)

    def begin(self, emb):
        B, S, _ = emb.shape
        self.prot[:] = False; self.forecasts.clear()
        self.decode, self.batch, self.layer = S == 1, B, -1
        if not self.decode:
            self.prob[:] = 1.0 / self.E
            self.req += 1
        if self.collect:
            assert B == 1, "map collection serves one request at a time"
            self._col = [emb[0].detach().float().cpu(), torch.zeros(S, self.L, self.E)]
            return
        if not self.decode or not self.bank.n:
            return
        x = F.normalize(emb[:, 0].float(), dim=-1)
        val, idx = (x @ self.bank.emb.T).max(-1)
        self.dots = torch.zeros(B, self.bank.n, device=emb.device)
        self.qn = torch.zeros(B, device=emb.device)
        self._sem = (idx.tolist(), val.clamp(-1, 1).tolist())
        if B > 1:
            self._match(self._sem, range(0, self.d))

    def observe(self, l, probs):
        if self.collect:
            self._col[1][:, l] = probs.detach().float().cpu()
            if l == self.L - 1:
                self.store.add(*self._col)
                if self.dump is not None and self.decode:
                    self.dump.append((self.req, self._col[0][0].numpy(), self._col[1][0].numpy()))
            return
        if not self.decode or not self.bank.n:
            return
        if l == 0 and self.batch == 1:
            self._match(self._sem, range(1, self.d))
        if l + self.d >= self.L:
            return
        self.dots += probs @ self.bank.maps[l].T
        self.qn += (probs * probs).sum(-1)
        sc = self.dots / (self.qn.sqrt()[:, None].clamp_min(1e-12) * self.bank.pn[:, l][None].clamp_min(1e-12))
        val, idx = sc.max(-1)
        self._match((idx.tolist(), val.clamp(-1, 1).tolist()), [l + self.d])

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "decode_hits": self.dec_hits,
                "decode_misses": self.dec_misses, "spec_issued": self.spec_issued,
                "spec_used": self.spec_used, "lookaheads": self.lookaheads, "plans": self.plans,
                "slots": self.cap, "distance": self.d, "maps": self.store.data_size}

    def run(self, l, experts, prefill, compute):
        for i, e in enumerate(experts):
            ent = self.acquire(l, e, experts[i + 1] if i + 1 < len(experts) else None)
            compute(e, self.slots.parts(ent.s, l, e)); self.release(l, e)
