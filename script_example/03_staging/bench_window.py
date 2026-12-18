import json
import os
import sys
import time

from transformers import AutoConfig
from common import Layout, ext

ckpt, out = sys.argv[1], sys.argv[2]
per = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
WINDOWS = [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
SLOT_MIB, DEPTH = 4, 3
lay = Layout(ckpt, AutoConfig.from_pretrained(ckpt))
unit = {k: len(v) for k, v in lay.reads.items()}
layer_gib = sum(r[2] for e in range(lay.E) for r in lay.reads[0, e]) / 2**30
n_layers = max(1, min(lay.L, round(per / layer_gib)))
res = []
for rep in range(2):
    for wg in WINDOWS:
        for f in lay.files:
            fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        eng = ext().Engine(lay.files, lay.L, lay.E, wg, SLOT_MIB, 0.0625, "phasor", 0.5, 8.0, 1.0)
        for (l, e), reads in lay.reads.items():
            eng.add_unit(l, e, reads)
        eng.finalize()
        ranges = max(4, int(wg * 1024 / SLOT_MIB) // 4)
        eng.step()
        b0 = eng.stats()[2]; t0 = time.perf_counter()
        first = (rep * len(WINDOWS) + WINDOWS.index(wg)) * n_layers % lay.L
        for l in [(first + i) % lay.L for i in range(n_layers)]:
            miss = list(range(lay.E)); most = -(-len(miss) // DEPTH)
            chunks, n = [], ranges
            for e in miss:
                r = unit[l, e]
                if n + r > ranges or len(chunks[-1]) >= most: chunks.append([]); n = 0
                chunks[-1].append(e); n += r
            flying, todo = [], list(chunks)
            while todo and len(flying) < DEPTH: flying.append(eng.submit(l, todo.pop(0)))
            while flying:
                h = flying.pop(0); eng.collect(h, True); eng.computed(h)
                while todo and len(flying) < DEPTH: flying.append(eng.submit(l, todo.pop(0)))
        dt = time.perf_counter() - t0; gib = (eng.stats()[2] - b0) / 2**30
        res.append(dict(rep=rep, window_gib=wg, layers=n_layers, read_gib=gib, seconds=dt, gibps=gib / dt))
        print("rep %d window %g GiB: %.2f GiB in %.2f s = %.3f GiB/s" % (rep, wg, gib, dt, gib / dt), flush=True)
        del eng
json.dump(dict(ckpt=ckpt, slot_mib=SLOT_MIB, depth=DEPTH, runs=res), open(out, "w"), indent=1)
