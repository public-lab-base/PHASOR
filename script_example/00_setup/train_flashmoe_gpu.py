import os, sys, time
import numpy as np, torch, torch.nn as nn
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_flashmoe.py")).read()
head, _ = src.split("torch.manual_seed(0)\n"); tail = src[src.index('with open(out, "w") as fo:'):]
t0 = time.time(); exec(compile(head, "train_flashmoe.py", "exec")); t1 = time.time()
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1)).cuda()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2, fused=True); lossf = nn.MSELoss()
n = len(X); bs = 4096; X, Y = X.cuda(), Y.cuda()
for epoch in range(20):
    perm = torch.randperm(n).cuda(); tot = torch.zeros((), device="cuda")
    for i in range(0, n, bs):
        idx = perm[i:i + bs]
        opt.zero_grad(); loss = lossf(net(X[idx]), Y[idx]); loss.backward(); opt.step()
        tot += loss.detach() * len(idx)
    if epoch % 5 == 4: print(f"epoch {epoch+1} mse {tot.item()/n:.5f}", file=sys.stderr)
net.cpu(); exec(compile(tail, "train_flashmoe.py", "exec"))
print(f"samples {t1 - t0:.0f}s training {time.time() - t1:.0f}s", file=sys.stderr)
