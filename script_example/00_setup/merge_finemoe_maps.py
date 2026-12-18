import importlib.util
import numpy as np
import torch
import paths
torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("em", paths.FINEMOE + "/finemoe/memory/expert_map.py")
EM = importlib.util.module_from_spec(spec); spec.loader.exec_module(EM)
D = paths.RESULTS + "/maps"
parts = [np.load(f"{D}/qnext_{w}.npz") for w in ("mmlu", "sharegpt", "longbench")]
L, E, H = parts[0]["maps"].shape[1], parts[0]["maps"].shape[2], parts[0]["embeds"].shape[1]
store = EM.ExpertMapStore(1000, L, E, H, 6)
n = max(len(p["embeds"]) for p in parts)
for i in range(n):
    for p in parts:
        if i < len(p["embeds"]):
            store.add(torch.from_numpy(p["embeds"][i:i + 1]), torch.from_numpy(p["maps"][i:i + 1]))
out = store.export_store_data(f"{D}/qnext_mixed")
print("wrote", out, "rows", store.data_size, "from", [len(p["embeds"]) for p in parts])
