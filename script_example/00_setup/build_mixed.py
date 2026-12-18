import json

import paths

W = paths.WORKLOADS
mmlu, sharegpt, longbench = (json.load(open(f"{W}/{w}.json")) for w in ("mmlu", "sharegpt", "longbench"))
again = [dict(r, name="mmlu-r_" + r["name"][len("mmlu_"):]) for r in mmlu]
stream = mmlu + sharegpt + longbench + again
json.dump(stream, open(f"{W}/mixed.json", "w"), ensure_ascii=False)
print(f"mixed: {len(stream)} requests")
