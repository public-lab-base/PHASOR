set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/00_setup
D=$PHASOR_ROOT/datasets
mkdir -p "$D" "$PHASOR_ROOT/workloads"
"$PHASOR_PY_HF4" - "$D" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
D = sys.argv[1]
print(hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json",
                      repo_type="dataset", local_dir=f"{D}/sharegpt"))
for repository, directory in (("THUDM/LongBench", "longbench"), ("cais/mmlu", "mmlu")):
    print(snapshot_download(repository, repo_type="dataset", local_dir=f"{D}/{directory}"))
PY
[[ -d "$D/longbench/data" ]] || unzip -q -o "$D/longbench/data.zip" -d "$D/longbench"
for w in mmlu sharegpt longbench; do
  "$PHASOR_PY_HF4" "$S/build_workloads.py" --workload "$w" --out "$PHASOR_ROOT/workloads/$w.json"
done
python3 "$S/build_mixed.py"
