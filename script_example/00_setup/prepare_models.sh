set -e
: "${REPO_ROOT:?source setup_env.sh first}"
mkdir -p "$PHASOR_ROOT/models/gguf"
cd "$PHASOR_ROOT/models"
"$PHASOR_PY_HF4" - <<'PY'
from huggingface_hub import snapshot_download
for repository, revision, directory in (
        ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "qwen3_30b_a3b"),
        ("Qwen/Qwen3-Next-80B-A3B-Instruct", "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7", "qwen3_next_80b_a3b"),
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", "eba92302a2861cdc0098cc54bc9f17cb2c47eb61", "mixtral_8x7b")):
    print(snapshot_download(repository, revision=revision, local_dir=directory,
                            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]))
PY
while read -r file checksum; do
  path=gguf/$file
  if [[ ! -s "$path" ]]; then
    curl -fL --retry 5 --retry-delay 10 -sS -o "$path.part" \
      "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/d5b1d57bd0b504ac62ae6c725904e96ef228dc74/BF16/$file"
    mv "$path.part" "$path"
  fi
  echo "$checksum  $path" | sha256sum --check
done <<'GGUF'
Qwen3-30B-A3B-BF16-00001-of-00002.gguf db696cd9c03d8ac8714a8222ea193ba978a0eb83737e73a182fd3eac2f9fb6a1
Qwen3-30B-A3B-BF16-00002-of-00002.gguf fc9e03dd44d72ffa49d7c3ded18388c0581c2d27e37771a52d4fa66eeb3d569f
GGUF
for m in qwen3_30b_a3b qwen3_next_80b_a3b mixtral_8x7b; do
  [[ -f ${m}_aligned/alignment_manifest.json ]] || python3 "$REPO_ROOT/script_example/00_setup/align_checkpoint.py" "$m" "${m}_aligned"
done
