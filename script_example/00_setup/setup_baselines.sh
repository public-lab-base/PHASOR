set -e
: "${REPO_ROOT:?source setup_env.sh first}"
cd "$PHASOR_ROOT/ext"
[[ -d FineMoE ]] || git clone --quiet https://github.com/IntelliSys-Lab/FineMoE-EuroSys26 FineMoE
git -C FineMoE checkout --quiet 416bdf5
[[ -d lz4 ]] || git clone --quiet --branch v1.10.0 https://github.com/lz4/lz4 lz4
make -C lz4 -s -j"$(nproc)" install PREFIX="$PHASOR_ROOT/ext/lz4-install"
if [[ ! -d ZipMoE ]]; then
  git clone --quiet https://github.com/npnothard/ZipMoE-ICML26 ZipMoE
  git -C ZipMoE checkout --quiet 1d0a56a
  git -C ZipMoE apply "$REPO_ROOT/phasor_code/baseline_systems/zipmoe.patch"
  prefix=$(dirname "$(dirname "$PHASOR_PY_HF4")")
  grep -rl --include='*.py' --include='*.hpp' --include='*.sh' --include='CMakeLists.txt' -e ZIPMOE-PREFIX -e CONDA_PREFIX -e LZ4-PREFIX ZipMoE |
    xargs sed -i -e "s#ZIPMOE-PREFIX/ZipMoE#$PHASOR_ROOT/ext/ZipMoE#g" -e "s#CONDA_PREFIX/zipmoe#$prefix#g" -e "s#LZ4-PREFIX#$PHASOR_ROOT/ext/lz4-install#g"
fi
mkdir -p ZipMoE/csrc/build ZipMoE/trace ZipMoE/offload/qwen3 ZipMoE/offload/mixtral
(cd ZipMoE/csrc/build && cmake .. >/dev/null && make -s -j"$(nproc)" install)
ln -sfn "$PHASOR_ROOT/models/qwen3_30b_a3b" ZipMoE/models/qwen3
ln -sfn "$PHASOR_ROOT/models/mixtral_8x7b" ZipMoE/models/mixtral
[[ -d llama.cpp ]] || git clone --quiet https://github.com/ggml-org/llama.cpp llama.cpp
git -C llama.cpp checkout --quiet 6f767fe96
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build llama.cpp/build -j"$(nproc)" --target llama-server
