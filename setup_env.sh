REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export REPO_ROOT
export PHASOR_ROOT=${PHASOR_ROOT:-$REPO_ROOT}
export PHASOR_PY_HF4=${PHASOR_PY_HF4:-$PHASOR_ROOT/ext/venv-hf4/bin/python}
export PHASOR_PY_HF5=${PHASOR_PY_HF5:-$PHASOR_ROOT/ext/venv-hf5/bin/python}
export CUDA_TARGET=${CUDA_TARGET:-/usr/local/cuda-13.0/targets/sbsa-linux}
_phasor_ld=$CUDA_TARGET/lib
for _phasor_py in "$PHASOR_PY_HF4" "$PHASOR_PY_HF5"; do
  _phasor_sp=$(dirname "$(dirname "$_phasor_py")")/lib/python3.12/site-packages
  _phasor_ld=$_phasor_sp/nvpl/lib:$_phasor_sp/nvidia/cu13/lib:$_phasor_ld
done
export LD_LIBRARY_PATH=$_phasor_ld${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
_phasor_path=$REPO_ROOT/phasor_code:$REPO_ROOT/phasor_code/baseline_systems
for _phasor_dir in "$REPO_ROOT"/script_example/*/; do
  _phasor_path=$_phasor_path:${_phasor_dir%/}
done
export PYTHONPATH=$_phasor_path${PYTHONPATH:+:$PYTHONPATH}
unset _phasor_path _phasor_dir _phasor_ld _phasor_py _phasor_sp
echo "code: $REPO_ROOT/phasor_code"
echo "data root: $PHASOR_ROOT"
echo "python (transformers 4): $PHASOR_PY_HF4"
echo "python (transformers 5): $PHASOR_PY_HF5"
