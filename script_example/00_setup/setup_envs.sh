set -e
: "${REPO_ROOT:?source setup_env.sh first}"
mkdir -p "$PHASOR_ROOT/ext"
for v in hf4:4.56.2 hf5:5.17.0; do
  venv=$PHASOR_ROOT/ext/venv-${v%%:*}
  [[ -x "$venv/bin/python" ]] || python3 -m venv "$venv"
  "$venv/bin/pip" install -q numpy filelock typing-extensions sympy networkx jinja2 fsspec
  "$venv/bin/pip" install -q --no-deps --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130 torch==2.11.0
  "$venv/bin/pip" install -q -r "$REPO_ROOT/requirements.txt" "transformers==${v#*:}"
  "$venv/bin/python" -c "import torch, transformers; assert torch.cuda.is_available(); print('$venv', torch.__version__, transformers.__version__)"
done
