set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/04_llamacpp
python3 "$S/llamacpp_runs.py" prepare
python3 "$S/llamacpp_runs.py" smoke
python3 "$S/llamacpp_runs.py" run
