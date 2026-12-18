set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/02_residency_replay
"$PHASOR_PY_HF4" "$S/replay_next.py"
"$PHASOR_PY_HF4" "$S/replay.py"
