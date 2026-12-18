set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/03_staging
make -C "$S/src" BIN="$PHASOR_ROOT/bin" ENGINE="$REPO_ROOT/phasor_code/engine" CUDA_TARGET="$CUDA_TARGET"
bash "$S/run_data_paths.sh"
bash "$S/run_expert_reads.sh"
python3 "$S/cpu_cost_table.py"
"$PHASOR_PY_HF5" "$S/bench_window.py" "$PHASOR_ROOT/models/qwen3_next_80b_a3b_aligned" "$PHASOR_ROOT/results/staging/window_qnext.json"
