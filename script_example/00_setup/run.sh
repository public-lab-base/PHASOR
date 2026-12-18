set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/00_setup
bash "$S/setup_envs.sh"
bash "$S/prepare_models.sh"
bash "$S/setup_baselines.sh"
bash "$S/prepare_workloads.sh"
bash "$S/prepare_inputs.sh"
