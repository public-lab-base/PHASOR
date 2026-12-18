set -e
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/00_setup
M=$PHASOR_ROOT/models
P=$PHASOR_ROOT/results/prep
N=$PHASOR_ROOT/results/nets
MAPS=$PHASOR_ROOT/results/maps
C=$PHASOR_ROOT/results/collect
mkdir -p "$P" "$N" "$MAPS" "$C" "$PHASOR_ROOT/ext/ZipMoE/trace"
cap(){ local name=$1; shift; python3 "$REPO_ROOT/phasor_code/memcap.py" prep 115 "$P/$name.mem" --log "$P/$name.log" -- "$@"; }
[[ -f $P/stock_qwen30b_longbench.json ]] || cap stock_qwen30b "$PHASOR_PY_HF4" "$S/stock_reference.py" "$M/qwen3_30b_a3b" "$P" --tag qwen30b
[[ -f $P/stock_mixtral8x7b_longbench.json ]] || cap stock_mixtral8x7b "$PHASOR_PY_HF4" "$S/stock_reference_mixtral.py" "$M/mixtral_8x7b" "$P" --tag mixtral8x7b
[[ -f $P/rt_qnext_longbench.npz ]] || cap collect_qnext "$PHASOR_PY_HF5" "$S/collect.py" "$M/qwen3_next_80b_a3b_aligned" qnext --cache-gib 80 --outdir "$P" --maps "$MAPS"
[[ -f $C/rt_qwen30b_longbench.npz ]] || cap collect_qwen30b "$PHASOR_PY_HF4" "$S/collect.py" "$M/qwen3_30b_a3b_aligned" qwen30b --cache-gib 45 --outdir "$C" --maps "$MAPS"
[[ -f $C/rt_mixtral8x7b_longbench.npz ]] || cap collect_mixtral8x7b "$PHASOR_PY_HF4" "$S/collect.py" "$M/mixtral_8x7b_aligned" mixtral8x7b --cache-gib 60 --slot-mib 128 --window-gib 1.5 --outdir "$C" --maps "$MAPS"
"$PHASOR_PY_HF4" "$S/merge_finemoe_maps.py"
WL="mmlu sharegpt longbench"
duo(){ local out=$N/duo_$1_$2.pt; shift 2; [[ -f $out ]] || OMP_NUM_THREADS=4 "$PHASOR_PY_HF4" "$S/train_duoserve.py" "$out" "$@"; }
for m in qwen30b qnext; do
  for w in $WL; do
    duo "$m" "$w" $(for x in $WL; do [[ $x != "$w" ]] && echo "$P/rt_${m}_$x.npz"; done)
  done
done
duo qnext mixed $(for x in $WL; do echo "$P/rt_qnext_$x.npz"; done)
duo mixtral8x7b mmlu "$P/rt_mixtral8x7b_sharegpt.npz" "$P/rt_mixtral8x7b_longbench.npz"
for m in qwen30b:qwen3 mixtral8x7b:mixtral; do
  for w in $WL; do
    out=$PHASOR_ROOT/ext/ZipMoE/trace/${m#*:}_${w}_heldout.pt
    [[ -f $out ]] || "$PHASOR_PY_HF4" "$S/zipmoe_trace.py" "$out" $(for x in $WL; do [[ $x != "$w" ]] && echo "$P/rt_${m%%:*}_$x.npz"; done)
  done
done
python3 "$S/allowance.py"
python3 "$S/allowance.py" mixtral8x7b/dummy
