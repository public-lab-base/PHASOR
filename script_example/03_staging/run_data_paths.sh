set -u
: "${REPO_ROOT:?source setup_env.sh first}"
BIN=$PHASOR_ROOT/bin
O=$PHASOR_ROOT/results/staging/CPU_COST
mkdir -p "$O"
F=${DATA_FILE:-$PHASOR_ROOT/results/staging/random32.bin}
drop(){ sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; sleep 1; }
busy(){ awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat; }
base(){
  local a=$(busy); sleep 3; local b=$(busy)
  echo "BASE machine_cores=$(awk -v a=$a -v b=$b -v h=$(getconf CLK_TCK) 'BEGIN{printf "%.3f", (b-a)/h/3}')"
}
if [ ! -s "$F" ] || [ "$(stat -c %s "$F")" -lt $((32<<30)) ]; then
  head -c $((32<<30)) /dev/urandom > "$F"
fi
MICRO=$O/micro.log; : > "$MICRO"
for rep in 1 2; do
  for item in 16384 65536 262144 1048576 4194304; do
    n=$((4194304 / item)); iters=$(( (4<<30) / 4194304 ))
    for b in 0 4 3 2 5 1; do
      drop
      echo "RUN rep=$rep item=$item backend=$b" >> "$MICRO"
      base >> "$MICRO"
      timeout 1800 "$BIN/data_path_bench" --file "$F" --only $b --item $item --n $n --slot $item \
        --iters $iters --span 16 --async 1 >> "$MICRO" 2>&1 || echo "FAILED rc=$?" >> "$MICRO"
    done
  done
done
