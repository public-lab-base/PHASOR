set -u
: "${REPO_ROOT:?source setup_env.sh first}"
S=$REPO_ROOT/script_example/03_staging
BIN=$PHASOR_ROOT/bin
O=$PHASOR_ROOT/results/staging
mkdir -p "$O/CPU_COST" "$O/limits"
MODEL=$PHASOR_ROOT/models/qwen3_30b_a3b
SHARDS=""; for f in "$MODEL"/model-*.safetensors; do SHARDS="$SHARDS --shard $f"; done
READS="--experts 128 --active 8 --skew 0.8 --tokens 16 --batch 8 --slot 4194304"
drop(){ sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; sleep 1; }
busy(){ awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat; }
base(){
  local a=$(busy); sleep 3; local b=$(busy)
  echo "BASE machine_cores=$(awk -v a=$a -v b=$b -v h=$(getconf CLK_TCK) 'BEGIN{printf "%.3f", (b-a)/h/3}')"
}
settle(){ until [ "$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)" -ge 100 ]; do sleep 5; done; }
cached(){ awk '/^Cached:/{c=$2} /^Shmem:/{s=$2} END{print c-s}' /proc/meminfo; }

REAL=$O/CPU_COST/real.log; : > "$REAL"
for b in 0 4 3 2 5 1; do
  extra=""; [ $b = 0 ] && extra="--async 1"
  drop
  echo "RUN backend=$b" >> "$REAL"
  base >> "$REAL"
  timeout 3600 bash "$S/in_cgroup.sh" cpucost $((8<<30)) "$BIN/expert_read_bench" $SHARDS $READS --slots 512 \
    --backend $b $extra >> "$REAL" 2>&1 || echo "FAILED rc=$?" >> "$REAL"
done

FOOT=$O/footprint_windows.txt; : > "$FOOT"
foot(){
  local label=$1 slots=$2 o; shift 2
  settle; drop
  o=$(timeout 1800 bash "$S/footprint.sh" "$BIN/expert_read_bench" $SHARDS $READS --slots $slots "$@" 2>&1)
  printf '%-12s win_gib=%.2f foot_gib=%s bw="%s"\n' "$label" "$(awk -v s=$slots 'BEGIN{print s*4/1024}')" \
    "$(echo "$o" | grep -o 'MEMFOOT_GIB=[0-9.]*' | cut -d= -f2)" "$(echo "$o" | grep -o '[0-9.]* GiB/s' | tail -1)" >> "$FOOT"
}
for slots in 128 256 512 1024; do
  foot phasor $slots --backend 0 --async 1
  foot preadcopy $slots --backend 3
  foot cufile $slots --backend 4
  foot uvm $slots --backend 5
done
foot mmapcpu 512 --backend 2

SWEEP=$O/limit_sweep.txt; : > "$SWEEP"
limit(){
  local label=$1 lim=$2 max; shift 2
  [ "$lim" = max ] && max=max || max=$((lim << 30))
  settle; drop; sleep 2
  local name=limit_${label}_$lim t=$O/limits/${label}_$lim.out
  local CG=/sys/fs/cgroup/phasor_bench/$name c0 cpk fpk=0 c f rc
  c0=$(cached); cpk=$c0
  timeout 1800 bash "$S/in_cgroup.sh" "$name" $max "$BIN/expert_read_bench" $SHARDS $READS --slots 512 "$@" > "$t" 2>&1 &
  local p=$!
  while kill -0 $p 2>/dev/null; do
    c=$(cached); [ -n "$c" ] && [ "$c" -gt "$cpk" ] && cpk=$c
    f=$(awk '/^file /{f=$2} /^shmem /{s=$2} END{if (f != "") print f-s}' "$CG/memory.stat" 2>/dev/null)
    [ -n "$f" ] && [ "$f" -gt "$fpk" ] && fpk=$f
    sleep 0.25
  done
  wait $p; rc=$?
  printf '%-9s limit=%-3s rc=%-3s bw="%s" cgfile_gib=%.2f cached_gib=%.2f\n' "$label" "$lim" "$rc" \
    "$(grep -o '[0-9.]* GiB/s' "$t" | tail -1)" "$(awk -v a=$fpk 'BEGIN{print a/1073741824}')" \
    "$(awk -v a=$cpk -v b=$c0 'BEGIN{print (a-b)/1048576}')" >> "$SWEEP"
}
for lim in max 16 12 10 8 6 4 3; do
  limit phasor $lim --backend 0 --async 1
  limit preadcopy $lim --backend 3
  limit cufile $lim --backend 4
  limit uvm $lim --backend 5
  limit mmapcpu $lim --backend 2
done
