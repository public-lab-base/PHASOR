CG=/sys/fs/cgroup/phasor_bench/$1; shift
MAX=$1; shift
GUARD_KIB=$(awk -v g="${GUARD_GIB:-16}" 'BEGIN{printf "%d", g*1048576}')
avail(){ awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
outside_kib(){ python3 - "$CG" <<'PY2'
import os, sys
cg = sys.argv[1].replace("/sys/fs/cgroup", "")
best = 0
for p in os.listdir("/proc"):
    if not p.isdigit(): continue
    try:
        if cg in open(f"/proc/{p}/cgroup").read(): continue
        for l in open(f"/proc/{p}/status"):
            if l.startswith("VmRSS:"): best = max(best, int(l.split()[1])); break
    except OSError: pass
print(best)
PY2
}
killcg(){ echo 1 | sudo -n tee "$CG/cgroup.kill" >/dev/null 2>&1; }
trap 'killcg; wait $pid; exit 143' TERM INT
attempt=0
while :; do
attempt=$((attempt+1))
[ -n "${BEFORE_EACH:-}" ] && bash -c "$BEFORE_EACH"
sudo -n rmdir "$CG" 2>/dev/null
sudo -n mkdir -p "$CG" || exit 97
grep -qw memory "$(dirname "$CG")/cgroup.subtree_control" 2>/dev/null || \
  echo "+cpu +io +memory" | sudo -n tee "$(dirname "$CG")/cgroup.subtree_control" >/dev/null 2>&1
[ -f "$CG/memory.max" ] || { echo "in_cgroup: no memory controller in $CG" >&2; exit 96; }
echo "$MAX" | sudo -n tee "$CG/memory.max" >/dev/null
echo 0 | sudo -n tee "$CG/memory.swap.max" >/dev/null 2>&1
a0=$(avail); o0=$(outside_kib)
( sudo -n sh -c "echo $BASHPID > $CG/cgroup.procs" || exit 98
  exec "$@" ) &
pid=$!
guard=0; pinned_since=0; tick=0
maxb=$(cat "$CG/memory.max")
while kill -0 $pid 2>/dev/null; do
  tick=$((tick+1))
  if [[ "$maxb" =~ ^[0-9]+$ ]] && [ $((tick % 10)) = 0 ]; then
    u=$(awk '/^anon /{a=$2} /^shmem /{s=$2} END{print a+s}' "$CG/memory.stat")
    if [ "$u" -ge $((maxb / 100 * 97)) ]; then
      [ $pinned_since = 0 ] && pinned_since=$SECONDS
      if [ $((SECONDS - pinned_since)) -ge 120 ]; then
        echo "CAPTHRASH kill: unreclaimable $((u>>20)) MiB >= 97% of the $((maxb>>20)) MiB cap for 120 s" >&2
        killcg; guard=1; break
      fi
    else pinned_since=0; fi
  fi
  a=$(avail)
  if [ "$a" -lt "$GUARD_KIB" ]; then
    gmsg="HOSTGUARD kill: MemAvailable $((a/1024)) MiB < ${GUARD_GIB:-16} GiB (cgroup charges do not include cudaMalloc)"
    o1=$(outside_kib)
    killcg; guard=2; break
  fi
  sleep 0.25
done
wait $pid; rc=$?
if [ $guard = 2 ]; then
  ext=1; for i in $(seq 1 12); do [ "$(avail)" -ge $((a0 - 8388608)) ] && { ext=0; break; }; sleep 5; done
  [ $((o1 - o0)) -ge 6291456 ] && ext=1
  if [ $ext = 1 ] && [ $attempt -lt 20 ]; then
    echo "HOSTPRESSURE (outside this run): MemAvailable $((a/1024)) MiB during the run, $(($(avail)/1024)) MiB a minute after it was stopped, $((a0/1024)) MiB at its start; run restarted when >= ${SETTLE_GIB:-100} GiB is available (attempt $((attempt+1)))" >&2
    until [ "$(avail)" -ge $(( ${SETTLE_GIB:-100} * 1048576 )) ]; do sleep 30; done
    continue
  fi
  echo "$gmsg" >&2; guard=1
fi
break
done
awk '{for(i=2;i<=NF;i++) if($i ~ /^rbytes=/){split($i,a,"="); s+=a[2]}} END{printf "cgroup_io_read_gib=%.3f\n", s/1073741824}' "$CG/io.stat" 2>/dev/null
awk '/^usage_usec/{u=$2} /^user_usec/{us=$2} /^system_usec/{sy=$2} END{printf "cgroup_cpu_s=%.1f cgroup_user_s=%.1f cgroup_sys_s=%.1f\n", u/1e6, us/1e6, sy/1e6}' "$CG/cpu.stat" 2>/dev/null
[ $guard = 1 ] && exit 137
exit $rc
