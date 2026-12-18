import json, os, signal, subprocess, sys, threading, time
GIB = 1 << 30
TOL = 0.10
GUARD = float(os.environ.get("GUARD_GIB", 16))
i = sys.argv.index("--")
name, limit, report = sys.argv[1], float(sys.argv[2]), os.path.abspath(sys.argv[3])
opt, cmd = sys.argv[4:i], sys.argv[i + 1:]
timeout = float(opt[opt.index("--timeout") + 1]) if "--timeout" in opt else 36000
log = open(opt[opt.index("--log") + 1], "wb") if "--log" in opt else None
CG = f"/sys/fs/cgroup/phasor_bench/{name}"


def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":"); d[k] = int(v.split()[0]) / 2**20
    return d


def stat():
    d = {}
    try:
        for l in open(CG + "/memory.stat"):
            k, v = l.split(); d[k] = int(v) / GIB
    except OSError: pass
    return d


def sudo(*c, inp=None):
    return subprocess.run(["sudo", "-n", *c], input=inp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


subprocess.run(["sync"]); sudo("tee", "/proc/sys/vm/drop_caches", inp=b"3")
sudo("rmdir", CG); sudo("mkdir", "-p", CG)
par = os.path.dirname(CG)
if "memory" not in open(par + "/cgroup.subtree_control").read():
    sudo("tee", par + "/cgroup.subtree_control", inp=b"+cpu +io +memory")
assert os.path.exists(CG + "/memory.max"), "no memory controller"
sudo("tee", CG + "/memory.swap.max", inp=b"0"); sudo("tee", CG + "/memory.oom.group", inp=b"1")
sudo("chown", str(os.getuid()), CG + "/memory.max", CG + "/cgroup.kill")
def cpu():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]; busy = (sum(v[:8]) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")
    own = 0
    try: own = int(open(CG + "/cpu.stat").readline().split()[1]) / 1e6
    except OSError: pass
    return busy, own


setmax = lambda g: open(CG + "/memory.max", "w").write(str(int(g * GIB)))
setmax(limit); time.sleep(1.0)
m0 = meminfo(); a0 = m0["MemAvailable"]; out0 = m0["AnonPages"] + m0["Shmem"]
proc = subprocess.Popen(["bash", "-c", 'sudo -n sh -c "echo $$ > $0/cgroup.procs" || exit 98; exec "$@"', CG, *cmd],
                        stdout=log or None, stderr=subprocess.STDOUT if log else None, start_new_session=True)
peak = dict(use=0, unreclaimable=0, host=0, cuda_and_driver=0, page_cache=0, outside_growth=0); at = {}
status = None; t0 = time.time(); c0 = cpu(); want = [limit]; cur = [limit]; n = 0


def adjust():
    while status is None and proc.poll() is None:
        if abs(want[0] - cur[0]) > 0.03:
            g = want[0]
            try: setmax(g); cur[0] = g
            except OSError: pass
        time.sleep(0.05)


def kill(why):
    global status
    status = why
    try: open(CG + "/cgroup.kill", "w").write("1")
    except OSError: sudo("tee", CG + "/cgroup.kill", inp=b"1")


signal.signal(signal.SIGTERM, lambda *_: (kill("stopped"), sys.exit(143)))
threading.Thread(target=adjust, daemon=True).start()
over = 0
while proc.poll() is None:
    m, s = meminfo(), stat(); n += 1
    host = s.get("anon", 0) + s.get("shmem", 0) + s.get("kernel", 0)
    pc = s.get("active_file", 0) + s.get("inactive_file", 0)
    outside = (m["AnonPages"] + m["Shmem"] - s.get("anon", 0) - s.get("shmem", 0)) - out0
    own = a0 - m["MemAvailable"] - outside
    use = own + pc
    if use > peak["use"]: at = dict(t_s=time.time() - t0, host=host, cuda_and_driver=own - host, page_cache=pc)
    for k, v in dict(use=use, unreclaimable=own, host=host, cuda_and_driver=own - host, page_cache=pc, outside_growth=outside).items():
        peak[k] = max(peak[k], v)
    want[0] = max(0.25, limit - (own - host))
    over = over + 1 if own > limit + TOL else 0
    if over >= 2: kill("over_limit"); break
    if m["MemAvailable"] < GUARD: kill("host_guard"); break
    if time.time() - t0 > timeout: kill("timeout"); break
    time.sleep(0.05)
rc = proc.wait(); wall = time.time() - t0; c1 = cpu()
ev = dict(l.split() for l in open(CG + "/memory.events")) if os.path.exists(CG + "/memory.events") else {}
if status is None:
    status = "ok" if rc == 0 else "over_limit" if rc == 42 or int(ev.get("oom_kill", 0)) else "cache_too_small" if rc == 43 else "failed"
io = 0
try:
    for l in open(CG + "/io.stat"):
        io += sum(int(x[7:]) for x in l.split() if x.startswith("rbytes="))
except OSError: pass
back = 0
for back in range(60):
    if meminfo()["MemAvailable"] > a0 - 2: break
    time.sleep(1)
sudo("rmdir", CG)
res = dict(name=name, status=status, rc=rc, limit_gib=limit, wall_s=wall, samples=n, peak_gib=peak, at_peak=at,
           available_at_start_gib=a0, available_after_gib=meminfo()["MemAvailable"], memory_back_s=back,
           cpu_s=c1[1] - c0[1], other_cpu_cores=(c1[0] - c0[0] - c1[1] + c0[1]) / max(wall, 1e-3),
           cgroup_io_read_gib=io / GIB, oom_kill=int(ev.get("oom_kill", 0)), cmd=cmd)
json.dump(res, open(report, "w"), indent=1)
print(f"MEMCAP {name} {status} rc={rc} limit={limit:.2f} use={peak['use']:.2f} unreclaimable={peak['unreclaimable']:.2f} "
      f"host={peak['host']:.2f} cuda={peak['cuda_and_driver']:.2f} page_cache={peak['page_cache']:.2f} outside={peak['outside_growth']:.2f} wall={wall:.0f}s", flush=True)
sys.exit({"ok": 0, "over_limit": 10, "host_guard": 11, "timeout": 12, "cache_too_small": 14}.get(status, 13))
