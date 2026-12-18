set -u
avail(){ awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
base=$(avail)
"$@" & pid=$!
low=$base
while kill -0 $pid 2>/dev/null; do
    a=$(avail); [ "$a" -lt "$low" ] && low=$a
done
wait $pid; rc=$?
echo "MEMFOOT_GIB=$(echo "scale=2;($base-$low)/1048576"|bc)"
exit $rc
