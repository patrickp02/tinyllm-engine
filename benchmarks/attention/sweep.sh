#!/bin/bash
set -euo pipefail
# Each executable is an independent build of benchmarks/context/probe.cpp.
out=${OUT:-runs}
mkdir -p "$out"
status() {
    date -Is
    vcgencmd measure_temp
    vcgencmd get_throttled
    vcgencmd measure_clock arm
}
run() {
    local file=$1 n=$2 tag=$3 exe=$4
    local p="$out/$tag-$file-$n-$exe"
    [[ ! -f "$p.log" ]] || { echo "Run exists: $p"; exit 1; }
    for i in {1..30}; do
        [[ $(cat /sys/class/thermal/thermal_zone0/temp) -lt 61500 ]] && break
        sleep 1
    done
    echo "$p"
    status > "$p.status"
    "./$exe" "$file.ids" "$n" 32 1 tiny 2048 > "$p.log" &
    local child=$!
    while kill -0 "$child" 2>/dev/null; do
        sleep 1
        status >> "$p.status"
    done
    wait "$child"
    tail -1 "$p.log"
}
file=$1; n=$2; tag=$3; shift 3
for exe in "$@"; do run "$file" "$n" "$tag" "$exe"; done
