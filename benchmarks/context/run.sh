#!/bin/bash
set -euo pipefail
out=${1:-results}
mkdir "$out"
ulimit -c 0
llama=(./probe-llama)
rt=rt/usr/lib/aarch64-linux-gnu
if [[ -x "$rt/ld-linux-aarch64.so.1" ]]; then
    llama=("$rt/ld-linux-aarch64.so.1" --library-path "$rt:bin" ./probe-llama)
fi
status() {
    date -Is
    if command -v vcgencmd >/dev/null; then
        vcgencmd get_throttled
        vcgencmd measure_temp
    fi
}
run() {
    local task=$1 n=$2 steps=$3 rounds=$4 mode=$5 cap=${6:-2048}
    local name="$task-$n-$steps-$mode-$cap"
    local cmd=("${llama[@]}")
    if [[ $mode == tiny ]]; then cmd=(./probe-tiny); fi
    echo "$name"
    if [[ $task == *1024 || $task == *1920 ]]; then
        for _ in {1..22}; do
            [[ $(cat /sys/class/thermal/thermal_zone0/temp) -lt 59000 ]] && break
            sleep 1
        done
    fi
    status > "$out/$name.status"
    "${cmd[@]}" "$task.ids" "$n" "$steps" "$rounds" "$mode" "$cap" > "$out/$name.log" 2> "$out/$name.err" &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        status >> "$out/$name.thermal"
        sleep 1
    done
    wait "$pid"
    status >> "$out/$name.status"
    tail -1 "$out/$name.log"
    sleep 1
}
if [[ ${2:-} == control ]]; then
    for mode in tiny matched original; do run 64 4 32 1 "$mode"; done
    exit
fi
if [[ ${2:-} != long ]]; then
for mode in tiny matched original; do run 64 4 32 1 "$mode"; done
for mode in tiny matched original; do run short 1 96 1 "$mode"; done
for mode in matched tiny original; do run quiz 4 32 1 "$mode"; done
for n in 4 1; do
    for mode in tiny matched original; do run short "$n" 32 3 "$mode"; done
    if [[ $n == 4 ]]; then
        run short 4 32 3 unified48
        run short 4 32 3 split
    fi
    run short "$n" 32 2 matched 256
    run short "$n" 32 2 lean
    run short "$n" 32 2 lean 256
done
fi
for size in 1024 1920; do
    head -n1 "$size.ids" > "one$size.ids"
    order=(matched tiny original)
    if [[ $size == 1920 ]]; then order=(original tiny matched); fi
    for mode in "${order[@]}"; do run "one$size" 1 32 1 "$mode"; done
done
for size in 1024 1920; do
    order=(original tiny matched)
    if [[ $size == 1920 ]]; then order=(matched tiny original); fi
    for mode in "${order[@]}"; do run "$size" 4 32 1 "$mode"; done
done
