#!/usr/bin/env bash
# Cross-compile with Zig 0.13 from the root of the repository.
set -euo pipefail
mkdir -p build/attention
common=(-std=c++20 -target aarch64-linux-musl -mcpu=cortex_a76+dotprod -O3 -ffp-contract=off -s -static -pthread)
build() {
    local name=$1
    shift
    zig c++ "${common[@]}" "$@" benchmarks/context/probe.cpp -o "build/attention/$name"
}
build base -DTINYLLM_NO_TILE -DTINYLLM_NO_HEADS
build half -DTINYLLM_NO_TILE -DTINYLLM_NO_HEADS -DTINYLLM_FP16_KV
build heads -DTINYLLM_NO_TILE
build tile -DTINYLLM_NO_HEADS
build combo
build compact -DTINYLLM_FP16_KV
for exe in evalbase eval eval16; do
    opts=()
    if [[ $exe == evalbase ]]; then opts=(-DTINYLLM_NO_TILE -DTINYLLM_NO_HEADS); fi
    if [[ $exe == eval16 ]]; then opts=(-DTINYLLM_FP16_KV); fi
    zig c++ "${common[@]}" "${opts[@]}" benchmarks/attention/eval.cpp -o "build/attention/$exe"
done
