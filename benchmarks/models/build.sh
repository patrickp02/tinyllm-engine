#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=src
if [[ ! -f "$src/engine.h" ]]; then src=native; fi
flags=(-std=c++20 -O3 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread "-I$src")
g++ "${flags[@]}" benchmarks/models/probe.cpp -o probe-tiny
if [[ -x rt/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1 ]]; then
    flags+=(-Wl,--allow-shlib-undefined)
fi
g++ "${flags[@]}" -DLLAMA -Iinclude -Wno-deprecated-declarations benchmarks/models/probe.cpp \
    -Lbin -lllama -lggml -lggml-base -Wl,-rpath,'$ORIGIN/bin' -o probe-llama
