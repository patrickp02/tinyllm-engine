#!/bin/bash
set -euo pipefail
flags=(-O3 -std=c++20 -mcpu=cortex-a76+dotprod)
if [[ ! -x ./probe-tiny ]]; then
    g++ "${flags[@]}" -ffp-contract=off -pthread benchmarks/context/probe.cpp -o probe-tiny
fi
flags+=(-Wno-deprecated-declarations)
# On Debian 12 our Ubuntu release uses the private runtime selected by run.sh.
if [[ -x rt/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1 ]]; then
    flags+=(-Wl,--allow-shlib-undefined)
fi
g++ "${flags[@]}" -DLLAMA -Iinclude benchmarks/context/probe.cpp -Lbin -lllama -lggml -lggml-base -Wl,-rpath,'$ORIGIN/bin' -o probe-llama
