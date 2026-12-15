#!/usr/bin/env bash
# Run from the folder with tinyllm, compare-cpu, model files and bin/.
set -euo pipefail
exec > >(tee "comparison-$(date +%Y%m%d-%H%M%S).log") 2>&1

status() {
    if command -v vcgencmd >/dev/null; then
        vcgencmd get_throttled
        vcgencmd measure_temp
    fi
}

./tinyllm --check --threads 4
status
for threads in 4 1 2; do
    for batch in 1 4; do
        sleep 2
        date -Is
        ./tinyllm --threads "$threads" --batch "$batch" --bench --tokens 32 --repeats 3
        sleep 2
        date -Is
        ./compare-cpu "$threads" "$batch" 3
    done
    status
done
