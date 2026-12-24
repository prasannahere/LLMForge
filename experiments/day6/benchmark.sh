#!/usr/bin/env bash

set -euo pipefail

MODEL="Qwen/Qwen2.5-1.5B-Instruct"

mkdir -p results

for C in 1 4 8 16 32
do
    echo "Running concurrency = $C"

    vllm bench serve \
        --backend openai \
        --base-url http://127.0.0.1:8000 \
        --endpoint /v1/completions \
        --model "$MODEL" \
        --dataset-name random \
        --random-input-len 512 \
        --random-output-len 128 \
        --random-range-ratio 0 \
        --num-prompts 100 \
        --num-warmups 5 \
        --max-concurrency "$C" \
        --request-rate inf \
        --ignore-eos \
        --seed 42 \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,95,99 \
        --save-result \
        --result-dir results \
        --result-filename "concurrency_${C}.json" \
        2>&1 | tee "results/concurrency_${C}.log"

done