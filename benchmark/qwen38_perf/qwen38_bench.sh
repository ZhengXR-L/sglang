python3 -m sglang.bench_serving \
    --backend sglang \
    --host 127.0.0.1 --port 32420 \
    --model /mnt/paas/weights/Qwen3.8-27B-w8a8-newest \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 160 --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len 0 --gsp-question-len 2048 --gsp-output-len 2048 \
    --tokenize-prompt \
    --max-concurrency 16 --warmup-requests 16 \
    --flush-cache --cache-report
