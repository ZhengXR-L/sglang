#!/usr/bin/env bash
# Run inside the B069 container. All output and optional wheels stay outside git.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
: "${MODEL:?Set MODEL to the absolute path of the Qwen3.8-27B checkpoint}"
: "${CARDS:?Set CARDS to two free physical NPU IDs, e.g. 6,7}"
[[ -s "$MODEL/config.json" ]] || { echo "Missing $MODEL/config.json" >&2; exit 1; }
[[ $CARDS =~ ^[0-9]+,[0-9]+$ ]] || exit 2
IFS=, read -r left right <<< "$CARDS"
[[ "$left" != "$right" ]] || exit 2
port=${PORT:-39761}
quant=auto
mtp=on
accuracy=off
vision=off
tp2=off
chunk=${CHUNKED_PREFILL_SIZE:-4096}
bench_args=()
while (( $# )); do
    case "$1" in
        --accuracy) accuracy=on; shift ;;
        --tp2) tp2=on; shift ;;
        --vision) vision=on; shift ;;
        --quantization)
            if [[ ${2:-} != mxfp4 ]]; then
                echo "Expected --quantization mxfp4, or omit for checkpoint defaults" >&2
                exit 2
            fi
            quant=mxfp4
            shift 2
            ;;
        --no-mtp) mtp=off; shift ;;
        *) bench_args+=("$1"); shift ;;
    esac
done

parallel=(--tp-size 1 --dp-size 2 --load-balance-method round_robin)
if [[ $tp2 == on ]]; then
    [[ $vision == on ]] || { echo "--tp2 requires --vision" >&2; exit 2; }
    parallel=(--tp-size 2 --dp-size 1)
    bench_args+=(--tp2)
fi
if ! [[ $chunk =~ ^[1-9][0-9]*$ ]] || (( chunk % 128 || chunk > 16384 )); then
    echo "CHUNKED_PREFILL_SIZE must be a multiple of 128 in [128,16384]" >&2
    exit 2
fi
if [[ $vision == on && $accuracy == on ]]; then
    echo "--vision and --accuracy are separate modes" >&2
    exit 2
fi

if [[ $accuracy == on ]]; then
    if [[ -n ${DATASET_DIR:-} ]]; then
        export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    fi
    if [[ $mtp != on ]]; then
        echo "Accuracy requires MXFP4 with three-step MTP; remove --no-mtp" >&2
        exit 2
    fi
    quant=mxfp4
fi

if [[ $quant == mxfp4 ]]; then
    python3 - "$MODEL" <<'PY'
import json
import sys
from pathlib import Path

model = Path(sys.argv[1])
cfg = json.loads((model / "config.json").read_text())
if (
    (model / "quant_model_description.json").exists()
    or (model / "hf_quant_config.json").exists()
    or cfg.get("quantization_config")
    or (cfg.get("text_config") or {}).get("quantization_config")
):
    sys.exit("Online MXFP4 requires the original unquantized Qwen3.8-27B weights")
PY
    unset SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8
    mamba_slots=${MAMBA_CACHE_SIZE:-160}
else
    mamba_slots=${MAMBA_CACHE_SIZE:-256}
fi
[[ $mamba_slots =~ ^[1-9][0-9]*$ ]] || { echo "Invalid MAMBA_CACHE_SIZE" >&2; exit 2; }

check_cards() {
    local info id idle failed=0
    if [[ ${SKIP_NPU_CHECK:-0} == 1 ]]; then
        echo "Skipping automatic NPU check for CARDS=$CARDS" >&2
        return
    fi
    info=$(LC_ALL=C npu-smi info)
    idle=$(awk 'tolower($0) ~ /no +running +process(es)? +found +in +npu +[0-9]+/ {
        for (i=1; i<NF; i++) if (tolower($i)=="npu" && $(i+1) ~ /^[0-9]+[.|]?$/) print $(i+1)+0
    }' <<< "$info")
    for id in "$left" "$right"; do
        if ! grep -Fxq "$id" <<< "$idle"; then
            echo "Cannot confirm NPU $id is idle." >&2
            failed=1
        fi
    done
    if ((failed)); then
        printf '%s\n' "$info" >&2
        echo "Detected idle NPU IDs: ${idle//$'\n'/ }" >&2
        echo "Check the process table and select two idle visible devices with CARDS." >&2
        echo "If the output format differs, use SKIP_NPU_CHECK=1 only after verifying both devices are idle." >&2
        exit 22
    fi
}
check_cards
out=${OUT:-$PWD/qwen38-results-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
echo "Results: $out"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
for env_file in /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -f $env_file ]]; then
        if [[ $env_file == */atb/* ]]; then source "$env_file" --cxx_abi=1
        else source "$env_file"; fi
    fi
done
unset ASCEND_LAUNCH_BLOCKING
eval_offline=${HF_HUB_OFFLINE:-0}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
if [[ -n "${WHEELS:-}" ]]; then
    (cd "$WHEELS" && sha256sum -c SHA256SUMS)
    python3 -m pip install --no-index --no-deps --target "$out/deps" \
        "$WHEELS"/sgl_kernel_npu-*.whl "$WHEELS"/meteorjson-*.whl
    export PYTHONPATH="$out/deps:${PYTHONPATH:-}"
fi
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=$CARDS
export GLOO_SOCKET_IFNAME=${IFACE:-lo} HCCL_SOCKET_IFNAME=${IFACE:-lo}
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=240
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 STREAMS_PER_DEVICE=32 SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_SPEC_V2=1 ASCEND_USE_FIA=1 SGLANG_NPU_USE_CANN_FLASH_ATTN=1

python3 - "$port" "$root" <<'PY' | tee "$out/environment.log"
import socket, sys
from pathlib import Path
with socket.socket() as probe:
    probe.bind(("127.0.0.1", int(sys.argv[1])))
import sglang, meteorjson, torch_npu, sgl_kernel_npu
from sgl_kernel_npu.operators.attention import flash_attn, flash_attn_metadata
for mod in (sglang, meteorjson, torch_npu, sgl_kernel_npu):
    print(mod.__name__, mod.__file__)
if not Path(sglang.__file__).resolve().is_relative_to(Path(sys.argv[2]) / "python"):
    raise SystemExit("SGLang did not load from this checkout")
PY
git -C "$root" rev-parse HEAD >> "$out/environment.log" || true

numa=()
if [[ -n "${NUMAS:-}" ]]; then
    read -ra nodes <<< "$NUMAS"
    [[ ${#nodes[@]} == 2 ]] || exit 2
    numa=(--numa-node "${nodes[@]}")
fi
server=(python3 -m sglang.launch_server --model-path "$MODEL" --trust-remote-code
    --host 127.0.0.1 --port "$port" --device npu --attention-backend ascend
    "${numa[@]}" "${parallel[@]}"
    --dtype bfloat16 --mamba-ssm-dtype bfloat16 --context-length 135168
    --page-size 128 --hybrid-cache-checkpoints-level 2 --enable-cache-report
    --stream-interval 1 --incremental-streaming-output --watchdog-timeout 900
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full
    --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 48
    --mem-fraction-static 0.89 --max-running-requests 48 --max-mamba-cache-size "$mamba_slots"
    --chunked-prefill-size "$chunk" --max-prefill-tokens 16384)
if [[ $quant == mxfp4 ]]; then
    server+=(--quantization mxfp4)
    if [[ $mtp == on ]]; then
        server+=(--speculative-draft-model-quantization unquant)
    fi
fi
if [[ $mtp == on ]]; then
    server+=(--speculative-algorithm NEXTN --speculative-num-steps 3
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
fi
url=http://127.0.0.1:$port
if [[ $accuracy == on ]]; then
    server+=(--reasoning-parser qwen3 --served-model-name Qwen3.8-27B)
    client=(env HF_HUB_OFFLINE="$eval_offline" python3 "$here/accuracy.py")
    "${client[@]}" "${bench_args[@]}" --out "$out" --preflight
    log=accuracy
else
    if [[ $vision == on ]]; then
        client=(python3 "$here/vision.py")
    else
        client=(python3 "$here/bench.py")
    fi
    if [[ $mtp == off ]]; then bench_args+=(--no-mtp); fi
    "${client[@]}" "${bench_args[@]}" --out "$out" --validate-only
    log=bench
fi
client+=("${bench_args[@]}" --url "$url" --out "$out")
printf '%q ' "${client[@]}" >> "$out/environment.log"
echo >> "$out/environment.log"
echo "MTP=$mtp quantization=$quant MAMBA_CACHE_SIZE=$mamba_slots" | tee -a "$out/environment.log"
printf 'CARDS=%s\n' "$CARDS" >> "$out/environment.log"
printf '%q ' "${server[@]}" >> "$out/environment.log"
check_cards
"${server[@]}" >"$out/server.log" 2>&1 &
pid=$!
cleanup() {
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for ((i=0; i<400; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then tail -60 "$out/server.log"; exit 1; fi
    if curl -fsS --max-time 3 "$url/model_info" > "$out/model.json" 2>/dev/null; then
        kill -0 "$pid"
        "${client[@]}" 2>&1 | tee "$out/$log.log"
        exit 0
    fi
    sleep 3
done
echo "Server readiness timed out" >&2
exit 1
