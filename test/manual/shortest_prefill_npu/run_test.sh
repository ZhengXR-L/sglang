#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: bash run_test.sh <output_dir>}
mkdir -p "$OUT"
OUT=$(cd -- "$OUT" && pwd)

stop_server() {
  if [[ -n ${SERVER_PID:-} ]]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 -- "-$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=
  fi
}

finish() {
  local rc=$?
  stop_server
  if ! python3 "$HERE/report.py" "$OUT" "$rc" > "$OUT/report.log" 2>&1; then
    rc=1
  fi
  printf '退出码 %s\n输出目录 %s\n' "$rc" "$OUT"
  shopt -s nullglob
  printf '  %s\n' "$OUT"/{eval.log,report.log,report.md,results.jsonl} "$OUT"/*/server.log
  exit "$rc"
}

: > "$OUT/eval.log"
: > "$OUT/results.jsonl"
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
source "$HERE/env.sh" >> "$OUT/eval.log" 2>&1

run_case() {
  local name=$1 prompt=$2 boundary=$3 first=$4
  shift 4
  local case_dir="$OUT/$name" deadline=$((SECONDS + STARTUP_TIMEOUT))
  mkdir -p "$case_dir"
  printf '运行 %s\n' "$name"
  if ! python3 -c 'import os,socket; s=socket.socket(); s.settimeout(2); raise SystemExit(s.connect_ex(("127.0.0.1",int(os.environ["PORT"]))) == 0)'; then
    printf '端口 %s 已占用\n' "$PORT"
    return 1
  fi
  setsid bash "$HERE/run_server.sh" "$@" > "$case_dir/server.log" 2>&1 &
  SERVER_PID=$!
  while ! curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null || (( SECONDS >= deadline )); then
      printf '服务未就绪 %s\n' "$name"
      stop_server
      return 1
    fi
    sleep 1
  done
  local rc=0
  python3 "$HERE/run_case.py" "$OUT" "$name" "$prompt" "$boundary" "$first" \
    >> "$OUT/eval.log" 2>&1 || rc=$?
  stop_server
  return "$rc"
}

run_case baseline 2048 off 1024
run_case defaults_low 512 1024 128 --shortest-prefill-boundary-halving-chunks 1
run_case defaults_full 3072 512 1024 --shortest-prefill-boundary-halving-chunks 1
run_case halving_1 2048 256 1024 --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-boundary-decay-start-chunks 0 --shortest-prefill-budget-min-ratio 0
run_case halving_2 2048 512 1024 --shortest-prefill-boundary-halving-chunks 2 \
  --shortest-prefill-boundary-decay-start-chunks 0 --shortest-prefill-budget-min-ratio 0
run_case decay_start_2 2048 1024 1024 --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-boundary-decay-start-chunks 2 --shortest-prefill-budget-min-ratio 0
run_case ratio_025_double_1 1024 1024 512 --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-budget-min-ratio 0.25 --shortest-prefill-budget-doubling-chunks 1
run_case ratio_0125_double_1 1024 1024 256 --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-budget-min-ratio 0.125 --shortest-prefill-budget-doubling-chunks 1
run_case ratio_025_double_2 1024 1024 256 --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-budget-min-ratio 0.25 --shortest-prefill-budget-doubling-chunks 2
