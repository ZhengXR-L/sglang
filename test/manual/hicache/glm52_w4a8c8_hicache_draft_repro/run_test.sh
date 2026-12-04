#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: bash run_test.sh <output_dir>}
mkdir -p -- "$OUT"
OUT=$(cd -- "$OUT" && pwd)
rm -f -- "$OUT/server.log" "$OUT/eval.log" "$OUT/report.log" \
  "$OUT/requests.jsonl" "$OUT/result.json" "$OUT/report.md"
touch "$OUT/server.log" "$OUT/eval.log" "$OUT/report.log" "$OUT/requests.jsonl"

finish() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n ${EVAL_PID:-} ]]; then
    kill -TERM "$EVAL_PID" 2>/dev/null
    wait "$EVAL_PID" 2>/dev/null
  fi
  if [[ -n ${SERVER_PID:-} ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
  python3 "$HERE/report.py" "$OUT" "$rc" > "$OUT/report.log" 2>&1
  local report_rc=$?
  if (( report_rc != 0 && rc == 0 )); then
    rc=2
  fi
  printf '退出码 %s\n输出目录 %s\n服务日志 %s/server.log\n评测日志 %s/eval.log\n报告日志 %s/report.log\n请求明细 %s/requests.jsonl\n报告 %s/report.md\n' \
    "$rc" "$OUT" "$OUT" "$OUT" "$OUT" "$OUT" "$OUT"
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! source "$HERE/env.sh" >> "$OUT/eval.log" 2>&1; then
  echo "加载环境配置失败，请查看 eval.log。"
  exit 2
fi
if curl -s --max-time 2 -o /dev/null "http://127.0.0.1:$PORT/health"; then
  echo "端口 $PORT 已有 HTTP 服务，请在 env.sh 更换端口。" | tee -a "$OUT/eval.log"
  exit 2
fi
bash "$HERE/run_server.sh" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
echo "正在等待 SGLang 服务启动。"
deadline=$((SECONDS + STARTUP_TIMEOUT))
while :; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null || (( SECONDS >= deadline )); then
    echo "服务退出或启动超时。" | tee -a "$OUT/eval.log"
    exit 2
  fi
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "正在采集冷跑、L1 命中和 L2 回载样本。"
set +e
python3 -u "$HERE/run_case.py" "$OUT" >> "$OUT/eval.log" 2>&1 &
EVAL_PID=$!
wait "$EVAL_PID"
rc=$?
unset EVAL_PID
set -e
if [[ -s "$OUT/result.json" ]]; then
  tail -n 1 "$OUT/eval.log"
else
  echo "请求采集未完成，请查看 eval.log。"
  rc=2
fi
exit "$rc"
