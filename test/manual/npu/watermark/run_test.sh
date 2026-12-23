#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ $# == 1 ]] || { echo 'bash run_test.sh <output_dir>'; exit 2; }
mkdir -p "$1"
out=$(cd -- "$1" && pwd)
[[ -z $(ls -A "$out") ]] || { echo "请使用空目录 $out"; exit 2; }
pids=()
stage=环境初始化
stop_servers() {
    local pid
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do
        local end=$((SECONDS + STOP_TIMEOUT))
        while kill -0 -- "-$pid" 2>/dev/null && ((SECONDS < end)); do sleep 1; done
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    pids=()
}
finish() {
    local rc=$?
    trap - EXIT INT TERM
    set +e
    stop_servers
    python3 "$HERE/report.py" "$out" "$rc" "$stage" >"$out/report.log" 2>&1
    if [[ $? != 0 && $rc == 0 ]]; then rc=1; fi
    echo "退出码 $rc，输出目录 $out"
    printf '%s\n' "$out"/*.log "$out/report.md"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
source "$HERE/env.sh" >"$out/env.log" 2>&1
roles=(single)
read -ra groups <<< "$ALGORITHMS"
(( ${#groups[@]} > 0 ))
case "$CASE" in
    normal|spec) ;;
    greedy) groups=(base "${groups[@]}") ;;
    pd|pdspec)
        stage='PD 需要两张不同的卡'
        (( ${#cards[@]} >= 2 )) && [[ ${cards[0]} != "${cards[1]}" ]] || exit 2
        roles=(prefill decode) ;;
    *) stage='未知 CASE'; exit 2 ;;
esac
stage=准备配置
python3 "$HERE/run_case.py" "$out" prepare >"$out/plan.log" 2>&1
rc=0
failed=()
for i in "${!groups[@]}"; do
    algorithm=${groups[i]}
    base=$((PORT + 100*i))
    echo "$CASE / $algorithm"
    for role in "${roles[@]}"; do
        stage="$algorithm $role 启动"
        listen=$base
        if [[ $role == decode ]]; then listen=$((base + 20)); fi
        if (: >"/dev/tcp/$HOST/$listen") 2>/dev/null; then
            stage="$algorithm $role 端口 $listen 已占用"
            exit 1
        fi
        ROLE="$role" PORT="$base" setsid bash "$HERE/run_server.sh" "$algorithm" "$out" \
            >"$out/$algorithm-$role.log" 2>&1 &
        pids+=("$!")
    done
    for j in "${!roles[@]}"; do
        stage="$algorithm ${roles[j]} 未就绪"
        end=$((SECONDS + STARTUP_TIMEOUT))
        until curl -fsS --max-time 3 "http://$HOST:$((base+20*j))/health" >/dev/null 2>&1; do
            kill -0 "${pids[j]}" 2>/dev/null && ((SECONDS < end)) || exit 1
            sleep 1
        done
        kill -0 "${pids[j]}" 2>/dev/null || exit 1
    done
    stage="$algorithm 评测"
    set +e
    PORT="$base" python3 -u "$HERE/run_case.py" "$out" "$algorithm" >"$out/$algorithm-eval.log" 2>&1
    status=$?
    set -e
    stop_servers
    if ((status)); then
        rc=$status
        failed+=("$algorithm")
        if [[ $algorithm == base ]]; then exit "$rc"; fi
    fi
done
stage="评测 ${failed[*]}"
exit "$rc"
