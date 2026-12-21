#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p -- "${1:?usage: bash run_test.sh OUTPUT_DIR}"
out=$(cd -- "$1" && pwd)
[[ -z $(ls -A "$out") ]] || { echo "Use an empty output directory"; exit 2; }
pids=()
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null; done
    for pid in "${pids[@]}"; do wait "$pid"; done
    python3 "$HERE/report.py" "$out" "$rc" >>"$out/eval.log" 2>&1 || rc=1
    echo "exit=$rc output=$out"
    printf '%s\n' "$out"/{prefill.log,decode.log,eval.log,results.jsonl,report.md}
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT TERM
source "$HERE/env.sh" test >>"$out/eval.log" 2>&1
for role in prefill decode; do
    bash "$HERE/run_server.sh" "$role" >"$out/$role.log" 2>&1 &
    pids+=("$!")
done
echo "Waiting for P and D"
until grep -q 'ready to roll' "$out/prefill.log" && grep -q 'ready to roll' "$out/decode.log"; do
    if ((SECONDS >= TIMEOUT)) || ! kill -0 "${pids[0]}" || ! kill -0 "${pids[1]}"; then
        echo "Startup timeout or process exited" >>"$out/eval.log"
        exit 1
    fi
    sleep 2
done
echo "Running PD requests"
set +e
python3 "$HERE/run_case.py" "$out" >>"$out/eval.log" 2>&1
exit $?
