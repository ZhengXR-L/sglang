"""Send one cold prompt and check the scheduler's first prefill."""

import json
import os
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    output, name, prompt, boundary, first = sys.argv[1:]
    output = Path(output)
    prompt, first = int(prompt), int(first)
    expected = {
        "backlog": None if boundary == "off" else prompt,
        "boundary": None if boundary == "off" else int(boundary),
        "first": first,
        "total": prompt,
    }
    row = {"case": name, "expected": expected, "actual": {}}
    log = output / name / "server.log"
    try:
        before = log.stat().st_size
        base_url = f'http://127.0.0.1:{os.environ["PORT"]}'
        timeout = int(os.environ["REQUEST_TIMEOUT"])
        with urlopen(f"{base_url}/server_info", timeout=timeout) as response:
            info = json.load(response)
        expected_config = {
            "device": "npu",
            "schedule_policy": "shortest-prefill-first",
            "chunked_prefill_size": 1024,
            "page_size": 128,
        }
        actual_config = {key: info.get(key) for key in expected_config}
        row["config"] = actual_config
        if actual_config != expected_config:
            raise ValueError(f"服务配置不符，期望 {expected_config}，实际 {actual_config}")

        payload = {
            "input_ids": [int(os.environ["TOKEN_ID"])] * prompt,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0},
        }
        request = Request(
            f"{base_url}/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=timeout) as response:
            meta = json.load(response)["meta_info"]
        if meta.get("prompt_tokens") != prompt or meta.get("completion_tokens") != 1:
            raise ValueError(f"生成 token 数异常：{meta}")

        with log.open("rb") as handle:
            handle.seek(before)
            trace = handle.read().decode(errors="replace")
        policy_logs = re.findall(
            r"Experimental shortest-prefill-first: queue=(\d+) "
            r"shortest_uncached=(\d+)(?: class_boundary=(\d+) backlog=(\d+))?",
            trace,
        )
        if not policy_logs or policy_logs[0][:2] != ("1", str(prompt)):
            raise ValueError("缺少匹配首个冷请求的 shortest-prefill-first 调度日志")
        _, _, observed_boundary, observed_backlog = policy_logs[0]
        batches = [
            int(tokens)
            for tokens in re.findall(r"Prefill batch[^\r\n]*#new-token: (\d+)", trace)
        ]
        row["batches"] = batches
        row["actual"] = {
            "backlog": int(observed_backlog) if observed_backlog else None,
            "boundary": int(observed_boundary) if observed_boundary else None,
            "first": batches[0] if batches else None,
            "total": sum(batches),
        }
        if row["actual"] != expected:
            raise ValueError(f'调度结果不符：{row["actual"]}，期望 {expected}')
    except Exception as error:
        row["error"] = str(error)

    row["passed"] = "error" not in row
    with (output / "results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False))
    return 0 if row["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
