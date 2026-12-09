#!/usr/bin/env python3
"""单阶段端到端验证：

1. sanity：两条短请求，确认服务能正常出字；
2. 负载：多波并发长请求（流式），制造 decode + prefill 交叠，驱动 coalesce 决策表；
3. 采集：抓取 /metrics 中 sglang:prefill_delayer_outcomes_total 按 output_reason 汇总，
   并从 server.log 解析 CoalesceParams 回显，与阶段配置逐项核对；
4. 判定：回显一致 + 期望 reason 至少出现一个 + sanity 全部非空 → 通过。

输出 <output-dir>/phase_result.json，退出码 0/1。
"""

import argparse
import json
import re
import sys
import threading
import time
import urllib.request

BASE_SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank every sunny morning. "
# 粗略 token 估算：该句子约 15 token
TOKENS_PER_SENTENCE = 15


def build_prompt(tokens: int) -> str:
    reps = max(1, tokens // TOKENS_PER_SENTENCE)
    return BASE_SENTENCE * reps + " Summarize the story above in one short sentence."


def http_generate(base_url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_generate(base_url: str, payload: dict, timeout: float):
    """流式请求，返回 (ttft 秒或 None, 全文)。"""
    payload = dict(payload, stream=True)
    req = urllib.request.Request(
        base_url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    ttft = None
    pieces = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[len("data:"):].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            text = obj.get("text", "")
            if text:
                if ttft is None:
                    ttft = time.time() - start
                pieces.append(text)
    return ttft, "".join(pieces)


def fetch_metrics(base_url: str) -> str:
    with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_outcome_counts(text: str) -> dict:
    """解析 sglang:prefill_delayer_outcomes_total，按 output_reason 求和。"""
    counts = {}
    for line in text.splitlines():
        if not line.startswith("sglang:prefill_delayer_outcomes_total{"):
            continue
        m = re.search(r'output_reason="([^"]*)"', line)
        value = line.rsplit("}", 1)[-1].strip()
        try:
            val = float(value)
        except ValueError:
            continue
        reason = m.group(1) if m else ""
        counts[reason] = counts.get(reason, 0.0) + val
    return {k: int(v) for k, v in counts.items()}


COALESCE_PARAMS_RE = re.compile(
    r"CoalesceParams\(dp_size=(\d+), chunk=(\d+), interval=(\d+), "
    r"fill_ratio=([\d.]+), stall_ticks=(\d+), ttft_ticks=(\d+)\)"
)


def parse_coalesce_echo(server_log: str):
    pat = re.compile(COALESCE_PARAMS_RE)
    with open(server_log, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if m:
                return {
                    "dp_size": int(m.group(1)),
                    "chunk": int(m.group(2)),
                    "interval": int(m.group(3)),
                    "fill_ratio": float(m.group(4)),
                    "stall_ticks": int(m.group(5)),
                    "ttft_ticks": int(m.group(6)),
                }
    return None


def run_sanity(base_url: str, timeout: float):
    results = []
    for text in ["Hello, who are you?", "What is 17 * 23? Answer with the number only."]:
        out = http_generate(
            base_url,
            {"text": text, "sampling_params": {"max_new_tokens": 32, "temperature": 0}},
            timeout,
        )
        output = (out.get("text") or "").strip()
        results.append({"prompt": text, "output": output, "non_empty": bool(output)})
    return results


def run_waves(base_url: str, prompt_tokens: int, num_waves: int, wave_concurrency: int,
              wave_interval_sec: float, max_new_tokens: int, timeout: float):
    prompt = build_prompt(prompt_tokens)
    payloads = [
        {
            "text": f"[Wave {w} req {i}] {prompt}",
            "sampling_params": {"max_new_tokens": max_new_tokens, "temperature": 0},
        }
        for w in range(num_waves)
        for i in range(wave_concurrency)
    ]

    results = [None] * len(payloads)

    def one(idx: int, payload: dict):
        try:
            ttft, text = stream_generate(base_url, payload, timeout)
            results[idx] = {"ttft": ttft, "output_len": len(text), "ok": bool(text)}
        except Exception as exc:  # noqa: BLE001
            results[idx] = {"ttft": None, "output_len": 0, "ok": False, "error": str(exc)}

    start = time.time()
    all_threads = []
    for w in range(num_waves):
        threads = []
        for i in range(wave_concurrency):
            idx = w * wave_concurrency + i
            t = threading.Thread(target=one, args=(idx, payloads[idx]), daemon=True)
            t.start()
            threads.append(t)
        all_threads.extend(threads)
        if w < num_waves - 1:
            time.sleep(wave_interval_sec)
    for t in all_threads:
        t.join()
    elapsed = time.time() - start

    time.sleep(3)  # 等最后几个 pass 的 outcome 落到指标里
    ttfts = [r["ttft"] for r in results if r and r["ttft"] is not None]
    ttfts.sort()
    stats = {
        "num_requests": len(payloads),
        "num_ok": sum(1 for r in results if r and r["ok"]),
        "ttft_p50": ttfts[len(ttfts) // 2] if ttfts else None,
        "ttft_max": ttfts[-1] if ttfts else None,
        "wall_seconds": elapsed,
    }
    return stats, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--fill-ratio", type=float, required=True)
    ap.add_argument("--stall-ticks", type=int, required=True)
    ap.add_argument("--ttft-ticks", type=int, required=True)
    ap.add_argument("--kv-high-watermark", type=float, required=True)
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--expect-reasons", required=True, help="逗号分隔，any-of 命中即算通过")
    ap.add_argument("--num-waves", type=int, default=4)
    ap.add_argument("--wave-concurrency", type=int, default=4)
    ap.add_argument("--wave-interval-sec", type=float, default=5.0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    result = {"phase": args.phase, "params": {
        "fill_ratio": args.fill_ratio, "stall_ticks": args.stall_ticks,
        "ttft_ticks": args.ttft_ticks, "kv_high_watermark": args.kv_high_watermark,
        "prompt_tokens": args.prompt_tokens,
    }}
    passed = True

    # 1. sanity
    sanity = run_sanity(args.base_url, args.timeout)
    sanity_ok = all(s["non_empty"] for s in sanity)
    result["sanity"] = sanity
    result["sanity_ok"] = sanity_ok
    passed &= sanity_ok
    print(f"[{args.phase}] sanity: {'PASS' if sanity_ok else 'FAIL'}")

    # 2. 负载
    stats, _ = run_waves(args.base_url, args.prompt_tokens, args.num_waves,
                         args.wave_concurrency, args.wave_interval_sec,
                         args.max_new_tokens, args.timeout)
    result["workload"] = stats
    print(f"[{args.phase}] workload: {stats['num_ok']}/{stats['num_requests']} ok, "
          f"ttft_p50={stats['ttft_p50']}, ttft_max={stats['ttft_max']}")
    if stats["num_ok"] < stats["num_requests"]:
        passed = False

    # 3. 指标采集（原始文本落盘，便于事后排查）
    raw_metrics = fetch_metrics(args.base_url)
    with open(f"{args.output_dir}/metrics.txt", "w", encoding="utf-8") as f:
        f.write(raw_metrics)
    counts = parse_outcome_counts(raw_metrics)
    result["outcome_reason_counts"] = counts
    print(f"[{args.phase}] outcome reasons: {counts}")

    # 4. CoalesceParams 回显核对（kv_high_watermark 不在回显里，靠 kv_high reason 验证）
    echo = parse_coalesce_echo(args.server_log)
    echo_ok = bool(echo) and (
        abs(echo["fill_ratio"] - args.fill_ratio) < 1e-6
        and echo["stall_ticks"] == args.stall_ticks
        and echo["ttft_ticks"] == args.ttft_ticks
    )
    result["coalesce_params_echo"] = echo
    result["coalesce_params_echo_ok"] = echo_ok
    passed &= echo_ok
    print(f"[{args.phase}] CoalesceParams echo: {echo} -> {'PASS' if echo_ok else 'FAIL'}")

    # 5. 期望 reason 命中（any-of）
    expected = [r.strip() for r in args.expect_reasons.split(",") if r.strip()]
    found = [r for r in expected if counts.get(r, 0) > 0]
    result["expected_reasons"] = expected
    result["found_reasons"] = found
    result["reasons_ok"] = bool(found)
    passed &= bool(found)
    print(f"[{args.phase}] expected(any-of)={expected}, found={found} -> "
          f"{'PASS' if found else 'FAIL'}")

    result["pass"] = bool(passed)
    with open(f"{args.output_dir}/phase_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[{args.phase}] verdict: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
