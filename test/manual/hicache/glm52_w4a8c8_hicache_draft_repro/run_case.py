"""Compare speculative acceptance before and after a verified L2 loadback."""
import json
import math
import os
import random
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path


def generate(input_ids, output_tokens):
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": output_tokens,
            "ignore_eos": True,
        },
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{os.environ['PORT']}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(
            request, timeout=int(os.environ["REQUEST_TIMEOUT"])
        ) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc
    meta = result["meta_info"]
    if meta.get("completion_tokens") != output_tokens:
        raise RuntimeError(f"Unexpected completion length: {meta}")
    return result, meta


def sample(log, trial, phase, prompt, output_tokens, filler=None):
    result, meta = generate(prompt, output_tokens)
    cache = meta.get("cached_tokens_details") or {}
    row = {
        "trial": trial,
        "phase": phase,
        "filler": filler,
        "prompt_tokens": len(prompt),
        "cached_tokens": meta.get("cached_tokens", 0),
        "device": cache.get("device", 0),
        "host": cache.get("host", 0),
        "rate": meta.get("spec_accept_rate"),
        "accept_length": meta.get("spec_accept_length"),
        "correct_drafts": meta.get("spec_num_correct_drafts"),
        "proposed_drafts": meta.get("spec_num_proposed_drafts"),
        "output_ids": result.get("output_ids"),
    }
    print(json.dumps(row), file=log, flush=True)
    return row


def classify(cold, l1, l2, min_host_tokens, max_drift):
    if cold["cached_tokens"] != 0 or cold["host"] != 0 or cold["device"] != 0:
        return "冷跑出现缓存命中"
    if l1["device"] < min_host_tokens or l1["host"] != 0:
        return "L1 基线的设备命中不足或混入 L2"
    if l2["host"] < min_host_tokens:
        return "L2 实际回载覆盖不足"
    if any(row["rate"] is None for row in (cold, l1, l2)):
        return "响应缺少逐请求 spec_accept_rate"
    if abs(cold["rate"] - l1["rate"]) > max_drift:
        return "冷跑与 L1 的接受率基线不稳定"
    return None


def main(out):
    from transformers import AutoTokenizer

    prefix_tokens = int(os.environ["PREFIX_TOKENS"])
    filler_tokens = int(os.environ["FILLER_TOKENS"])
    output_tokens = int(os.environ["OUTPUT_TOKENS"])
    filler_requests = int(os.environ["FILLER_REQUESTS"])
    trials = int(os.environ["TRIALS"])
    page_size = int(os.environ["PAGE_SIZE"])
    min_fraction = float(os.environ["MIN_HIT_FRACTION"])
    min_drop = float(os.environ["MIN_DROP"])
    max_drift = float(os.environ["MAX_BASELINE_DRIFT"])
    # The radix cache only matches full pages and excludes the last input token.
    matchable_prefix = (prefix_tokens - 1) // page_size * page_size
    min_host_tokens = math.ceil(matchable_prefix * min_fraction)

    tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"], trust_remote_code=True)
    rng = random.Random(52)
    suffix = tokenizer.encode(
        "\nSummarize the evidence in a numbered list and explain how the measurements were collected.\n",
        add_special_tokens=False,
    )
    trial_results = []
    with (out / "requests.jsonl").open("a", encoding="utf-8") as log:
        for trial in range(1, trials + 1):
            lines = [f"Laboratory notebook, experiment {trial}.\n"]
            lines.extend(
                f"Entry {index}: Team {index % 13} recorded {17 + index % 41} "
                f"measurements at station {index % 19} and checked each result against the control.\n"
                for index in range(prefix_tokens // 8 + 1)
            )
            document = tokenizer.encode("".join(lines), add_special_tokens=False)
            prompt = document[:prefix_tokens - len(suffix)] + suffix
            cold = sample(log, trial, "cold", prompt, output_tokens)
            l1 = sample(log, trial, "l1", prompt, output_tokens)

            # Keep the filler first pages distinct so the requests consume L1 pages.
            # Sample only IDs already produced by the checkpoint's tokenizer.
            vocabulary = sorted(set(document))
            for filler in range(1, filler_requests + 1):
                filler_ids = rng.choices(vocabulary, k=filler_tokens)
                sample(log, trial, "filler", filler_ids, 1, filler)

            l2 = sample(log, trial, "l2", prompt, output_tokens)
            error = classify(cold, l1, l2, min_host_tokens, max_drift)
            drop = None if error else min(cold["rate"], l1["rate"]) - l2["rate"]
            trial_results.append({"trial": trial, "error": error, "drop": drop})
            print(f"trial={trial}: {error or f'drop={drop:.4f}'}", flush=True)

    server_log = (out / "server.log").read_text(encoding="utf-8", errors="replace")
    skipped_indexer = "draft indexer KV is not backed up" in server_log
    skipped_kv = "skipping MTP draft pool whose" in server_log
    valid = [trial["drop"] for trial in trial_results if trial["error"] is None]
    median_drop = statistics.median(valid) if valid else None
    if skipped_kv:
        status, detail, code = "无法判定", "至少一个 draft pool 的 K/V 也被跳过", 2
    elif len(valid) < trials:
        status, detail, code = "无法判定", "部分试次未达到缓存覆盖或基线要求", 2
    elif median_drop < min_drop:
        status, detail, code = "未复现", "L2 接受率降幅中位数低于阈值", 1
    elif not skipped_indexer:
        status, detail, code = "无法判定", "检测到 L2 接受率下降，但缺少 draft indexer 跳过日志", 2
    else:
        status, detail, code = "复现", "检测到 L2 接受率下降和 draft indexer 跳过日志", 0
    summary = {
        "status": status,
        "detail": detail,
        "code": code,
        "trials": trial_results,
        "valid_trials": len(valid),
        "median_drop": median_drop,
        "min_host_tokens": min_host_tokens,
        "skipped_indexer": skipped_indexer,
        "skipped_kv": skipped_kv,
    }
    (out / "result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{status}：{detail}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
