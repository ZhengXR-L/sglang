"""水印端到端请求与判定。"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

env = os.environ
out = Path(sys.argv[1])
algo = sys.argv[2]
port = int(env["PORT"])
timeout = int(env["REQUEST_TIMEOUT"])
pd = env["CASE"] in ("pd", "pdspec")
spec = env["CASE"] in ("spec", "pdspec")


def save(name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def prepare():
    algorithms = env["ALGORITHMS"].split()
    if not algorithms or not set(algorithms) <= {"gumbel", "synthid"}:
        raise ValueError("ALGORITHMS 仅支持 gumbel 和 synthid")
    if len(set(algorithms)) != len(algorithms) or env["KEY_A"] == env["KEY_B"]:
        raise ValueError("算法不可重复，测试密钥必须不同")
    save(
        "gumbel.json",
        {
            "key": env["KEY_A"],
            "context_window": int(env["WINDOW"]),
            "default_enabled": True,
        },
    )
    save(
        "synthid.json",
        {
            "keys": list(range(1, int(env["SYNTH_KEYS"]) + 1)),
            "ngram_len": int(env["NGRAM_LEN"]),
            "num_candidates": int(env["CANDIDATES"]),
            "context_history_size": int(env["HISTORY"]),
            "default_enabled": True,
        },
    )
    for name in ("gumbel.json", "synthid.json"):
        (out / name).chmod(0o600)


def post(path, body, offset=0):
    url = f"http://{env['HOST']}:{port + offset}/{path}"
    r = requests.post(url, json=body, timeout=timeout)
    r.raise_for_status()
    if path != "flush_cache":
        return r.json()


def signal(ids, tokens, case):
    if algo == "gumbel":
        from sglang.srt.sampling.watermarking import WatermarkDetector

        a, b = [
            WatermarkDetector(env[key], context_window=int(env["WINDOW"]))
            .detect_tokens(tokens, prompt_token_ids=ids)
            .combined
            for key in ("KEY_A", "KEY_B")
        ]
        x, y = (b, a) if case == "keyB" else (a, b)
        ok = x.num_contexts >= 100 and x.z_score >= 5 and x.z_score - y.z_score >= 4
        if case == "off":
            ok = max(abs(x.z_score), abs(y.z_score)) < 5
        return f"上下文 {a.num_contexts}, A={a.z_score:.3f}, B={b.z_score:.3f}", ok

    from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
    from sglang.test.synthid_utils import synthid_g_values, synthid_z_score

    cfg = json.loads((out / "synthid.json").read_text())
    cfg.pop("default_enabled")
    cfg["keys"] = tuple(cfg["keys"])
    values = synthid_g_values(tokens, SynthIDConfig(**cfg))
    z = synthid_z_score(values, len(cfg["keys"]))
    return f"z={z:.3f}", (abs(z) < 4 if case == "off" else z > 4)


def watermark():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(env["MODEL_PATH"])
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": env["PROMPT"]}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        enable_thinking=False,
    )
    count = int(env["MAX_TOKENS"])
    cases = {"on": None, "off": {"enabled": False}}
    if algo == "gumbel":
        cases["keyB"] = {"key": env["KEY_B"]}
    room = time.time_ns() % 100000000 + 1

    def generate(item):
        i, (case, override) = item

        def send(offset):
            params = {
                "temperature": float(env["TEMPERATURE"]),
                "top_p": float(env["TOP_P"]),
                "top_k": int(env["TOP_K"]),
                "ignore_eos": True,
                "max_new_tokens": 1 if pd and offset == 0 else count,
            }
            if override:
                params["watermark"] = override
            body = {"input_ids": ids, "sampling_params": params}
            if pd:
                body.update(
                    bootstrap_room=room + i,
                    bootstrap_host=env["HOST"],
                    bootstrap_port=port + 2,
                )
            return post("generate", body, offset)

        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(send, [0, 20] if pd else [0]))
        save(f"{algo}-{case}.json", {"ids": ids, "res": replies})
        return case, replies

    with ThreadPoolExecutor(len(cases)) as pool:
        replies = list(pool.map(generate, enumerate(cases.items())))
    for case, responses in replies:
        tokens = responses[-1]["output_ids"]
        meta = responses[-1]["meta_info"]
        actual, ok = signal(ids, tokens, case)
        ok = ok and len(tokens) == meta["completion_tokens"] == count
        actual += f", 长度 {len(tokens)}"
        if pd:
            first = responses[0]["output_ids"]
            actual += f", P/D {first}/{tokens[:1]}"
            ok = ok and first == tokens[:1]
        if spec:
            accepted = meta["spec_num_correct_drafts"]
            proposed = meta["spec_num_proposed_drafts"]
            actual += f", 草稿 {accepted}/{proposed}"
            ok = ok and meta["spec_verify_ct"] > 0 and 0 < accepted <= proposed
        expected = (
            "未检出"
            if case == "off"
            else "检出 " + ("B" if case == "keyB" else "默认配置")
        )
        yield case, expected, actual, bool(ok)


def greedy():
    def read(split, n):
        with (Path(env["DATA_DIR"]) / f"{split}.jsonl").open(encoding="utf-8") as f:
            return [json.loads(next(f)) for _ in range(n)]

    def prompt(row):
        return "Question: " + row["question"] + "\nAnswer:"

    n, batch = int(env["GREEDY_COUNT"]), int(env["BATCH_SIZE"])
    examples = read("train", int(env["GREEDY_SHOTS"]))
    prefix = "".join(prompt(x) + " " + x["answer"] + "\n\n" for x in examples)
    prompts = [prefix + prompt(x) for x in read("test", n)]
    for tag in ["base"] if algo == "base" else ["off", "on"]:
        post("flush_cache", {})
        rows = []
        for start in range(0, n, batch):
            part = prompts[start : start + batch]
            body = {
                "model": env["MODEL_PATH"],
                "prompt": part,
                "temperature": 0,
                "max_tokens": int(env["GREEDY_TOKENS"]),
                "return_token_ids": True,
                "stop": ["Question:", "\n\n"],
            }
            if algo != "base":
                body["watermark"] = {"enabled": tag == "on"}
            choices = sorted(
                post("v1/completions", body)["choices"], key=lambda c: c["index"]
            )
            if [c["index"] for c in choices] != list(range(len(part))):
                raise ValueError("响应题号不完整")
            for c in choices:
                if not c["token_ids"] or not c["finish_reason"]:
                    raise ValueError("缺少输出 Token 或停止原因")
                rows.append([c["token_ids"], c["finish_reason"]])
        save(f"{algo}-{tag}.json", rows)
        if algo == "base":
            yield tag, str(n), str(len(rows)), len(rows) == n and n > 0
        else:
            baseline = json.loads((out / "base-base.json").read_text())
            for i, (ref, row) in enumerate(zip(baseline, rows, strict=True)):
                same = ref[0] == row[0]
                yield (
                    f"{tag} #{i}",
                    f"{len(ref[0])} / {ref[1]}",
                    f"{len(row[0])} / {row[1]}, Token 一致 {same}",
                    ref == row,
                )


if __name__ == "__main__":
    if algo == "prepare":
        prepare()
    else:
        rows = list(greedy() if env["CASE"] == "greedy" else watermark())
        save(f"{algo}-results.json", rows)
        print(rows)
        sys.exit(0 if rows and all(r[-1] for r in rows) else 1)
