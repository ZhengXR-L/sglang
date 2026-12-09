#!/usr/bin/env bash
# 检查宿主机 GSM8K 缓存文件的 schema，转换为 openai simple-evals 格式（question/answer，含 #### 标记），
# 输出到共享目录供拷入容器 /tmp/test.jsonl
set -euo pipefail
SRC=/root/.cache/sgl_eval/gsm8k/test.jsonl
DST=/home/lzx/workspace/gsm8k_test_openai.jsonl

echo "== 原始首行 =="
head -c 700 "$SRC"; echo; echo

python3 - "$SRC" "$DST" <<"PYEOF"
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(src) as fin, open(dst, "w") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        # modelscope 格式: problem / expected_answer / reference_solution
        # openai 格式:    question / answer（推理过程 + "\n#### <数值>"，评分取最后一个数字）
        problem = d.get("question", d.get("problem"))
        expected = d.get("expected_answer", d.get("answer_value"))
        solution = d.get("reference_solution", "")
        if problem is None or expected is None:
            raise SystemExit(f"unexpected schema: {list(d.keys())}")
        answer = f"{solution.rstrip()}\n#### {expected}"
        fout.write(json.dumps({"question": problem, "answer": answer}, ensure_ascii=False) + "\n")
        n += 1
print(f"converted {n} lines -> {dst}")

with open(dst) as f:
    first = json.loads(f.readline())
print("KEYS:", list(first.keys()))
print("answer tail:", repr(first["answer"][-60:]))
PYEOF
