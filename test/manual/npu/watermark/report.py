"""汇总已记录的判定，不重新执行检测。"""

import json
import os
import sys
from pathlib import Path

out = Path(sys.argv[1])
rc = int(sys.argv[2])
stage = sys.argv[3]
env = os.environ.get
scene = env("CASE")
cards = (env("NPU_DEVICES") or "").split(",")
is_pd = scene in ("pd", "pdspec")
devices = ",".join(cards[:2] if is_pd else cards[:1])
groups = (["base"] if scene == "greedy" else []) + (env("ALGORITHMS") or "").split()
ports = []
for index, group in enumerate(groups):
    if not (env("PORT") or "").isdigit():
        break
    port = int(env("PORT")) + 100 * index
    endpoints = f"P {port} / D {port + 20}" if is_pd else str(port)
    ports.append(f"{group} {endpoints}")
summary, details = [], []
for file in sorted(out.glob("*-results.json")):
    name = file.name.removesuffix("-results.json")
    rows = json.loads(file.read_text(encoding="utf-8"))
    passed = sum(r[-1] for r in rows)
    summary.append(f"| {name} | {passed} / {len(rows)} |")
    for case, expected, actual, ok in rows:
        result = "通过" if ok else "失败"
        details.append(f"| {name} | {case} | {expected} | {actual} | {result} |")

verdict = (
    "通过" if rc == 0 else f"失败，{stage}，退出码 {rc}。请查看下方失败项及相应日志。"
)
report = [
    f"# 水印测试 · {env('CASE')}",
    "",
    verdict,
    "",
    f"- 源码 {env('SGLANG_ROOT')} @ {env('CODE_REVISION')}",
    f"- 主模型 {env('MODEL_PATH')}，沿用权重原始量化配置",
    f"- 草稿模型 {env('DRAFT_PATH') if env('CASE') in ('spec', 'pdspec') else '未使用'}",
    f"- Ascend NPU {devices}，TP1，主机 {env('HOST')}",
    f"- 服务端口 {'，'.join(ports)}",
    f"- 执行命令 `CASE={scene} bash run_test.sh {out}`",
    "",
    "| 组别 | 通过数 / 总数 |",
    "|---|---|",
    *summary,
    "",
    "| 组别 | 请求 / 题号 | 预期 | 实际 | 结果 |",
    "|---|---|---|---|---|",
    *details,
    "",
    "## 日志",
    "",
    *[f"- [{f.name}]({f.name})" for f in sorted(out.glob("*.log"))],
]
(out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
