"""Summarize evaluated cases and the exit status of the test runner."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    output = Path(sys.argv[1])
    status = int(sys.argv[2])
    rows = [
        json.loads(line)
        for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    root = os.environ.get("SGLANG_ROOT")
    revision = "未知"
    if root:
        try:
            revision = subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    lines = [
        "# NPU shortest-prefill-first 测试报告",
        "",
        f'结论为 **{"通过" if status == 0 else "失败"}**，入口退出码为 `{status}`。',
        f'已记录 {len(rows)} 个用例，通过 {sum(row["passed"] for row in rows)} 个。',
        "",
        f'- 仓库 `{root or "未知"}`，提交 `{revision}`',
        f'- 模型 `{os.environ.get("MODEL_PATH", "未知")}`',
        f'- 物理卡 `{os.environ.get("NPU_DEVICES", "未知")}`，端口 `{os.environ.get("PORT", "未知")}`',
        "",
        "| 用例 | 预期 B / 边界 / 首批 / 总数 | 实际 B / 边界 / 首批 / 总数 | 判定 |",
        "| --- | --- | --- | --- |",
    ]
    keys = ("backlog", "boundary", "first", "total")
    for row in rows:
        expected, actual = (
            " / ".join(str(values.get(key)) if values.get(key) is not None else "—" for key in keys)
            for values in (row["expected"], row["actual"])
        )
        verdict = "通过" if row["passed"] else "失败"
        lines.append(f'| {row["case"]} | {expected} | {actual} | {verdict} |')
        if not row["passed"]:
            lines.extend(["", row["error"], ""])
    if status and (not rows or rows[-1]["passed"]):
        lines.extend(
            ["", "入口在记录用例结果前退出，请查看终端输出、`eval.log` 和对应的 `server.log`。"]
        )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
