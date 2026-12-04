"""Render the recorded verdict, including interrupted and failed runs."""
import json
import os
import subprocess
import sys
from pathlib import Path


def format_rate(value):
    return "—" if value is None else f"{value:.2%}"


def main(out, code):
    result_path = out / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    root = os.environ.get("SGLANG_ROOT")
    commit = "未知"
    if root:
        try:
            commit = subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    lines = [
        "# GLM-5.2-W4A8C8 draft indexer L2 复现报告",
        "",
        f"- 结论：**{result.get('status', '未完成')}**（退出码 `{code}`）",
        f"- 原因：{result.get('detail', '查看 eval.log 和 server.log 中的启动或请求错误')}",
        f"- SGLang：`{root or '未知'}` · `{commit}`",
        f"- 模型：`{os.environ.get('MODEL_PATH', '未知')}`",
        f"- NPU：`{os.environ.get('NPU_DEVICES', '未知')}` · TP："
        f"`{os.environ.get('TP_SIZE', '未知')}`",
        f"- 端口：`{os.environ.get('PORT', '未知')}` · 量化：`modelslim`",
    ]
    if result:
        lines.extend([
            f"- 有效试次：{result['valid_trials']}/{len(result['trials'])}",
            f"- 最低命中 token 数：{result['min_host_tokens']}",
            f"- L2 接受率降幅中位数：{format_rate(result['median_drop'])}",
            f"- draft indexer 跳过日志：{'有' if result['skipped_indexer'] else '无'}",
            f"- draft K/V 不兼容日志：{'有' if result['skipped_kv'] else '无'}",
        ])
    rows = []
    for line in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # An interrupted append can leave the final line incomplete.
        if row["phase"] != "filler":
            rows.append(row)
    if rows:
        lines.extend([
            "",
            "| 试次 | 阶段 | L1 token | L2 token | 接受率 | 接受长度 | 与冷跑输出一致 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ])
        cold_ids = {row["trial"]: row["output_ids"] for row in rows if row["phase"] == "cold"}
        for row in rows:
            rate = format_rate(row["rate"])
            length = "—" if row["accept_length"] is None else f"{row['accept_length']:.2f}"
            baseline = cold_ids.get(row["trial"])
            match = "—" if baseline is None or row["output_ids"] is None else (
                "是" if baseline == row["output_ids"] else "否"
            )
            lines.append(
                f"| {row['trial']} | {row['phase']} | {row['device']} | {row['host']} | "
                f"{rate} | {length} | {match} |"
            )
    if result:
        for trial in result["trials"]:
            if trial["error"]:
                lines.append(f"\n- 试次 {trial['trial']}：{trial['error']}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
