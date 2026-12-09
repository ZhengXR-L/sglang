#!/usr/bin/env python3
"""读取输出目录下的 phase_result.json，汇总生成 report.md。只做汇总，不重新判定。"""

import json
import os
import subprocess
import sys

PHASE_ORDER = ["p_ticks", "p_fill", "p_kv"]
PARAM_KEYS = ["fill_ratio", "stall_ticks", "ttft_ticks", "kv_high_watermark"]


def git_commit():
    root = os.environ.get("SGLANG_ROOT") or os.getcwd()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    phases = []
    for name in sorted(
        p for p in os.listdir(out_dir)
        if os.path.isdir(os.path.join(out_dir, p)) and p.startswith("p_")
    ):
        path = os.path.join(out_dir, name, "phase_result.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                phases.append(json.load(f))
        else:
            # 有目录但没有结果文件：服务未就绪或压测中途失败，不能静默略过
            phases.append({"phase": name, "pass": False, "missing_result": True})
    phases.sort(key=lambda r: PHASE_ORDER.index(r["phase"]) if r["phase"] in PHASE_ORDER else 99)

    overall = bool(phases) and all(p.get("pass") for p in phases)
    lines = ["# Prefill delayer coalesce 模式 NPU 端到端验证报告", ""]
    lines.append(f"## 结论: {'PASS' if overall else 'FAIL'}")
    if phases:
        failed = [p["phase"] for p in phases if not p.get("pass")]
        lines.append(f"- 失败阶段: {', '.join(failed) if failed else '无'}" if failed
                     else "- 全部阶段通过")
    else:
        lines.append("- 未收集到任何阶段结果（服务可能从未就绪，见各 p_*/server.log）")
    lines.append("")
    lines.append("## 被测代码版本")
    lines.append(f"- 仓库: `{os.environ.get('SGLANG_ROOT') or os.getcwd()}`，提交: `{git_commit()}`")
    lines.append("")
    lines.append("## 关键配置")
    lines.append(f"- 模型: `{os.environ.get('MODEL_PATH', '-')}`")
    lines.append(f"- 硬件: Ascend NPU，卡号 `{os.environ.get('NPU_DEVICES', '-')}`，"
                 f"tp={os.environ.get('TP_SIZE', '-')}，attn_dp={os.environ.get('ATTN_DP_SIZE', '-')}")
    lines.append(f"- 端口: {os.environ.get('PORT', '-')}，chunked_prefill_size="
                 f"{os.environ.get('CHUNKED_PREFILL_SIZE', '-')}")
    lines.append(f"- 负载: waves={os.environ.get('NUM_WAVES', '-')}, "
                 f"concurrency={os.environ.get('WAVE_CONCURRENCY', '-')}, "
                 f"interval={os.environ.get('WAVE_INTERVAL_SEC', '-')}s")
    lines.append("")
    lines.append("## 阶段结果")
    lines.append("")
    if phases:
        lines.append("| 阶段 | fill/stall/ttft/kv | 参数回显 | 期望reason命中 | sanity | 请求成功 | TTFT p50/max(s) | 判定 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for p in phases:
            if p.get("missing_result"):
                lines.append(
                    f"| {p['phase']} | - | - | - | - | - | - | FAIL（无结果，见该目录 server.log） |"
                )
                continue
            prm = p.get("params", {})
            echo = p.get("coalesce_params_echo")
            echo_str = (f"dp={echo['dp_size']},chunk={echo['chunk']}"
                        if echo else "未找到")
            stats = p.get("workload", {})
            lines.append(
                f"| {p['phase']} | {fmt(prm.get('fill_ratio'))}/{fmt(prm.get('stall_ticks'))}/"
                f"{fmt(prm.get('ttft_ticks'))}/{fmt(prm.get('kv_high_watermark'))} "
                f"| {'一致' if p.get('coalesce_params_echo_ok') else '不一致'} "
                f"| {','.join(p.get('found_reasons', [])) or '无'} "
                f"| {'PASS' if p.get('sanity_ok') else 'FAIL'} "
                f"| {stats.get('num_ok', 0)}/{stats.get('num_requests', 0)} "
                f"| {fmt(stats.get('ttft_p50'))}/{fmt(stats.get('ttft_max'))} "
                f"| {'PASS' if p.get('pass') else 'FAIL'} |"
            )
    else:
        lines.append("无阶段结果。")
    lines.append("")
    lines.append("## 逐阶段 outcome reason 计数")
    lines.append("")
    for p in phases:
        if p.get("missing_result"):
            lines.append(f"- **{p['phase']}**: 无结果——服务未就绪或压测未执行，"
                         f"见 `{p['phase']}/server.log`")
            continue
        counts = p.get("outcome_reason_counts", {})
        lines.append(f"- **{p['phase']}**（期望 any-of: {','.join(p.get('expected_reasons', []))}）: "
                     + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "无记录"))
        if p.get("phase") == "p_kv" and counts.get("kv_high", 0) == 0:
            lines.append("  - 注意: kv_high_watermark 无启动回显；此阶段未观测到 kv_high 通常是"
                         "负载峰值 usage 低于水位（本机 KV 容量 336640 token/rank，可在 server.log "
                         "搜 'token usage' 确认），应下调水位或加大负载")
    lines.append("")
    lines.append("## sanity 输出摘录")
    lines.append("")
    for p in phases:
        for s in p.get("sanity", []):
            snippet = (s.get("output") or "")[:80].replace("\n", " ")
            lines.append(f"- {p['phase']} | `{s['prompt'][:40]}` → `{snippet}`")
    lines.append("")

    report = os.path.join(out_dir, "report.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"report written: {report}")


if __name__ == "__main__":
    main()
