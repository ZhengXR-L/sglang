import json
import os
import sys
from pathlib import Path

out = Path(sys.argv[1])
rc = int(sys.argv[2])
env = os.environ
path = out / "results.jsonl"
rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
log = (out / "eval.log").read_text(errors="replace").strip().splitlines()
status = "通过" if not rc else "失败 " + (log[-1][:250] if log else "请检查服务日志")
devices = env.get("NPU_DEVICES", "").split(",")
size = len(devices) // 2
port = int(env.get("BASE_PORT", "0"))
expected = len(env.get("LENGTHS", "").split(",")) * size
with (out / "report.md").open("w") as f:
    print(f"# Dense DWDP 单机 PD 测试\n\n**{status}**\n", file=f)
    print(f"- 代码 {env.get('ROOT')} @ {env.get('REVISION')}（配置值）", file=f)
    print(f"- 模型 {env.get('MODEL_PATH')}，ModelSlim，Ascend NPU", file=f)
    print(f"- P {devices[:size]}，端口 {port}，DWDP 开关 {env.get('P_DWDP')}", file=f)
    print(f"- D {devices[size:]}，端口 {port+20}，未设置 DWDP", file=f)
    print(f"- Ascend 传输协议 {env.get('ASCEND_MF_TRANSFER_PROTOCOL')}\n", file=f)
    print(f"参考输出 {env.get('BASELINE') or '同长度首次输出'}\n", file=f)
    print("|计划|完成|通过|首 token 一致|P/D rank|", file=f)
    print("|---|---|---|---|---|", file=f)
    ranks = sorted({tuple(r["dp"]) for r in rows})
    matches = sum(r["first"] == r["tokens"][:1] for r in rows)
    print(f"|{expected}|{len(rows)}|{sum(r['ok'] for r in rows)}|{matches}|{ranks}|", file=f)
    print("\n|输入长度|P/D rank|P 首 token|D 输出|与参考一致|通过|", file=f)
    print("|---|---|---|---|---|---|", file=f)
    for r in rows:
        print(
            f"|{r['length']}|{r['dp']}|{r['first']}|{r['tokens']}|"
            f"{r['expected'] == r['tokens']}|{r['ok']}|",
            file=f,
        )
