# Prefill delayer coalesce 模式 NPU 端到端测试

## 测试目的

验证 Qwen3-8B 在 Ascend NPU 上开启 `--prefill-delayer-mode coalesce` 后，以下四个调度参数被正确解析、生效并驱动决策表：

- `--prefill-delayer-fill-ratio`（凑批目标：组 pending tokens ≥ ratio × chunk × 可 prefill rank 数时放行）
- `--prefill-delayer-stall-ticks`（停滞释放：连续 N 个 pass 工作量不增长则放行）
- `--prefill-delayer-ttft-ticks`（TTFT 兜底：hold 超过 N 个 pass 则放行）
- `--prefill-delayer-kv-high-watermark`（KV 压力释放：任一可 prefill rank 使用率 ≥ 水位立即放行）

预期看到的现象：

1. 服务启动日志回显 `PrefillDelayer coalesce mode: CoalesceParams(dp_size=..., chunk=..., interval=..., fill_ratio=..., stall_ticks=..., ttft_ticks=...)`，且各阶段配置值与回显一致；
2. 压测期间 Prometheus 指标 `sglang:prefill_delayer_outcomes_total` 出现对应阶段的 `output_reason`（`stall`/`ttft`、`fill`、`kv_high`）；
3. 全部请求正常返回非空文本。

## 测试原理

四个参数都是 coalesce 决策表（`prefill_delayer.py` 的 `decide_coalesce`）的纯 CPU 输入，验证思路是"每个参数配一个能让它主导释放路径的取值 + 一个能触发该路径的负载"：

| 阶段 | fill_ratio | stall_ticks | ttft_ticks | kv_high_watermark | prompt_tokens | 期望 reason（any-of） | 原理 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p_ticks | 0.9 | **2** | **5** | 0.9 | 300 | `stall`, `ttft`, `stall_unaligned` | 短 prompt 凑不满 0.9×chunk，hold 快速累积，小 ticks 提前触发停滞/TTFT 释放 |
| p_fill | **0.1** | 10 | 200 | 0.9 | 3000 | `fill` | 阈值降到 0.1×chunk（数百 token），容易凑满 → `fill` 放行 |
| p_kv | 0.9 | 10 | 200 | **0.003** | 1000 | `kv_high` | 水位降到 0.003（≈1010 token，低于单个 chunk），任何在途 prefill + decode 都会越过 → `kv_high` 立即放行 |

负载为多波并发长请求（流式），波与波之间不等待，制造 decode + prefill 交叠与新请求不均衡到达，驱动"interval hold → 对齐 hold → 凑批/兜底释放"的真实决策路径。

判定证据链：

- **参数解析生效**：启动日志 `CoalesceParams` 回显与各阶段注入值逐项核对（注：`kv_high_watermark` 不在回显里，代码中只存于 `PrefillDelayer._kv_high_watermark`，其生效由 p_kv 阶段观测到 `kv_high` reason 间接证明）；
- **决策路径生效**：`/metrics` 的 `sglang:prefill_delayer_outcomes_total`（需 `--enable-metrics`）按 `output_reason` 标签聚合，期望 reason 计数 > 0；
- **服务功能正常**：sanity 短请求 + 全部压测请求非空返回。

## 前置依赖

- 模型：`/mnt/paas/weights/Qwen3-8B`（可通过 `MODEL_PATH` 覆盖）
- 硬件：Ascend NPU。coalesce 的目标形态是 DP attention，默认 `--tp-size 2 --attn-dp-size 2`，即 1 张 A3 卡（2 die）或任意 2 个空闲 die；其他机型按 `NPU_DEVICES` 提供至少 `TP_SIZE` 个 die
- 软件：CANN/ascend-toolkit（`/usr/local/Ascend/ascend-toolkit/latest/set_env.sh`）、pip 安装或源码可用的 sglang（`SGLANG_ROOT`）
- 代码版本：本仓库引入 coalesce 的提交为 `d0dc5dd17e`（#51265），更早版本不支持 `--prefill-delayer-mode`

## 环境变量

| 变量 | 示例值 | 含义 | 必填 |
| --- | --- | --- | --- |
| `MODEL_PATH` | `/mnt/paas/weights/Qwen3-8B` | 模型权重目录 | 是 |
| `SGLANG_ROOT` | （空） | sglang 源码根目录；pip 安装则留空 | 否 |
| `NPU_DEVICES` | `0,1` | 空闲物理卡 ID 列表，导出为 `ASCEND_RT_VISIBLE_DEVICES` | 是 |
| `PORT` | `30000` | 服务端口 | 否 |
| `TP_SIZE` | `2` | 张量并行 | 否 |
| `ATTN_DP_SIZE` | `2` | attention 数据并行（DP attention）；环境不支持时改 1 | 否 |
| `CHUNKED_PREFILL_SIZE` | `16384` | chunk；attn-dp>1 时按 DP 平分到每 rank | 否 |
| `PREFILL_DECODE_INTERVAL` | `4` | decode 保护间隔（coalesce 下由 delayer 接管） | 否 |
| `MAX_RUNNING_REQUESTS` | `32` | 最大并发请求槽位 | 否 |
| `NUM_WAVES` / `WAVE_CONCURRENCY` / `WAVE_INTERVAL_SEC` | `4` / `4` / `5` | 负载波形：波数 / 每波并发 / 波间隔秒 | 否 |
| `MAX_NEW_TOKENS` | `128` | 每请求生成上限 | 否 |
| `STARTUP_TIMEOUT` | `1800` | 服务健康等待秒数 | 否 |
| `GLOO_SOCKET_IFNAME` / `HCCL_SOCKET_IFNAME` | `lo` | 主机通信网卡；单机 lo 一般可用，多机改实际网卡 | 否 |
| `HCCL_OP_EXPANSION_MODE` | `AIV` | HCCL 优化模式 | 否 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` | NPU 显存分配策略 | 否 |

## 执行方式

```bash
bash run_test.sh /path/to/output
```

一条命令完成：三个阶段各自起服务 → 压测与指标采集 → 停服务 → 汇总报告。任一阶段失败不影响后续阶段继续跑，最终以是否存在失败阶段决定退出码。

## 服务启动命令

`run_server.sh` 按阶段注入四个参数，展开后的完整命令（以 p_fill 阶段取值为例）：

```bash
python3 -m sglang.launch_server \
  --model-path /mnt/paas/weights/Qwen3-8B \
  --host 127.0.0.1 --port 30000 --trust-remote-code \
  --device npu --attention-backend ascend \
  --tp-size 2 --attn-dp-size 2 \
  --chunked-prefill-size 16384 \
  --prefill-decode-interval 4 \
  --max-running-requests 32 \
  --mem-fraction-static 0.85 \
  --enable-prefill-delayer \
  --prefill-delayer-mode coalesce \
  --prefill-delayer-fill-ratio 0.1 \
  --prefill-delayer-stall-ticks 10 \
  --prefill-delayer-ttft-ticks 200 \
  --prefill-delayer-kv-high-watermark 0.9 \
  --enable-metrics
```

三个阶段的注入值见「测试原理」表格；单独调试某阶段可用：

```bash
FILL_RATIO=0.9 STALL_TICKS=2 TTFT_TICKS=5 KV_HIGH_WATERMARK=0.9 bash run_server.sh
```

## 输出物与判定

```
<output_dir>/
├── report.md                    # 汇总报告（report.py 生成，失败也生成）
├── report.log                   # 报告生成日志
├── p_ticks/
│   ├── server.log               # 该阶段服务日志（含 CoalesceParams 回显与 token usage 打点）
│   ├── eval.log                 # 压测与判定过程日志
│   ├── metrics.txt              # 压测结束时 /metrics 原始文本
│   └── phase_result.json        # 结构化结果（回显核对、reason 计数、TTFT、sanity）
├── p_fill/ （同上）
└── p_kv/   （同上）
```

判定规则（每阶段独立，run_case.py 退出码）：

- **通过**：`CoalesceParams` 回显与阶段值一致（fill_ratio/stall_ticks/ttft_ticks）**且** 期望 reason 至少一个计数 > 0 **且** sanity 非空 **且** 压测请求全部成功；
- **失败**：以上任一不满足；服务未就绪也判失败（看该阶段 `server.log`）；
- **整体**：三阶段全过 → `report.md` 结论 PASS、退出码 0；任一失败 → FAIL、退出码 1。

## 已知限制

- 行为类判定（reason 出现）依赖负载形态。若某阶段未观测到期望 reason，先增大 `NUM_WAVES`/`WAVE_CONCURRENCY` 或 `WAVE_INTERVAL_SEC` 再复跑；`p_ticks` 尤其依赖"凑不满 fill"的短 prompt 设定。
- **`kv_high_watermark` 必须低于负载的峰值 KV 使用率才会触发**。实测本机（卡 14,15）每 rank KV 容量 `max_total_num_tokens=336640`，默认负载峰值 usage ≈ 0.01–0.03，因此 p_kv 用 0.003；换机器/换负载后若 p_kv 仍无 `kv_high`，在 `server.log` 里搜 `token usage` 看峰值，把水位设到峰值以下（或加大负载）。
- 行为类判定前会先核对启动日志的参数回显，回显不一致直接判 FAIL，与负载无关。
- `--attn-dp-size 2` 若环境不支持（起服报错），把 `ATTN_DP_SIZE=1 TP_SIZE=1` 后四个参数仍会走同一决策表（回显 dp_size=1，`fill`/`stall`/`ttft`/`kv_high` 仍可观测），但跨 rank 对齐（`align`）路径不会被覆盖，不再等同于 DP attention 形态的验证。
- `kv_high_watermark` 无启动回显（代码中不打印该字段），只能通过 p_kv 阶段的 `kv_high` reason 间接验证。
- 不做性能评价：TTFT 仅记录 p50/max 供参考，不设阈值断言；不与 legacy 模式做吞吐对比。
- `sglang serve` 在本仓库是 Cookbook 命令运行器，不是原生服务入口，故脚本使用 `python3 -m sglang.launch_server`（与官方 NPU 文档一致）。
- 每阶段起服前与结束后都会按端口清理残留进程（`pkill -f "sglang.launch_server.*--port $PORT"` + `pkill -f "sglang::"`）：内部端口（dist_init/detokenizer 等，如 30234）被旧进程占用会导致新服务 30 秒等待后退出，清理逻辑即为此设。勿与同机其他 sglang 任务并行运行。
- 已知产品缺陷（本仓库已修复）：`scheduler.py` 的 `_coalesce_pending_tokens` 曾把 `SchedulePolicy._shortest_prefill_work` 当静态方法调用导致首次 prefill 协商必崩，修复为经 `self.policy` 实例调用（提交以仓库为准）。
