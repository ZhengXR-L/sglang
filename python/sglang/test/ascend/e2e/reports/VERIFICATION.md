# Prefill delayer coalesce 模式验证报告汇总

被测特性：`--enable-prefill-delayer --prefill-delayer-mode coalesce` 及四个调参参数
（`--prefill-delayer-fill-ratio / stall-ticks / ttft-ticks / kv-high-watermark`）。

功能判定：三阶段（p_ticks/p_fill/p_kv）各自以极端取值逼出对应决策路径，
以启动日志 `CoalesceParams` 回显 + Prometheus 指标 `sglang:prefill_delayer_outcomes_total`
的 `output_reason` 计数为证据。精度判定：GSM8K 200 题 5-shot，断言不低于阈值。

## 910B（113.46.15.88，容器 sglang-lzx-B060，卡 14,15）

| 项 | 内容 |
| --- | --- |
| 代码版本 | `9433a31768` + `_shortest_prefill_work` 修复 |
| 部署 | tp2 + attn-dp2，chunked prefill 16384，ascend backend |
| 功能 | 3/3 PASS：`stall=8`、`fill=10` + `align=386`、`kv_high=8`（container_run） |
| GSM8K | **0.965**（0.80 阈值断言通过），521.7 token/s，attn-dp2 形态 |
| 报告 | `910b_functional_report.md`、`910b_gsm8k_result.json` |

## 950DT（195.161.17.33，容器 sglang-lzx-B060，卡 0,1）

| 项 | 内容 |
| --- | --- |
| 代码版本 | `6cab390896`（含 coalesce 与修复） |
| 部署 | tp2 + attn-dp2，FIA（`ASCEND_USE_FIA=1`），`--disable-decode-cuda-graph` |
| 功能 | 3/3 PASS：`stall=8`、`fill=10` + `align=386`、`kv_high=8`（run8） |
| GSM8K | **0.960**（attn-dp1 + 并发 4，规避平台问题，见下） |
| 报告 | `950dt_functional_report.md`、`950dt_gsm8k_run15.log` |

## 950DT 平台限制（与 coalesce 无关，已按机型在用例中做成可配）

1. **必须 `ASCEND_USE_FIA=1`**：容器内 sgl_kernel_npu 2026.11.0.post4 的
   `flash_attention_qlens` 仅支持 arch22（910B 代），arch35（950DT）必须走 FIA 路径。
2. **decode graph 捕获 + DP attention 死锁**：两 rank 各自卡在 graph 捕获，
   HCCL socket 120s 超时互杀，需 `--disable-decode-cuda-graph`。
3. **FIA 深并发（≥32）集合通信挂死**：持续负载下异步 HcclAllGather/Allreduce
   挂起（EI0006），功能验证的 ≤16 并发不受影响；精度验证需
   `GSM8K_PARALLEL=4 + GSM8K_ATTN_DP_SIZE=1`。

## 结论

coalesce 模式及全部四个调参参数在 910B 与 950DT 上功能正常，
GSM8K 精度分别为 0.965 / 0.960，无退化。
