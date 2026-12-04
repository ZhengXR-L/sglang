# GLM-5.2-W4A8C8 GSM8K L2 回迁精度报告

2026-12-03，`sglang-lzx-B060` 容器，SGLang 提交 `e5ff573c72`。

**缓存覆盖通过，精度相等断言失败。** 200 题的第二轮都完整命中 L2 Host 的可缓存前缀，精度从 95.0% 变为 96.0%。用例要求两轮正确数相同，`190 != 192`，退出码为 `1`。

## 配置与方法

- 模型为 GLM-5.2-W4A8C8，使用 ModelSlim 量化，Ascend 物理卡 0–7，TP8。
- 从 GSM8K 测试集取前 200 题，使用训练集的 5 个示例。两轮都使用相同的 token ID、每题独立的 `cache_salt`、温度 0 和最多 512 个生成 token。请求并发为 2。
- 开启 NEXTN，`speculative-num-steps=3`、`speculative-eagle-topk=1`、`speculative-num-draft-tokens=4`。关闭 prefill 和 decode graph。
- L1 上限为 4,096 token。L2 使用 `kernel_ascend`、`page_first_kv_split`、`write_through` 和 LRU，页大小为 128，`hicache-ratio=96`。Host 使用 ACL 分配，每个 rank 有 393,344 个 Host token 槽位，约 43.75 GB。L3 未启用。
- 第一轮结束后发送两条独立的 3,840 token 驱逐请求，再重放第一轮的全部请求。Host 命中按 NEXTN 的 bigram 缓存键和整页对齐后可命中的前缀判定。
- 本次完成的运行使用 `HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable`，总耗时 2,993.392 秒，包含启动、两轮评测、驱逐和清理。

## 结果

| 阶段 | 正确数 | 精度 | 完整 Host 命中请求 | L1 命中 token | L3 命中 token | 平均投机接受率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第一轮冷跑 | 190/200 | 95.0% | 0/200 | 0 | 0 | 74.93% |
| 第二轮 L2 回迁 | 192/200 | 96.0% | 200/200 | 0 | 0 | 75.06% |

第二轮共命中 112,384 个 Host token。122 题各命中 512 token，78 题各命中 640 token。所有请求均记录了投机接受率，表中使用逐请求接受率的算术平均值。

| 题号 | 标准答案 | 第一轮答案 | 第二轮答案 | 第二轮 Host token |
| --- | ---: | ---: | ---: | ---: |
| 34 | 70 | 40 | 70 | 512 |
| 38 | 2 | 0 | 2 | 512 |
| 46 | 104 | 104 | 44 | 640 |
| 154 | 48 | 54 | 48 | 640 |

三题由错变对，一题由对变错。总体精度增加 1.0 个百分点。本次验证覆盖请求级缓存来源、投机接受率和 GSM8K 判分。逐题差异的成因尚未确定。

## 结果来源

远端运行目录为 `/home/lzx/workspace/sglang/test/manual/hicache/glm52_w4a8c8_hicache_draft_repro/out/glm52-gsm8k-l2-200-20261203-r5/`。判分、完整命中计数和退出状态来自 `result.json` 与 `exit_code`，逐题指标来自 `requests.jsonl`，Host 分配与总耗时来自 `run.log`。
