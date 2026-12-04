# GLM-5.2-W4A8C8 draft indexer L2 回载复现

## 测试目的

在 Ascend SGLang 上复现 GLM-5.2-W4A8C8 的 NEXTN 请求从 HiCache L2 回载后，投机接受率低于冷跑和 L1 命中的现象。服务日志同时记录 draft indexer 是否被跳过，以及 draft 主 K/V 是否也被跳过。

## 测试原理

启动一次服务。每个试次先请求一个独立的长前缀，再用原请求确认 L1 命中。随后发送一组不同首块的长请求占满 L1，促使原前缀从设备端被淘汰。最后重发原请求，只在响应报告了足够多的 `cached_tokens_details.host` token 时计入 L2 样本。脚本用原生 `/generate` 的 `spec_accept_rate`，评测请求固定为贪心采样和相同输出 token 数。默认请求长于 GLM-5.2 的 DSA top-k 预算。

降幅按每次试验的 `min(冷跑接受率, L1 接受率) - L2 接受率` 计算。确认复现仍然需要区分相关性和因果关系。只有在保持其余配置不变、补齐 draft indexer 搬运后重复对照，才能进一步检验因果。

## 前置依赖

- Linux、Bash、curl、Python 3 和与当前 SGLang 分支匹配的 Transformers。
- Ascend NPU、与已安装的 `torch_npu` 和 `sgl-kernel-npu` 匹配的 CANN。使用已能加载该 checkpoint 的 SGLang NPU 镜像或环境。
- 完整的 GLM-5.2-W4A8C8 ModelSlim checkpoint，包含 tokenizer 和 NEXTN 权重。脚本生成请求，无需外部数据集。
- 有足够的卡和主机内存容纳完整权重、运行时和两级 KV pool。可见卡全部用于 TP，默认 TP8。服务固定关闭 decode/prefill graph。

## 环境变量

只需编辑 `env.sh`，也可用同名环境变量覆盖。

| 变量 | 示例值 | 含义 | 必填 |
| --- | --- | --- | --- |
| `MODEL_PATH` | `/models/GLM-5.2-w4a8c8` | 本地权重目录 | 是 |
| `SGLANG_ROOT` | `/sgl-workspace/sglang` | 被测 SGLang 仓库 | 是 |
| `ASCEND_ENV` | `/usr/local/Ascend/ascend-toolkit/latest/set_env.sh` | CANN 环境脚本 | 是 |
| `NPU_DEVICES` | `0,1,2,3,4,5,6,7` | 可见物理卡 | 是 |
| `PORT` | `30000` | 本地服务端口 | 否 |
| `STARTUP_TIMEOUT` | `1800` | 等待健康检查的秒数 | 否 |
| `REQUEST_TIMEOUT` | `240` | 单条 HTTP 请求的超时秒数 | 否 |
| `MEM_FRACTION_STATIC` | `0.85` | 设备内存静态比例 | 否 |
| `PAGE_SIZE` | `128` | KV page 的 token 数 | 否 |
| `MAX_TOTAL_TOKENS` | `4096` | 限制 L1 KV 容量，便于触发淘汰 | 否 |
| `HICACHE_RATIO` | `4` | L2 与 L1 容量比例，须留够原前缀和填充请求 | 否 |
| `TRIALS` | `3` | 用不同前缀做对照的次数 | 否 |
| `PREFIX_TOKENS` | `3072` | 评测输入 token 数 | 否 |
| `FILLER_TOKENS` | `3072` | 每条驱逐用请求的输入 token 数 | 否 |
| `FILLER_REQUESTS` | `2` | 每个试次的驱逐用请求数 | 否 |
| `OUTPUT_TOKENS` | `128` | 每条评测请求的输出 token 数 | 否 |
| `MIN_HIT_FRACTION` | `0.75` | L1/L2 至少命中的完整前缀页比例 | 否 |
| `MIN_DROP` | `0.10` | L2 接受率降幅判定阈值，默认 10 个百分点 | 否 |
| `MAX_BASELINE_DRIFT` | `0.05` | 冷跑和 L1 允许的最大接受率差，默认 5 个百分点 | 否 |
| `TP_SIZE` | `8` | 由可见卡数得到 | 派生 |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | 从 `NPU_DEVICES` 得到 | 派生 |
| `PYTHONPATH` | `$SGLANG_ROOT/python` | 被测源码追加原有搜索路径 | 派生 |

## 执行命令

在本目录执行。可复用上次的输出目录，本脚本生成的日志、请求明细和报告会覆盖。

```bash
bash run_test.sh ./out/glm52-l2-trial
```

## 服务启动命令

```bash
source ./env.sh
sglang serve \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --host 127.0.0.1 --port "$PORT" \
  --device npu --attention-backend ascend \
  --tp-size "$TP_SIZE" \
  --quantization modelslim \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --mem-fraction-static "$MEM_FRACTION_STATIC" --max-total-tokens "$MAX_TOTAL_TOKENS" \
  --page-size "$PAGE_SIZE" \
  --speculative-algorithm NEXTN \
  --enable-hierarchical-cache --hicache-io-backend kernel_ascend \
  --hicache-mem-layout page_first_kv_split \
  --hicache-ratio "$HICACHE_RATIO"
```

## 输出物与判定

- `server.log` 记录服务和 draft 缓存跳过日志。
- `eval.log` 记录每个试次的接受率降幅或失败原因。
- `requests.jsonl` 记录各阶段的请求级缓存命中、接受率和输出 token。
- `result.json` 记录评测判定和各试次降幅，评测完成后写入。
- `report.md` 汇总有效试次、命中 token、接受率、输出一致性和判定。`report.log` 记录报告生成过程。

| 退出码 | 意义 |
| --- | --- |
| `0` | 所有试次缓存命中和基线符合要求，L2 降幅中位数达到阈值，且服务记录了 draft indexer 被跳过。 |
| `1` | 所有试次符合要求，L2 降幅中位数低于阈值。 |
| `2` | 无法判定。包括缓存覆盖不足、基线漂移、缺少接受率、draft 主 K/V 不兼容、降幅达标但缺少跳过日志，以及启动或请求失败。 |

若 L2 覆盖不足，查看请求明细。L1 命中仍高时可增加填充请求数。L1 和 L2 命中都低时，原前缀也可能被 L2 淘汰，可提高 `HICACHE_RATIO` 或减小填充量。调节时保留长于 DSA top-k 的前缀，并让单条完整请求小于 L1 容量。

## 已知限制

- 只测单实例串行请求和 L2 host 回载，无 L3、并发或吞吐评估。
- 只从服务日志确认跳过路径。请求统计能确认 L2 回载和接受率变化，脚本没有直接比较 draft `index_k`、`index_scales` 或 top-k 的设备内容。
- 接受率变化与输入和采样步数有关。某次未复现只用于描述该次的输入和配置。
- 目标 NPU 与完整权重需要在部署环境验证。
