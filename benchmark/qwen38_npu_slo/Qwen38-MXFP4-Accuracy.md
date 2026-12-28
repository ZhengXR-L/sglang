# Qwen3.8-27B MXFP4 精度测试记录

## 1. 最佳全量成绩

每种硬件和数据集组合仅保留准确率最高的一次全量评测。配置、耗时和吞吐均对应同一轮。

| 硬件 | 数据集 | 最佳准确率 | 正确 / 总题数 | 截断率 | 无效答案率 | 配置与结果 |
|---|---|---:|---:|---:|---:|---|
| 650 | AIME 2026 | **96.67%** | **29 / 30** | 0% | 3.33% | [记录 001](#run-001) |
| 650 | GPQA Diamond | **89.39%** | **177 / 198** | 1.52% | 2.02% | [记录 005](#run-005) |
| 650 | MMMU-Pro 图文标准版（10 选项） | **72.20%** | **1249 / 1730** | 0% | 0.17% | [记录 008](#run-008) |
| 650E | AIME 2026 | **96.67%** | **29 / 30** | 0% | 0% | [记录 006](#run-006) |
| 650E | GPQA Diamond | **89.39%** | **177 / 198** | 1.52% | 2.53% | [记录 009](#run-009) |
| 650E | MMMU-Pro 图文标准版（10 选项） | **72.54%** | **1255 / 1730** | 0.06% | 0.29% | [记录 007](#run-007) |

<a id="run-001"></a>

## 2. 记录 001 · 650 · AIME 2026

**2026-12-26 的全量测试答对 29 道，共 30 道。** 所有请求均正常停止，未发生截断或请求错误。唯一失分题未能提取有效答案，题号尚未核实。此轮硬件已由测试人员确认是 650。

### 评测结果

| 指标 | 实测值 |
|---|---:|
| 准确率（每题生成一次） | 96.67% |
| 正常停止 | 30 / 30 |
| 达到输出长度上限 | 0 / 30 |
| 无效答案 | 1 / 30 |
| 请求错误 | 0 / 30 |
| 评测耗时 | 1704.08 秒（约 28 分 24 秒） |
| sgl-eval 报告的整体输出吞吐 | 288.71 tokens/s |

整体输出吞吐仅用于描述本轮评测，不与性能测试的单卡吞吐直接比较。

### 评测配置

以下参数来自本轮 `generation` 和 `RESULT` 日志。

| 参数 | 取值 |
|---|---|
| 模型名 / 数据集 | `Qwen3.8-27B` / `aime26` |
| 题目范围 | 全量 30 题，未指定题号 |
| 客户端并发 | 4 |
| 每题最大输出 | 131072 tokens |
| 温度 / top_p / min_p | 0.0 / 0.95 / 0.0 |
| 重复惩罚 repetition_penalty | **1.08** |
| 思考模式 | `thinking=true`、`enable_thinking=true` |
| 随机种子 | 未指定 |

### 服务配置

按本轮启动命令和当时的 `qwen38` 脚本整理。服务实际生效值、Git 提交、软件版本及算子回退情况以该轮 `environment.log` 和 `server.log` 为准。尚未核对这两个文件。

| 项目 | 配置 |
|---|---|
| 部署 | 650 双卡，卡号 6、7，TP1 × DP2，PD 混部 |
| 权重 | `/mnt/share/weight/Qwen3.8-27B`，原始 BF16 |
| 主模型 | 在线 MXFP4 W4A4，适用层在加载时量化 |
| MTP | NEXTN，3 步，top-k 1，4 个 draft tokens，Draft 保留 BF16 |
| 上下文长度 / Page Size | 135168 / 128 tokens |
| Mamba 状态类型 / 最大槽位 | BF16 / **128** |
| 静态显存比例 / 最大运行请求配置 | 0.89 / 48 |
| Chunked Prefill / Max Prefill Tokens | 4096 / 16384 |
| Graph | Prefill 关闭，Decode full，BS 为 1、2、4、8、12、16、24、32、48 |
| 推理解析器 | `qwen3` |

### 复现命令

在已部署对应版本的 650 容器中运行。确认卡号和端口可用，使用已安装 `sgl-eval==0.1.3` 的环境和内置 AIME 2026 数据集。脚本的 `--accuracy` 模式自动启用在线 MXFP4 和三步 MTP。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate
unset DATASET_DIR
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export MODEL=/mnt/share/weight/Qwen3.8-27B
export CARDS=6,7 PORT=39762 MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-aime26-full-rp108-$(date +%Y%m%d-%H%M%S)

bash benchmark/qwen38_npu_slo/run.sh \
    --accuracy --datasets aime26 --threads 4 \
    --max-tokens 131072 --temperature 0 --repetition-penalty 1.08
```

### 原始记录位置

容器内的结果目录为

```text
/mnt/share/lzx/workspace/qwen38-mxfp4-aime26-full-rp108-20261226-085308/
```

- 评测指标文件为 `sgl_eval_aime26_706835e2bb6a4c5aad36397aa895c2fe/metrics.json`。
- 同一子目录中的 `output-rs0.jsonl` 保存逐题结果。
- 结果根目录中的 `accuracy.csv`、`accuracy.log`、`environment.log` 和 `server.log` 用于复核。

<a id="run-005"></a>

## 3. 记录 005 · 650 · GPQA Diamond · 重复惩罚 1.08

2026-12-28 全量答对 **177 / 198（89.39%）**。正常停止 195 题，截断 3 题，无效答案 4 题，请求错误 0 次。耗时 4429.94 秒，整体输出吞吐 571.84 tokens/s。

`gpqa-48`、`gpqa-71` 和 `gpqa-99` 均生成到 81920 tokens，答案文本为空，得分为 0。

### 评测配置与复现

日志确认模型为 Qwen3.8-27B，数据集为 gpqa，全量 198 题，8 线程。temperature 为 0.0，top_p 为 0.95，min_p 为 0.0，seed 未指定，thinking 和 enable_thinking 均为 true。以下卡号、端口及服务端配置为复现示例，未经本轮服务日志核实。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate

export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export MODEL=/mnt/share/weight/Qwen3.8-27B
export DATASET_DIR=/mnt/share/lzx/dataset/qwen38-datasets
export CARDS=4,5
export PORT=39444
export MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-gpqa-80k-rp108-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh \
    --accuracy --datasets gpqa --threads 8 \
    --max-tokens 81920 --repetition-penalty 1.08
```

本轮指标文件

```text
/mnt/share/lzx/workspace/qwen38-mxfp4-gpqa-80k-rp108-20261228-030700/sgl_eval_gpqa_96afb34e5e3a477bacce0df499458b76/metrics.json
```

<a id="run-006"></a>

## 4. 记录 006 · 650E · AIME 2026 全量复测

2026-12-26 全量答对 **29 / 30（96.67%）**。30 题均正常停止，无截断、无效答案或请求错误。耗时 1142.57 秒，整体输出吞吐 462.59 tokens/s。

模型为 `Qwen3.8-27B`，数据集为 `aime26`，全量 30 题，4 线程，最大输出 131072 tokens，重复惩罚 1.08，temperature 0.0，top_p 0.95，min_p 0.0，seed 未指定，thinking 和 enable_thinking 均开启。以下卡号、端口及服务端配置为复现示例，未经本轮服务日志核实。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export MODEL=/mnt/share/weight/Qwen3.8-27B
export DATASET_DIR=/mnt/share/lzx/dataset/qwen38-datasets
export CARDS=0,1 PORT=39001 MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-aime26-650E-128k-rp108-$(date +%Y%m%d-%H%M%S)

bash benchmark/qwen38_npu_slo/run.sh \
    --accuracy --datasets aime26 --threads 4 \
    --max-tokens 131072 --repetition-penalty 1.08
```

本轮指标文件

```text
/mnt/share/lzx/workspace/qwen38-mxfp4-aime26-650E-128k-rp108-20261226-112904/sgl_eval_aime26_afdad7bcb57641bbbf6b951703b7ce70/metrics.json
```

<a id="run-007"></a>

## 5. 记录 007 · 650E · MMMU-Pro 全量评测

2026-12-27 完成 1730 题，答对 **1255 / 1730（72.54%）**。与[650 全量结果](#run-008)相比，多答对 6 题，按原始计数计算高 0.35 个百分点。评测耗时缩短 34.4%，整体输出吞吐提高 54.0%。

| 指标 | 650 | 650E |
|---|---:|---:|
| 正确题数 | 1249 / 1730 | 1255 / 1730 |
| 准确率 | 72.20% | 72.54% |
| 正常停止 | 1730 | 1729 |
| 截断 | 0 | 1（0.06%） |
| 无效答案 | 3（0.17%） | 5（0.29%） |
| 请求错误 | 0 | 0 |
| 评测耗时（秒） | 16918.48 | 11091.92 |
| sgl-eval 整体输出吞吐（tokens/s） | 367.95 | 566.82 |

唯一截断题为 `test_Architecture_and_Engineering_395`，生成到 81920 tokens，答案文本为空，得分为 0。

日志确认模型为 `Qwen3.8-27B`，数据集为 `mmmu_pro`，4 线程，最大输出 81920 tokens，重复惩罚 1.08，temperature 0.0。以下复现命令沿用此前建议的卡号、端口和缓存配置，本轮日志未核实这些环境参数。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export MODEL=/mnt/share/weight/Qwen3.8-27B
export DATASET_DIR=/mnt/share/lzx/dataset/qwen38-datasets
export CARDS=4,5 PORT=39445 MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-mmmupro-650E-80k-full-rp108-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh \
    --accuracy --datasets mmmu_pro --threads 4 \
    --max-tokens 81920 --repetition-penalty 1.08
```

原始指标路径保留当时的目录名。进度条和 RESULT 均确认本轮覆盖全部 1730 题。

```text
/mnt/share/lzx/workspace/qwen38-mxfp4-mmmupro-650E-80k-300-rp108-20261227-011954/sgl_eval_mmmu_pro_a6ac0d7c31ed4710b53053ec3c578e63/metrics.json
```

<a id="run-008"></a>

## 6. 记录 008 · 650 · MMMU-Pro 全量评测

2026-12-26 使用离线图文标准版（10 选项），校验通过。全量答对 **1249 / 1730（72.20%）**。

| 指标 | 实测值 |
|---|---:|
| 正常停止 | 1730 / 1730 |
| 截断 | 0 |
| 请求错误 | 0 |
| 无效答案 | 3（0.17%） |
| 评测耗时 | 16918.48 秒（4 小时 41 分 58 秒） |
| sgl-eval 整体输出吞吐 | 367.95 tokens/s |

### 运行配置

日志确认 MXFP4、MTP 开启、Mamba 缓存大小 128。使用 meteorjson 3.13.0 和 sgl-kernel-npu 2026.11.0.post4。生成参数为 temperature 0.0、top_p 0.95、min_p 0.0、enable_thinking=true，未指定 seed。命令未设置 `--limit`。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export MODEL=/mnt/share/weight/Qwen3.8-27B
export DATASET_DIR=/mnt/share/lzx/dataset/qwen38-datasets
export CARDS=0,1
export PORT=39010
export MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-mmmupro-80k-$(date +%Y%m%d-%H%M%S)

bash benchmark/qwen38_npu_slo/run.sh \
    --accuracy --datasets mmmu_pro --threads 4 \
    --max-tokens 81920 --repetition-penalty 1.08
```

本轮指标文件

```text
/mnt/share/lzx/workspace/qwen38-mxfp4-mmmupro-80k-20261226-123007/sgl_eval_mmmu_pro_58269d59c0b947de88ab571eaf80b41c/metrics.json
```

<a id="run-009"></a>

## 7. 记录 009 · 650E · GPQA Diamond 全量评测

2026-12-27，650E 答对 **177 / 198（89.39%）**。与 [650 记录 005](#run-005) 准确率持平。两轮客户端并发不同，耗时和吞吐不能直接用于判断硬件性能差异。

| 指标 | 650 | 650E |
|---|---:|---:|
| 客户端并发 | 8 | 4 |
| 正确题数 | 177 / 198 | 177 / 198 |
| 准确率 | 89.39% | 89.39% |
| 正常停止 | 195 | 195 |
| 截断 | 3（1.52%） | 3（1.52%） |
| 无效答案 | 4（2.02%） | 5（2.53%） |
| 请求错误 | 0 | 0 |
| 耗时（秒） | 4429.94 | 4381.60 |
| sgl-eval 整体输出吞吐（tokens/s） | 571.84 | 557.65 |

650E 截断了 `gpqa-79`、`gpqa-88` 和 `gpqa-127`，与 650 的截断题目没有重合。这三题均生成到 81920 tokens，答案文本为空，得分为 0。截断与无效答案可能重叠。

### 评测配置与复现

日志确认模型为 `Qwen3.8-27B`，数据集为 `gpqa`，全量 198 题，4 线程，最大输出 81920 tokens，重复惩罚 1.08，temperature 0.0，top_p 0.95，min_p 0.0，seed 未指定，thinking 和 enable_thinking 均开启。以下沿用此前建议的启动命令，实际卡号、端口和服务端参数未从本轮日志核实。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export MODEL=/mnt/share/weight/Qwen3.8-27B
export DATASET_DIR=/mnt/share/lzx/dataset/qwen38-datasets
export CARDS=2,3 PORT=39223 MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-gpqa-650E-80k-rp108-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh \
    --accuracy --datasets gpqa --threads 4 \
    --max-tokens 81920 --repetition-penalty 1.08
```

本轮指标文件

```text
/mnt/share/lzx/workspace/qwen38-mxfp4-gpqa-650E-80k-rp108-20261227-011914/sgl_eval_gpqa_30a03ff3449c47298711c1935a1deca2/metrics.json
```
