# Qwen3.8-27B 在 Ascend 950 上的双卡吞吐测试

在 CANN 9.2.0 B069 容器内运行。需要两张空闲 NPU、Python 3.12、aarch64、模型权重和当前 SGLang 仓库。服务默认采用两个独立副本（TP1、DP2），每个副本同时处理 Prefill 和 Decode。NEXTN 推测解码使用 3 步、top-k 1、4 个 draft tokens。默认自动识别权重量化配置，也可以对原始 BF16 权重在线量化。

## 从 BF16 权重在线量化为 MXFP4

在支持双层 MXFP4 量化算子的 NPU 容器内，从仓库根目录运行。确认两张卡空闲，按实际环境修改路径。

```bash
export MODEL=/mnt/share/weight/Qwen3.8-27B
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export CARDS=6,7 PORT=39762
export OUT=/mnt/share/lzx/workspace/qwen38-mxfp4-$(date +%Y%m%d-%H%M%S)
export MAMBA_CACHE_SIZE=160  # 650E 的起测值，650 可先试 128
bash benchmark/qwen38_npu_slo/run.sh --quantization mxfp4 --max-waves 10
```

主模型在加载时对支持的层做 W4A4 在线量化，原权重文件保持不变。开启 MTP 时自动添加 `--speculative-draft-model-quantization unquant`，让 Draft 使用 BF16。可追加 `--no-mtp` 关闭 MTP，或追加 `--lengths 65536 131072` 只测长序列。Mamba 槽位默认值为在线 MXFP4 160、自动识别模式 256。用 `MAMBA_CACHE_SIZE` 覆盖，旧的 sed 替换命令不再适用。

请使用未量化权重。脚本会检查常见量化配置文件。查看 `environment.log` 的实际启动参数及 `server.log` 的权重加载、未量化回退和 KV 容量。吞吐测试不验证模型精度。

## 在容器内运行预量化权重

在 SGLang 仓库根目录执行。将离线依赖包放在容器可读目录，按实际情况修改路径、卡号和网卡。选择同一 NUMA 节点的两张空闲卡。

```bash
git switch qwen38
git pull --ff-only origin qwen38
npu-smi info
npu-smi info -t topo

# 将压缩包解到一个新目录
DEPS=$(mktemp -d)
tar -xzf /data/qwen38-wheels-b069.tar.gz -C "$DEPS"
export WHEELS="$DEPS/qwen38-wheels"
export MODEL=/home/weights/Qwen3.8-27B-FP8
export CARDS=6,7
# 可选。按本机 CPU 亲和性和网卡设置，不设置时不指定 NUMA，通信网卡默认 lo
# export NUMAS="1 1"
# export IFACE=enp161s0f0
export OUT=/data/qwen38-slo-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh
```

脚本优先导入当前仓库的 `python/`，记录模块来源和 Git 提交。指定 `WHEELS` 时，先校验 SHA256，再将两个 wheel 离线安装到本次输出目录的 `deps/`。容器内的全局 Python 环境保持不变。若已从另一份 sgl-kernel-npu 仓库构建安装兼容的 kernel，并已安装 meteorjson 3.13，运行前可 `unset WHEELS`。只有 kernel 源码目录时仍需安装编译产物。

服务仅监听 127.0.0.1，默认端口 39761，可设置 `PORT`。每轮启动前检查卡占用，不会抢占已有进程。输出目录必须尚不存在。脚本退出时停止本次启动的服务。启动失败检查 `server.log`，运行时可用 `tail -f "$OUT/bench.log"` 查看进度。

如果出现 `Cannot confirm NPU ... is idle`，请检查打印的进程表。卡被占用时换两张空闲卡，卡不可见时检查容器的设备映射。仅当驱动输出格式不兼容且已人工确认两张卡都可见、空闲时，才使用 `SKIP_NPU_CHECK=1 bash benchmark/qwen38_npu_slo/run.sh`。若上次运行已创建输出目录，重新设置 `OUT`。

## 图文 10K 输入、300 输出的最大达标并发

沿用上方环境设置和含视觉权重的 Qwen3.8-27B 原始模型，客户端需要 Pillow。以下命令分别用于搜索和独立复核。每次运行使用新目录。

```bash
export OUT=/mnt/share/lzx/workspace/q38-vision-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh --quantization mxfp4 --vision --max-waves 10

# 示例：只复核双卡总并发 4，固定三轮
export OUT=/mnt/share/lzx/workspace/q38-fixed-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh --quantization mxfp4 --vision --fixed 4
```

- 每请求一张独立生成的 1024×1024 RGB JPEG（质量 85）和固定种子的随机字母文本，直接使用 Qwen 视觉占位符。客户端先用服务端实际计数校准文本量，再逐个预热所有副本。可用 `--check-only` 只做校准和预热。
- 每条计时请求均须满足 `prompt_tokens=10240`（含图片和特殊标记）、`image_tokens` 为正且与校准一致、`completion_tokens=300`、`cached_tokens=0`。异常会中止。图片生成、JPEG 编码和组包在计时前完成，TTFT 从发送请求前到收到首 token，涵盖本机 HTTP 传输及服务端图像处理。
- 双卡总并发从 1 倍增，再二分缩小边界。每轮同时发出 C 条请求，等待全部完成。每轮都要求请求平均 TTFT 严格小于 1000 ms，且平均 TPOT 严格小于 20 ms。搜索后用独立的连续三轮确认，失败且预算足够时降低并发重试。固定并发模式只运行三轮，验证同样的双阈值。
- 默认 `--cap 96`、`--max-waves 10`。预算含搜索和确认，不含预热。若预算不足、性能不单调或达到上限，结果仅代表已确认的最大值。扩大预算或用 `--fixed` 补测边界。与纯文本的 `--grid`、`--accept`、`--lengths` 等选项分开使用。
- 查看 `summary.csv` 的 `max_confirmed_c`、`worst_wave_ttft_ms`、`worst_wave_tpot_ms` 和三轮平均单卡吞吐。无通过点时输出 `NO_CONFIRMED_POINT` 并返回 1。逐轮结果在 `waves.csv`，各轮 JSON 保存请求级时延和图片 token 数。合成负载只用于性能测试。

### 图文 TP2 + DP1

加 `--vision --tp2`，两张卡共同运行一个副本。客户端仅预热该副本，请求不附带 DP 路由。总并发 C 表示同时向该副本提交 C 个请求。单卡吞吐仍按双卡总吞吐除以 2。检查 `summary.csv` 中的 `tp_size` 和 `dp_size`。默认仍为 TP1 + DP2。

```bash
export OUT=/mnt/share/lzx/workspace/q38-vision-tp2-$(date +%Y%m%d-%H%M%S)
CHUNKED_PREFILL_SIZE=16384 bash benchmark/qwen38_npu_slo/run.sh \
    --quantization mxfp4 --vision --tp2 --no-mtp --fixed 1
```

换新 OUT，移除 `--fixed 1` 即可搜索。移除 `--no-mtp` 可测试三步 MTP。分块大小通过 `CHUNKED_PREFILL_SIZE` 指定，默认 4096，旧的 sed 分块替换命令不再适用。

## 固定并发三轮验收

使用 `--accept 输入长度 双卡总并发 单卡吞吐基线`，每个输入长度指定一次。基线单位为 tokens/s/卡，支持小数。沿用上方的 MODEL、CARDS 和依赖配置，每次运行设置新 OUT。以下为 650 上的 MXFP4 命令示例，400 和 180 仅演示写法，请替换为约定的验收基线。

```bash
export OUT=/mnt/share/lzx/workspace/q38-accept-$(date +%Y%m%d-%H%M%S)
export MAMBA_CACHE_SIZE=128
bash benchmark/qwen38_npu_slo/run.sh --quantization mxfp4 \
    --accept 65536 16 400 \
    --accept 131072 8 180
```

- 只测指定场景。每个场景先清缓存并验证两个副本，再以指定并发连续执行三轮，每轮每请求输出 2048 tokens。预热不计入轮次。每轮同时发出 C 条请求，等待整批完成。无需 512 短测或并发搜索。
- 每一轮都要求 **Mean TPOT < 20 ms 且单卡输出吞吐 > 该场景基线**。以原始值严格比较，等于阈值也失败。P95 和三轮平均值仅供观察。
- 性能未达标时继续跑完三轮和后续场景。全部通过返回 0，任意场景不达标返回 1。请求异常或长度、缓存等数据校验失败会中止，此时不得将不完整结果作为验收通过。
- `acceptance.csv` 每轮一行，`tpot_ok` 和 `throughput_ok` 标明两项判定。`summary.csv` 每场景一行，包含 `status`、失败轮次 `failed_rounds`、最慢轮 `worst_wave_tpot_ms`、最低吞吐 `min_per_card_tok_s` 和三轮均值。各轮请求级 JSON 保留。
- 兼容 `--no-mtp`。不要与 `--lengths`、`--grid`、`--cap`、`--pilot`、`--confirm`、`--max-waves`、`--check-only` 或 `--accuracy` 混用。省略 `--accept` 保持原搜索流程。

## 选择测试范围

以下命令任选一条，每次运行使用新的 OUT。默认搜索上限为双卡总并发 96，每个副本最多 48 个运行中请求。Decode Graph 捕获 1、2、4、8、12、16、24、32、48。

```bash
# 快速检查两个副本和长前缀，仍然输出完整的 2048 tokens
OUT=/data/q38-check bash benchmark/qwen38_npu_slo/run.sh --lengths 16384 --grid 2

# 仅检查长输入和缓存，预热、探测各输出 1 token，不生成性能成绩
OUT=/data/q38-long-check bash benchmark/qwen38_npu_slo/run.sh --lengths 65536 131072 --check-only

# 固定总并发列表，适合在吞吐峰值附近加密测点
OUT=/data/q38-grid bash benchmark/qwen38_npu_slo/run.sh --lengths 2048 4096 --grid 32 48 64 80 88 96 --confirm 3

# 已经手工启动相同配置的独占服务时，仅运行客户端。它会清空该服务的缓存
python3 benchmark/qwen38_npu_slo/bench.py --url http://127.0.0.1:39761 --out /data/q38-client
```

## 精度评测（仅 MXFP4 + 三步 MTP）

使用原始 BF16 图文权重。传入 `--accuracy` 自动启用在线 MXFP4 和三步 MTP，Draft 保留 BF16。客户端评测前检查 `/server_info`，配置不匹配时退出。

复用仓库 [run_sgl_eval](../../python/sglang/test/sgl_eval_utils.py) 的加载、提示词、响应解析及判分流程。依赖版本与 [python/pyproject.toml](../../python/pyproject.toml) 一致。使用完整的 Qwen 图文权重和处理器文件。先按上文设置 MODEL、CARDS、WHEELS、MAMBA_CACHE_SIZE 和 PORT。

| 参数名 | 数据集 | 数据来源 |
|---|---|---|
| gpqa | GPQA Diamond | Idavidrein/gpqa 的 gpqa_diamond，需要已获授权的 HF 账户或本机缓存 |
| aime26 | AIME 2026 | sgl-eval 自带 30 道题 |
| mmmu_pro | MMMU-Pro 图文标准版，10 选项 | MMMU/MMMU_Pro 的 standard (10 options)，test |

在容器 Python 环境中检查依赖，缺失时建议用继承系统包的独立虚拟环境。原来的两个 NPU wheel 不包含精度评测依赖。未使用离线包时，首次运行需要能访问数据源，GPQA 如有访问限制请预先登录获授权的账户。

```bash
python3 -m venv --system-site-packages /tmp/q38-eval
source /tmp/q38-eval/bin/activate
python3 -m pip install 'sgl-eval==0.1.3'
export OUT=/mnt/share/lzx/workspace/q38-smoke-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh --accuracy --limit 1
# 重新设置输出目录后全量评测
export OUT=/mnt/share/lzx/workspace/q38-accuracy-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh --accuracy
```

### 定向复测 AIME 2026

保留上文设置的模型、卡号和依赖。使用 sgl-eval 内置 AIME 时可先 `unset DATASET_DIR`，无需联网。每次复测使用新输出目录。

```bash
export OUT=/mnt/share/lzx/workspace/q38-aime-retry-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh --accuracy --datasets aime26 \
    --max-tokens 131072 --threads 4 --temperature 0 --repetition-penalty 1.08 \
    --example-ids aime26-6 aime26-14 aime26-16 aime26-23
```

`--example-ids` 使用逐题预测文件中的原始 ID，一次指定一个数据集，不能与 `--limit` 同用。未知或重复 ID 在启动前报错。默认温度为 0，默认不覆盖服务端重复惩罚。定向复测结果只代表所选题目。删除整段 `--example-ids` 参数并换新 OUT 后重新全量评估。

### 使用离线数据包

将 `qwen38-datasets.tar.gz` 传到容器（无需提交到 Git）。需要 Python 3.12、`sgl-eval==0.1.3` 及其依赖，包括 PyArrow 和 Pillow。以下示例使用已安装好依赖的虚拟环境。首次部署建议用 `--check-data` 检查全量数据，无需启动 NPU 服务。

```bash
cd /mnt/share/lzx/workspace/sglang
source /tmp/q38-eval/bin/activate
tar -xzf ../qwen38-datasets.tar.gz -C ..
export DATASET_DIR=/mnt/share/lzx/workspace/qwen38-datasets
(cd "$DATASET_DIR" && sha256sum -c SHA256SUMS)
python3 benchmark/qwen38_npu_slo/accuracy.py --check-data
export MODEL=/mnt/share/weight/Qwen3.8-27B
export WHEELS=/mnt/share/lzx/workspace/qwen38-wheels
export CARDS=6,7 PORT=39762 MAMBA_CACHE_SIZE=128
export OUT=/mnt/share/lzx/workspace/q38-offline-$(date +%Y%m%d-%H%M%S)
bash benchmark/qwen38_npu_slo/run.sh --accuracy
```

目录中需有 SHA256SUMS、gpqa_diamond.csv（198 题）、aime26.jsonl（30 题）、mmmu0.parquet 和 mmmu1.parquet（共 1730 题，内嵌图片）。GPQA 使用评测包的种子 42 打乱选项，MMMU-Pro 按原题引用顺序加载图片。请勿公开上传测试样本或预测明细。

设置 `DATASET_DIR` 或传入 `--data-dir 路径` 后只读取本地数据，缺文件、校验失败或解码错误时中止。每次启动前校验选中数据文件的 SHA-256 并试读每集首题。只测子集时无需其他数据文件。未指定路径时仍使用 sgl-eval 默认加载器。

离线安装 Python 依赖时，可在相同架构和 Python 版本的联网环境用 `python3 -m pip download 'sgl-eval==0.1.3' -d /data/eval-wheels` 准备依赖，离线用 `python3 -m pip install --no-index --find-links /data/eval-wheels 'sgl-eval==0.1.3'`。

- 默认按表中顺序全量评测，单次生成，温度 0，开启思考，服务使用 qwen3 推理解析器。可追加 `--datasets gpqa aime26` 选择子集，`--threads 4` 控制并行数，`--max-tokens 32768` 控制单题输出上限，`--limit 2` 限制每集题数。小样本只用于检查流程。精度模式不使用吞吐搜索参数。
- 每个数据集结束后更新 `$OUT/accuracy.csv`。accuracy、invalid_rate、truncated_rate 取值 0～1，分别为得分、答案无法提取比例和达到输出上限的比例。检查实际题数和截断率，必要时增加输出上限重测。每个数据集有独立的 metrics.json 和预测明细。请求错误或评测中断会返回非零退出码，保留已完成的数据。没有设置模型达标阈值。
- 复用已启动的图文服务时，在仓库根目录执行 `PYTHONPATH="$PWD/python:$PYTHONPATH" python3 benchmark/qwen38_npu_slo/accuracy.py --url http://127.0.0.1:39762 --model Qwen3.8-27B --out /tmp/q38-results --datasets mmmu_pro`，模型名须与服务一致。

## 吞吐测试专用：关闭 MTP 做对照

保留相同的环境变量，换一个新输出目录。默认开启三步 MTP。`--no-mtp` 同时关闭服务端推测解码和客户端对 MTP 数据的要求。单独运行 `bench.py` 测无 MTP 服务时也要传此参数。关闭后接受长度在 JSON 中为 `null`，在 CSV 中留空。

```bash
export OUT="$PWD/../qwen38-no-mtp-$(date +%Y%m%d-%H%M%S)"
bash benchmark/qwen38_npu_slo/run.sh --no-mtp
```

## 负载和验收

每个输入长度默认最多 10 组，进入下一个长度时重新计数。每轮并发请求算一组，包含短测、正式测试和复测，不包含预热。用 `bash benchmark/qwen38_npu_slo/run.sh --max-waves 8` 调整上限。`--cap` 仍控制并发数。日志显示当前组数，汇总中的 `waves` 和 `max_waves` 分别记录实际组数和上限。

短测最多占总组数的三分之一，优先为正式复测留出名额。预算不足时可能错过更优并发，未完成规定复测的点不会判为通过。`--max-waves` 至少等于 `--confirm`，指定 `--grid` 时还需能覆盖所有不同并发的首轮和一个点的复测。

| 输入 tokens | 预期命中 tokens | 命中率 |
|---:|---:|---:|
| 2048 | 0 | 0% |
| 4096 | 0 | 0% |
| 16384 | 14720 | 89.84% |
| 65536 | 59008 | 90.04% |
| 131072 | 118016 | 90.04% |

- 使用固定随机种子和范围 [1000, 5096) 的 token ID，结果受输入分布影响。长输入按 128 tokens 分页取整。每种长度清空缓存，两个副本分别预热并验证，正式请求显式轮流指定 DP rank。每轮同时发出 C 条请求，等待整轮完成。这里只统计一批请求的端到端吞吐。
- 默认用 512 tokens 的短输出估计并发范围，用 `--pilot 2048` 可跳过短测。正式测试固定输出 2048。自动搜索按倍数扩缩再二分，补测较低并发。可用 `--cap` 限制总并发。若 TPOT 随并发不单调，使用 `--grid` 补测。结果仅代表已测点。
- 单请求 TPOT 为首 token 到末 token 的时间除以 2047。每轮取请求均值，严格小于 20 ms 才合格。每轮单卡吞吐为总输出 token 数除以整轮墙钟耗时，再除以 2。MTP 接受长度取各请求 `spec_accept_length` 的算术平均。
- 优先复测初测达标的两档高吞吐点，另确认最高达标并发。默认至少两轮，每轮都要达标。最高平均单卡吞吐点为最终结果。平均 TPOT 达标不保证每一条请求达标。输入输出、缓存、首个流式事件或 MTP 校验失败会中止，保留已完成的原始记录。

## 结果文件

- `summary.csv` 每个长度一行。看 `best_c`、`per_card_tok_s`、`tpot_ms`、`worst_wave_tpot_ms`、`accept_length`。另列 `max_confirmed_c` 和对应的 `tok_s_per_card_at_max_c`。没有复测达标点时标为 `NO_CONFIRMED_POINT`。
- `*-c*-o2048-r*.json` 保存各正式轮次、请求级 TTFT、TPOT、MTP 验证次数、接受长度和缓存命中量。短测文件按实际输出长度区分，不进入汇总。
- `environment.log`、`server.log`、`bench.log` 和 `model.json` 用于复现和排查。
