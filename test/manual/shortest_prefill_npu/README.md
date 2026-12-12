# NPU shortest-prefill-first 测试

## 测试目的

验证 Ascend NPU 服务能够应用 shortest-prefill-first 的负载分界和动态 prefill 预算，并检查首个 prefill batch 实际处理的 token 数。

## 测试原理

`C` 是每个 attention DP rank 生效的 chunked prefill 大小，`B` 是该 rank 等待请求的未缓存 token 数，加上正在分块的请求尚未 prefill 的 token 数。HiCache 已确认的存储命中也会从 backlog 扣除。

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--shortest-prefill-boundary-halving-chunks`（`H`） | 开启负载自适应。超过起点后，`B` 每增加 `H × C`，分界减半 | `0`，关闭负载自适应 |
| `--shortest-prefill-boundary-decay-start-chunks`（`S`） | 在 `B ≤ S × C` 时维持分界 `C`。设为 `0` 时，从正 backlog 开始衰减 | `2 × H` |
| `--shortest-prefill-budget-min-ratio`（`R`） | 空 backlog 的预算基数为 `R × C`。取值 `[0, 1]`，`0` 关闭动态预算，`1` 从一开始就达到解除上限的条件 | `1/8` |
| `--shortest-prefill-budget-doubling-chunks`（`D`） | 动态预算开启时，`B` 每增加 `D × C`，预算翻倍。必须大于零 | `H` |

分界为 `C × 2^(-max(0, B / C - S) / H)`。未缓存工作量低于分界的请求优先按工作量升序排列，可以在满足准入条件时加入正在继续 prefill 的 batch。等于或超过分界的请求在后一组按到达顺序排列，并且不能加入正在继续 prefill 的 batch。同前缀请求仍受批内前缀去重规则影响。

原始预算为 `R × C × 2^(B / (D × C))`。达到 `C` 时撤销额外限制。生效时按 page size 和切块对齐的最小公倍数向下取整，最低保留一个对齐单位。调度器在构造 `PrefillAdder` 前将该预算用于限制当轮 chunk 和总 prefill token；最终能接纳多少 token 还受其他准入条件限制。

当前代码支持满足前置条件的 NPU 路径。NPU 后端设置 attention backend 和 page size 等默认值，共用的 `Scheduler` 负责排序及施加预算。启用 `H` 要求使用 `--schedule-policy shortest-prefill-first`、前缀缓存和有效的 chunked prefill，且与非零 aging、`--dllm-algorithm` 不兼容。启用该模式时，`bidir_prefix_len` 请求会被拒绝。`S/R/D` 只在 `H > 0` 时可显式配置，关闭预算时须省略 `D`。所有显式值必须有限且非负。

每个用例重启服务并跳过 warmup，通过 `/generate` 发送一个长度确定的冷请求。首轮 `B` 等于 prompt token 数。读取首条策略日志中的边界和 backlog，读取 `Prefill batch` 的 `#new-token` 判断预算是否真正改变了 NPU 执行的切块。

## 前置依赖

- Linux Ascend 910B 或其他已能运行所选模型的 Ascend NPU。建议使用一张空闲卡和 BF16 Qwen2.5-7B-Instruct 本地权重。
- 含本特性的 SGLang checkout。分析基于 `12a4308443`。使用与该 checkout 和硬件匹配的 Ascend 容器或安装环境，其中含 CANN、`torch_npu` 和 `sgl_kernel_npu`。在 `env.sh` 配置实际 CANN 初始化脚本。
- `sglang`、Python 3、Bash、`curl`、`setsid` 和 Git。用例自行构造 token IDs。

## 环境变量

| 变量 | 示例值 | 含义 | 是否必填 |
| --- | --- | --- | --- |
| `MODEL_PATH` | `/models/Qwen2.5-7B-Instruct` | 本地模型目录 | 是 |
| `SGLANG_ROOT` | 当前 checkout 根目录 | 源码位置和版本记录 | 自动推导 |
| `KERNEL_PYTHON_PATH` | `/path/to/sgl-kernel-npu/python` | 本地 NPU kernel 包的导入路径 | 仅在未安装包时填写 |
| `ASCEND_ENV_SH` | `/usr/local/Ascend/ascend-toolkit/set_env.sh` | CANN 初始化文件 | 默认路径存在时可省略 |
| `NPU_DEVICES` | `0` | 逗号分隔的物理卡 ID | 否 |
| `PORT` | `30000` | 本机空闲服务端口 | 否 |
| `STARTUP_TIMEOUT` | `600` | 每次启动的健康检查超时，单位秒 | 否 |
| `REQUEST_TIMEOUT` | `120` | HTTP 请求超时，单位秒 | 否 |
| `TOKEN_ID` | `100` | 用于构造 prompt 的普通 token ID | 否 |
| `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` | `0` | 保持为 `0`，使健康探针不消耗首轮调度 | 否 |
| `ASCEND_USE_FIA` | `1` | 使用 Ascend FIA attention 路径。A5 的 `arch35` 若缺少默认 `flash_attention_qlens` 实现，需要开启 | 视后端而定 |
| `ASCEND_RT_VISIBLE_DEVICES` | `0` | 由 `NPU_DEVICES` 派生 | 自动推导 |
| `TP_SIZE` | `1` | 可见卡数量 | 自动推导 |
| `PYTHONPATH` | checkout 的 `python` 目录 | 优先加载被测源码及可选本地 kernel 包 | 自动派生 |

## 执行命令

从 SGLang checkout 根目录执行：

```bash
bash test/manual/shortest_prefill_npu/run_test.sh ./shortest_prefill_npu_results
```

已安装本仓库测试依赖的环境可以额外执行已有单测，验证多请求排序、后续 chunk 拼批以及非法参数拒绝：

```bash
python3 -m pytest -q test/registered/unit/managers/test_schedule_policy.py::TestShortestPrefillLoadScaling test/registered/unit/server_args/test_server_args.py::TestShortestPrefillLoadScalingArgs
```

## 服务启动命令

进入本目录后运行。示例为 `ratio_025_double_2`，切换 `set --` 的参数即可单独启动其他用例。

```bash
HERE=$(pwd)
source "$HERE/env.sh"
set -- --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-budget-min-ratio 0.25 --shortest-prefill-budget-doubling-chunks 2
sglang serve \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 --port "$PORT" \
  --device npu --attention-backend ascend --tp-size "$TP_SIZE" \
  --schedule-policy shortest-prefill-first \
  --chunked-prefill-size 1024 --page-size 128 \
  --skip-server-warmup --disable-overlap-schedule --log-level info \
  "$@"
```

## 输出物与判定

测试要求 `/server_info` 回报 NPU 和指定配置，每次生成恰好一个 token，策略日志和首批 token 数符合预期，且各 prefill batch 的新 token 总数等于 prompt 长度。以下为预期值。

| 用例 | Prompt | H | S | R | D | 首轮分界 | 首批 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 2048 | 0 | — | — | — | — | 1024 |
| defaults_low | 512 | 1 | 默认 | 默认 | 默认 | 1024 | 128 |
| defaults_full | 3072 | 1 | 默认 | 默认 | 默认 | 512 | 1024 |
| halving_1 | 2048 | 1 | 0 | 0 | — | 256 | 1024 |
| halving_2 | 2048 | 2 | 0 | 0 | — | 512 | 1024 |
| decay_start_2 | 2048 | 1 | 2 | 0 | — | 1024 | 1024 |
| ratio_025_double_1 | 1024 | 1 | 默认 | 0.25 | 1 | 1024 | 512 |
| ratio_0125_double_1 | 1024 | 1 | 默认 | 0.125 | 1 | 1024 | 256 |
| ratio_025_double_2 | 1024 | 1 | 默认 | 0.25 | 2 | 1024 | 256 |

输出包括 `<用例>/server.log`、评测日志 `eval.log`、逐例记录 `results.jsonl`、报告 `report.md` 和报告生成日志 `report.log`。任一用例失败时停止测试、关闭服务并生成报告。入口退出码为零表示全部通过。

## 已知限制

- NPU 用例覆盖单 attention DP rank、标准文本模型和单条冷请求。并发顺序、已有缓存命中和继续 chunk 的拼批逻辑由上述调度单测覆盖。
- 用例依赖当前版本的策略日志和 batch 日志格式，并固定 `C=1024`、page size 为 128。使用带额外切块对齐的模型或不同 page size 时，需要重新计算预期值。

## GSM8K 200 题精度回归

在仓库根目录运行。先初始化 CANN、选择一张空闲卡，并设置 `GSM8K_MODEL_PATH`、`GSM8K_DATA_PATH` 和 `GSM8K_ACCURACY`。阈值按同一环境、模型、题目和服务配置下关闭四个负载自适应参数的基线实测值减 0.02。A5 使用 FIA 时，两组均设置 `ASCEND_USE_FIA=1`。

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest -v sglang.test.ascend.e2e.test_qwen3_gsm8k_shortest_prefill
```

用例默认使用 200 题、5-shot、temperature 0、每题最多生成 512 token。四个参数显式取 `H=1`、`S=2`、`R=0.125`、`D=1`。基线保持 `shortest-prefill-first`，执行前将同一测试类的 `other_args` 设置为文件中的 `BASE_ARGS`，以隔离这四个参数的影响。评分器输出逐题 HTML 和 JSON 指标文件，路径见评测日志。
