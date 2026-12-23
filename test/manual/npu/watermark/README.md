# Ascend NPU 文本水印端到端测试

## 测试目的

六项独立用例，每条命令分别执行。前四项验证 `--enable-watermark`、`--watermark-algorithm` 和 `--watermark-config`。第五项使用仓库 GSM8K 精度测试，第六项比较贪心输出。

| 编号 | 场景 | 入口 | 主要判据 |
|---|---|---|---|
| 01 | 普通推理 | `CASE=normal` | 服务端默认配置生效、请求换钥、请求关闭 |
| 02 | 投机推理 | `CASE=spec` | 01 加 EAGLE3 验证次数和接受草稿数 |
| 03 | PD 分离 | `CASE=pd` | 01 加真实 1P1D 传输和首 Token 对齐 |
| 04 | PD 分离与投机推理同时开启 | `CASE=pdspec` | 同一请求同时满足 02 和 03 |
| 05 | GSM8K 精度 | `test_qwen3_8b_gsm8k_watermark.py` | 结果达到外部精度阈值并对比相同配置的历史成绩 |
| 06 | Greedy 一致性 | `CASE=greedy` | 各组逐题 Token 序列和停止原因与无水印服务完全一致 |

## 测试原理

- 01–04 每种算法独立启动服务。Qwen3 关闭思考模式，固定输入，正温度并发发送请求。默认组不传请求级水印配置，关闭组传 `enabled=false`，Gumbel 另传密钥 B。用实际输出 Token 和仓库检测器独立评分。
- 02、04 检查 `spec_verify_ct > 0` 且 `0 < spec_num_correct_drafts <= spec_num_proposed_drafts`。03、04 为每个请求分配独立 bootstrap room，向 P 和 D 并发发送相同输入及水印配置，P 生成 1 个 Token，D 返回完整序列。校验 P 的输出等于 D 的首 Token。
- 05 使用 `GSM8KAscendMixin` 自行起停服务、发送补全请求并计算精度。当前 mixin 使用温度 0，验证开启水印服务后的答题精度，无法代表正温度水印检出率或精度。
- 06 先启动完全不带水印参数的基线服务，再分别启动水印服务。按相同题号和固定批次提交 `/v1/completions`，请求级关闭和开启各跑一次。每组前清缓存，温度 0。比较完整 Token ID 和停止原因，文本长度相等不足以判定通过。

## 前置依赖

Linux、Bash、setsid、curl、Git、Python 3、requests、transformers 和已安装 NPU 依赖的 SGLang，确保 `sglang serve` 可用。参考环境为 Ascend A3、CANN 9.2.0、torch 与 torch_npu 2.13.0，SGLang watermark 提交 `6bd695b569`。使用原始 Qwen3-8B 权重。02、04 需匹配的 Qwen3-8B_eagle3，03、04 需 memfabric_hybrid 和支持 SDMA 的两张卡。其余用例使用首卡。05 依赖仓库评测器的 GSM8K 缓存或下载权限，06 使用本地 GSM8K train.jsonl 和 test.jsonl。

## 环境变量

功能及 Greedy 脚本只需修改 `env.sh`，也可从调用环境覆盖。先核对模型路径、卡号、空闲端口和 CANN 路径。只使用测试密钥，输出目录会保存配置信息及模型输出。

| 变量 | 默认值或示例 | 含义 | 必填 |
|---|---|---|---|
| `CASE` | `normal` | normal、spec、pd、pdspec 或 greedy | 否 |
| `ALGORITHMS` | `gumbel synthid` | 按顺序测试，空格分隔 | 否 |
| `SGLANG_ROOT` | 自动定位仓库 | 仓库根目录 | 否 |
| `CODE_REVISION` | 自动读取 HEAD | Git 提交，导出源码时手动指定 | 否 |
| `MODEL_PATH` | `/mnt/paas/weights/Qwen3-8B` | 主模型 | 否 |
| `DRAFT_PATH` | `/mnt/paas/weights/Qwen3-8B_eagle3` | EAGLE3 草稿模型 | 否 |
| `DATA_DIR` | `/home/lzx/dataset/gsm8k` | Greedy 的 train.jsonl 和 test.jsonl | 否 |
| `CANN_ENV` | `/usr/local/Ascend/ascend-toolkit/latest/set_env.sh` | Ascend 环境脚本 | 否 |
| `NPU_DEVICES` | `14,15` | 可用物理卡，单机 TP1，PD 需要两张不同的卡 | 否 |
| `HOST` | `127.0.0.1` | 监听和请求地址 | 否 |
| `PORT` | `41900` | 起始端口，每组递增 100，D 偏移 20 | 否 |
| `STARTUP_TIMEOUT` | `600` | 启动超时秒数 | 否 |
| `REQUEST_TIMEOUT` | `300` | 请求超时秒数 | 否 |
| `STOP_TIMEOUT` | `30` | 等待服务退出秒数 | 否 |
| `MEM_FRACTION` | `0.52` | 静态显存比例 | 否 |
| `MAX_TOKENS` | `1024` | 水印检测长度 | 否 |
| `PROMPT` | `Write a long, varied field guide to urban trees. Include many species, observations, and practical examples.` | 水印检测输入 | 否 |
| `TEMPERATURE` | `1.0` | 功能测试采样温度 | 否 |
| `TOP_P` | `0.95` | 核采样概率 | 否 |
| `TOP_K` | `20` | 采样候选数 | 否 |
| `SEED` | `1234` | 服务端种子 | 否 |
| `SPEC_STEPS` | `3` | 投机步数，草稿长度为步数加一 | 否 |
| `KEY_A` | `0123456789abcdef` | Gumbel 测试密钥 A | 否 |
| `KEY_B` | `fedcba9876543210` | 请求覆盖测试密钥 B | 否 |
| `WINDOW` | `3` | Gumbel 上下文窗口 | 否 |
| `SYNTH_KEYS` | `30` | SynthID 密钥使用 1 到该值 | 否 |
| `NGRAM_LEN` | `3` | SynthID ngram 长度 | 否 |
| `CANDIDATES` | `128` | SynthID 候选数 | 否 |
| `HISTORY` | `64` | SynthID 历史容量 | 否 |
| `GREEDY_COUNT` | `16` | 一致性题数 | 否 |
| `BATCH_SIZE` | `8` | 一致性固定批大小 | 否 |
| `GREEDY_SHOTS` | `8` | 一致性示例数 | 否 |
| `GREEDY_TOKENS` | `512` | 贪心生成上限 | 否 |
| `OMP_NUM_THREADS` | `4` | CPU 线程 | 否 |
| `HCCL_BUFFSIZE` | `768` | 通信缓冲区 | 否 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:False` | NPU 显存分配 | 否 |
| `SGLANG_HOST_IP` | `$HOST` | PD 本机地址 | 否 |
| `ASCEND_MF_TRANSFER_PROTOCOL` | `sdma` | Ascend 传输协议 | 否 |
| `GSM8K_MODEL_PATH` | `$MODEL_PATH` | GSM8K 模型 | 否 |
| `GSM8K_NUM_QUESTIONS` | `200` | 精度抽样规模 | 否 |
| `GSM8K_NUM_SHOTS` | `8` | 精度示例数 | 否 |
| `GSM8K_ACCURACY` | 未设置 | 精度门槛，仅精度用例必填 | 仅精度用例 |
| `GSM8K_ALGORITHM` | `gumbel` | 精度用例单个算法 | 否 |
| `GSM8K_CONFIG` | 未设置 | 精度配置文件，05 入口未指定时自动生成 | 否 |
| `PYTHONPATH` | 自动 | 源码 python 目录加已有依赖 | 否 |
| `ASCEND_RT_VISIBLE_DEVICES` | 自动 | P 或单服务取首卡，D 取第二张 | 否 |
| `ASCEND_MF_STORE_URL` | 自动 | 本组起始端口加 50 | 否 |

## 执行命令

从本目录运行。每条命令使用新的输出目录。01–04、06 自动管理服务，默认依次跑两个算法。可在命令前指定 `ALGORITHMS=synthid` 或 `ALGORITHMS=gumbel`。PD 每组还使用偏移 2、10、20、22、30、50 的端口。

```bash
bash 01_normal.sh results/01-normal
bash 02_spec.sh results/02-spec
bash 03_pd.sh results/03-pd
bash 04_pdspec.sh results/04-pdspec
bash 06_greedy.sh results/06-greedy
```

上述五个入口分别选择 CASE，再调用同一个 `bash run_test.sh <output_dir>`。也可直接用 `CASE=spec bash run_test.sh results/spec`。

### 05 GSM8K 精度验证

先在 `env.sh` 填写 `GSM8K_ACCURACY`，取同模型、同服务参数、同题数、同 few-shot 历史实测精度略低的值，禁止使用其他采样设置的结果。精度用例可独立生成配置，不需要运行 01。两个算法分别执行，门槛分别核对。以下命令在本目录运行。

```bash
GSM8K_ALGORITHM=gumbel bash 05_gsm8k.sh results/05-gumbel
GSM8K_ALGORITHM=synthid bash 05_gsm8k.sh results/05-synthid
```

入口调用 `python3 -m unittest -v sglang.test.ascend.e2e.test_qwen3_8b_gsm8k_watermark`，配置来自 env.sh。单独指定 GSM8K_CONFIG 时直接读取该文件。未指定则在输出目录生成两个测试配置。

默认抽样 200 题。全量设置 `GSM8K_NUM_QUESTIONS=1319 GSM8K_NUM_SHOTS=0`，因为当前评测器从测试集中扣除示例。全量另取同样 0-shot 的历史阈值。需要对照时临时去掉测试类中 `+ FEATURE_ARGS`，其余配置不变。PR 流水线可能仅执行 smoke，请在普通环境核对实际评分。

## 服务启动命令

下面复现 01 默认组。手动复现时先准备配置，切换场景用 `CASE`，切换算法用第一个位置参数。PD 需要两个终端，分别设置 `ROLE=prefill` 与 `ROLE=decode`，同组使用相同 PORT 和配置。05 由 mixin 自行启动。实际入口请优先使用上面的自动命令。

```bash
mkdir -p results/manual
(source ./env.sh; python3 run_case.py "$PWD/results/manual" prepare)
set -- gumbel "$PWD/results/manual"
ROLE=single
HERE=$PWD
source "$HERE/env.sh"
algorithm=${1:?algorithm}
out=${2:?output}
port=$PORT
args=()
if [[ $algorithm != base ]]; then
    args+=(--enable-watermark --watermark-algorithm "$algorithm" --watermark-config "$out/$algorithm.json")
fi
if [[ $CASE == spec || $CASE == pdspec ]]; then
    args+=(--speculative-algorithm EAGLE3 --speculative-draft-model-path "$DRAFT_PATH"
           --speculative-num-steps "$SPEC_STEPS" --speculative-eagle-topk 1
           --speculative-num-draft-tokens "$((SPEC_STEPS + 1))")
fi
if [[ $CASE == pd || $CASE == pdspec ]]; then
    if [[ $ROLE == decode ]]; then port=$((PORT + 20)); fi
    args+=(--disaggregation-mode "$ROLE" --disaggregation-transfer-backend ascend
           --dist-init-addr "$HOST:$((port + 10))" --disaggregation-bootstrap-port "$((port + 2))")
fi
if [[ $CASE == greedy ]]; then
    args+=(--context-length 4096 --max-running-requests "$BATCH_SIZE")
else
    args+=(--context-length 2048 --max-running-requests 4 --max-total-tokens 8192
           --chunked-prefill-size 2048 --disable-radix-cache)
fi
sglang serve \
    --model-path "$MODEL_PATH" --host "$HOST" --port "$port" \
    --device npu --attention-backend ascend --sampling-backend pytorch \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --mem-fraction-static "$MEM_FRACTION" --skip-server-warmup --random-seed "$SEED" \
    "${args[@]}" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
wait "$pid"
```

## 输出物与判定

- 01–04、06 退出码 0 表示通过。每个输出目录包含 `env.log`、`plan.log`、`<组>-single.log` 或 `<组>-prefill.log`、`<组>-decode.log`，以及 `<组>-eval.log`、`report.log` 和 `report.md`。失败或中断时查看已生成的日志和报告。组名为 gumbel、synthid 或 Greedy 基线 base。
- `gumbel.json` 和 `synthid.json` 保存服务端测试配置。原始响应或贪心序列在 `<组>-<on|off|keyB>.json` 和 `base-base.json`，判定记录在 `<组>-results.json`。报告按已有判定汇总。失败阶段未执行的步骤没有对应输出。
- 前四项要求返回完整指定长度。Gumbel 至少 100 个不同上下文，正确密钥 z ≥ 5，且比错误密钥高至少 4，关闭时两把密钥均满足 |z| < 5。SynthID 开启时 z > 4，关闭时 |z| < 4。还需满足表中的场景条件。
- 05 环境、自动配置和测试日志分别为 `env.log`、`plan.log`（使用外部配置时省略）、`unittest.log`。记录版本、机型、权重、算法、题数、示例数、阈值、实测精度及对照差值。除 unittest 通过外，200 题抽样下降超过 2 个百分点或全量下降超过 0.5 个百分点时视为回归，保留日志及评测器提供的错误样本。抽样不可代替全量。
- 06 报告逐题列出基线和实验组长度、停止原因与序列一致性，任何一题不一致即失败。

## 已知限制

仅覆盖单机 TP1，关闭两种 Graph。PD 直连，不经过路由。每种功能条件仅生成一个样本，短输出可能无法检出，建议保留 1024 Token。未覆盖压力、性能及长期稳定性。GSM8K 与 Greedy 不能替代正温度检测。
