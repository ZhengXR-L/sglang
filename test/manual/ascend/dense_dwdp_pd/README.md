# Kimi-K3 单机 Ascend PD 分离测试

## 测试目的

验证仅 Prefill 端启用 `--dense-dwdp-size 2` 时，Decode 端能接收状态、续写，并与关闭 DWDP 的对照组逐 token 一致。默认逻辑设备 12、13 做 P，14、15 做 D。

## 测试原理

直接并行请求两个服务的 `/generate`，使用相同的 bootstrap 地址、端口和唯一 room。P 请求一个 token，D 请求完整序列，走 Ascend MemFabric SDMA。输入为从 101 开始、周期 80 的 token ID，默认长度 32、128、512。温度为零，忽略 EOS。每个长度按分组大小重复，改变 room 让 P 的各个 DP rank 都接收该输入。

检查两端 server_args 和 P 的分组日志。Kimi-K3 在 latent projections 组中同时注册 routed expert 的上下投影和 router gate，日志只显示组名。

## 前置依赖

- 单机 4 个空闲 Ascend A3 逻辑设备，已验证 CANN 9.2、memfabric_hybrid 1.5.0.dev20261124、DeepEP、torch_npu、requests 和 sglang CLI。
- 当前分支源码部署到 ROOT/python，额外依赖放 ROOT/deps。默认按提交 3ccea54f06 的日志格式检查。
- 已准备 Kimi-K3 五层 ModelSlim 减层模型、BF16 覆盖权重和 k3_dwdp_overlay 包。包依赖的原始 W4A8 权重需可读。只使用本地可信模型。

## 环境变量

默认值集中在 env.sh。运行前核对标注需修改的路径与版本，其他设置按需覆盖。

|变量|默认值或示例|用途|必填|
|---|---|---|---|
|ROOT|dwdp-3ccea54f06 部署目录|源码及依赖|核对|
|REVISION|3ccea54f06|报告中的部署版本|核对|
|MODEL_PATH|Kimi-K3-5layers-W4A8-BF16-DWDP|模型和覆盖包|核对|
|CANN_ENV|cann/set_env.sh|CANN 初始化|核对|
|NPU_DEVICES|12,13,14,15|按顺序对半分配，推导 TP、EP、Attention DP|核对|
|HOST|127.0.0.1|单机服务地址|否|
|BASE_PORT|32100|P、D 端口分别偏移 0、20，bootstrap 和分布式初始化再偏移 2、10|否|
|TIMEOUT|900|服务启动及每个请求超时秒数|否|
|LENGTHS|32,128,512|输入长度列表|否|
|NEW_TOKENS|8|D 输出长度，至少 2|否|
|P_DWDP|1|设为 0 运行对照组|否|
|BASELINE|空|对照组 results.jsonl 路径|跨组比较时需要|
|ASCEND_MF_STORE_URL|tcp://127.0.0.1:32150|默认 BASE_PORT 加 50|否|
|ASCEND_MF_TRANSFER_PROTOCOL|sdma|传输协议|否|
|HCCL_BUFFSIZE|768|DeepEP 通信缓冲区 MB|否|
|OMP_NUM_THREADS|4|CPU 线程数|否|
|SGLANG_ENABLE_FAST_INPUT_LOGPROBS|0|关闭快速输入 logprob 路径|否|
|PYTORCH_NPU_ALLOC_CONF|expandable_segments:True|NPU 分配器|否|
|SGLANG_EXTERNAL_MODEL_PACKAGE|k3_dwdp_overlay|减层模型加载包|否|
|PYTHONDONTWRITEBYTECODE|1|避免写入 pyc|自动|
|PYTHONPATH|模型、deps、python、原路径|模块搜索路径|自动|
|ASCEND_RT_VISIBLE_DEVICES|12,13 或 14,15|各进程可见设备|自动|

## 执行命令

在本目录执行。输出使用新目录或空目录，先确认卡和端口空闲。

```bash
P_DWDP=0 bash run_test.sh baseline &&
BASELINE="$PWD/baseline/results.jsonl" bash run_test.sh verified
```

只做一次启用 DWDP 的冒烟测试可执行 `bash run_test.sh smoke`。

## 服务启动命令

入口自动启动两端。手动启动时分别在两个 Bash 终端进入本目录，P 执行 `set -- prefill`，D 执行 `set -- decode`，随后各自执行下列命令。

```bash
set -euo pipefail
source ./env.sh
extra=()
case "$1" in
    prefill) offset=0; if ((P_DWDP)); then extra=(--dense-dwdp-size "$size"); fi ;;
    decode) offset=20 ;;
    *) exit 2 ;;
esac
port=$((BASE_PORT + offset))
echo "$1 devices=$ASCEND_RT_VISIBLE_DEVICES ${extra[*]}"
sglang serve --model-path "$MODEL_PATH" --quantization modelslim \
    --trust-remote-code --device npu --attention-backend ascend \
    --host "$HOST" --port "$port" --dist-init-addr "$HOST:$((port+10))" \
    --disaggregation-bootstrap-port "$((port+2))" --disaggregation-mode "$1" \
    --disaggregation-transfer-backend ascend --tp "$size" --ep "$size" \
    --moe-a2a-backend deepep --deepep-mode normal --moe-dense-tp-size 1 \
    --attn-dp-size "$size" --context-length 2048 --max-running-requests 4 \
    --max-total-tokens 8192 --chunked-prefill-size 2048 --mem-fraction-static 0.88 \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache \
    --skip-server-warmup --random-seed 1234 "${extra[@]}" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' TERM INT
wait "$pid"
```

## 输出物与判定

每个输出目录包含 prefill.log、decode.log、eval.log、results.jsonl 和 report.md。启动或请求失败时可能没有结果文件，检查对应日志。入口退出时回收本轮服务并打印文件路径。

通过要求两端角色、传输后端、DWDP 参数正确，启用时 P 每个 rank 均报告四类权重切分。请求均按长度结束，D 的输出长度正确且首 token 与 P 一致，P 路由符合 room 取模规则，两端均覆盖全部 DP rank。指定基线时逐 token 比对，否则只检查同长度重复输出的一致性。任一检查失败返回非零。

## 已知限制

只测单机、串行样本和固定输入模式，绕过独立路由器。关闭图和 radix cache。结果不代表完整模型精度、吞吐或显存收益。基线按输入长度索引，请保持两轮模型、脚本、长度列表和生成参数相同。
