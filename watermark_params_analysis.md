# SGLang 文本水印参数深度分析：`--enable-watermark` / `--watermark-algorithm` / `--watermark-config`

> 分析基线：本地仓库工作区（HEAD `6bd695b569`）。三个参数属于 **ServerArgs 执行期特性组**（`arg_groups/fields/exec_.py`），作用是为生成文本注入**密钥可控的统计水印**（keyed watermarking），并提供请求级开关、算法选择与服务端策略配置。支持两种算法：
> - **gumbel**：Aaronson-Gumbel 键控采样（Gumbel-Max 等价选择）
> - **synthid**：SynthID Text 多层 Tournament 概率重加权（Google DeepMind 方案的复现）

---

## 1. 参数总览与关系

| 参数 | 类型 | 默认值 | 角色 |
| --- | --- | --- | --- |
| `--enable-watermark` | bool | `False` | **总开关**。分配水印引擎与设备状态，允许请求携带水印配置 |
| `--watermark-algorithm` | str | `"gumbel"` | **算法选择**。决定适配器分发、配置字段白名单与内核路径 |
| `--watermark-config` | Optional[str] | `None` | **策略载体**。JSON 文件路径或内联 JSON（以 `{` 开头），承载 key、双 key、上下文窗口、门控概率、默认开启/强制开启等全部策略字段 |

三者关系（定义见 [exec_.py:91-158](python/sglang/srt/arg_groups/fields/exec_.py#L91-L158)）：

```mermaid
flowchart LR
    A["--enable-watermark\n(总开关)"] --> B["--watermark-algorithm\n(gumbel | synthid)"]
    A --> C["--watermark-config\n(JSON 策略)"]
    B -->|"字段白名单校验"| C
    C -->|"handle_watermark_config 解析声明"| D["watermark_key / watermark_key_b /\nwatermark_context_window / watermark_mixing_probability /\nwatermark_max_probability / watermark_default_enabled /\nwatermark_enforce_all / watermark_keys / watermark_ngram_len /\nwatermark_num_candidates / watermark_context_history_size /\nwatermark_skip_first_ngram_calls"]
    D --> E["watermark_* 派生 ServerArgs 字段\n(no_cli=True, resolvable=True)"]
    A --> F["ModelRunner.maybe_init_watermark\n→ make_watermark_engine"]
    B --> F
```

`watermark_*` 后缀的 12 个字段**不是 CLI 参数**（`no_cli=True`），它们只能由 `--watermark-config` 解析后通过 `declare_resolution` 派生写入（[serving_hook.py:38-51](python/sglang/srt/arg_groups/serving_hook.py#L38-L51)）。直接把另一算法的字段当命令行参数传入会被启动校验拒绝。

---

## 2. 整体代码调用时序图

### 2.1 启动阶段（参数解析 → 校验 → 引擎创建）

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI / ServerArgs
    participant SH as serving_hook
    participant CFG as watermarking/config.py
    participant VH as validation_hook
    participant ADP as adapter (gumbel/synthid)
    participant MR as ModelRunner
    participant RT as watermarking/runtime.py
    participant ENG as WatermarkEngine + State

    CLI->>SH: handle_watermark_config(server_args)
    SH->>CFG: load_watermark_config(path|inline, algorithm)
    CFG->>CFG: 读文件(≤4096B) / JSON 解析 / 字段白名单 / key 十六进制校验 / context_window 1..64
    CFG-->>SH: WatermarkServerConfig
    SH->>CLI: declare_resolution → 派生 watermark_* 字段
    CLI->>VH: check_watermark_server_args(server_args)
    VH->>VH: 约束矩阵（见 §4.2）
    VH->>ADP: check_watermark_algorithm_args(cfg)
    ADP->>ADP: gumbel: 禁 rejection sampling<br/>synthid: 必须 keys、CUDA/NPU、EAGLE topk=1、阈值=1、draft_tokens≤8
    CLI->>CLI: _launch_command = redact_watermark_command_line(...)（密钥脱敏落盘）
    Note over MR: 每个 TP rank 启动
    MR->>RT: make_watermark_engine(max_num_reqs, max_contexts_per_req, vocab_size, device)
    RT->>RT: features.enable_watermark? False→None（引擎与全部状态不创建）
    RT->>ADP: _ADAPTERS[watermark_algorithm].make_engine(...)
    ADP->>ENG: 分配设备状态（gumbel: 每槽 token 环+context-hash 历史<br/>synthid: 每槽 ngram 上下文+hash 环）
    MR->>MR: self.watermark = engine；init_sampling_pipeline 注入 SamplingPipeline
    Note over MR: draft worker 不创建引擎（watermark=None）
```

关键代码位置：

- 引擎创建：[model_runner.py:827-842](python/sglang/srt/model_executor/model_runner.py#L827-L842)（`maybe_init_watermark`，`max_num_reqs=req_to_token.shape[0]`、`max_contexts_per_req=row_width`、`vocab_size`、`device` 全部来自目标 ModelRunner 自身；draft worker 返回 `None`），[runtime.py:38-54](python/sglang/srt/sampling/watermarking/runtime.py#L38-L54)（唯一分发点 `_ADAPTERS = {"gumbel": gumbel_adapter, "synthid": synthid_adapter}`，[runtime.py:32-35](python/sglang/srt/sampling/watermarking/runtime.py#L32-L35)）。

### 2.2 请求阶段（前端 → 请求级策略解析 → 入池）

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端
    participant TM as TokenizerManager
    participant SP as SamplingParams
    participant R as Req / SamplingParamsPool

    C->>TM: /generate 或 OpenAI 端点<br/>watermark: {enabled, key, context_window}
    TM->>TM: 顶层 obj.watermark 合并进 sampling_kwargs["watermark"]<br/>（两处同时给出 → 报错）
    TM->>SP: SamplingParams.normalize()
    SP->>SP: normalize_watermark_request(watermark)<br/>校验 enabled:bool / key:hex / context_window:正整数
    TM->>TM: watermark_request_enabled(sp) → true 时拒绝 beam search
    TM->>R: 请求入队
    R->>R: pool.write() → adapter.pool_values(req)
    Note over R: watermark_candidates_host[slot]=候选位<br/>int32 表写入 NUM_POOL_FIELDS 字段<br/>gumbel=4 (key_lo,key_hi,context_window,enabled)<br/>synthid=1 (candidate)
```

- 请求字段定义：[protocol.py:401-407](python/sglang/srt/entrypoints/openai/protocol.py#L401-L407)（OpenAI Chat/Completion 均支持）、[io_struct.py:320](python/sglang/srt/managers/io_struct.py#L320)（`GenerateReqInput.watermark`，list 按 batch 展开 [:955-963](python/sglang/srt/managers/io_struct.py#L955-L963)）。
- 合并与校验：[tokenizer_manager.py:2631-2637](python/sglang/srt/managers/tokenizer_manager.py#L2631-L2637)、beam search 拒绝 [:307-311](python/sglang/srt/managers/tokenizer_manager.py#L307-L311)。
- 入池写表：[sampling_params_pool.py:117-125](python/sglang/srt/sampling/sampling_params_pool.py#L117-L125)（`WATERMARK = LOGIT_BIAS_COUNT + 1`，表宽 `WATERMARK + num_watermark_fields`）、[:217-220](python/sglang/srt/sampling/sampling_params_pool.py#L217-L220)（`write()`）、[:161](python/sglang/srt/sampling/sampling_params_pool.py#L161)（`watermark_candidates_host` host bool 数组）。

### 2.3 每步采样阶段（批构建 → logits 改写 → 提交）

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler 组批
    participant BI as SamplingBatchInfo
    participant P as SamplingPipeline
    participant E as Engine/State (GPU)
    participant KS as stock sampler

    S->>S: pool.gather() 按 req_pool_indices 取列
    S->>BI: build_watermark_rows(values[WATERMARK:], candidates_host)<br/>无候选行 → watermark=None（整批跳过水印路径）
    S->>BI: filter() → build_watermark_prefill<br/>seed=本轮 prefill 完成的行 / commit=完成 prefill 的行及 decode 行
    opt PD decode 首个 forward 前
        S->>E: seed_pd_watermark → engine.seed_disagg_decode(候选请求)
    end
    P->>E: bind_sample(forward_batch) → SampleWatermark
    alt synthid 快路径（TP=1、全行开启、无 logprobs/截断/seed/mask/自定义 processor）
        P->>E: sample_if_fused(logits) — 融合内核直接出 token<br/>跳过 stock sampler（grammar mask 已在前置阶段应用）
    else 通用路径
        P->>E: apply(logits) 就地改写（gumbel: force 掩码<br/>synthid: tournament logits 变换 + 请求过滤）
        E-->>P: 返回水印前 logits（keep_logits 时供 logprobs）
        P->>KS: stock sampler 采样<br/>request_filtered_rows 以 top_p=1/min_p=0 采样（水印已应用请求过滤）
    end
    P->>E: commit(next_token_ids) — 推进已提交 Token 的上下文
```

- 生效点：[sampling_pipeline.py:105-124](python/sglang/srt/sampling/sampling_pipeline.py#L105-L124)（阶段顺序 `penalty → grammar mask → logit_bias → watermark → custom logit processor`，[:4](python/sglang/srt/sampling/sampling_pipeline.py#L4)）、提交 [:159-160](python/sglang/srt/sampling/sampling_pipeline.py#L159-L160)。
- 行构建：[sampling_params_pool.py:226-267](python/sglang/srt/sampling/sampling_params_pool.py#L226-L267)（`gather`）、[runtime.py:96-105](python/sglang/srt/sampling/watermarking/runtime.py#L96-L105)（`build_watermark_rows`）、[sampling_batch_info.py:117-120/203-206](python/sglang/srt/sampling/sampling_batch_info.py#L117-L120)（`watermark`/`watermark_prefill`）、[batch_layout.py:9-18](python/sglang/srt/sampling/watermarking/batch_layout.py#L9-L18)（seed/commit 掩码：`seed = index < num_prefill_rows and req.extend_is_final`）。

### 2.4 投机解码与 PD 分离式

```mermaid
sequenceDiagram
    autonumber
    participant W as 投机 worker (EAGLE/NGRAM/DSPARK/DFLASH...)
    participant P as SamplingPipeline (VerifyStep)
    participant E as Engine/State
    participant PF as Prefill peer
    participant DC as Decode peer
    participant CN as disaggregation/common/conn.py

    W->>P: bind_verify(batch.sampling_info.watermark)
    P->>E: VerifyWatermark.apply(verify logits, verify_rows, ...) — 改写待验证 logits
    P->>P: 需要精确接受时阈值必须=1<br/>（watermark_requires_exact_acceptance → 运行时改阈值被拒绝）
    P->>E: commit(accept) — 仅提交被接受 token
    Note over PF,DC: bootstrap/连接期
    PF->>PF: kv_args.watermark_policy = pd_watermark_policy(engine)
    DC->>DC: 同上，两边计算 blake2b 策略哈希
    DC->>CN: info.watermark_policy != self.kv_args.watermark_policy → 拒绝连接
    DC->>E: decode admit 首个 forward 前 seed_pd_watermark<br/>（按 watermark_candidates_host 筛候选，恢复水印状态）
```

- verify 集成：[sampling_pipeline.py:183-188/264-265/283-297](python/sglang/srt/sampling/sampling_pipeline.py#L183-L188)；worker 绑定点 [eagle_worker_common.py:689](python/sglang/srt/speculative/eagle_worker_common.py#L689)、[dflash_worker_v2.py:4266](python/sglang/srt/speculative/dflash_worker_v2.py#L4266)、[dspark_worker_v2.py:1306](python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L1306)、[dfly_worker_v2.py:457](python/sglang/srt/speculative/dfly_worker_v2.py#L457)、[ngram_worker.py:450-451](python/sglang/srt/speculative/ngram_worker.py#L450-L451)。
- 运行时阈值守卫：[internal_state.py:272-286](python/sglang/srt/managers/scheduler_components/internal_state.py#L272-L286) + [runtime.py:126-134](python/sglang/srt/sampling/watermarking/runtime.py#L126-L134)。
- PD：[decode.py:4450-4455](python/sglang/srt/disaggregation/decode.py#L4450-L4455)（seed）、[prefill.py:734-736](python/sglang/srt/disaggregation/prefill.py#L734-L736) / [decode.py:1031-1032](python/sglang/srt/disaggregation/decode.py#L1031-L1032)（policy 挂载）、[conn.py:2027-2029](python/sglang/srt/disaggregation/common/conn.py#L2027-L2029)（哈希不一致拒绝连接）。

---

## 3. 参数详解：作用、默认值、范围与约束

### 3.1 `--enable-watermark`

| 项 | 内容 |
| --- | --- |
| 类型/默认 | `bool`，默认 **`False`**（[exec_.py:91-94](python/sglang/srt/arg_groups/fields/exec_.py#L91-L94)） |
| 作用 | 总开关。开启后：① `ModelRunner` 分配水印引擎与每槽 GPU 状态；② 请求允许携带 `watermark` 对象（不开时请求 `{"enabled":true}` 或带 `key` 直接 HTTP 400）；③ `pd_watermark_policy` 才会生成 |
| 关闭时行为 | 引擎为 `None`，`num_watermark_fields()=0`，参数表不占水印槽位，整条水印路径零开销（`build_watermark_rows` 因 `candidates_host.any()==False` 返回 None） |
| 硬约束 | 仅 `--device cuda` 或 `npu`；与 `--enable-custom-logit-processor`、自定义 sampling backend、diffusion LLM、`SGLANG_RUST_SERVER=1`、`--preferred-sampling-params` 含 `watermark` 互斥；PD 分离要求 `--pp-size 1`；投机算法仅支持 None/NGRAM/EAGLE/EAGLE3/DSPARK（DFLASH 等支持 block verify 的算法走 `supports_watermark_block_verify()` 白名单），具体阈值见 §4.2，PP+投机不支持（[validation_hook.py:51-134](python/sglang/srt/arg_groups/validation_hook.py#L51-L134)） |
| 隐含依赖 | `--watermark-config` 必须与它同时出现（config 单独给出直接报错 `--watermark-config requires --enable-watermark`） |

### 3.2 `--watermark-algorithm`

| 项 | 内容 |
| --- | --- |
| 类型/默认 | `str`，默认 **`"gumbel"`**；可选值 **`gumbel` \| `synthid`**（`WATERMARK_ALGORITHM_CHOICES`，[exec_.py:95-102](python/sglang/srt/arg_groups/fields/exec_.py#L95-L102)） |
| 作用 | 全仓库**唯一**算法分发点：[runtime.py](python/sglang/srt/sampling/watermarking/runtime.py) 中所有入口（make_engine / pool_values / build_rows / build_prefill / request_enabled / check_server_args / num_watermark_fields）都索引 `_ADAPTERS[watermark_algorithm]` |
| 校验时机 | **即使 `--enable-watermark` 关闭也会校验**算法名合法性（每个请求的策略解析都依赖已配置算法，[validation_hook.py:55-61](python/sglang/srt/arg_groups/validation_hook.py#L55-L61)） |
| 字段白名单 | 决定 `--watermark-config` 允许的字段集合（`ALGORITHM_CONFIG_FIELDS`，[config.py:74-77](python/sglang/srt/sampling/watermarking/config.py#L74-L77)）：gumbel 读 `key/key_b/context_window/mixing_probability/max_probability`，synthid 读 `keys/ngram_len/num_candidates/context_history_size/skip_first_ngram_calls`；跨算法字段（如 synthid 场景传 `key`）在 config 文件和服务端直传两层都被拒绝 |
| 算法差异 | gumbel：支持请求级 key/context_window、双 key、检测器；synthid：不支持请求 key/context_window（请求必须显式 `enabled`）、服务端必须配 `keys`、仅 CUDA/NPU、EAGLE 需 `topk=1`、投机 draft tokens ≤ 8（[synthid/adapter.py:380-426](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L380-L426)） |

### 3.3 `--watermark-config`

| 项 | 内容 |
| --- | --- |
| 类型/默认 | `Optional[str]`，默认 **`None`**（[exec_.py:103-110](python/sglang/srt/arg_groups/fields/exec_.py#L103-L110)） |
| 形式 | 文件路径，或以 `{` 开头的内联 JSON 字符串；**≤4096 字节**（`_MAX_CONFIG_BYTES`，[config.py:14](python/sglang/srt/sampling/watermarking/config.py#L14)）；必须是 JSON object；未知字段拒绝；文件权限建议仅服务器账号可读（group/other 可读会 warning） |
| 作用 | 唯一策略入口。解析后经 `declare_resolution` 写入派生字段 `watermark_key/key_b/context_window/mixing_probability/max_probability/default_enabled/enforce_all/keys/ngram_len/num_candidates/context_history_size/skip_first_ngram_calls` |
| 必需性 | `synthid` **必须**提供 `keys`（缺失直接启动失败）；`gumbel` 全字段可选（无 key 时仅允许请求自带 key 的请求打标） |

**gumbel 字段**（默认值来自派生字段，[exec_.py:111-138](python/sglang/srt/arg_groups/fields/exec_.py#L111-L138)；取值约束见 [config.py](python/sglang/srt/sampling/watermarking/config.py) 与 [gumbel/adapter.py](python/sglang/srt/sampling/watermarking/gumbel/adapter.py)）：

| 字段 | 默认 | 取值范围/约束 | 行为 |
| --- | --- | --- | --- |
| `key` | unset | 1–16 位十六进制（可 `0x` 前缀）→ uint64（≥2^63 映射到 int64） | 服务端 key A |
| `key_b` | unset | 同上；**必须与 key 同时给出** | 开启双 key 模式 |
| `context_window` | `4` | 整数 **1–64**（`MAX_WATERMARK_CONTEXT_WINDOW`） | 默认上下文窗口，同时是请求级上限 |
| `mixing_probability` | `0.5` | (0,1)；非默认值要求 `key_b` | 每 context 以该概率选 key A |
| `max_probability` | `1.0` | (0,1] | 熵门控：截断后最大概率超过它→该位置普通采样 |
| `default_enabled` | `false` | — | 请求省略 `watermark` 时用服务端 key 打标（显式 opt-out 仍允许）；开启需服务端 key |
| `enforce_all` | `false` | — | 默认打标且**拒绝显式 opt-out**（请求 `enabled=false` → HTTP 400）；开启需服务端 key |

**synthid 字段**（默认值与范围来自 `SynthIDConfig`，[synthid/algorithm.py:60-90](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L60-L90)；内核上限 [kernels/ops/sampling/synthid.py:11-21](python/sglang/kernels/ops/sampling/synthid.py#L11-L21)）：

| 字段 | 默认 | 取值范围/约束 | 行为 |
| --- | --- | --- | --- |
| `keys` | **必填** | 1–64 个互异的有符号 int64（`MAX_KEYS=64`），重复或越界拒绝 | 多层 key，SHA-256 聚合为 `hash_iv` |
| `ngram_len` | `5` | 整数 2–17（`MAX_CONTEXT_WIDTH+1`） | n-gram 长度；上下文宽度 = `ngram_len-1` |
| `num_candidates` | `1024` | 整数 2–65536（`MAX_NUM_CANDIDATES`） | Tournament 候选数；≤1024（`MAX_BLOCK_CANDIDATES`）才可走融合采样快路径 |
| `context_history_size` | `1024` | 整数 1–2048（`MAX_CONTEXT_HISTORY_SIZE`） | 每 slot 的 context-hash 去重环容量 |
| `skip_first_ngram_calls` | `false` | bool | 为 true 时前 `ngram_len-1` 个 ngram 调用不参与打标（上下文不足时跳过） |
| `default_enabled` / `enforce_all` | `false`/`false` | — | 同 gumbel 语义；请求级仅支持 `enabled` 布尔，不支持 key/context_window |

其它全局常量：`MAX_WATERMARKED_CONTEXTS_PER_REQUEST = 4096`（gumbel 每 slot context-hash 历史上限，实际取 `min(max_contexts_per_req, 4096)`，[config.py:16](python/sglang/srt/sampling/watermarking/config.py#L16)）。

### 3.4 请求级 `watermark` 对象（运行时覆盖）

`/generate` 顶层或 `sampling_params` 内（**二选一**，同时给出报错）与 OpenAI 兼容端点均可携带（[protocol.py:401-407](python/sglang/srt/entrypoints/openai/protocol.py#L401-L407)）：

| 字段 | 类型 | 行为 |
| --- | --- | --- |
| `enabled` | bool | `true` 用服务端 key；`false` opt-out（enforce_all 下被拒） |
| `key` | hex 串 | 替换 key A 并**隐式开启**打标 |
| `context_window` | int | 1 ~ 服务端上限 |

Gumbel 请求级语义矩阵（[sampling/watermarking/README.md](python/sglang/srt/sampling/watermarking/README.md)）：

| 服务端模式 | 请求省略 | `{"enabled":false}` | `{"enabled":true}` | `{"key":"HEX"}` |
| --- | --- | --- | --- | --- |
| 未开水印 | Off | Off | HTTP 400 | HTTP 400 |
| 开启、无服务端 key | Off | Off | HTTP 400 | 请求 key |
| 开启、有服务端 key | Off | Off | 服务端 key | 请求 key |
| default_enabled | 服务端 key | Off | 服务端 key | 请求 key |
| enforce_all | 服务端 key | HTTP 400 | 服务端 key | 请求 key |

请求级判定实现：gumbel [gumbel/adapter.py:48-101](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L48-L101)（带 key 隐式 enabled、请求 context_window 不得超过服务端值）；synthid [synthid/adapter.py:51-78](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L51-L78)（key/context_window 不支持、必须显式 `enabled`）。请求级被拒的情形：要不可用的 key、key 与 `enabled=false` 组合、超出服务端窗口上限、fail-closed 不兼容模式。

---

## 4. 参数生效的重要逻辑

### 4.1 配置解析与字段声明（启动期第一站）

`handle_watermark_config`（[serving_hook.py:38-51](python/sglang/srt/arg_groups/serving_hook.py#L38-L51)）→ `load_watermark_config`（[config.py:113-170](python/sglang/srt/sampling/watermarking/config.py#L113-L170)）：

1. 区分文件/内联（`source.lstrip().startswith("{")`）；文件读取限 4096 字节。
2. JSON object 校验 → 未知字段拒绝 → 按算法白名单拒绝非 null 的跨算法字段。
3. `context_window` ∈ [1,64]、key 十六进制解析（`parse_watermark_key`，[config.py:80-89](python/sglang/srt/sampling/watermarking/config.py#L80-L89)）。
4. 解析出的非 None 字段组成字典，一次调用 `declare_resolution(server_args, "handle_watermark_config", **resolved)`，填充派生字段。

#### 4.1.1 跟踪一份配置如何进入引擎

以下命令在 Linux shell 中演示参数解析，密钥仅供测试。部署时可把同一份 JSON 写入仅服务账号可读的文件，再用文件路径替换内联 JSON。

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --enable-watermark \
  --watermark-algorithm gumbel \
  --watermark-config '{"key":"2a","context_window":4,"max_probability":0.8,"default_enabled":true}'
```

从 [字段定义](python/sglang/srt/arg_groups/fields/exec_.py#L91) 到 [引擎初始化](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L236)，同一份配置在不同阶段承担不同职责。

| 阶段 | 示例中的值 | 这一步解决的问题 |
| --- | --- | --- |
| CLI | `enable_watermark=True`，算法名为 `gumbel`，配置仍是字符串 | 决定能否创建引擎，以及用哪套字段白名单 |
| `load_watermark_config` | `key="2a"`、窗口 4、门限 0.8、默认开启 | 检查字段和类型。验证 key 时能解析为整数 42，配置对象仍保存字符串 |
| `handle_watermark_config` | 得到 `watermark_key` 等四个字段 | 只合并非 `None` 值。显式 `false` 可以写入，未给出的 `enforce_all` 沿用默认值 |
| `check_server_args` | 默认开启且存在主密钥，门限合法 | 校验跨字段依赖。若删掉 key，默认开启的服务会在这里失败 |
| `make_engine` | 状态按窗口 4 分配，保存门限 0.8 | 窗口决定状态宽度。主密钥留到请求入池时解析，允许不同请求选用不同主密钥 |

这里有两种默认值来源。`no_cli=True` 的 Gumbel 派生字段在服务参数里已有默认值。SynthID 的可选字段先保持 `None`，[\_synthid_config](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L158) 只把有值的字段传给 `SynthIDConfig`，因此省略 `ngram_len` 时最终用的是算法类的默认值 5。

#### 4.1.2 同一台服务收到不同请求时发生什么

沿用上面的服务端配置。请求在 [SamplingParams](python/sglang/srt/sampling/sampling_params.py#L339) 中先规范化，再由 [TokenizerManager](python/sglang/srt/managers/tokenizer_manager.py#L307) 校验策略和 Beam Search。下面是 [Gumbel 请求解析](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L48) 的分支摘要，省略错误处理细节。

```python
# 伪代码。窗口越界、enabled=false 与 key 冲突等情况会单独报错。
if config is None:
    enabled = default_enabled or enforce_all
elif config.enabled is False:
    reject_if(enforce_all)
    enabled = False
else:
    enabled = config.enabled is True or config.key is not None
    reject_if(not enabled)

if enabled:
    reject_if(not server_enabled)
    resolved_key = request_key if request_key is not None else default_key
    reject_if(resolved_key is None)
```

| 请求中的 `watermark` | 结果 | 对应分支 |
| --- | --- | --- |
| 省略 | 开启，主密钥 42，窗口 4 | 进入 `config is None`，继承服务策略 |
| `{}` 或 `{"context_window":2}` | 报错 | 对象存在，必须给出启用意图。空对象不等价于省略 |
| `{"key":"2b","context_window":2}` | 开启，主密钥 43，窗口 2 | key 隐式开启，窗口只缩短这一行读取的尾部 |
| `{"enabled":false}` | 关闭 | 服务端允许退出 |
| `{"enabled":false,"context_window":5}` | 报错 | 窗口上限检查早于关闭分支 |

如果只给 `--enable-watermark`，Gumbel 可以启动。省略请求配置会关闭水印，传 `{"enabled":true}` 会因没有主密钥被拒，传 `{"key":"2a"}` 则能启用。换成 SynthID 后必须在启动时给出 `keys`，请求只控制开关。**强制启用、固定服务端主密钥、每个位置实际执行水印选择是三件不同的事。** `enforce_all` 只禁止主动关闭，Gumbel 仍允许替换主密钥，贪心位置仍会跳过。

### 4.2 启动约束矩阵（check_watermark_server_args）

[validation_hook.py:51-134](python/sglang/srt/arg_groups/validation_hook.py#L51-L134)，全部 fail-closed（直接 ValueError 拒绝启动）：

| # | 检查 | 规则 |
| --- | --- | --- |
| 1 | config↔开关 | `watermark_config` 非空必须 `enable_watermark` |
| 2 | 算法名 | 必须在 choices 内（**关闭水印也检查**） |
| 3 | 设备 | `cuda` 或 `npu` |
| 4 | 互斥 | custom logit processor / 自定义 sampling backend / diffusion LLM / RUST server / preferred_sampling_params 含 watermark |
| 5 | PD×PP | PD 分离（prefill/decode 模式）要求 `pp_size=1` |
| 6 | 投机算法 | 仅 None/NGRAM/EAGLE/EAGLE3/DSPARK 及 block-verify 白名单；进入额外 block-verify 分支时禁止模拟接受长度且两个阈值均须为 1 |
| 7 | PP×投机 | pipeline-parallel + 投机不支持 |
| 8 | 跨算法字段 | 另一算法的 `watermark_*` 字段被直传为服务端参数时拒绝 |
| 9 | 算法适配器 | gumbel：禁 `--speculative-use-rejection-sampling`；synthid：必须 `keys`、必须 CUDA/NPU、禁 `--rl-on-policy-target`（改变采样分布）、禁 `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION`、EAGLE/EAGLE3 需 `speculative_eagle_topk=1` 且阈值=1、draft tokens ≤ `MAX_CHAIN_WIDTH=8` |

另有运行时守卫：`watermark_requires_exact_acceptance`（[runtime.py:126-134](python/sglang/srt/sampling/watermarking/runtime.py#L126-L134)）= 支持块验证的算法，或（EAGLE 系 + synthid + 未开 rejection sampling）；[internal_state.py:272-286](python/sglang/srt/managers/scheduler_components/internal_state.py#L272-L286) 在运行时把 accept 阈值改成 <1.0 的行为直接拒绝。DFlash 开水印时额外要求**采样式 target verify**（[dflash_worker_v2.py:794-800](python/sglang/srt/speculative/dflash_worker_v2.py#L794-L800)：argmax/精确匹配验证会让水印强制结果无法影响接受概率，直接拒绝启动）。

### 4.3 引擎与状态布局（NUM_POOL_FIELDS 与设备状态）

- 参数表集成：`SamplingParamsTable` 在 `LOGIT_BIAS_COUNT+1` 处预留 `WATERMARK` 槽位，表宽 = `WATERMARK + num_watermark_fields()`（[sampling_params_pool.py:117-125](python/sglang/srt/sampling/sampling_params_pool.py#L117-L125)）。**gumbel 每请求 4 个 int32**（key 低/高 32 位、context_window、enabled 位），**synthid 每请求 1 个 int32**（candidate 标志）。
- 请求 admit 时 `write()` 调 `adapter.pool_values` 写表 + `watermark_candidates_host`（host 侧 bool）；`gather()` 按本步 `req_pool_indices` 收集列并 `build_watermark_rows`（[runtime.py:96-105](python/sglang/srt/sampling/watermarking/runtime.py#L96-L105)：无任何候选行 → None → 整批跳过，这是"关闭批次早退"的基础）。
- gumbel 状态（[gumbel/state.py:16-45](python/sglang/srt/sampling/watermarking/gumbel/state.py#L16-L45)）：每 `req_pool_idx` 一个 `(max_num_reqs, context_window)` token 环 + context-hash 历史（容量 `min(max_contexts_per_req, 4096)`）。GPU 侧状态避免 overlap 调度下 CPU output_ids 陈旧问题，也为投机树行提供当前 context。
- synthid 状态（[synthid/state.py](python/sglang/srt/sampling/watermarking/synthid/state.py)）：每 slot 保存最近 `ngram_len-1` 个已提交 token、context-hash 环（同一 context 不重复打标）与调用计数。

#### 4.3.1 从请求槽位到本轮 Batch 行号

继续用上面的 Gumbel 服务。假设调度器本轮给出的 `req_pool_indices=[7,2,9]`。槽位由请求持有，行号随调度顺序变化。

| Batch 行 | 池槽位 | 请求参数 | 规范化后的 top_k | 写入的四个 int32 | host 候选位 |
| --- | --- | --- | ---: | --- | --- |
| 0 | 7 | 省略 watermark | 50 | `[42,0,4,1]` | True |
| 1 | 2 | `enabled=false` | 50 | `[0,0,4,0]` | False |
| 2 | 9 | `key="2b", context_window=2` | 1 | `[43,0,2,1]` | False |

[参数池写入和收集](python/sglang/srt/sampling/sampling_params_pool.py#L217) 中有两处容易读反的维度。

```python
# write：每个请求先贡献一组字段，再转成 [字段数, 请求数]
host_values[self.table.WATERMARK : -1] = np.array(values, dtype=np.int32).T
# gather：第 1 维是请求池槽位，按本轮 Batch 顺序重新取列
values = self.table.values.index_select(1, req_pool_indices)
```

因此本轮水印切片是 `[4,3]`，第 0 行为低 32 位 `[42,0,43]`，第 3 行为策略位 `[1,0,1]`。[Gumbel.build_rows](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L130) 把两半按请求配对，重解释成 int64。SynthID 只存一个候选位，再用 `rows_where` 取出候选的 **Batch 行号**，访问持久状态前还要映射回池槽位。

这里可以分清三次判断。

1. **请求是否启用**由策略决定。第 2 行的策略位是 1。
2. **本轮是否需要水印计算**还看 `top_k > 1`。第 2 行走贪心，因此候选位为 False。若下一轮只剩槽位 2 和 9，[build_watermark_rows](python/sglang/srt/sampling/watermarking/runtime.py#L96) 返回 `None`，整批无需绑定水印操作。
3. **当前位置是否真的打标**还要看设备上的上下文历史及算法门控。即使第 0 行是候选，也可能因概率过于集中而跳过。

#### 4.3.2 分块 Prefill 为什么要分开计算 seed 和 commit

[seed_and_commit_masks](python/sglang/srt/sampling/watermarking/batch_layout.py#L9) 先判断哪一行在本轮完成 Prefill，再判断哪些行有真实输出需要提交。下面假定三行都是水印候选，前两行是 Prefill。

| 行 | 本轮状态 | seed | commit | 原因 |
| --- | --- | --- | --- | --- |
| 0 | Prefill 中间块 | 否 | 否 | 临时采样结果会被丢弃，不能推进生成历史 |
| 1 | Prefill 最后一块 | 是 | 是 | 先恢复初始上下文，再把第一个输出写入状态 |
| 2 | Decode | 否 | 是 | 沿用上一轮状态，追加本轮输出 |

Gumbel 首次初始化取逻辑输入尾部，即使命中前缀缓存也不能只取本轮新计算的部分。SynthID 用 [state.seed](python/sglang/srt/sampling/watermarking/synthid/state.py#L49) 清空槽位并回放已有的输出 Token。新请求没有输出时从初始状态开始，被回撤后重新调度的请求则需要恢复原有生成进度。

### 4.4 采样注入语义（通用路径与融合路径）

[SamplingPipeline.sample](python/sglang/srt/sampling/sampling_pipeline.py#L80) 先执行 `penalty → grammar mask → logit_bias`。随后水印适配器在内部处理温度和请求截断，再进行选择或重加权。通用路径接着执行后处理和原生采样器。自定义 logit processor 虽有通用后处理入口，但启动校验禁止与水印同时开启。

- gumbel：在截断后的支持集上计算 `argmax_t log(u[t])/p[t]`（[gumbel/algorithm.py:84-108](python/sglang/srt/sampling/watermarking/gumbel/algorithm.py#L84-L108)）。被 mask/截断的 token 支持集为 0，不可能胜出 → 语法/偏置约束不被破坏。
- synthid：`probs = softmax(scores)` 后逐深度 `g_mass = Σ g·p`，`p *= (1 + g − g_mass)`，最后 `log(probs)` 回写 logits（[synthid/algorithm.py:130-152](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L130-L152)）。
- 应用过请求级 top-p/min-p 的行记入 `SampleWatermark.request_filtered_rows`，stock sampler 对这些行以 `top_p=1, min_p=0` 采样（避免二次过滤偏移分布）；logprobs 用 `keep_logits` 返回的**水印前** logits（[sampler.py:170](python/sglang/srt/layers/sampler.py#L170)）。
- 快路径：synthid 在 `TP=1、全行开启、无 logprobs/截断/seed/采样掩码/自定义 processor` 时走 `sample_if_fused` 融合内核（变换+采样一 kernel），**整体跳过 stock sampler**（grammar mask 已在前置阶段应用）；commit 仍在 token 上执行。快路径条件还包括 `use_triton and num_candidates ≤ MAX_BLOCK_CANDIDATES(1024)`（[synthid/watermark.py:102](python/sglang/srt/sampling/watermarking/synthid/watermark.py#L102)）。

### 4.5 gumbel（Aaronson-Gumbel）打标核心

- **哈希契约**：全部算术回绕到无符号 32 位，`mix/fmix32` 为 MurmurHash3 x86 32 位体与终结器：

```text
context_hash = fmix32(mix(...mix(mix(0, c_1), c_2)..., c_L) XOR (4 * L))
token_hash   = fmix32(mix(mix(mix(mix(0, key_lo), key_hi), context_hash), t) XOR 16)
u            = (token_hash + 0.5) / 2^32
选择          = argmax_t log(u[t]) / p[t]     # 等价 argmax u^(1/p)
```

`u[t]` 独立均匀分布时，每个 token 以概率 `p[t]` 被选中 → **理想哈希下保持目标分布**；平局取最小 token id。fp32 直接算 `u` 会把最大 128 个哈希值舍入为 1.0，实现按 `token_hash` 是否 ≥ 2^31 分别用直接式或 `log1p(-(2^32 - token_hash - 0.5)/2^32)` 保精度。
- **上下文**：采样位置前 `h` 个 prompt+已提交 output token（首 token 用 prompt 尾部）。
- **双 key**：`coin = fmix32(mix(...a_lo,a_hi,b_lo,b_hi... , context_hash) XOR 20)`，`coin < floor(P*2^32)` 选 key A 否则 key B；请求 key 替换 key A，key B 仍属服务端（[gumbel/algorithm.py:61-74](python/sglang/srt/sampling/watermarking/gumbel/algorithm.py#L61-L74)）。
- **门控与旁路**（[README.md Runtime design](python/sglang/srt/sampling/watermarking/README.md)）：
  - greedy bypass：`top_k<=1`（含 `temperature=0` 归一化后）行走普通贪心，不记录；
  - 熵门控：截断后最大概率 > `max_probability` → 该位置普通采样（低熵位置换信号为普通采样，跳过位置后续更高熵时仍可用）；
  - 重复上下文 masking：同一 context hash 每请求最多 force 一次，防止确定性短循环反复排除 EOS；
  - 选择器路径：CUDA 满足 §4.5.1 所列条件时走 `torch.topk` + TextSeal Triton 选择器（[kernels/ops/sampling/textseal_selector.py](python/sglang/kernels/ops/sampling/textseal_selector.py)，改编自 Meta TextSeal）；其他路径见下文。

#### 4.5.1 逐步执行一次 Gumbel 采样

沿用槽位 7，设 Prompt 尾部为 `[101,102,103,104]`。从 [GumbelSample.apply](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L315) 进入 [WatermarkState.force](python/sglang/srt/sampling/watermarking/gumbel/state.py#L618) 后，先看整个 Batch 的 `max_top_k`，再看每行的条件。

- `max_top_k == 1` 直接返回。否则准备选择缓冲区，根据有无第二密钥决定是否取出混合阈值。
- CUDA 只有满足 [can_use_finite_topk_watermark](python/sglang/kernels/ops/sampling/textseal_selector.py#L24) 才走带状态的快速选择器，即 `V >= 64`、`1 < max_top_k < V` 且 `max_top_k <= 8192`。该分支内部完成历史处理并提前返回。批中一行使用很大的 top-k 就可能改变整批路径。
- 其余 CUDA 路径先用 `record_context=False` 准备上下文。非 CUDA 路径用 `contexts_tail → hash_contexts → _new_context_mask`。后者检查策略位、非贪心、上下文非空、历史未命中且记录未满。两条路径都要等选择器返回实际选中标志后才调用 `_record_contexts`。

**第一步，得到可选分布。** [PyTorch 参考路径](python/sglang/srt/sampling/watermarking/gumbel/algorithm.py#L111) 先计算 `softmax(logits / temperature)`，按概率降序排列，依次计算排名、当前项之前的累计概率和相对最大概率。三个条件取交集，保留项重新归一化，再用 `scatter_` 还原 Token ID 顺序。门限 0.8 比较的是这个分布的最大值。比如原概率为 `[0.72,0.12,0.10,0.06]`，若只保留前两项，最大值会变成 `0.72/0.84 ≈ 0.857`，此时跳过水印。

**第二步，计算赢家。** 假设另一次过滤后有以下四个候选。为方便手算，表中的 u 是演示值，并非密钥 42 的实际哈希输出。

| Token ID | p | u | ln(u)/p |
| --- | ---: | ---: | ---: |
| 11 | 0.50 | 0.60 | −1.022 |
| 22 | 0.30 | 0.95 | **−0.171** |
| 33 | 0.15 | 0.50 | −4.621 |
| 44 | 0.05 | 0.30 | −24.079 |

最大概率 0.50 通过门限，得分最大的是 22。为什么这个规则仍能按 p 采样？若各个 U 独立且均匀，`-ln(U)` 服从速率为 1 的指数分布，除以 p 后速率变成 p。独立指数变量中，第 i 项最先到达的概率为 `p_i / Σp_j = p_i`。取最小负对数与取最大对数等价。这是对随机值取平均的单步性质；固定密钥和上下文后，选择结果可以复现。

**第三步，把选择交给原生采样器。** [force_watermark_tokens](python/sglang/srt/sampling/watermarking/gumbel/algorithm.py#L173) 在参考路径执行以下两行。

```python
logits[rows] = -torch.inf
logits[rows, selected] = 0.0
```

本例中只有 ID 22 的 logit 是 0，其他位置都是负无穷。softmax 后 22 的概率是 1，后续采样不会再选出其他 Token。未通过门控的行没有被这两行覆盖，仍由原生采样器正常处理。若请求要求 logprobs，`apply` 在改写前保存副本，否则从这个单点分布只能读到赢家的 logprob 为 0。

**第四步，分别更新两类历史。** 普通解码中，选择成功后登记的是选择前的上下文 `hash([101,102,103,104])`。等 `commit(22)` 后，下一步看到的窗口才变为 `[102,103,104,22]`。如果本轮因概率门限跳过，普通采样得到的 Token 仍推进窗口，但旧上下文不消耗去重预算。这解释了为什么不能简单地把生成长度当成已打标的上下文数。

### 4.6 synthid 打标核心

- g 值：`compute_g_values_torch` 对每个候选 token 的 ngram-key 与各层 key 分别组合，多轮混合后右移 `G_VALUE_SHIFT=30` 再取最低位得二进制 g 值 `[rows, candidates, depth]`（[synthid/algorithm.py:112-127](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L112-L127)）。
- 两叶 Tournament：`probs=softmax(scores)`；逐 depth：`g_mass = Σ_t g[t]·p[t]`；`p[t] *= (1 + g[t] − g_mass)`；最后 `log(probs)` 回写 logits —— 等价于按 g 值质量逐层重分配概率，水印信号通过多轮独立 g 值累积。
- CUDA 上 Triton 内核（[kernels/ops/sampling/synthid_triton.py](python/sglang/kernels/ops/sampling/synthid_triton.py)），**Ascend NPU 走 PyTorch 参考路径**（[synthid/adapter.py:385-388](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L385-L388) 显式允许 CUDA/NPU）。

#### 4.6.1 用同一组概率看 SynthID 如何改变分布

将算法切换为 `synthid`，配置也换成专属字段。以下测试配置开启前四步跳过策略。

```json
{
  "keys": [654, 400, 836, 123],
  "ngram_len": 5,
  "num_candidates": 1024,
  "context_history_size": 1024,
  "skip_first_ngram_calls": true,
  "default_enabled": true
}
```

[状态管理](python/sglang/srt/sampling/watermarking/synthid/state.py#L103) 使用最近 4 个已提交的输出 Token 构成上下文，与当前候选组成长度为 5 的 n-gram。前四次没有足够的已生成历史，仍然需要 commit，才会在第五次得到完整上下文。近期重复上下文也会使 `apply_mask` 为假。这个掩码决定是否采用 Tournament 的结果，候选截取和请求过滤在它之前已经执行。

对 [\_watermark_rows](python/sglang/srt/sampling/watermarking/synthid/watermark.py#L137) 的通用路径，设水印行数为 R，词表大小为 V，候选数为 K，密钥数为 L。

1. 从 `[B,V]` 中取出水印行。逐行 `torch.topk` 得到 `[R,K]` 的分数与原词表 ID，其中 `K=min(num_candidates,V)`。即使请求不限制 top-k，算法自身仍有候选上限。
2. 分数除以温度。需要请求截断时，[\_request_filter](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L231) 对概率排序、过滤、还原候选顺序并归一化。算法后面还需要用原 Token ID 将结果写回词表。
3. PyTorch 参考实现生成 `[R,K,L]` 的二值 g。每层用**上一层更新后的概率**计算本层的 `g_mass`。层数等于密钥数，示例中共四层。

假设第一层的 g 如下，仍使用前面四个候选。此时 `g_mass=0.30+0.15=0.45`。

| Token ID | 输入 p | g | 乘数 1+g−g_mass | 输出 p′ |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.50 | 0 | 0.55 | 0.2750 |
| 22 | 0.30 | 1 | 1.55 | 0.4650 |
| 33 | 0.15 | 1 | 1.55 | 0.2325 |
| 44 | 0.05 | 0 | 0.55 | 0.0275 |

总概率仍为 1，因为 `Σp′ = Σp + Σ(p·g) − g_mass·Σp = 1`。ID 22 的概率提高到 0.465，其他候选仍有机会被选中。与上例 Gumbel 已确定赢家的处理方式相比，这里还需要从最终分布抽样。

#### 4.6.2 为什么除过温度，还要再乘回去

[通用路径回写](python/sglang/srt/sampling/watermarking/synthid/watermark.py#L153) 有三个容易漏读的操作。

- **恢复温度尺度。** 假设最终概率为 q，温度为 T，Tournament 输出 `log(q)`。写回前执行 `scores.mul_(temperatures)`，原生采样器再除以 T，最终得到 `softmax(T·log(q)/T)=q`。如果漏乘一次，温度会再次改变水印分布。
- **恢复词表位置。** 对请求过滤为零的项重新填负无穷，清空目标行，再按候选 ID 写回。混合 Batch 只覆盖指定行，其他行保留自己的 logits。
- **避免重复截断。** [\_without_request_filters](python/sglang/srt/sampling/sampling_pipeline.py#L369) 生成给下游使用的采样参数副本。假设两行的 top-p 原为 `[0.9,0.8]`，只有第 0 行已过滤，下游收到 `[1.0,0.8]`。min-p 对应位置改为 0。只有所有行都处理过，才将整批的 `need_top_p` 和 `need_min_p` 置为 False。

若 [\_can_fuse](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L323) 允许融合，`sample_if_fused` 直接给出 Token ID，跳过上述面向原生采样器的回写流程。无论经过哪个分支，最终都要把真实输出提交给状态对象。

### 4.7 投机解码 verify 中的水印

- verify 行可能含树 padding，水印只读真实行（[verify_rows.py:30/36](python/sglang/srt/sampling/verify_rows.py#L30)）。
- `VerifyWatermark.apply` 在接受判定前处理目标模型的 logits。启用块验证的算法和 SynthID 的 EAGLE/EAGLE3 路径要求接受阈值为 1，具体检查见 §4.2。
- EAGLE 系开水印时禁用 fused accept（[eagle_worker_common.py:828](python/sglang/srt/speculative/eagle_worker_common.py#L828)、[eagle_utils:1266-1273](python/sglang/srt/speculative/eagle_utils.py#L1266-L1273)）。
- NGRAM/EAGLE/EAGLE3/NEXTN/DSPARK/DFLASH 从已提交 ring tail + tree mask + draft tokens + positions 重建 verify 行 context；DSPARK/DFLASH 线性链验证：被 force 的行接受匹配的 draft token 或把 force token 作为 bonus 输出。
- 普通解码和验证路径均传入 `keep_logits=return_logprob`。请求 logprobs 时要保留水印前的目标分布，不能据此推断所有验证步骤都会复制整份 logits。

#### 4.7.1 为什么验证过的上下文不能立刻写入历史

假设已提交的尾部是 `[7,8]`，窗口长度为 2，草稿预测接下来是 `9,10,11`。目标模型在上下文 `[7,8]` 接受 9，却在 `[8,9]` 选出 12。此时实际输出为 `9,12`，下一轮应从 `[9,12]` 开始。即使并行验证时已经为 `[9,10]` 算过水印，也不能让这条被放弃的分支占用历史预算。

[GumbelVerify.apply](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L356) 把 `(req_pool_indices, context_hashes, selected)` 暂存到 `self._forced`。其中 `selected` 表示哪些验证行执行了水印选择，尚不能说明哪些行最终产生输出。[commit](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L426) 收到接受结果后分两步处理。

1. `record_speculative` 同时拿到 `selected`、`accept_rows()` 和 `accept_lens`，据此登记实际输出路径上打过水印的上下文。
2. `append_speculative` 根据 `accept_tokens()` 和 `accept_lens` 推进 Token 环。被普通采样选中的有效输出也要追加。

还有一处额外复制开销。若 `verify_rows.is_block and max_probability < 1.0`，即使未请求 logprobs，Gumbel 也会克隆 logits。因为 `admit_gated_chain` 在初选之后还要复核资格，代码用 `torch.where(selected[:, None], logits, original, out=logits)` 为未获准的行恢复原始分数。

### 4.8 PD 分离式部署的水印一致性与状态交接

- 策略指纹：`pd_watermark_policy`（[runtime.py:57-71](python/sglang/srt/sampling/watermarking/runtime.py#L57-L71)）= `blake2b(json([算法, default_enabled or enforce_all, enforce_all, handoff_settings]), person="sglang-pd-wm-v1", 16B)`。prefill/decode 双侧各自计算并挂到 `kv_args.watermark_policy`；decode 连接时哈希不一致 → 拒绝连接（只影响路由到它的请求）。
- 状态交接：prefill 只产 prompt 侧上下文；decode 侧首个 forward 前 `seed_pd_watermark` 按 `watermark_candidates_host` 筛出候选请求，`engine.seed_disagg_decode` 用 prompt tail + 已有 output tail + 历史 hash 初始化水印状态（gumbel [gumbel/adapter.py:272-293](python/sglang/srt/sampling/watermarking/gumbel/adapter.py#L272-L293)；synthid `state.seed(slots, output_ids)`）。

### 4.9 Gumbel 检测（两种算法的对比见 §7 Q8–Q12）

- 检测器用匹配的密钥和窗口重建上下文，对每个首次出现的上下文，用实际输出的 Token 重算 `u`，累加 `-ln(1-u)`。原始 Prompt 的 Token ID 可选。假设无水印时各位置的 `u` 独立且均匀，n 项之和服从 `Gamma(n, 1)`。检测器报告单侧上尾 p 值、log p 与 `z = (score-n)/√n`。
- 运行时用 32 位 context hash 判 admission（罕见碰撞只会稀释信号）；只统计前 `min(4096, 每请求 token 池容量)` 个 distinct context（运行时到达同样历史预算后的位置是普通样本，计入会稀释检验）。
- 对外接口：`from sglang.srt.sampling.watermarking import WatermarkDetector`（[gumbel/detector.py](python/sglang/srt/sampling/watermarking/gumbel/detector.py)，仅依赖标准库+msgspec，可拷贝出仓独立使用）；HTTP 检测服务示例 [examples/watermark/detection_server.py](examples/watermark/detection_server.py)：`POST /detect`，请求 `{text|token_ids, prompt_token_ids, tokenizer}`（二选一），响应 `{watermarked, p_value, z_score, num_contexts, per_key?}`。

---

## 5. 其它重要信息

### 5.1 密钥脱敏（安全设计）

水印 key 是长期秘密，仓库在**所有渲染面**做了统一脱敏（[redaction.py:20-118](python/sglang/srt/sampling/watermarking/redaction.py#L20-L118)）：

- 启动命令：`server_args._launch_command = redact_watermark_command_line(...)`（[server_args.py:874-876](python/sglang/srt/server_args.py#L874-L876)），`--watermark-config` 值渲染为 `--watermark-config=<redacted>`，`key/key_b/keys` 渲染为 `<redacted>`；
- `/server_info` 与 metrics exporter 信息源整体过 `redact_watermark_secrets`（[http_server.py:956-966](python/sglang/srt/entrypoints/http_server.py#L956-L966)）；
- 请求日志/dump：[request_logger.py:345-402](python/sglang/srt/observability/request_logger.py#L345-L402)（按 `watermark` 字段名的容器感知脱敏，**不开水印也生效**）、[request_dump.py:73/128-129](python/sglang/srt/observability/request_dump.py#L73)。
- 残余暴露面：进程命令行（内联 JSON 可见）、客户端请求体、进程/GPU core dump —— 运营建议用仅服务器账号可读的**配置文件**传 key。

### 5.2 请求路径细节与坑

- `watermark` 在 `/generate` 中放顶层或 `sampling_params` 二选一；`--preferred-sampling-params` 中含 `watermark` 直接启动报错（[serving_hook.py:547-550](python/sglang/srt/arg_groups/serving_hook.py#L547-L550)）。
- 顶层 `obj.watermark` 与 `sampling_params.watermark` 同时出现 → TokenizerManager 报错；list 形式按 batch/parallel_sample_num 展开。
- 水印请求 + beam search 不兼容（请求期拒绝）。
- slot 重用：新请求重置该 `req_pool_idx` 全部水印状态；retraction 重新 prefill 时从已接受 output 重建 distinct-context 历史。
- 未完成的 Prefill 分块既不 seed 也不 commit。最后一块先 seed，再提交首个输出 Token。

### 5.3 NPU 支持

- synthid：显式允许 CUDA/NPU；NPU 上走 PyTorch 参考实现（无 Triton）。
- gumbel：Triton 选择器（TextSeal 改编）用于有限 top-k（≤8192）路径；NPU 无该 Triton 内核时依赖 PyTorch 路径。启动校验层面水印只允许 `--device cuda|npu`。

### 5.4 兼容性速查

| 维度 | gumbel | synthid |
| --- | --- | --- |
| 请求级 key / context_window | 支持 | 不支持（必须显式 `enabled`） |
| 服务端必填 | 无（无 key 时仅请求自带 key 可打标） | `keys` |
| 设备 | cuda / npu | cuda / npu（NPU 走 PyTorch 路径） |
| 请求级粒度 | 混批独立配置与状态 | 同（但仅 enabled 位） |
| 投机 | NGRAM/EAGLE/EAGLE3/NEXTN/DSPARK/DFLASH（按 §4.2 校验） | EAGLE/EAGLE3（topk=1）或支持块验证的算法，草稿宽度≤8 |
| 快路径 | CUDA 有限 top-k 的 TextSeal 选择器，仍由原生采样器输出 Token | `num_candidates≤1024` + Triton + TP=1 全行开启 |
| 检测器 | 内置（可独立部署） | 无内置检测端点 |
| PD | 支持（policy 哈希 + decode seed） | 同 |

### 5.5 同名概念区分（易混淆点）

仓库中还有两处与本文参数**无关**的 "watermark"：

1. **KV 传输流控水位**：`disaggregation/nixl|mooncake conn.py` 中的 `handle_watermark_msg / watermark_cv` 是 KV staging 传输的高水位流控信号，与文本水印无关；
2. 缓存/内存管理中的"水位线"概念（如 host pool 水位），属容量管理术语。

判定方法：文本水印相关符号全部收敛在 `sglang/srt/sampling/watermarking/` 包与 `arg_groups` 参数组、`kernels/ops/sampling/textseal_selector.py|synthid*` 内核。

### 5.6 关键文件索引

| 文件 | 职责 |
| --- | --- |
| [arg_groups/fields/exec_.py:91-158](python/sglang/srt/arg_groups/fields/exec_.py#L91-L158) | 三参数与 12 个派生字段定义 |
| [arg_groups/serving_hook.py:38-51](python/sglang/srt/arg_groups/serving_hook.py#L38-L51) | config 解析→派生字段声明 |
| [arg_groups/validation_hook.py:51-134](python/sglang/srt/arg_groups/validation_hook.py#L51-L134) | 启动约束矩阵 |
| [sampling/watermarking/config.py](python/sglang/srt/sampling/watermarking/config.py) | key 解析、JSON 配置加载、请求对象、协议上限 |
| [sampling/watermarking/runtime.py](python/sglang/srt/sampling/watermarking/runtime.py) | 引擎入口与唯一算法分发点 |
| [sampling/watermarking/interface.py](python/sglang/srt/sampling/watermarking/interface.py) | 算法中立契约（WatermarkAdapter/Engine/Sample/Verify/Prefill） |
| [sampling/watermarking/batch_layout.py](python/sglang/srt/sampling/watermarking/batch_layout.py) | 每步 seed/commit 行掩码 |
| [sampling/watermarking/redaction.py](python/sglang/srt/sampling/watermarking/redaction.py) | 密钥脱敏 |
| [sampling/watermarking/gumbel/*](python/sglang/srt/sampling/watermarking/gumbel) | algorithm（哈希+选择+force）、state（环+历史）、adapter、detector |
| [sampling/watermarking/synthid/*](python/sglang/srt/sampling/watermarking/synthid) | algorithm（SynthIDConfig+Tournament）、state、watermark（fused sample）、adapter |
| [kernels/ops/sampling/textseal_selector.py](python/sglang/kernels/ops/sampling/textseal_selector.py) / [synthid.py](python/sglang/kernels/ops/sampling/synthid.py) / [synthid_triton.py](python/sglang/kernels/ops/sampling/synthid_triton.py) | Triton 内核与上限常量 |
| [model_executor/model_runner.py:827-842](python/sglang/srt/model_executor/model_runner.py#L827-L842) | 引擎创建与注入 |
| [sampling/sampling_params_pool.py](python/sglang/srt/sampling/sampling_params_pool.py) | 参数表水印槽位、写表、gather |
| [sampling/sampling_pipeline.py](python/sglang/srt/sampling/sampling_pipeline.py) | 采样/verify 阶段的水印注入 |
| [disaggregation/decode.py / prefill.py / common/conn.py](python/sglang/srt/disaggregation) | PD 策略哈希与状态 seed |
| [examples/watermark/detection_server.py](examples/watermark/detection_server.py) | 独立检测 HTTP 服务 |
| [docs/docs/advanced_features/text_watermarking.mdx](docs/docs/advanced_features/text_watermarking.mdx) / [synthid_text_watermarking.mdx](docs/docs/advanced_features/synthid_text_watermarking.mdx) | 运营指南与兼容矩阵 |

### 5.7 局限性（README §Limitations）

- greedy 生成无水印信号；短文本/低熵文本统计功效弱（熵门控用信号换普通采样）。
- 改写、翻译会抹除信号；编辑减少可用 context。
- 32 位 Murmur 派生哈希**不是密码学 PRF**：持钥者可检测并伪造水印。
- Gumbel 检测需要密钥、匹配的上下文窗口和输出 Token ID。只有文本时才需要 Tokenizer，重新编码可能无法复现原序列。
- 生成在 context 历史预算耗尽后不再 force；32 位 hash 碰撞与宽投机树的保守跨 sibling 抑制只会降低信号。
- 无限 top-k 全词表排序有吞吐代价；不支持组合一律 fail-closed。

---

### 5.8 如何验证策略和定位采样开销

| 观察到的现象 | 建议先检查的变量 | 对应代码或测试 |
| --- | --- | --- |
| 启动成功但默认请求没有信号 | `default_enabled`、`enforce_all`、请求是否省略、是否有可用密钥 | [Gumbel 请求隔离与退出策略测试](test/registered/e2e/openai_server/test_watermark.py#L118) |
| 请求已启用但整批没有进入 apply | 规范化后的 `top_k`、`watermark_candidates_host`、是否走融合采样 | [运行时构建行信息](python/sglang/srt/sampling/watermarking/runtime.py#L96) |
| Gumbel 进入 force 但仅部分位置打标 | `eligible`、重复上下文、剩余预算、截断后最大概率 | [状态测试](test/registered/kernels/ops/sampling/test_watermark_state.py) 和 [选择器测试](test/registered/kernels/ops/sampling/test_watermark_selector.py) |
| SynthID 混批或分块时表现不同 | `rows.indices`、`seed_rows`、`commit_rows`、`num_calls` | [混批及分块测试](test/registered/e2e/openai_server/test_synthid_watermark.py#L124) |
| 仅在 NPU 环境需要复核 | 先确认实际进入的设备分支，再分别验证算子与端到端请求 | [NPU 算子测试](test/registered/kernels/ops/sampling/test_npu_watermark.py) 和 [NPU 功能测试](test/registered/npu/basic_function/sampling/test_npu_watermark.py) |

**测量开销时应先固定模型、并发、输入输出长度与非贪心采样参数。** 对同一算法依次测量关闭服务端水印、创建引擎但所有请求关闭、所有请求开启、部分请求开启四种情况。前两组的差异反映初始化后常驻状态和请求管理成本，后两组有助于定位逐步采样及混批路径的成本。记录显存、首 Token 延迟、每输出 Token 耗时和输出吞吐量，并注明实际使用的设备和快路径。

例如普通解码时，若 logits 为 FP32、Batch 为 128、词表大小为 151936，完整副本占 `128 × 151936 × 4 / 2²⁰ ≈ 74.2 MiB`。这是单次张量副本的容量估算。开启 `return_logprob` 还可能让 SynthID 退出融合路径，比较时应单独控制这个变量。本文示例依据源码演算，未运行设备基准测试。

## 6. 从文本溯源到首个生成 Token

以下数值按本仓库的哈希、整数溢出和概率更新公式独立复算，使用公开示例密钥。候选分布是假设值，哈希与 g 值由指定输入计算得出。§4.5、§4.6 的手算示意使用了另一组人为指定的 u 和 g。

### 6.1 实际能回答什么问题

假设某平台收到一段转载文本，原始请求 ID、HTTP 头和文件元数据都已丢失。若生成服务使用已知策略，平台仍可以用匹配的检测器检查文本是否带有该策略的统计信号。运营团队也可以抽检已知由服务生成的长文本，核实切换采样后端、更新配置或启用混批后，检测信号是否仍然存在。

单条文本的检测结果只提供统计证据。短文本、贪心采样、重复上下文及大幅改写都可能使信号不足。检测阳性不能单独证明作者、具体模型或账号，阴性也不能排除 AI 生成。若要区分服务实例，还需管理密钥与服务的对应关系，并控制请求覆盖主密钥的权限。

### 6.2 Gumbel 的密钥究竟改变了什么

[生成端](python/sglang/srt/sampling/watermarking/gumbel/algorithm.py#L32) 和 [检测端](python/sglang/srt/sampling/watermarking/gumbel/detector.py#L23) 使用相同的 32 位 MurmurHash3 混合规则。记 H 为从 0 开始逐个混入 32 位整数，最后对状态异或输入字节数并执行 fmix32 的函数。单密钥路径可以写为以下伪代码。

```python
c = H(context_token_ids)                   # 只取窗口中有效的 Token
h = H([key & 0xffffffff, (key >> 32) & 0xffffffff, c, token_id])
u = (h + 0.5) / 2**32
score = log(u) / p if p > 0 else -inf
```

上下文 `[101,102,103,104]` 得到 `c=1796349629`。十六进制密钥 `"2a"` 对应 42，候选 11 的哈希输入为 `[42,0,1796349629,11]`，输出 926044345，映射为 u≈0.215612。保持上下文和概率不变，只将密钥从 42 换为 43，可得下表。

| ID | p | u，密钥 42 | 得分，密钥 42 | u，密钥 43 | 得分，密钥 43 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 0.50 | 0.215612 | **−3.069** | 0.031660 | −6.905 |
| 22 | 0.30 | 0.058471 | −9.464 | 0.164857 | −6.009 |
| 33 | 0.15 | 0.068956 | −17.829 | 0.905511 | **−0.662** |
| 44 | 0.05 | 0.768185 | −5.275 | 0.917211 | −1.728 |

密钥改变候选的伪随机得分，赢家从 11 变成 33。检测时只需要对实际出现的 Token 重算 u，累计 `−ln(1−u)`，无需重跑模型获取 p。检测器检验许多位置上的总体偏向，单个赢家的 u 不一定很大。密钥用于复现选择偏好，文本本身始终可读。

### 6.3 SynthID 的 keys 用了两次

1. [compute_hash_iv](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L46) 按给定顺序把所有密钥打包为小端有符号 int64，取 SHA-256 摘要，按大端整数解释并对 `2^63−1` 取模。结果是每次计算上下文哈希的初始值。改变一把密钥或调换顺序，通常都会改变所有层的输入。
2. [compute_g_values_torch](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L112) 先混入上下文和候选 ID，再分别混入每把密钥。每个候选每层得到一个二值 g。各层的 g 可并行计算，概率则逐层更新。每个位置使用整组密钥，没有轮流抽取某一把的过程。

具体地，按 [内核常量](python/sglang/kernels/ops/sampling/synthid.py#L3)，令 `F(x,y)=(x+y)×6364136223846793005+1`，每步按有符号 int64 回绕。由初值逐个混入上下文 Token 得到 c。每个候选 i 和层 d 先算 `x=F(F(c,i),keys[d])`，再执行 12 轮 `x=F(x,1)>>5`，最后取 `g=(x>>30)&1`。

### 6.4 首个输出如何参与 SynthID

沿用 §4.6.1 的密钥 `[654,400,836,123]`，但将 `skip_first_ngram_calls` 改成 **false**。[build_prefill](python/sglang/srt/sampling/watermarking/synthid/adapter.py#L117) 传入的是 `req.output_ids`。新请求没有已生成 Token，[seed](python/sglang/srt/sampling/watermarking/synthid/state.py#L49) 把上下文、历史、游标和计数清零。模型根据 Prompt 产生首步 logits，水印模块则以四个 0 作为起始上下文，逐个尝试候选 ID。无需提前知道首个输出，也不会向 Prompt 或 KV Cache 插入四个 Token。

本例初值为 `8697477082750937784`，依次混入四个 0 后得到 `−6583210015028544444`。它与清零的历史不匹配，首步可执行 Tournament。若仅有以下四个正概率候选，则计算结果为：

| 候选 ID | 四层 g | 初始概率 | 第 1 层后 | 第 2 层后 | 第 3 层后 | 第 4 层后 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 0,0,1,1 | 0.50 | 0.350 | 0.350 | 0.540750 | 0.691051 |
| 22 | 1,0,0,0 | 0.30 | 0.510 | 0.510 | 0.277950 | 0.077256 |
| 33 | 0,0,1,1 | 0.15 | 0.105 | 0.105 | 0.162225 | 0.207315 |
| 44 | 0,0,0,1 | 0.05 | 0.035 | 0.035 | 0.019075 | 0.024377 |

第二层所有 g 都为 0，概率保持不变。最终按最后一列抽样，概率最大者也不保证被选中。若依次提交 t1、t2、t3、t4，水印窗口按下表推进。表中假设没有重复哈希，且请求满足非贪心等条件。

| 待生成 | 生成前的窗口 | skip=false | skip=true |
| --- | --- | --- | --- |
| t1 | [0,0,0,0] | 参与 | 跳过 |
| t2 | [0,0,0,t1] | 参与 | 跳过 |
| t3 | [0,0,t1,t2] | 参与 | 跳过 |
| t4 | [0,t1,t2,t3] | 参与 | 跳过 |
| t5 | [t1,t2,t3,t4] | 参与 | 参与 |

同一组密钥下，各个新请求的零窗口相同，同一候选 ID 在首步得到的 g 也相同。但 Prompt 会改变候选集合和概率，因此首个输出仍可不同。

### 6.5 context_history_size 记录的是哪些历史

[状态提交和查重](python/sglang/srt/sampling/watermarking/synthid/state.py#L218) 分开维护两组数据。`ngram_len−1` 决定当前窗口有多少个 Token，`context_history_size` 决定每个请求保留多少个先前窗口的 int64 哈希。默认 1024 个哈希占每个槽位 8 KiB，不含其他状态。

假设容量为 3，A、B、C、D 代表不同窗口的哈希。下表按从旧到新列出逻辑历史，所有步骤均已通过初始跳过条件。

| 本步哈希 | 是否执行重加权 | 提交后的历史 |
| --- | --- | --- |
| A | 是 | A |
| B | 是 | A, B |
| A | 否，命中历史 | A, B, A |
| C | 是 | B, A, C |
| D | 是 | A, C, D |
| B | 是，原 B 已被覆盖 | C, D, B |

关键区别在于查询时使用 `eligible & ~repeated`，提交时使用 `committed & eligible`。重复位置虽然跳过重加权，仍会把该窗口哈希再次写入环形历史。容量控制去重能回看多远，既不限制输出长度，也不会在写满后永久关闭水印。

## 7. 文本水印 Q&A

### Q1. 给生成文本加水印有什么现实意义？

**A. 即使请求 ID 和文件元数据已经丢失，仍有机会从文本本身检测生成来源的统计信号。** 例如，平台拿到一段被转载的文章，可以用对应密钥和检测器检查它是否具有某个服务的采样偏好。服务团队也可以在更换采样后端后，抽检水印是否仍然生效。

检测结果不能单独证明作者身份或具体模型。短文本、贪心生成和大幅改写都可能让信号不足。检测原理和应用边界见 §4.9、§6.1。

### Q2. Gumbel 的伪随机值怎么算？密钥有什么用？

**A. 密钥让生成端和检测端能够对同一个上下文、同一个候选 Token 复算出相同的伪随机值。** 文本仍然可直接阅读，无需解密。

1. 将最近的有效 Token ID 按顺序混合，得到 32 位上下文哈希。
2. 依次混入密钥低 32 位、高 32 位、上下文哈希和候选 Token ID，得到该候选的 32 位哈希值 h。
3. 用 `u = (h + 0.5) / 2^32` 映射到开区间 (0,1)。生成时在正概率候选中选择 `ln(u) / p` 最大的 Token，其中 p 是过滤后归一化的概率。

在 §6.2 的例子中，只把密钥从十六进制 `2a` 换成 `2b`，赢家就从 Token 11 变成 33。检测器只需对实际出现的 Token 复算 u，跨多个位置累计 `−ln(1−u)`，无需重新运行模型。参见[生成端](python/sglang/srt/sampling/watermarking/gumbel/algorithm.py#L32)和[检测端](python/sglang/srt/sampling/watermarking/gumbel/detector.py#L227)。

### Q3. SynthID 的密钥数量由 Transformer 层数决定吗？

**A. 两者相互独立。** Transformer 层数由模型结构决定。SynthID 在模型输出 logits 之后执行，`len(keys)` 决定每个符合条件的采样位置要进行多少轮概率重加权。

例如，80 层模型配置 `keys=[654,400,836,123]`，仍然只执行 4 轮 Tournament。当前实现支持 1～64 把互不相同的有符号 64 位整数密钥。参见 [SynthIDConfig](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L60)。

### Q4. SynthID 每层计算 g 时用一把密钥，还是所有密钥？

**A. 全部密钥共同决定初始值，每层再直接使用自己的那一把。** 以四把密钥为例，先按给定顺序用整组密钥计算 `hash_iv`，再混入上下文和候选 Token ID，得到各层共享的候选哈希。四层分别混入 654、400、836、123，得出四个二值 g。

各层的 g 可以并行计算，概率更新则有先后顺序。第 2 层用第 1 层更新后的概率计算自己的 `g_mass`。因此只换一把密钥也可能通过公共初始值改变其他层的 g。§6.3～§6.4 给出了[这段计算](python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L112)的逐层数值。

### Q5. context_history_size 有什么作用？它和 ngram_len 有什么区别？

**A. `ngram_len` 决定当前看多少个 Token，`context_history_size` 决定向前查多少条上下文哈希记录。**

以默认值为例，`ngram_len=5` 表示最近 4 个已提交输出 Token 与当前候选组成一个 5-gram。`context_history_size=1024` 表示每个请求用环形缓冲区保存最近 1024 条符合记录条件的上下文哈希。当前窗口命中历史时跳过重加权，避免反复施加相同偏好。

重复窗口仍可能再次写入历史。写满后旧记录被覆盖，先前的窗口便可能重新参与水印计算。该参数不会限制输出长度。环形覆盖示例见 §6.5，代码见[状态提交与查重](python/sglang/srt/sampling/watermarking/synthid/state.py#L218)。

### Q6. Prefill 后还没有输出，skip_first_ngram_calls=false 时怎么生成第一个 Token？

**A. 模型用完整 Prompt 计算首步 logits，SynthID 用全零窗口给各个候选计算 g。** 两者使用不同的上下文。零只出现在水印状态中，不会被插入 Prompt 或 KV Cache。

以 `ngram_len=5` 为例，新请求的 `output_ids=[]`，[初始化](python/sglang/srt/sampling/watermarking/synthid/state.py#L49)后的窗口是 `[0,0,0,0]`。对候选 11 可以先计算 `[0,0,0,0,11]` 的 g，对候选 22 同理。完成重加权后再抽样。若实际选中 11，提交后窗口变为 `[0,0,0,11]`。

当开关为 `false` 时，首步即可参与重加权，仍需通过非贪心和查重等判断。设为 `true` 时，前 4 个输出照常提交，从第 5 个 Token 开始才有资格重加权。完整窗口变化见 §6.4。

### Q7. 水印会改变输出，是否也会影响任务准确率？

**A. 会有这种可能。** 水印不修改模型权重。给定相同前缀时，干预发生在采样阶段。一旦选中了不同的 Token，下一步模型看到的前缀就会变化，后续推理和最终答案都可能随之改变。

| 算法 | 单步概率性质 | 对实际任务的含义 |
| --- | --- | --- |
| Gumbel | 假设各候选的 u 独立且均匀，某候选胜出的概率等于其过滤后的 p | 固定密钥和上下文会复现特定偏好，无法保证固定测试集上的正确率不变 |
| SynthID | 固定密钥下逐层重加权，`num_candidates` 还可能截断候选集合 | 某个正确答案的概率可能上升或下降，具体影响需要实测 |

例如，假设正确答案恰好对应一个 Token，当前概率为 0.90，其他候选合计 0.10。若该层正确项的 g 为 0、其余均为 1，则 `g_mass=0.10`，正确项概率变为 `0.90 × (1−0.10) = 0.81`。若 g 全部取反，概率则变为 `0.90 × (2−0.90) = 0.99`。这是单步概率的变化，不能直接换算成整套题的准确率变化。

**如何验证精度影响？** 固定模型、题集和采样参数，在相同的非贪心配置下比较关闭水印、开启 Gumbel 和开启 SynthID 三组。使用多组密钥并重复采样，同时报告任务准确率、检测率和误检率。另设 `temperature=0` 或 `top_k=1` 作为旁路对照。这两种配置会跳过水印选择，即使 `enforce_all=true` 也无法用它们衡量实际打标的影响。这里给出的是评测方法，尚无实机准确率数据。

### Q8. 拿到一段模型输出，怎么判断它有没有水印？

**A. 用生成时的密钥，逐个检查模型实际选中的 Token，再看整段输出是否持续符合这把密钥产生的选词规律。** 生成时要比较同一位置的多个候选，检测时只需沿着已经生成的序列往后看。

例如，前四个 Token 是 `[101, 205, 306, 408]`，模型接着选了 `502`。检测器用这个窗口、密钥和 `502` 重算一次分数。下一步窗口变成 `[205, 306, 408, 502]`，再给下一个实际输出打分。检测器无需知道当时有哪些落选的候选，也无需保存生成时的随机数、logits 或模型权重。

单个 Token 恰好符合规律很常见。只有在足够多的有效位置上观察到明显偏向，才有证据支持文本携带对应水印。**未检出只说明当前证据不足，不能据此判定文本由人类撰写。**

### Q9. 检测需要哪些输入？只有文字，没有原始 Prompt 可以吗？

**A. 优先保留原始输出 Token ID。** 只有文字时，用生成模型的 Tokenizer 重新编码，避免额外添加特殊 Token。若文本经过编辑、截断或移除了思考内容，重建的上下文可能与生成时不同。

| 检测输入 | Gumbel | SynthID |
| --- | --- | --- |
| 密钥 | 使用该请求实际生效的 `key`。请求指定的密钥优先于服务端默认密钥。双密钥联合检测还要匹配 `key_b` 和 `mixing_probability` | 使用服务端相同且顺序一致的 `keys`。请求可控制开关，不能覆盖密钥 |
| 上下文配置 | 匹配 `context_window` | 匹配 `ngram_len`、`context_history_size` 和 `skip_first_ngram_calls` |
| 原始 Prompt | 可选。提供时只用末尾的窗口；缺失时跳过开头最多 `context_window` 个输出 Token | 不需要。按生成顺序从全零窗口开始更新状态，见 Q6 |

例如，Gumbel 单密钥检测可以直接使用 [WatermarkDetector](python/sglang/srt/sampling/watermarking/gumbel/detector.py)。下例假设生成时窗口为 4，且使用示例密钥。

```python
from sglang.srt.sampling.watermarking import WatermarkDetector

detector = WatermarkDetector(key="0123456789abcdef", context_window=4)
result = detector.detect_tokens(
    choice["response_token_ids"],
    prompt_token_ids=choice.get("prompt_token_ids") or [],
)
stats = result.combined
print(stats.num_contexts, stats.z_score, stats.p_value)
```

其中 `choice` 取自开启 `return_token_ids=True` 后的聊天响应 `response.json()["choices"][0]`。只有文字时可改用 `detector.detect_text(text, tokenizer)`。

### Q10. Gumbel 为什么重新计算 u？为什么用 −ln(1−u) 打分？

**A. 相同的密钥、上下文和 Token ID 会产生相同的 u。** 生成时，Gumbel 比较候选的 `ln(u) / p`，取最大值。在候选概率 p 相同的条件下，u 越接近 1，越容易胜出。检测时只需重算胜出者的 u，衡量这个值在无水印情况下有多罕见。

假设无水印时 U 在 (0, 1) 上均匀分布，随机得到至少 u 的概率就是 `1−u`。对它取负自然对数，越罕见的结果贡献越大。例如，u 为 0.90 时得 2.30 分，u 为 0.99 时得 4.61 分。

在上述假设下，单项得分服从均值和方差均为 1 的指数分布。对 N 个独立有效位置累加得到 S，无水印时预期总分为 N，标准差为 √N。因此 [Gumbel 检测器](python/sglang/srt/sampling/watermarking/gumbel/detector.py) 计算 **Z = (S − N) / √N**，并用 Gamma 分布计算上尾概率。

### Q11. SynthID 如何检测？需要重做生成时的多轮概率调整吗？

**A. 只需对实际输出的 Token 逐层重算 0 或 1 的 g 值。** 生成时，每层都根据 g 调整候选概率，使 g 为 1 的候选更容易入选。检测时复现上下文更新和重复位置跳过规则，统计所有有效位置、所有密钥层中 1 所占的比例。

例如，某个 Token 在三层密钥下得到 `[1, 0, 1]`，这个位置的平均值就是 2/3。设整段平均值为 ḡ，N 为有效位置数，K 为密钥层数。[SGLang 测试工具](python/sglang/test/synthid_utils.py) 先用 `synthid_g_values(output_ids, config)` 计算每个有效位置的均值，再用 `synthid_z_score(g_values, len(config.keys))` 计算 **Z = 2 × (ḡ − 0.5) × √(N × K)**。没有有效位置时应报告样本不足。

### Q12. Z-score 多高算检出？为什么 256 Token 有时不够？

**A. Z-score 表示观测分数比无水印时的预期高出多少个标准差。** Z 为 4 不代表有 96% 的概率来自 AI。两种算法的打分方式不同，不能直接按 Z 的大小比较算法优劣。

| [NPU 端到端测试](test/registered/npu/basic_function/sampling/test_npu_watermark.py) | 用例判定条件 |
| --- | --- |
| Gumbel 默认密钥与请求级密钥覆盖 | 有效上下文至少 100 个，正确密钥 Z ≥ 5，且比错误密钥至少高 4 |
| SynthID 开启水印 | Z > 4 |
| SynthID 请求关闭水印 | Z 的绝对值 < 4 |

以 SynthID 为例，若 K = 30、ḡ = 0.52，256 个有效位置得到 Z ≈ 3.51，512 个得到 Z ≈ 4.96。即使平均信号强度不变，前者也会低于测试阈值。重复上下文还可能让有效位置少于输出 Token 总数。

这些阈值用于回归测试。实际部署时，应使用目标模型、采样设置和不同文本长度，分别收集开启和关闭水印的样本，再根据可接受的误报率选择阈值。

## 8. 总结

**排查水印是否生效时，按“服务端是否建引擎 → 请求是否启用 → 本批是否有候选行 → 当前位置是否通过算法门控 → 最终输出是否提交”依次检查。** `--watermark-algorithm` 选择整台服务的算法，`--watermark-config` 提供密钥、默认策略和门限，`--enable-watermark` 允许创建运行时状态。只看启动命令无法判断某个 Token 是否携带水印。
