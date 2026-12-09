# SGLang Prefill Delayer 参数分析

> 分析对象：`--prefill-delayer-mode` / `--prefill-delayer-fill-ratio` / `--prefill-delayer-stall-ticks` / `--prefill-delayer-ttft-ticks` / `--prefill-delayer-kv-high-watermark`
>
> 代码基线：`python/sglang/srt/arg_groups/fields/schedule.py`、`python/sglang/srt/managers/prefill_delayer.py`、`python/sglang/srt/managers/scheduler.py`
>
> **适用范围说明**：本文的参数总览、调用链与决策表分析以**新增的 `coalesce` 模式**为主线——`--prefill-delayer-fill-ratio` / `--prefill-delayer-stall-ticks` / `--prefill-delayer-ttft-ticks` / `--prefill-delayer-kv-high-watermark` 四个参数仅在 coalesce 模式下生效；默认的 `legacy` 模式仅在背景介绍与 `--prefill-delayer-mode` 一节作对照说明，其自身参数（`max_delay_passes` 等）不在本文展开范围。

---

## 1. 背景：为什么需要 Prefill Delayer

在 DP attention（每个 DP rank 独立调度）场景下，prefill 与 decode 的核心矛盾：

- **prefill 打断 decode**：一个 prefill pass 挤占 GPU，导致 decode 批的 token 间延迟（ITL）尖刺；
- **小批 prefill 浪费算力**：队列里只有一个 500 token 的小请求时，单独为它跑一个 prefill pass，GPU 利用率极低；
- **DP 步调问题**：DP attention 要求所有 rank 在同一 pass 内步调一致，某 rank 频繁插入 prefill 会干扰其它 rank 的 decode 节奏。

Prefill Delayer 的思路（源自 ATOM 论文的决策表，`decide_coalesce` docstring 明确标注 "ATOM's prefill_delayer decision table without its cost gate"）：**主动把 prefill 扣住几个 pass，等排队请求攒成更大的批再一起放行**，用可预算的 TTFT 代价换取更大的 prefill 批和更规整的 prefill/decode 交替节奏。

两种实现模式（`--prefill-delayer-mode`）：

| 模式 | 决策时机 | 决策依据 | 相关参数 |
|---|---|---|---|
| `legacy`（默认） | PrefillAdder 内部，按槽位/队列触发 | running 槽位数、队列长度、token 低水位 | `max_delay_passes` / `token_usage_low_watermark` / `queue_min_ratio` / `max_delay_ms` |
| `coalesce` | 每 pass 排队后集中协商一次（本文重点） | DP 组级状态表 + 决策表 | 本文的 4 个 coalesce 参数 |

---

## 2. 参数总览

| 参数 | 默认值 | 生效模式 | 一句话作用 |
|---|---|---|---|
| `--enable-prefill-delayer` | `False` | 两者 | 总开关，不开则其余参数全部无效 |
| `--prefill-delayer-mode` | `legacy` | 两者 | 选择决策引擎：`legacy`（槽位/队列触发）或 `coalesce`（组级凑批协商） |
| `--prefill-delayer-fill-ratio` | `0.9` | 仅 coalesce | **凑批目标**：组内 pending token 达到 `ratio × chunk × 可建批 rank 数` 就放行 |
| `--prefill-delayer-stall-ticks` | `10` | 仅 coalesce | **无进展兜底**：连续 N 个 pass 组内 prefill 工作量无增长则放行 |
| `--prefill-delayer-ttft-ticks` | `200` | 仅 coalesce | **绝对上限**：已就绪的组最多被 hold N 个 pass 后强制放行（同时决定 partial 半价阈值） |
| `--prefill-delayer-kv-high-watermark` | `0.9` | 仅 coalesce | **内存压力兜底**：任一可建批 rank 的 KV 用量达到该值立即放行 |

参数定义位于 [schedule.py L289-L356]；官方参数表见 [server_arguments.mdx L649-L715]。

---

## 3. 整体代码调用顺序图

### 3.1 启动期：参数装配链

```mermaid
flowchart LR
    A[ServerArgs<br/>CLI 参数解析] --> B[schedule.py L289-L356<br/>参数定义与默认值]
    B --> C[Scheduler.__init__<br/>scheduler.py L1711-L1740]
    C --> C1{"enable_prefill_delayer?<br/>非 decode 引擎?<br/>chunk_tokens > 0?"}
    C1 -- 否 --> X[不创建 delayer<br/>所有参数无效]
    C1 -- 是 --> D[PrefillDelayer.__init__<br/>prefill_delayer.py L184-L280]
    D --> D1{"prefill_delayer_mode == 'coalesce'?"}
    D1 -- "legacy" --> L[走 legacy 路径<br/>coalesce 参数被忽略]
    D1 -- "coalesce" --> E["CoalesceParams(<br/>  chunk = chunked_prefill_size,<br/>  interval = prefill_decode_interval,<br/>  fill_ratio / stall_ticks /<br/>  ttft_ticks ← CLI 参数<br/>)<br/>L256-L263"]
    E --> F[_kv_high_watermark ← CLI<br/>L264]
    E --> G[初始化 CoalesceState<br/>与 all-gather 缓冲区<br/>设备后端或 CPU gloo, L223-L243]
    E --> H["coalesce 模式下<br/>scheduler 侧 prefill_decode_interval 清零<br/>（decode 保护间隔归 delayer 所有）"]
```

要点：

- coalesce 模式**接管** `--prefill-decode-interval`：scheduler 侧的间隔计数清零，decode 保护改由 delayer 的 `interval_remaining` 状态机实现（见 4.2 决策表第 2 行）。
- all-gather 通道选择（[prefill_delayer.py L223-L233]，镜像 DP attention 的 [dp_attn.py L770-L783]）：关闭 overlap 调度或显式设 `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` 时走**设备侧 group**（`tp_group.device_group` + `tp_group.device`），否则走 CPU 侧 group（`tp_group.cpu_group`，gloo）。
- **NPU 路径**：设备侧 group 的通信后端由平台决定（[device_mixin.py L88-L96]）——CUDA 走 NCCL，**Ascend NPU 走 HCCL**（若 `SGLANG_ZBAL_LOCAL_MEM_SIZE > 0` 则为 zbal）。注意该 env 名中的 "NCCL" 是历史命名，实际语义是"设备侧 gather"：它描述的是用 `device_group` 而非 CPU group，后端类型随设备变化。CPU 侧路径（gloo）与设备无关，NPU 上行为一致；其余决策逻辑（`decide_coalesce`、状态机、metrics）均为设备无关的纯 CPU 代码。
- `dp_size` 取 `num_dp_ranks`（仅 `attn_dp_enabled` 时），否则为 1——非 DP attention 下 coalesce 退化为单 rank 决策，align 门恒满足。

### 3.2 运行期：每个 forward pass 的协商链

每个 pass = scheduler 主循环的一次迭代 = 一次 forward。协商发生在**排队之后、建批之前**：

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler (每个 DP rank)
    participant E as SinglePassExecutor
    participant D as PrefillDelayer
    participant DC as decide_coalesce (纯函数)
    participant G as TP组 all_gather_single

    Note over S: 本 pass 开始（get_new_batch_prefill）
    S->>S: _should_defer_prefill?（decode 保护 / legacy 间隔）
    S->>E: 创建 executor（token_usage, running_batch, 队列长度）
    Note over S: policy.calc_priority() 排队（保证前缀命中数新鲜）
    S->>S: _coalesce_pending_tokens()<br/>chunked 剩余 + 队列逐个累加，封顶 chunk
    S->>E: negotiate_coalesce(local_prefillable, pending_tokens, partial)
    E->>D: negotiate_coalesce(...)
    D->>G: 打包 6 列状态 [prefillable, running,<br/>min(pending,chunk), queue, partial, kv_high]
    G-->>D: 组内所有 rank 状态表
    D->>DC: decide_coalesce(state, params, 表)
    DC-->>D: (新 CoalesceState, allow, reason)
    D-->>E: _NegotiateOutput(output_allow, output_reason)
    E-->>S: allow?
    alt fire（allow=True）
        Note over S: PrefillAdder 组 prefill 批<br/>prepare_for_extend() → forward_mode=EXTEND
        S->>D: _arm_prefill_decode_interval() → arm_decode_interval()
    else hold（allow=False）
        Note over S: batch_to_run=None<br/>→ update_running_batch() 只跑 decode<br/>prepare_for_decode() → forward_mode=DECODE
        Note over S: waiting queue 原封不动，等下一 pass
    end
    S->>E: finalize(actual_prefill_bs)<br/>未协商则补一次 prefillable=False；记录 metrics
```

对应代码位置：

| 步骤 | 位置 |
|---|---|
| defer 时空手入组（保持每 pass 恰好协商一次） | [scheduler.py L1634-L1645] |
| executor 创建 | [scheduler.py L5047-L5066] |
| pending tokens 计算（`_shortest_prefill_work` = 原始输入 + 已生成 − 前缀命中） | [scheduler.py L5147-L5157]、[schedule_policy.py L726-L731] |
| 协商调用点（不通过则 `return None`） | [scheduler.py L5250-L5258] |
| all-gather 打包与决策 | [prefill_delayer.py L522-L569] |
| decode 间隔布防（prefill 跑完 → arm） | [scheduler.py L1647-L1665]、[prefill_delayer.py L518-L520] |
| finalize 收尾与指标 | [prefill_delayer.py L606-L621]、L677-L715 |

**"本 pass 不建批"的含义**：`return None` 意味着本轮不从 waiting queue 组 prefill 批——新请求不分配 KV、不发 forward；引擎本轮全部算力让给已有请求的 decode（[scheduler.py L4984-L4990]）。代价是排队请求 TTFT 每 hold 一个 pass 增加约一次 forward 时间。

### 3.3 协商的触发路径与 `local_prefillable` 的判定

**`negotiate_coalesce` 的调用时机**——两条互斥路径 + finalize 兜底，保证**每 rank 每 pass 恰好参与一次** all-gather + `decide_coalesce`（DP 锁步决策一致的前提）：

| 路径 | 触发点 | 上报参数 |
|---|---|---|
| 1. 主协商点 | [scheduler.py L5250-L5258]：通过协商点之前所有 admission gate 后、组批前显式调用 | `local_prefillable=True, pending_tokens=..., partial=...`（真实值） |
| 2a. gate 拦截兜底 | [prefill_delayer.py L606-L613]：`finalize` 发现未协商（`not self._called`）时补协商；调用点 [scheduler.py L5073-L5076] | `local_prefillable=False, pending_tokens=0, partial=False` |
| 2b. defer 兜底 | [scheduler.py L1634-L1645]：decode 保护 defer 未进 `get_new_batch_prefill`，直接 `finalize(0)` 空手入组 | 同上 |

```text
本 pass 开始
├─ defer（decode 保护）           → 路径 2b 补协商（prefillable=0）
├─ 进 get_new_batch_prefill：
│   ├─ 协商点之前被 gate 拦截      → 路径 2a 补协商（prefillable=0）
│   └─ 走到协商点                 → 路径 1 主协商（prefillable=1）
└─ finalize 统一兜底：not called 则补，然后记 metrics
```

[executor.negotiate_coalesce L591-L604] 开头的 assert（`coalesce and not self._called`）杜绝重复协商。两条路径的参数语义差异是关键：主协商点上报真实 pending/partial（可触发 fill/partial 门）；兜底上报全零——对 fill 门槛贡献为 0，只影响 `prefillable`/`running` 列（决策表的空转 rank 判定即来源于此）。

**`local_prefillable`（第 0 列）的判定**：`prefillable=1` ⇔ 本 rank 本 pass 走到了主协商点，即下表所有 gate 全部通过；任一拦截则由 finalize 以 `prefillable=0` 补协商：

| Gate | 位置 | 拦截条件 |
|---|---|---|
| elastic 缩容过渡 | [scheduler.py L4958-L4959] | FLIP_MASK→RECONFIG 迁移中 |
| decode 保护 defer | [scheduler.py L4963-L4965]、[L1615-L1632] | decode 保护间隔未到期，且 running batch ≥ `prefill_decode_interval_min_bs` 且有 decode 在跑（小批/空批豁免） |
| chunked_req verdict 阻塞 | [scheduler.py L5165-L5169] | PP 场景下在途 chunk 等 linker verdict 且不能提前继续 |
| 队列空 | [scheduler.py L5185-L5188] | `batch_is_full` 或 waiting_queue 为空，且无 chunked_req |
| min_free_slots 拦截 | [scheduler.py L5193-L5202] | min-free-slots delayer 判定该延迟 |
| running batch 满 | [scheduler.py L5218-L5224] | `num_allocatable_reqs ≤ 0`（max_running_requests 槽位被占满） |

三个语义边界：

1. **乐观判定，非建批保证**——`prefillable=1` 只表示"有活可尝试"：fire 之后仍要过 token budget（L5269-L5276）与 PrefillAdder 的 KV/页对齐检查，极端情况 fire 了也可能建不出批；
2. **恰好一次**（见上表）——被拦截的 rank 必须补协商，否则 all-gather 状态表缺列、DP 各 rank 决策分叉；
3. **与决策表第 1 行联动**——`num_prefillable == 0` 直接 `fire("")`，依赖每个 rank 如实上报自己的 gate 结果；上报语义错误（如明明有队列却报 0）会导致假放行。

---

## 4. 决策核心：`decide_coalesce` 决策表

### 4.1 函数签名、输入与返回值

[prefill_delayer.py L116-L181]：输入 DP 组状态表 + 当前 `CoalesceState` + `CoalesceParams`，返回三元组：

```python
def decide_coalesce(...) -> Tuple[CoalesceState, bool, str]:
```

**输入参数说明**（打包来源见 [L532-L559]）：

| 参数 | 类型 | 含义 | 来源 |
|---|---|---|---|
| `state` | `CoalesceState` | 跨 pass 状态机：`interval_remaining`（decode 保护剩余 pass 数）、`hold_ticks`、`stall`、三个 prev 快照 | delayer 自己维护，即上一 pass 的返回值 |
| `params` | `CoalesceParams` | 启动期定死的配置：`dp_size`、`chunk`、`interval`（= prefill_decode_interval）、`fill_ratio`、`stall_ticks`、`ttft_ticks` | CLI 参数，不可变 |
| `armed` | `bool` | "上一 pass 组内确实跑了 prefill"标志——True 时本 pass 的 decode 保护间隔从头重数（`remaining = params.interval`），False 时继续递减旧值 | 上 pass 组内建了 prefill 批则置位 |
| `prefillable` | `Sequence[int]` | 每 rank 一列（0/1）：本 rank 有没有可建的 prefill 工作（判定规则见 3.3） | all-gather 列 0 |
| `running` | `Sequence[int]` | 每 rank running batch 大小（在跑 decode 的请求数） | 列 1 |
| `pending` | `Sequence[int]` | 每 rank 待 prefill 的 token 数（chunked 剩余 + 队列逐个累加，已截断到 chunk） | 列 2 |
| `queue` | `Sequence[int]` | 每 rank waiting queue 长度 | 列 3 |
| `partial` | `Sequence[int]` | 每 rank 是否有在途 chunked_req（长请求切了一半） | 列 4 |
| `kv_high` | `Sequence[int]` | 每 rank KV 用量是否 ≥ `kv_high_watermark`（0/1） | 列 5 |

其中 6 个 `Sequence` 是**同一个 all-gather 张量的 6 列**——每个 rank 把自己的 `[prefillable, running, min(pending, chunk), queue, partial, kv_high]` 打包（L532-L543），`all_gather_single` 后按列拆出（L547）。函数收到的是"DP 组内所有 rank 的本 pass 状态表"，每个 rank 读同一张表、跑同一个纯函数，决策结果天然一致。

**`params.chunk` 的取值**：

```python
chunk_tokens=self.chunked_prefill_size or self.max_prefill_tokens,
```

- 正常情况 = **`--chunked-prefill-size`**（一个 prefill chunk 的 token 预算，常用值如 4096/8192）；
- `--chunked-prefill-size` 被禁用（-1）时回退 = **`--max-prefill-tokens`**；
- 两者都无效时启动期 assert 失败（coalesce 需要 `chunk_tokens > 0`。

chunk 在决策里起两个作用：fill 门槛的分母（`fill_ratio × chunk × num_prefillable`）与单 rank pending 的截断上限（超长请求不会抬高门槛，见 L136 与打包处 L536）。

**返回值**：三元组 `Tuple[CoalesceState, bool, str]`：

| 返回值 | 含义 |
|---|---|
| `CoalesceState` | 更新后的状态机（`interval_remaining` / `hold_ticks` / `stall` / 三个 prev 快照），下一 pass 传入 |
| `bool` | 本 pass 是否放行 prefill（True=fire，False=hold） |
| `str` | 决策原因标签（metrics 的 `output_reason`） |

两个闭包构造所有返回值（L153-L158）：

```python
def fire(reason):        # 放行：清零 hold_ticks / stall
    return replace(base, hold_ticks=0, stall=0), True, reason

def hold(reason, count=True):   # 继续等：count=True 时 hold_ticks+1
    ticks = state.hold_ticks + 1 if count else state.hold_ticks
    return replace(base, hold_ticks=ticks), False, reason
```

### 4.2 完整决策表（按优先级从上到下短路）

```mermaid
flowchart TD
    A["每 pass 入口：<br/>先计算 stall（L138-L143）"] --> B{"所有 rank 都不可建批?"}
    B -- 是 --> F0["fire('')<br/>组内无任何工作"]
    B -- 否 --> C{"decode 间隔未到期<br/>且组内有 decode?"}
    C -- 是 --> H1["hold('interval')<br/>hold_ticks 不增加"]
    C -- 否 --> D1{"组内没有任何 decode?"}
    D1 -- 是 --> F1["fire('no_decode')<br/>无 decode 可保护"]
    D1 -- 否 --> D2{"某可建批 rank<br/>KV 用量 ≥ kv_high_watermark?"}
    D2 -- 是 --> F2["fire('kv_high')<br/>内存压力，立即放行"]
    D2 -- 否 --> D3{"hold_ticks ≥ ttft_ticks?"}
    D3 -- 是 --> F3["fire('ttft')<br/>绝对时间上限"]
    D3 -- 否 --> D4{"有在途 chunked_req 且<br/>hold_ticks ≥ ttft_ticks/2?"}
    D4 -- 是 --> F4["fire('partial')<br/>在途请求半价放行"]
    D4 -- 否 --> D5{"存在不可建批 rank?"}
    D5 -- 是 --> D6{"存在空转 rank（不可建批且无 decode）<br/>且 stall ≥ stall_ticks?"}
    D6 -- 是 --> F5["fire('stall_unaligned')<br/>放弃等彻底空闲的 rank"]
    D6 -- 否 --> H2["hold('align')<br/>等全员对齐"]
    D5 -- 否 --> D7{"组 pending ≥<br/>fill_ratio × chunk × 可建批数?"}
    D7 -- 是 --> F6["fire('fill')<br/>凑批目标达成"]
    D7 -- 否 --> D8{"stall ≥ stall_ticks?"}
    D8 -- 是 --> F7["fire('stall')<br/>无进展兜底"]
    D8 -- 否 --> H3["hold('fill_wait')<br/>继续凑批"]
```

| 序 | 条件 | 结果 | 说明 |
|---|---|---|---|
| 1 | `num_prefillable == 0` | `fire("")` | 组内谁都没活干；fire 语义上清零计数器 |
| 2 | `interval_remaining > 0` 且组内有 decode | `hold("interval")` | **decode 保护**：刚有 rank prefill 过，先保护 N 个 pass 的 decode；`count=False`（不计入 hold_ticks） |
| 3 | `running_decode == 0` | `fire("no_decode")` | 没有 decode 就没有需要保护的对象，空等只是浪费 |
| 4 | 任一**可建批** rank KV 用量 ≥ `kv_high_watermark` | `fire("kv_high")` | 内存压力门，立即放行 |
| 5 | `hold_ticks ≥ ttft_ticks` | `fire("ttft")` | 绝对上限 |
| 6 | 有在途 chunked_req 且 `hold_ticks ≥ partial_ticks` | `fire("partial")` | `partial_ticks = max(ttft_ticks // 2, 1)`：已经处理过的长请求等待预算减半 |
| 7 | 存在不可建批 rank | 有空转 rank 且 stall 够 → `fire("stall_unaligned")`；否则 `hold("align")` | 空转 rank = 不可建批 **且** running==0，靠自己永远不会变 |
| 8 | `group_pending ≥ fill_ratio × chunk × num_prefillable` | `fire("fill")` | 凑批目标达成（**fill_ratio 唯一生效点**，L177） |
| 9 | `stall ≥ stall_ticks` | `fire("stall")` | 对齐了但凑不满，且无进展 |
| 10 | 以上都不满足 | `hold("fill_wait")` | 继续凑批 |

### 4.3 状态变量的更新规则

每 pass **入口处**（先于所有门）统一更新（L133-L151）：

```python
group_pending = sum(min(p, chunk) for p, f in zip(pending, prefillable) if f)  # 只统计可建批 rank，逐 rank 截断
work_changed = (group_pending > prev_pending            # pending token 变多
             or num_prefillable != prev_num_prefillable # 可建批 rank 数变化
             or group_queue > prev_queue)               # 等待队列变长
stall = 0 if work_changed else state.stall + 1
```

**"组内工作量无增长"的判定**：用三个组级快照与上一 pass 的 `prev_*` 比较，三个维度**任一**变化即视为"有增长"（注意 ② 用 `!=`，减少也算变化）：

| 维度 | 含义 | 变化说明什么 |
|---|---|---|
| `group_pending` | 各可建批 rank 的 pending token 之和（逐 rank 截断到 chunk） | 有新的 prefill 工作进来了 |
| `num_prefillable` | 可建批 rank 数 | 有 rank 从"没活干/在 defer"变为"有活可干"（或反向） |
| `group_queue` | 各 rank waiting queue 长度之和 | 有新请求排队 |

关键边界：

- **decode 不算工作量**——decode 只消耗 pending 的 token，不产生新的 prefill 工作；
- `hold("interval")` 期间 stall 照常累计（与走哪个 hold 分支无关）；
- 所以 `stall` 真正度量的是"**排队等 prefill 的工作已连续 N 个 pass 没有任何新东西进来**"——再等下去不会变好，放行。

| 计数器 | 何时 +1 | 何时清零 | 谁不影响它 |
|---|---|---|---|
| `hold_ticks` | `hold("align")` / `hold("fill_wait")`（有活可干却在等） | 任何 `fire` | `hold("interval")` 不计数（decode 保护不算白等）；新工作到来**不清零**（纯时间度量） |
| `stall` | 本 pass 组内工作量无增长（decode 继续跑**不算**进展） | 任何 `fire`，或工作量有增长 | 与走哪个 hold 分支无关——align/interval 期间照常累计 |

---

## 5. 参数逐一分析

### 5.1 `--prefill-delayer-mode`

- **默认值**：`"legacy"`；**可选值**：`legacy` / `coalesce`
- **定义**：[schedule.py L326-L340]
- **作用**：选择 prefill delay 的决策引擎。
  - `legacy`：在 PrefillAdder 内按槽位/队列触发延迟（参数：`max_delay_passes=30`、`token_usage_low_watermark`、`queue_min_ratio`、`max_delay_ms`，reason 为 `wait_success/no_wait/delay/wait_timeout/token_watermark`）；**本文其余 4 个参数在此模式下完全不生效**。
  - `coalesce`：每 pass 排队后集中协商一次（见第 3、4 节），决策表来自 ATOM 论文（去掉 cost gate）。
- **生效约束**：
  - 前置：`--enable-prefill-delayer` 必须开启，且当前是 prefill 侧引擎（decode-only 引擎无效）；
  - `coalesce` 要求 `chunked_prefill_size > 0`（assert，[prefill_delayer.py L253-L255]）；
  - coalesce 模式下 delayer **接管** `--prefill-decode-interval`（scheduler 侧清零），即该参数的语义从"scheduler 间隔"变为"决策表第 2 行的 `interval_remaining`"。
- **生效逻辑**：[PrefillDelayer.__init__ L251] `self.coalesce = schedule.prefill_delayer_mode == "coalesce"`，后续所有协商路径据此分叉；executor 侧同样 assert 两种模式互斥（L662-L665）。

### 5.2 `--prefill-delayer-fill-ratio`

- **默认值**：`0.9`；**建议范围**：`(0, 1.0]`（数学上可为任意 float，但 >1 会使 `fill` 永不触发、退化为纯兜底放行；≤0 等价于不做凑批）
- **定义**：[schedule.py L341-L344]；**唯一生效点**：[prefill_delayer.py L177-L178]
- **作用**：定义 coalesce 凑批的**释放目标**——组内可建批 rank 的 pending token 总量达到 `fill_ratio × chunk × num_prefillable` 时放行。语义是"每个可建批 rank 各自攒到约 `ratio × chunk` 个 token，一起放行"。
- **生效逻辑细节**：
  - `group_pending` 只统计 prefillable rank，且每个 rank 的 pending 先截断到 chunk（L136，打包时也截断，L536），超长请求不会抬高门槛；
  - 阈值随 `num_prefillable` 线性缩放：3 个可建批 rank 时门槛是 `0.9 × chunk × 3`；
  - pending 的分子是 `_shortest_prefill_work`（原始输入 + 已生成 − 前缀缓存命中），在 `policy.calc_priority` **之后**计算，前缀命中数是新鲜的；
  - 走到该判断的前提：interval/no_decode/kv_high/ttft/partial/align 六道门都没命中——即 fill 是"理想路径"，前面任何一道兜底命中都会绕过它。
- **调参**：

| 取值 | 效果 | 风险 |
|---|---|---|
| 调大（→1.0） | 每 rank 攒接近整 chunk 才放行，批更大、吞吐更好 | TTFT 变长，更多依赖 stall/ttft 兜底；频繁命中 `stall` 说明设太高 |
| 调小（如 0.1） | 很容易凑满，尽快放行 | 批碎，凑批收益下降 |
| 默认 0.9 | 留 10% 余量，避免精确凑满导致长时间差一点点 | 折中选择 |

### 5.3 `--prefill-delayer-stall-ticks`

- **默认值**：`10`；**类型**：int（设 0 会使"组已对齐但未凑满"的每个 pass 都直接 `fire("stall")`，等价于关闭凑批等待）
- **定义**：[schedule.py L345-L348]；**生效点**：[prefill_delayer.py L174-L175]（`stall_unaligned`）与 [L179-L180]（`stall`）
- **作用**：**无进展看门狗**。fill 门槛可能永远凑不满（如队列只剩几个小请求、再无新流量），若不放行则请求无限期 delay。`stall_ticks` 表示：连续 N 个 pass 组内 prefill 工作量（pending/可建批数/队列长度三者任一）无增长，就停止等待、放行现有工作。
- **两个释放点**：
  - `stall`（L179）：DP 全员可建批（对齐），但凑不满 fill 且无进展 → 放行；
  - `stall_unaligned`（L174）：存在不可建批 rank；若其中有**空转 rank**（不可建批且 running==0，既无 prefill 也无 decode，只能等天降请求），等待毫无意义 → 放行其余 rank，空转 rank 跑 idle forward 保持 DP 同步。若缺席 rank 还有 decode（running>0）则不算空转——它跑完 decode 后可能变为可建批，继续 `hold("align")` 是有意义的。
- **与 ttft_ticks 的本质区别**：stall 是**进展感知**上限——只要持续有新请求进来，`stall` 不断清零、永不触发；ttft 是**绝对**上限——不管有没有进展，等满就放。慢流量场景 stall 先触发；持续高流量场景 ttft 兜底。
- **调参**：调小 → 队列静止时更快放行，尾延迟好但凑批收益差；调大 → 更耐心，突发流量下凑批更好。观测 `output_reason="stall"` / `"stall_unaligned"` 频繁命中 → fill_ratio 偏高或流量稀疏。

### 5.4 `--prefill-delayer-ttft-ticks`

- **默认值**：`200`；**类型**：int ≥1
- **定义**：[schedule.py L349-L352]；**生效点**：[prefill_delayer.py L168-L171]；派生阈值：`partial_ticks = max(ttft_ticks // 2, 1)`（[L101-L103]）
- **作用**：**绝对上限保险丝**——一个已就绪的 prefill 组最多被 hold N 个 pass 后无条件放行。名字含义：直接为排队请求的 TTFT 最坏情况封顶（每 hold 一个 pass ≈ 多等一次 forward）。
- **hold_ticks 计数规则**（L156-L158）：`fill_wait` / `align` 计数；`interval` 不计数（主动的 decode 保护不算白等）；任何 fire 清零；新工作到来不清零（与 stall 的关键区别）。注意 `hold_ticks` 是**单一计数器**，跨 align/fill_wait 持续累计。
- **两个释放点**：
  - `ttft`（L168）：`hold_ticks ≥ ttft_ticks`，不管 fill 减没凑满、stall 有没有进展，必放；
  - `partial`（L170）：组内有在途 chunked_req（`chunked_req is not None`）且 `hold_ticks ≥ ttft_ticks/2`。**减半原因**：该长请求的前缀 KV 已占住、输出还没开始，在途时间全额计入其 TTFT，比队列里未动的新请求更亏，chunk 之间的空窗不能拖太久。
- **调参**：调大 → 极端情况凑批机会更多，但最坏 TTFT 更大；调小 → TTFT 上界收紧。需要同步意识到它还隐式控制 `partial` 半价阈值。

### 5.5 `--prefill-delayer-kv-high-watermark`

- **默认值**：`0.9`；**建议范围**：`(0, 1]`，且应低于触发 `retract_decode` / `check_decode_mem` 失败的临界点（留出 admission 余量）
- **定义**：[schedule.py L353-L356]；**装配**：[prefill_delayer.py L264]；**打标**：[L539]；**生效点**：[L166-L167]
- **作用**：**内存压力兜底**，所有压力门中优先级最高——任一可建批 rank 的 KV（token pool）使用率达到阈值，本 pass 立即放行。
- **生效逻辑**：每 rank 把自己的 `token_usage >= kv_high_watermark` 压成 0/1 塞进 all-gather 张量第 5 列；决策条件是 `any(k and f for k, f in zip(kv_high, prefillable))`——必须是"**既高压又有活可干**"的 rank：空队列的高压 rank 放不出任何 prefill，不能触发组决策。
- **为什么 KV 高了反而要立刻放行**：
  1. **凑批收益已拿不到**：KV 快满时 decode 批无法再扩（新请求进不来），继续 hold 空转；
  2. **admission 需要 KV 余量**：放行 prefill 时 PrefillAdder 要给输入分配 KV，等到 100% 连 prefill 都进不来，下一轮 decode 直接触发 `retract_decode`（在跑请求被逐出、KV 全丢、之后重付 prefill），代价远大于现在放行；
  3. **尽快完结才释放内存**：请求走完 prefill→decode→finish 才归还 KV，让排队请求进来是减压第一步。
  - 且 hold 期间 decode 每 pass 都在生成 token，KV 只会更满——所以必须在 0.9 触发而非等真正 OOM。
- **与 legacy 的对照**：legacy 用 `token_usage_low_watermark`（KV 富余才 delay 的"低水位"），coalesce 用 high watermark 作为反向兜底。
- **调参**：调大（0.95）→ 更贴近硬上限，凑批机会多一点但 retract 风险升高；调小 → 更早放弃凑批，内存安全边际大。`output_reason="kv_high"` 频繁命中 → chunked_prefill_size 偏大或流量已超内存承载。

---

## 6. 参数之间的关系

### 6.1 三层模型

```mermaid
flowchart TD
    L0["第 0 层：总开关<br/>enable_prefill_delayer + mode<br/>（不开/选 legacy → 其余 4 个参数无效）"]
    L1["第 1 层：目标<br/>fill_ratio —— 什么时候'该'放行（理想路径 fire('fill')）"]
    L2["第 2 层：三种兜底 —— 目标达不到时什么时候'必须'放行<br/>kv_high（内存状态，立即）<br/>stall_ticks（进展感知，10 pass）<br/>ttft_ticks（绝对时间，200 pass；partial 半价 100）"]
    L3["第 3 层：一票否决<br/>interval（prefill_decode_interval）—— decode 保护，优先于一切"]
    L0 --> L3 --> L2 --> L1
```

一句话：**fill_ratio 定义"等什么"，stall/ttft/kv_high 定义"等到什么程度就不许再等"，interval 定义"什么时候根本不许放"**。mode 决定整套机制是否启用以及用哪个引擎。

### 6.2 决策表中的优先级关系

```
interval  >  no_decode  >  kv_high  >  ttft  >  partial  >  align  >  fill  >  stall  >  fill_wait
(一票否决)   (空转直通)    (内存必放)  (绝对上限) (在途半价)  (全员对齐)  (凑批目标)  (无进展)  (继续等)
```

- 兜底参数排得越靠前，对 fill_ratio 的"覆盖"越强：kv_high/ttft/partial 命中时 fill 即使凑满也不作为 reason 上报；
- fill 排在兜底之后意味着：**凑批永远是"有机会就赚"，兜底保证"最坏情况有界"**。

### 6.3 计数器与参数的对应关系

| 参数 | 读的计数器 | +1 条件 | 清零条件 | 与其它参数的耦合 |
|---|---|---|---|---|
| `ttft_ticks` | `hold_ticks` | align / fill_wait hold | 任何 fire | 派生 `partial_ticks = ttft_ticks // 2` |
| `stall_ticks` | `stall` | 组工作量无增长（与走哪个门无关） | 任何 fire 或工作量增长 | 同时用于 `stall` 与 `stall_unaligned` 两个释放点 |
| `kv_high_watermark` | （无计数器，纯状态比较） | — | — | 只统计 prefillable rank；`no_decode`/`interval` 命中时轮不到它 |
| `fill_ratio` | `group_pending` | — | — | 分母 `chunk` = chunked_prefill_size，随 `num_prefillable` 缩放 |

### 6.4 相互影响的调参联动

- `fill_ratio ↑` → fill 更难触发 → `stall` / `ttft` 成为实际释放者 → 实际批大小由兜底决定；
- `ttft_ticks ↑` → `partial_ticks` 同步变大（减半关系固定）；
- `stall_ticks ≪ ttft_ticks`（默认 10 vs 200）→ 静止队列场景实际生效的是 stall；持续突发流量场景实际生效的是 ttft；
- `kv_high_watermark` 与 `chunked_prefill_size` 强相关：chunk 越大，单次 admission 需要的 KV 余量越大，watermark 需要留出更多余量。

---

## 7. 观测

### 7.1 Metrics（需 `--enable-metrics`）

| 指标 | 类型 | 内容 |
|---|---|---|
| `sglang:prefill_delayer_outcomes_total` | Counter（label: `output_reason` 等） | 每个 pass 的决策结果；coalesce reasons 见 `COALESCE_REASONS`（[prefill_delayer.py L76-L89]） |
| `sglang:prefill_delayer_forward_passes` | Histogram | 被放行的 prefill 等了多少个 pass（`wait_forward_passes = prev.hold_ticks if allow else 0`，L568） |
| `sglang:prefill_delayer_wait_seconds` | Histogram | 等待的墙钟时间 |

定义见 [metrics_collector.py L1340-L1370]，上报入口 [prefill_delayer.py L708-L710]。

**解读要点**：`fill` 占比高 → 凑批机制按设计工作；`stall`/`ttft` 占比高 → 兜底成了主力，考虑调低 fill_ratio 或加大流量；`kv_high` 占比高 → 内存是瓶颈；`interval` 占比高 → decode 保护窗口偏大。

### 7.2 常见疑问

- **hold 期间 decode 会停吗？** 不会。hold 只是"本 pass 不建 prefill 批"，decode 每个 pass 照常推进（`update_running_batch`）。
- **为什么所有 rank 能做同一决策？** 每个 pass 恰好协商一次（含 defer 时空手入组），all-gather 后各 rank 读同一张状态表跑同一个纯函数 `decide_coalesce`，结果天然一致（DP 锁步的确定性来源）。
- **fire("") 为什么也清零计数器？** 组内无工作（`num_prefillable == 0`）时没有可 delay 的对象，重置状态避免旧计数污染下一波工作。
- **pending 为什么在排队之后算？** `calc_priority` 更新了每个请求的 `num_matched_prefix_tokens`，使 `_shortest_prefill_work`（输入+生成−前缀命中）反映真实工作量，门槛估计更准。

---

## 8. 附：关键代码索引

| 内容 | 位置 |
|---|---|
| 参数定义（全部） | [schedule.py L289-L356] |
| `CoalesceParams` / `CoalesceState` / `COALESCE_REASONS` | [prefill_delayer.py L76-L114] |
| `decide_coalesce` 决策表（纯函数） | [prefill_delayer.py L116-L181] |
| `PrefillDelayer.__init__`（装配） | [prefill_delayer.py L184-L280] |
| `negotiate_coalesce`（打包 + all-gather） | [prefill_delayer.py L522-L569] |
| scheduler 创建 delayer 与前置 assert | [scheduler.py L1711-L1740] |
| 每 pass 协商调用点 | [scheduler.py L5250-L5258] |
| pending tokens 计算 | [scheduler.py L5147-L5157] |
| defer 时空手入组 / arm 间隔 | [scheduler.py L1634-L1665] |
| `update_running_batch`（decode 路径） | [scheduler.py L5818-L5916] |
| forward_mode 唯一写入口（EXTEND/DECODE/MIXED/IDLE） | [schedule_batch.py L835-L840]、L1721-L1722、L1271、L1610 |
| metrics 定义 | [metrics_collector.py L1340-L1370] |
| 官方参数表文档 | [server_arguments.mdx L649-L715] |
