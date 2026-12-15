# SGLang Prefill Delayer 参数分析
>
> **适用范围说明**：本文的参数总览、调用链与决策表分析以**新增的 `coalesce` 模式**为主线——`--prefill-delayer-fill-ratio` / `--prefill-delayer-stall-ticks` / `--prefill-delayer-ttft-ticks` / `--prefill-delayer-kv-high-watermark` 四个参数仅在 coalesce 模式下生效；默认的 `legacy` 模式仅在背景介绍与 `--prefill-delayer-mode` 一节作对照说明，其自身参数（`max_delay_passes` 等）不在本文展开范围。

---

## 1. 背景：为什么需要 Prefill Delayer

在 DP Attention 场景下，一个 rank 频繁插入小批 prefill，可能打乱整个通信组的 decode 节奏，导致**相邻输出 token 之间的时间（ITL）明显抖动**。

### 1.1 为什么各 rank 必须同步推进？

以双卡 Attention DP、MLP TP 为例。每张卡独立计算 Attention，但只持有部分 MLP 权重，需要通过集合通信汇集输入、合并结果。

- **快的 rank 要等慢的 rank。** rank 0 做 prefill 时，rank 1 即使先完成 decode 的 Attention，也要在通信处等 rank 0，本轮耗时随之增加。
- **空闲的 rank 也要参与通信。** 组内有任务时，空闲 rank 通过 IDLE 批次执行空转 forward，避免其他 rank 卡在通信处。

### 1.2 coalesce 的核心思想

**让 decode 继续推进，把零散的 prefill 请求攒成大批，尽量让各 rank 同轮执行。决策表限制凑批等待的轮数。**

- **同一 rank 合批**，摊薄算子启动和通信开销。
- **多个 rank 同时做 prefill**，减少彼此等待的时间。

代价是先到的请求可能要多等几轮，首字延迟（TTFT）随之增加。

默认的 `legacy` 模式主要解决“忙的时候先别插队”。它根据槽位和队列等条件推迟准入，达到延迟上限后就允许尝试接纳现有请求，批次仍可能很小。`coalesce` 则有明确的组级凑批目标，通常等到各 rank 都能尝试 prefill 且全组填充达标才放行。

**如果一直凑不满怎么办？** 第 4 节的 `decide_coalesce` 决策表规定了何时结束等待。没有 decode 可推进时直接放行。经过 decode 保护间隔后，KV 高水位、续块等待或凑批停滞等条件也能触发放行。即使这些条件都没触发，`ttft_ticks` 仍限制累计凑批等待轮数。保护间隔单独计数，放行后仍需通过资源准入检查，因此这个上限不能直接换算成用户看到的 TTFT。

---

## 2. 参数总览

| 参数 | 默认值 | 生效模式 | 作用 |
|---|---|---|---|
| `--enable-prefill-delayer` | `False` | 两者 | 总开关，不开则其余参数全部无效 |
| `--prefill-delayer-mode` | `legacy` | 两者 | 决策引擎：`legacy`（槽位/队列触发）或 `coalesce`（组级凑批协商） |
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



## 4. 决策核心：`decide_coalesce` 决策表

### 4.1 函数签名、输入与返回值

输入 DP 组状态表 + 当前 `CoalesceState` + `CoalesceParams`，返回三元组：

```python
def decide_coalesce(...) -> Tuple[CoalesceState, bool, str]:
```

**输入参数说明**：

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

**coalesce 先保护 decode，再判断是否需要提前放行，最后看能否凑齐一批。** 有可建批的 rank 时，按以下顺序判断。

1. **这轮能插入 prefill 吗？** 组内仍有 decode 且保护间隔未结束时，继续 decode。保护间隔内的等待不计入 `hold_ticks`。
2. **还值得等吗？** 组内已无 decode、任一可建批 rank 达到 KV 高水位，或累计等待达到普通请求或续块的上限时，直接放行。
3. **凑够了吗？** 全员就绪且组内填充率达到 `fill_ratio` 就放行。填充不足时，停滞达到 `stall_ticks` 也可放行。若尚未全员就绪，停滞放行还要求至少一个未就绪的 rank 没有 decode 在跑。

```mermaid
flowchart TD
    A["每 pass 入口：<br/>先计算 stall（L138-L143）"] --> B{"所有 rank 都不可建批?"}
    B -- 是 --> F0["fire('')<br/>组内无可建批的 rank"]
    B -- 否 --> C{"decode 间隔未到期<br/>且组内有 decode?"}
    C -- 是 --> H1["hold('interval')<br/>hold_ticks 不增加"]
    C -- 否 --> D1{"组内没有任何 decode?"}
    D1 -- 是 --> F1["fire('no_decode')<br/>无 decode 可保护"]
    D1 -- 否 --> D2{"某可建批 rank<br/>KV 用量 ≥ kv_high_watermark?"}
    D2 -- 是 --> F2["fire('kv_high')<br/>内存压力，立即放行"]
    D2 -- 否 --> D3{"hold_ticks ≥ ttft_ticks?"}
    D3 -- 是 --> F3["fire('ttft')<br/>累计等待轮数上限"]
    D3 -- 否 --> D4{"有在途 chunked_req 且<br/>hold_ticks ≥ partial_ticks?"}
    D4 -- 是 --> F4["fire('partial')<br/>续块达到等待上限"]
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
| 1 | `num_prefillable == 0` | `fire("")` | 没有可prefill的rank；fire 语义上清零计数器 |
| 2 | `interval_remaining > 0` 且组内有 decode | `hold("interval")` | **decode 保护**：刚有 rank prefill 过，先保护 N 个 pass 的 decode；`count=False`（不计入 hold_ticks） |
| 3 | `running_decode == 0` | `fire("no_decode")` | 没有 decode 就没有需要保护的对象，空等只是浪费 |
| 4 | 任一**可建批** rank KV 用量 ≥ `kv_high_watermark` | `fire("kv_high")` | 内存压力门，立即放行 |
| 5 | `hold_ticks ≥ ttft_ticks` | `fire("ttft")` | 就绪prefill的等待上限 |
| 6 | 有在途 chunked_req 且 `hold_ticks ≥ partial_ticks` | `fire("partial")` | `partial_ticks = max(ttft_ticks // 2, 1)`：已经处理过的长请求等待预算减半 |
| 7 | 存在不可建批 rank | 有空转 rank 且 stall 够 → `fire("stall_unaligned")`；否则 `hold("align")` | 空转 rank = 不可建批 **且** running==0，靠自己永远不会变 |
| 8 | `group_pending ≥ fill_ratio × chunk × num_prefillable` | `fire("fill")` | pending的token数足够，凑批目标达成|
| 9 | `stall ≥ stall_ticks` | `fire("stall")` | pending的token数不够，且无变化 |
| 10 | 以上都不满足 | `hold("fill_wait")` | 继续凑批 |

### 4.3 状态更新与参数联动

#### 计数器如何更新

每轮先汇总各 rank 的状态，再判断是否放行。任何 `fire` 都会清零 `hold_ticks` 和 `stall`。

| 状态变量 | 更新规则 | 参数与放行条件 |
|---|---|---|
| `hold_ticks` | 仅 `align` 和 `fill_wait` 等待时加 1。新工作到来时继续累计，`interval` 等待期间保持原值 | 达到 `ttft_ticks` 时触发 `ttft`。有续块时，达到 `partial_ticks = max(ttft_ticks // 2, 1)` 即可触发 `partial` |
| `stall` | 组内 pending token 增加、排队请求总数增加，或可建批 rank 数变化时清零。其他情况加 1，`align` 和 `interval` 期间也按这个规则更新 | 达到 `stall_ticks` 后，全员就绪但填充不足时可触发 `stall`。尚未就绪且至少一个不可建批 rank 也没有 decode 在跑时，可触发 `stall_unaligned` |

`fill_ratio` 和 KV 高水位直接读取本轮状态。全员就绪后，填充分支比较 `group_pending` 与 `fill_ratio × chunk × num_prefillable`。每个可建批 rank 最多贡献一个 `chunk`，调度器优先取 `chunked_prefill_size`，否则取 `max_prefill_tokens`。KV 高水位分支检查是否有可建批 rank 达到水位，并受决策表中排在前面的 `interval` 和 `no_decode` 分支约束。

#### 参数一起调整时会发生什么

- **提高 `fill_ratio` 会抬高正常放行的门槛。** 如果流量凑不到目标，放行原因可能从 `fill` 转为 `stall`、`ttft` 等兜底分支，实际批大小取决于放行时的待处理量和准入结果。
- **`stall_ticks` 和 `ttft_ticks` 分别限制停滞与累计等待。** 默认分别是 10 和 200 轮。队列长期无变化且满足停滞放行条件时，通常由 `stall` 或 `stall_unaligned` 先放行。若新工作不断重置 `stall`，又一直达不到填充目标，`ttft` 仍能结束等待。调大 `ttft_ticks` 也会提高续块的 `partial_ticks`。

---

## 5. 参数分析

### 5.1 `--prefill-delayer-mode`

- **默认值**：`"legacy"`；**可选值**：`legacy` / `coalesce`
- **作用**：选择 prefill delay 的决策引擎。
  - `legacy`：在 PrefillAdder 内按槽位/队列触发延迟
  - `coalesce`：每 pass 排队后集中协商一次，决策表来自 ATOM 论文。
- **生效约束**：
  - 前置：`--enable-prefill-delayer` 必须开启，且当前是 prefill 侧引擎（decode-only 引擎无效）；
  - `coalesce` 要求 `chunked_prefill_size > 0`（assert，[prefill_delayer.py L253-L255]）；
  - coalesce 模式下 delayer **接管** `--prefill-decode-interval`（scheduler 侧清零），即该参数的语义从"scheduler 间隔"变为"决策表第 2 行的 `interval_remaining`"。
- **生效逻辑**：`self.coalesce = schedule.prefill_delayer_mode == "coalesce"`，后续所有协商路径据此分叉。

### 5.2 `--prefill-delayer-fill-ratio`

- **默认值**：`0.9`；**建议范围**：`(0, 1.0]`
- **作用**：定义 coalesce 凑批的**释放目标**——组内可建批 rank 的 pending token 总量达到 `fill_ratio × chunk × num_prefillable` 时放行。
- **生效逻辑细节**：
  - `group_pending` 只统计 prefillable rank，且每个 rank 的 pending 先截断到 chunk，超长请求不会抬高门槛；
  - 阈值随 `num_prefillable` 线性缩放：3 个可建批 rank 时门槛是 `0.9 × chunk × 3`；
  - 走到该判断的前提：interval/no_decode/kv_high/ttft/partial/align 六道门都没命中——即 fill 是"理想路径"，前面任何一道兜底命中都会绕过它。
- **调参**：

| 取值 | 效果 | 风险 |
|---|---|---|
| 调大（→1.0） | 每 rank 攒接近整 chunk 才放行，批更大、吞吐更好 | TTFT 变长，更多依赖 stall/ttft 兜底；频繁命中 `stall` 说明设太高 |
| 调小（如 0.1） | 很容易凑满，尽快放行 | 批碎，凑批收益下降 |
| 默认 0.9 | 留 10% 余量，避免精确凑满导致长时间差一点点 | 折中选择 |

### 5.3 `--prefill-delayer-stall-ticks`

- **默认值**：`10`；**类型**：int
- **作用**：**无进展看门狗**。fill 门槛可能永远凑不满（如再无新流量），若不放行则请求无限期 delay。`stall_ticks` 表示：连续 N 个 pass 组内 prefill 工作量（pending/可建批数/队列长度三者任一）无增长，就停止等待、放行现有工作。
- **两个释放点**：
  - `stall`（L179）：DP 全员可建批（对齐），但凑不满 fill 且无进展 → 放行；
  - `stall_unaligned`（L174）：存在不可建批 rank；若其中有**空转 rank**（不可建批且 running==0，既无 prefill 也无 decode，只能等天降请求），等待毫无意义 → 放行其余 rank，空转 rank 跑 idle forward 保持 DP 同步。若缺席 rank 还有 decode（running>0）则不算空转——它跑完 decode 后可能变为可建批，继续 `hold("align")` 是有意义的。
- **调参**：调小 → 队列静止时更快放行，尾延迟好但凑批收益差；调大 → 更耐心，突发流量下凑批更好。观测 `output_reason="stall"` / `"stall_unaligned"` 频繁命中 → fill_ratio 偏高或流量稀疏。

### 5.4 `--prefill-delayer-ttft-ticks`

- **默认值**：`200`；**类型**：int ≥1
- **作用**：**绝对上限保险丝**——一个已就绪的 prefill 组最多被 hold N 个 pass 后无条件放行。名字含义：直接为排队请求的 TTFT 最坏情况封顶（每 hold 一个 pass ≈ 多等一次 forward）。
- **hold_ticks 计数规则**（L156-L158）：`fill_wait` / `align` 计数；`interval` 不计数（主动的 decode 保护不算白等）；任何 fire 清零；新工作到来不清零（与 stall 的关键区别）。注意 `hold_ticks` 是**单一计数器**，跨 align/fill_wait 持续累计。
- **两个释放点**：
  - `ttft`（L168）：`hold_ticks ≥ ttft_ticks`，不管 fill 减没凑满、stall 有没有进展，必放；
  - `partial`（L170）：组内有在途 chunked_req（`chunked_req is not None`）且 `hold_ticks ≥ ttft_ticks/2`。**减半原因**：该长请求的前缀 KV 已占住、输出还没开始，在途时间全额计入其 TTFT，比队列里未动的新请求更亏，chunk 之间的空窗不能拖太久。
- **与 ttft_ticks 的本质区别**：stall 是**进展感知**上限——只要持续有新请求进来，`stall` 不断清零、永不触发；ttft 是**绝对**上限——不管有没有进展，等满就放。慢流量场景 stall 先触发；持续高流量场景 ttft 兜底。
- **调参**：调大 → 极端情况凑批机会更多，但最坏 TTFT 更大；调小 → TTFT 上界收紧。

### 5.5 `--prefill-delayer-kv-high-watermark`

- **默认值**：`0.9`；**建议范围**：`(0, 1]`
- **作用**：**内存压力兜底**，所有压力门中优先级最高——任一可建批 rank 的 KV（token pool）使用率达到阈值，本 pass 立即放行。
- **生效逻辑**：每 rank 把自己的 `token_usage >= kv_high_watermark` 压成 0/1 塞进 all-gather 张量第 5 列；决策条件是 `any(k and f for k, f in zip(kv_high, prefillable))`——必须是"**既高压又有活可干**"的 rank：空队列的高压 rank 放不出任何 prefill，不能触发组决策。
- **为什么 KV 高了反而要立刻放行**：
  1. **凑批收益已拿不到**：KV 快满时 decode 批无法再扩（新请求进不来）；
  2. **admission 需要 KV 余量**：放行 prefill 时 PrefillAdder 要给输入分配 KV，等到 100% 连 prefill 都进不来，下一轮 decode 直接触发 `retract_decode`（在跑请求被逐出、KV 全丢、之后重付 prefill），代价远大于现在放行；
  3. **尽快完结释放内存**：请求走完 prefill→decode→finish 才归还 KV，让排队请求进来是减压第一步。
- **调参**：调大（0.95）→ 更贴近硬上限，凑批机会多一点但 retract 风险升高；调小 → 更早放弃凑批，内存安全边际大。

---

## 6. 观测

### 6.1 如何确认配置生效

开启 `--enable-metrics`启动服务。启动日志中出现下面这行，说明调度器已启用 coalesce。核对参与协商的 rank 数和每个 rank 的实际 chunk 大小。

```text
PrefillDelayer coalesce mode: CoalesceParams(dp_size=2, chunk=1024, interval=0, fill_ratio=0.9, stall_ticks=10, ttft_ticks=200)
```

在已有 decode 持续运行时分批送入新请求。单独发送一条冷启动请求通常会触发 `no_decode`，很难观察到凑批。在服务所在环境另开终端，按第 7.2 节的端口查询。

```bash
curl -fsS http://127.0.0.1:30000/metrics | grep '^sglang:prefill_delayer_'
```

| 指标 | 类型 | 观察重点 |
|---|---|---|
| `sglang:prefill_delayer_outcomes_total` | Counter | `output_reason` 记录本轮决策原因，`output_allow` 表示全组是否放行，`actual_execution` 表示本地是否实际建成 prefill 批次 |
| `sglang:prefill_delayer_wait_forward_passes` | Histogram | 本地实际建批时记录累计凑批等待轮数，包含 `align` 和 `fill_wait`，不含 `interval` |
| `sglang:prefill_delayer_wait_seconds` | Histogram | 当前分支的 coalesce 路径未单独填入等待秒数。即使 `_sum` 为 0，也可能发生过等待，端到端 TTFT 请从客户端测量 |

### 6.2 如何从输出判断等待和放行的原因？

多个 rank 会上报同一轮协商结果，统计全组决策次数时取一个 rank 即可。

```bash
curl -fsS http://127.0.0.1:30000/metrics \
  | grep '^sglang:prefill_delayer_outcomes_total{' \
  | grep 'dp_rank="0"' | grep -v 'output_reason=""'
```

以下数据来自 88 环境的 Ascend 双卡实测，模型为 Qwen3-0.6B，使用默认 coalesce 参数，最大并发为 4。第一轮包含 4 条预热请求和 40 条正式请求。下方摘录轮末快照，省略重复标签。

```text
sglang:prefill_delayer_outcomes_total{dp_rank="0",output_reason="align",output_allow="false",actual_execution="false"} 85.0
sglang:prefill_delayer_outcomes_total{dp_rank="0",output_reason="fill_wait",output_allow="false",actual_execution="false"} 111.0
sglang:prefill_delayer_outcomes_total{dp_rank="0",output_reason="stall",output_allow="true",actual_execution="true"} 11.0
sglang:prefill_delayer_outcomes_total{dp_rank="0",output_reason="no_decode",output_allow="true",actual_execution="true"} 13.0
```

**计数器显示服务启动以来的累计值。** 同一进程内用轮末值减去轮前值，得到该轮的调度次数。

| 原因 | 轮前 | 轮末 | 本轮增量 | 如何解读 |
|---|---:|---:|---:|---|
| `align` | 0 | 85 | 85 | 部分 rank 尚未就绪，继续等 |
| `fill_wait` | 0 | 111 | 111 | 全员就绪，待算 token 总量仍低于目标 |
| `stall` | 0 | 11 | 11 | 全员就绪后凑批停滞，提前放行 |
| `no_decode` | 2 | 13 | 11 | 组内没有 decode 可以推进，直接放行 |

本轮 rank 0 实际建成 22 个 prefill 批次，其中 11 次因 `stall` 放行，11 次因 `no_decode` 放行。没有一次通过 `fill` 放行。若要判断是否值得降低填充目标，可结合 prefill 日志中的 `#new-token` 查看实际批次大小，再按第 7.3 节对比调参前后的吞吐量、P99 TTFT 和 P99 ITL。

---

## 7. 参数用法（以 Ascend NPU 为例）

### 7.1 如何开启和切换模式

在承担 prefill 的服务上保持 overlap 调度开启。下面配置任选一种，修改启动参数后重启服务。

| 目的 | 在现有启动命令中使用的参数 |
|---|---|
| 关闭延迟，作为对照组 | 省略 `--enable-prefill-delayer` 及相关选项 |
| 使用 `coalesce` | `--enable-prefill-delayer --prefill-delayer-mode coalesce`，其余四项省略时使用默认值 |

### 7.2 双卡启动示例

在已安装当前分支 SGLang、已加载 CANN 环境的 Linux 主机上，将模型路径和 NPU 编号替换为实际值。示例显式写出四个默认值，便于逐项调整。首次对比将 decode 保护间隔设为 0，便于观察凑批本身引入的等待。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export MODEL_PATH=/models/Qwen3-8B

sglang serve \
  --model-path "$MODEL_PATH" --device npu --attention-backend ascend \
  --host 127.0.0.1 --port 30000 --dtype bfloat16 \
  --tp-size 2 --attn-dp-size 2 \
  --chunked-prefill-size 2048 --page-size 128 \
  --prefill-decode-interval 0 \
  --enable-metrics \
  --enable-prefill-delayer --prefill-delayer-mode coalesce \
  --prefill-delayer-fill-ratio 0.9 \
  --prefill-delayer-stall-ticks 10 \
  --prefill-delayer-ttft-ticks 200 \
  --prefill-delayer-kv-high-watermark 0.9
```

启动时查找 `PrefillDelayer coalesce mode` 日志，核对 `dp_size=2` 和 `chunk=1024`。当前分支将命令行的 chunk 大小按 attention DP 数量平分，每个 rank 最多贡献 `2048 ÷ 2 = 1024` 个 token。两边都就绪后，全组至少需要 `ceil(0.9 × 1024 × 2) = 1844` 个待算 token 才能通过 `fill` 分支。

### 7.3 如何根据现象调参

先用默认值跑一轮，再固定模型、并发、请求到达顺序和输入输出长度，每次只改一项。下表给出从默认值出发的试验点。

| 观测到的现象 | 尝试修改的启动参数 | 预期变化与验证重点 |
|---|---|---|
| 各 rank 已就绪，经常 `fill_wait`，TTFT 偏高 | `--prefill-delayer-fill-ratio 0.75` | 双卡示例中目标从 1,844 降至 1,536 个 token。观察 TTFT 是否下降，以及小批 prefill 增多后 ITL 是否变差 |
| 突发流量结束后，最后一小批经常等到 `stall` 才放行 | `--prefill-delayer-stall-ticks 5` | 停滞阈值从 10 轮降到 5 轮。若卡在 `align` 且未就绪的 rank 都在 decode，仍需等其他放行条件 |
| 新请求持续到达，反复重置 `stall`，累计等待过长 | `--prefill-delayer-ttft-ticks 100` | 普通凑批等待上限从 200 轮降到 100 轮，续块从 100 轮降到 50 轮。用客户端 P99 TTFT 判断实际改善 |
| 经常到 `kv_high` 才放行，届时 KV 余量已限制实际组批 | `--prefill-delayer-kv-high-watermark 0.85` | 将触发点从 90% 提前到 85%。对比实际接纳的 token 数、KV 使用率和请求回退次数 |

---

## 8. Ascend 双卡实测：短请求持续到达时，coalesce 能带来多少收益？

在已有请求持续 decode 时，新到的短请求很容易单独形成小批 prefill。本次实测中，开启 coalesce 后，**输出吞吐提升 12.79%，P99 ITL 降低 42.43%，同时 P50 TTFT 增加 86.69 ms**。用户通常要多等一会儿才能看到首字，但生成过程中较长的出字间隔明显缩短。

### 8.1 对照组和实验组区别

两组在 88 环境的 `sglang-lzx-B060` 容器内依次使用同一对 Ascend 910 设备（8、9 号）。对照组关闭 Prefill Delayer，实验组在相同的服务配置上加入下面的参数。

```bash
--enable-prefill-delayer \
--prefill-delayer-mode coalesce \
--prefill-delayer-fill-ratio 0.5 \
--prefill-delayer-stall-ticks 2 \
--prefill-delayer-ttft-ticks 5 \
--prefill-delayer-kv-high-watermark 0.9
```

| 共同配置 | 实验设置 |
|---|---|
| 模型与并行 | Qwen3-0.6B，TP=2，Attention DP=2，开启 overlap|
| 调度 | `--chunked-prefill-size 2048`，每个 rank 的 chunk 为 1,024。两组均设 `--prefill-decode-interval 0` 并开启 `--enable-metrics` |
| 请求负载 | `random-ids`，输入 96～192 token，输出 24～48 token，目标到达速率 26 请求/秒，最大并发 32 |
| 测试方法 | 每组 3 轮，每轮预热 32 条后清空缓存，再测 160 条。客户端种子固定为 42，使用贪心解码，服务端种子随启动自动生成 |

六轮均成功完成全部正式请求，每轮输入 23,061 个 token、输出 5,727 个 token。实验组针对短请求将填充目标从默认的 90% 降至 50%，同时缩短停滞和累计等待上限。下文的收益对应这组参数共同生效时的结果。

### 8.2 开启前后的性能对比

先由客户端统计每轮指标，再取同组 3 轮的中位数。预热请求不计入性能结果。

| 指标 | 对照组（关闭） | 实验组（coalesce） | 相对变化 |
|---|---:|---:|---:|
| **输出吞吐（token/s）** | **400.48** | **451.70** | **+12.79%** |
| 请求吞吐（请求/s） | 11.19 | 12.62 | +12.79% |
| **P50 TTFT（ms）** | **153.88** | **240.57** | **+56.34%** |
| P99 TTFT（ms） | 681.64 | 655.04 | −3.90% |
| 平均 ITL（ms） | 67.41 | 55.43 | −17.77% |
| **P99 ITL（ms）** | **206.51** | **118.88** | **−42.43%** |
| 平均 TPOT（ms） | 66.82 | 55.05 | −17.62% |
| P99 端到端延迟（ms） | 3,514.28 | 2,954.65 | −15.92% |
| 完成 160 条请求的耗时（s） | 14.30 | 12.68 | −11.34% |

三轮输出吞吐分别为 400.48、388.66、416.82 token/s（关闭）和 436.04、452.61、451.70 token/s（开启）。三轮开启后的吞吐均高于对照组最高值。

### 8.3 coalesce 在这批请求上如何发挥作用？

**第一步，给短请求留出一起组批的时间。** 每个 rank 的 chunk 为 1,024，全组目标为 `0.5 × 1024 × 2 = 1024` 个待算 token。假设两个 rank 各收到一条 150 token 的请求，两边都已就绪，但合计只有 300 个 token。此时若还有 decode 可推进，且没有触发提前放行条件，调度器就会选择 `fill_wait`。等待期间，已有请求继续生成，新请求可以加入队列。

**第二步，达到目标或等待上限就放行。** 以实验组第 2 轮为例，下面是 rank 0 在压测前后两次 `/metrics` 快照的计数差。该窗口包含预热，记录的是调度决策次数，同一请求可能经历多轮等待。

| 决策原因 | 次数 | 当时的调度行为 |
|---|---:|---|
| `align` | 61 | 部分 rank 尚未就绪，继续等待 |
| `fill_wait` | 85 | 全员就绪，但全组待算量还没达到 1,024 个 token |
| `fill` | 9 | 达到填充目标，放行 |
| `stall` | 9 | 全员就绪，凑批连续 2 轮没有进展，放行 |
| `ttft` | 21 | 累计凑批等待达到 5 轮，放行 |
| `no_decode` | 2 | 组内已无 decode 可推进，直接放行 |

这 41 次有明确原因的放行中，只有 9 次达到填充目标，另有 30 次由 `stall` 或 `ttft` 触发。**即使最终没凑到 1,024 个 token，等待期间到达的请求仍有机会合并到同一批。**

### 8.4 为什么吞吐提高了，首字却更慢？

从每轮清空缓存后的 `Prefill batch` 日志统计两个 rank 实际建成的非空本地批次，取 3 轮中位数。同一个 pass 中两个 rank 各建一批会计为两个本地批次，因此下表的批次数与全组决策次数口径不同。

| 实际组批指标 | 对照组 | 实验组 | 相对变化 |
|---|---:|---:|---:|
| 两个 rank 的本地 prefill 批次总数 | 147 | 71 | −51.70% |
| 只包含一条请求的本地批次数 | 135 | 25 | −81.48% |
| 每个本地批次平均新增 token 数 | 165.02 | 341.66 | +107.04% |

同样处理 160 条请求，对照组大多是一条请求单独做一次 prefill。开启后，单请求批次从 135 个降到 25 个，每批平均处理的新增 token 数约翻了一倍。更大的批次有助于摊薄算子启动和通信开销，零散 prefill 减少也让 decode 更容易连续推进。这与实测的吞吐上升和 P99 ITL 下降一致。

先到的请求要等凑批结束才能开始 prefill，这段等待计入 TTFT。本次实验的 P50 TTFT 从 153.88 ms 增至 240.57 ms。

### 8.5 一句话总结与适用场景

**当系统的性能瓶颈来自频繁的小批 Prefill 打断 Decode，以及跨 rank 的计算负载不均衡时，Coalesce 可以通过适当牺牲 TTFT，换取更高的吞吐量和更稳定的 Decode 执行节奏。**

**适用场景：**

- 中高并发的流式对话服务中，短请求频繁到达，Decode 持续运行，KV 余量充足。
- 各 rank 的请求到达时间略有错开，短暂等待就能合批。
- 业务能接受首字稍晚，以换取更高的吞吐量和更流畅的输出。

**慎用场景：**

- 业务对首字延迟要求严格，当前 TTFT 已接近业务上限。
- 请求稀疏，或流量长期集中在少数 rank，等待多轮仍难以合批。
- 单条长请求就能填满 chunk，继续凑批的空间有限。

---

## Q&A

### 协商的触发路径与 `local_prefillable` 的判定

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
### 为什么 coalesce 按这个顺序做决策？

`decide_coalesce` 命中第一条满足条件的规则就返回。组内有可建批的 rank 时，判断顺序有三个考虑。

1. **先保护 decode。** `interval` 优先，避免连续到来的 prefill 反复打断 decode，造成 ITL 抖动。
2. **再判断是否还值得等。** 没有 decode 可推进、KV 达到高水位，或普通请求、续块等到各自的上限时，直接放行。把这些条件放在 `align` 前，可以避免某个 rank 迟迟未就绪，让其他 rank 一直等下去。
3. **先看各 rank 是否就绪，再看填充率。** 填充率只按可建批的 rank 计算。假如 4 个 rank 中只有 2 个就绪，且各自都已填满，填充率也能达到 100%。先检查 `align` 再检查 `fill`，才能让更多 rank 有机会同轮做 prefill。

有些条件同时命中时，顺序只影响记录的放行原因。例如全员就绪后，填充达标和停滞达到阈值同时发生，优先记录 `fill`。

### 为什么有 `chunked_req` 时，凑批等待上限要减半？

减半的是 `ttft_ticks`。`partial_ticks = max(ttft_ticks // 2, 1)`，默认从 200 轮缩短到 100 轮。`stall_ticks` 仍按原值判断凑批是否停滞。

1. **减少多次凑批对 TTFT 的影响。** 16K 输入按 4K 分块，需要 4 轮 prefill 才能生成首个 token。每次续块前都可能重新等待凑批，几次等待会累加到同一请求的首字延迟里。
2. **缩短已分配的 KV Cache 在等待期间的占用时间。** 已算完的分块在等待续块时仍占用 KV Cache。让续块更早推进，可以减少请求停在 prefill 阶段、持续占用 KV 空间的时间。

### 为什么任一可建批 rank 的 KV 用量达到高水位，就要提前放行 prefill？

1. **KV 余量限制了实际批次大小。** 假设剩余 KV 空间最多能容纳 2,000 个新 token，当前已有 2,000 个待算 token。只要可用空间不变，即使队列攒到 4,000 个 token，这一轮最多也只能接纳 2,000 个。
2. **继续等，还可能错过当前的准入机会。** 等待期间 decode 仍在生成 token。如果新增的 KV 占用超过已完成请求释放的空间，下一轮能接纳的 token 反而更少。

coalesce 由全组统一决定是否继续等待。decode 保护间隔结束后，只要一个可建批 rank 达到高水位（默认 90%），全组就可以停止凑批，让该 rank 及时尝试准入。各 rank 仍由 `PrefillAdder` 根据本地 KV 余量和 token 预算决定实际接纳量。

### `legacy` 的核心思想是什么？和 `coalesce` 有什么区别？各有什么优劣？

两种模式都会跨 rank 协商，尽量减少零散的小批 prefill 对 decode 的打断。区别在于**用什么衡量一批工作是否攒够了**。

- **`legacy` 看请求和槽位。** 等更多 rank 就绪、更多 decode 请求结束并释放槽位，争取一次接纳更多请求。还可以设置等待队列的请求数门槛。
- **`coalesce` 看待算 token 数。** 各 rank 就绪后，再看全组填充率是否达标。即使槽位充足，短请求的计算量也可能偏小，值得再等一轮。

例如，两个 rank 都在做 decode，各有 10 条请求等待 prefill，每条待算 100 个 token。假设两边均已就绪、槽位充足，`legacy` 的队列门槛已关闭，且没有触发保护间隔或提前放行条件。此时 **`legacy` 放行**。若每个 rank 的 chunk 为 4,096，全组填充率只有 `2,000 ÷ 8,192 ≈ 24.4%`，低于 90% 的目标，**`coalesce` 继续凑批**。

| 对比维度 | `legacy` | `coalesce` |
|---|---|---|
| 凑批与吞吐 | 请求长度相近时，请求数能较好地反映工作量。长短混合时，容易放行计算量偏小的批次 | 按待算 token 数凑批，更容易合并零散输入，摊薄算子启动和通信开销，有机会提高吞吐 |
| TTFT | 槽位充足、各 rank 就绪时，通常能更早接纳新请求 | 主动凑批会增加排队时间。流量稀疏或集中在少数 rank 时，可能等到兜底条件触发才放行 |
| ITL | 小批 prefill 可能频繁打断 decode | 打断次数可能减少，但大批 prefill 可能让单次打断持续更久 |
| 调度与调参成本 | 主要判断槽位和队列条件，逻辑相对简单 | 每轮还要估算待算 token 数、跟踪凑批进展，调参时需兼顾填充目标和等待上限 |
| 适用场景 | 请求稀疏、输入长度较均匀，或特别关注 TTFT 时可优先评估 | 高并发下持续有 decode，多个 rank 频繁收到零散请求，或输入长短差异大时可优先评估 |
