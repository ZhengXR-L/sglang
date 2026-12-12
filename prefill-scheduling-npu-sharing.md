# SGLang Prefill 调度：什么时候等、谁先算、一次算多少

> **组内分享 · 约 30 分钟**  
> 先用 5 分钟走完一次请求，再用 8 分钟讲 `coalesce` 如何跨 rank 凑批、8 分钟讲最短 Prefill 优先，最后用 9 分钟推演两者联动、看 Ascend NPU 数据和压测方法。  
> 以本仓库 `npu/shortest_prefill` 分支的调度接口为准，源码定位基于 `83936cd029`。范围为标准文本生成、Prefill 与 Decode 同机的常规路径。历史实验的版本单列在第 6 节。

**开场题**　两张卡都在生成文本。这时，两个 attention DP rank 分别又来了 1,280 和 896 个需要计算的输入 token。每个 rank 的分块大小是 1,024，凑批目标为 90%。第二个 rank 没到 90%，这一轮能开始 Prefill 吗？如果可以，两张卡各会算多少？

先记住下表中的三个问题。第 5 节用同一组数字给出答案。

| 调度问题 | 谁来判断 | 直接改变什么 |
| --- | --- | --- |
| 这一轮要不要等？ | 第一组 `prefill-delayer-*`，重点是 `coalesce` | 跨 rank 协商本轮能否尝试 Prefill |
| 等待队列里谁先算？ | 第二组 `shortest-prefill-boundary-*` | 按未缓存工作量分组、排序，限制哪些请求能和续块同行 |
| 放行后一次算多少？ | 第二组 `shortest-prefill-budget-*` | 给本 rank 的本轮 Prefill 增加 token 上限，最终由准入检查决定 |

## 1. 从一条请求看调度

### 1.1 一条请求经历什么

1. **接收和排队。** 客户端发来 prompt，Tokenizer 将其转成 token ID。Scheduler 收到请求后，符合条件的请求进入 `waiting_queue`。已生成、因资源压力被退回的请求也可能重新排队。
2. **Prefill（预填充）。** 模型处理尚未缓存的输入，建立后续生成所需的 Key/Value 缓存（KV Cache）。普通生成请求通常在最后一段 Prefill 完成后采样出首个输出 token。
3. **Decode（解码）。** 首个 token 后仍需生成的请求进入 `running_batch`。常规自回归解码每轮每条活跃序列生成一个 token，复用已有 KV。请求结束后释放占用的运行槽位，可复用的前缀可能留在缓存中。
4. **每轮重新组批。** 这叫连续批处理（continuous batching）。调度器可以把新请求加入服务，也会把完成的请求移出。开启分块预填充（chunked prefill）后，长输入可跨多轮执行，未完成的请求由 `chunked_req` 单独跟踪。

例如，一个 4,096 token 的 prompt 命中 3,840 token 的前缀，只剩 256 token 要算。另一个 600 token 的 prompt 完全未命中。若两者都在短请求组，前者优先。这里的“短”指本轮看到的**未缓存工作量**，与用户要求生成多少 token 是两个问题。

**看图前先认清三个单位。** 一个 batch 可以包含多条请求。一个 chunk 是一次分块计算的 token 规模。一个 tick 是调度器做一次判断的轮次。批里有几条请求、这一轮算几个 token、等了几轮，需要分别记录。

### 1.2 为什么要在 Prefill 和 Decode 之间取舍

假设每轮最多处理 1,024 个 Prefill token，有一条 2,560 token 的冷请求 L，已有若干请求在 Decode。为便于说明，忽略其他限制，关闭混合批处理。

| 轮次 | 选中的工作 | L 尚未处理的输入 | 用户感受 |
| --- | --- | ---: | --- |
| 1 | L 处理 1,024 | 1,536 | L 还没有首字，老请求这轮没有新字 |
| 2 | 让已有请求 Decode 一轮 | 1,536 | 老请求继续输出，L 多等一轮 |
| 3 | L 再处理 1,024 | 512 | 此时若有新请求到达，下次调度才有机会加入 |
| 4 | 已有请求再 Decode 一轮 | 512 | L 继续等待，老请求获得输出机会 |
| 5 | L 处理最后 512 | 0 | L 可以产出首个 token，之后可加入 Decode |

这个排程假设 `--prefill-decode-interval 1`，且全程有 Decode 可做。普通路径优先尝试构造 Prefill 批次，未成批时再尝试 Decode。开启 `--enable-mixed-chunk` 时，两类工作也可能同批执行。

| 现场常问的指标 | 如何理解 | 哪些调度行为会影响它 |
| --- | --- | --- |
| TTFT，首 token 时延 | 客户端发出请求到收到首个 token | 排队、等待凑批、分块次数、Prefill 计算和链路开销 |
| ITL，逐 token 间隔 | 相邻输出 token 的时间差，尤其看 P99 | 大 Prefill 批次插入可能造成偶发长停顿 |
| TPOT，后续每 token 耗时 | 单请求常用 `(总耗时 − TTFT) / (输出数 − 1)`，要求输出数大于 1 | 解码批量、Prefill 插入频率和单轮耗时 |
| 吞吐 | 每秒完成的请求数，或每秒输出的 token 数 | 大批次可摊薄固定开销，过小的批次可能增加前向轮数 |

**讲解重点**　缩小 Prefill 批次，可能让刚到的短请求更早获得调度机会，也可能让当前长请求更晚拿到首字。判断收益时要按长短请求分别看 TTFT，并同时看老请求的 ITL。

## 2. 顺着源码走一轮

### 2.1 启动时确定参数

`arg_groups/fields/schedule.py` 声明 CLI 类型和默认值。启动解析阶段结合平台、并行方式和 `check_server_args()` 做配置解析与校验。Scheduler 先执行 `init_chunked_prefill()`，再由 `init_schedule_policy()` 完成两件事。

- 调用 `ShortestPrefillLoadScaling.resolve()`，把以 chunk 为单位的参数换算成 token，挂到 `SchedulePolicy`。未开启时得到 `None`。
- 如果开启 `--enable-prefill-delayer` 且引擎承担 Prefill，则创建 `PrefillDelayer`。选择 `coalesce` 时将 Decode 间隔交给它管理，清零调度器原有的间隔计数，避免重复等待。

### 2.2 每轮调用时序

图中假设已启用 `coalesce` 和最短 Prefill 优先。沿着调用顺序看三个关键点。各 rank 先给本地队列排序，再一起决定是否放行，放行后才各自计算本轮预算。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant P as SchedulePolicy
    participant D as PrefillDelayer
    participant A as PrefillAdder
    S->>S: ingest_requests / get_next_batch_to_run
    S->>S: 合并已完成 Prefill 的请求，保留续块
    S->>S: get_new_batch_prefill 保存运行数、队列长度和池使用率
    S->>S: _get_new_batch_prefill_raw 检查队列和槽位
    S->>P: calc_priority 等待队列与续块
    P->>P: 匹配前缀，按策略算积压、分界和顺序
    P-->>S: waiting_queue.reorder
    S->>S: _coalesce_pending_tokens 估算本地待算量
    S->>D: negotiate_coalesce 合并入口取值和排序后状态
    D->>D: all_gather_single 汇总各 rank 的六项状态
    D->>D: decide_coalesce 判断是否放行
    D-->>S: 放行或等待，记录原因
    alt 等待
        S->>S: 返回空的 Prefill 计划，续块也暂缓
    else 放行
        S->>P: prefill_token_budget
        P-->>S: 本地预算或 None
        S->>A: 按本轮上限创建 PrefillAdder
        S->>P: 有续块时调用 shortest_prefill_chunk_limit
        S->>A: 有续块先尝试 add_chunked_req
        S->>A: 还有容量再用 add_one_req 接纳新请求
        A-->>S: can_run_list
        S->>S: 非空时构造 ScheduleBatch 并 prepare_for_extend
    end
    S->>D: finalize 记录实际组批结果，必要时补齐协商
    S->>S: 选 Prefill 或 Decode，DP 同步并设置下一轮间隔
    S->>S: run_batch / process_batch_result
```

- **图里省略了部分提前返回。** 例如没有待处理请求也没有续块，或槽位不足。已进入 `get_new_batch_prefill()` 的 rank 即使提前返回，`finalize()` 也会在尚未协商时以 `local_prefillable=False` 参与，保证其他 rank 能完成集合通信。
- **放行后还要过准入检查。** `PrefillAdder` 检查 KV、请求槽位、token 上限、页对齐等。`output_allow=true` 与 `actual_execution=false` 可同时出现，后者在这里指本地未形成非空 Prefill 批次。
- **执行与结果处理可重叠。** `event_loop_normal()` 按顺序执行和处理结果。`event_loop_overlap()` 通常提交本轮计算后处理上一批结果，部分情况会提前处理。所以图的最后一行表示职责，不能据此推算单轮耗时。

## 3. 第一部分 · Prefill Delayer 的 coalesce 模式

> **8 分钟讲法**　先用 3.1 的双卡时间账讲为什么要等，再用 3.4、3.6 讲什么条件下不再等，最后用 3.8 让听众选阈值。参数表、取样过程和完整判断顺序可以留作现场查阅。

### 3.1 为什么一起做 Prefill 可能更快

**同样的输入，分两轮让不同的卡轮流忙，还是集中到一轮让两张卡同时忙？** `coalesce` 选择在已有 Decode 可做时，让先到的输入短暂等待。它希望把分散的 Prefill 合到更少的轮次里，让多个 rank 同时处理较大的工作量，减少每轮先做完的一侧等待另一侧的时间。代价是先到请求的首字可能变晚。

#### 两个独立的队列，为什么会互相影响

在同一个张量并行（TP）组内，注意力数据并行（attention DP）让各组分别处理自己的请求。下文的 rank 指一个 attention DP rank，可以对应一张或多张卡。以各 rank 独立做 Attention、随后需要汇合数据才能做前馈网络（FFN）或混合专家（MoE）计算的路径为例。

- 两边各有 16 条活跃序列。普通 Decode 一步，每侧只需处理 16 个新 token。此时若 rank 0 插入 1,024 token 的 Prefill，而 rank 1 继续 Decode，两边抵达下一次集合通信的时间可能相差很大。
- 先到的 rank 即使还有下一轮的工作，也不能独自完成依赖另一侧数据的计算。若下一轮换 rank 1 做 Prefill，**同样的等待会在另一侧再发生一次**。这就是 [上游 PR #51265](https://github.com/sgl-project/sglang/pull/51265) 针对的负载不均衡。
- `coalesce` 让两侧先各走一步 Decode，等另一边也有输入，再同时进入 Prefill。请求仍留在原来的 rank 上。调度器改变的是两侧执行重任务的时机。

#### 算一笔时间账

第 1 轮前 rank 0 收到 1,024 个未缓存 token，第 2 轮前 rank 1 收到 896 个。两侧都能继续 Decode。令 `C=1024`，凑批目标 90%，无混合批次、额外预算或提前放行。比较完成**相同的两段 Prefill 和每侧各一步 Decode**需要多长时间。

为了单独看同步等待，只取一次汇合前、两边能各自并行计算的片段。假设两段 Prefill 在这个片段分别用 8 ms 和 7 ms，Decode 各用 1 ms。两边同时开始，先到的一侧等另一侧到齐。**以下是教学假设，未使用 NPU 实测时间。**

| 排法 | 轮次 | rank 0 | rank 1 | 两边到齐用时 | 哪一侧等了多久 |
| --- | --- | --- | --- | ---: | --- |
| 错开 | 1 | Prefill 8 ms | Decode 1 ms | 8 ms | rank 1 等 7 ms |
| 错开 | 2 | Decode 1 ms | Prefill 7 ms | 7 ms | rank 0 等 6 ms |
| 凑批 | 1 | Decode 1 ms | Decode 1 ms | 1 ms | 都不用等 |
| 凑批 | 2 | Prefill 8 ms | Prefill 7 ms | 8 ms | rank 1 等 1 ms |

```text
错开时，两轮到齐用时 = max(8, 1) + max(1, 7) = 15 ms
凑批时，两轮到齐用时 = max(1, 1) + max(8, 7) =  9 ms
```

两张卡合计的有效计算量都是 `8 + 7 + 1 + 1 = 17 卡·毫秒`。等待量从 `7 + 6 = 13 卡·毫秒` 降到 `0 + 1 = 1 卡·毫秒`。**省下的是两张卡合计 12 卡·毫秒的等待，对应这两个并行片段合计缩短 6 ms。** 这两个数字不能直接换算成端到端吞吐提升。

#### 为什么既要等齐，又要看填充率

| 只做到哪一步 | 还会有什么问题 | `coalesce` 的考虑 |
| --- | --- | --- |
| 只看总量 | 一边有很长的队列，另一边没有候选，仍可能持续出现单边重负载 | 先看每个 rank 能否尝试 Prefill，减少同步时的等待 |
| 只等全员就绪 | 两侧各来 32 个 token 就立刻做一次 Prefill，下一小批又要再做一次 | 再看填充率。将零散输入合并，可能减少含 Prefill 的前向次数，摊薄算子启动和通信等固定开销 |
| 一直等齐、等满 | 到达稀疏或长期偏向一侧时，先到请求的 TTFT 会增加 | 用停滞、等待轮数、续块和 KV 压力限制等待。没有 Decode 可推进时直接放行 |

**收益取决于瓶颈。** [SGLang 的 DP 同步路径](python/sglang/srt/managers/scheduler_components/dp_attn.py#L678) 会汇总各 rank 的批次信息。某些 [`MAX_LEN` 路径](python/sglang/srt/model_executor/forward_batch_info.py#L1908) 还要把各侧补到同样的长度，工作量更接近时可能少做填充。多 rank 的 Prefill 也常走 [`SUM_LEN` 路径](python/sglang/srt/layers/dp_attention.py#L198)，此时不能套用“所有卡都补到最长”来估算收益。

**什么时候不划算？** 即使 token 数接近，历史上下文长度不同也会让 Attention 耗时不同。若另一侧迟迟没有输入，或原本就很均衡，每轮多做一次状态交换，外加新请求的等待时间，收益可能很小。现场看吞吐的同时，检查含 Prefill 的轮数、各 rank 的实际 token 数、同步等待和 P99 TTFT / ITL。

> **两种模式的区别**　`legacy` 在请求准入时，主要根据剩余槽位和可选的队列条件决定是否等待。`coalesce` 在排序后、准入前统一协商，重点看各 rank 是否就绪、待算 token 能否凑够一批。

### 3.2 五个参数

**启用方式**　Delayer 默认关闭。要使用本节策略，需同时传入 `--enable-prefill-delayer` 和 `--prefill-delayer-mode coalesce`。

**启用前检查三项条件。** 其中两项由初始化断言检查，纯 Decode 引擎则会忽略开关。

| 条件 | 不满足时的结果 | 原因 |
| --- | --- | --- |
| 保持 overlap 调度开启 | 传入 `--disable-overlap-schedule` 或最终配置被设为禁用时，初始化触发断言 | 这是当前 [`PrefillDelayer` 构造函数](python/sglang/srt/managers/prefill_delayer.py#L275) 明确限定的支持范围。overlap 可让 CPU 调度与设备计算重叠。源码未说明排除非 overlap 路径的更深层原因 |
| 在负责 Prefill 的引擎上开启 | PD 分离的纯 Decode 端忽略开关 | 纯 Decode 端不负责挑选 Prefill 批次，[初始化时直接跳过](python/sglang/srt/managers/scheduler.py#L1716)，没有可延迟的 Prefill |
| 凑批基准 C 必须为正 | 传入 Delayer 的基准为空或非正会触发断言 | C 同时决定每个 rank 最多贡献多少 token 和全组填充目标。调度器[优先取有效 chunk，否则取 `max_prefill_tokens`](python/sglang/srt/managers/scheduler.py#L1732)。若还要开启第 4 节的动态分界，必须真的启用分块 |

| 参数 | 类型与默认值 | 设置范围 | 调大或调小的结果 |
| --- | --- | --- | --- |
| `--prefill-delayer-mode` | str，`legacy` | 可选默认值或 `coalesce` | 选 `coalesce` 后，下四项才参与凑批决策 |
| `--prefill-delayer-fill-ratio` | float，`0.9` | 建议 `(0, 1]` | 调高需积累更多工作，调低更易提前放行。设 1 需要全部填满 |
| `--prefill-delayer-stall-ticks` | int，`10` | 建议正整数 | 调小可更快结束没有进展的等待。未对齐时另有条件 |
| `--prefill-delayer-ttft-ticks` | int，`200` | 建议正整数 | 调小会同时缩短普通等待和续块等待。单位为调度轮，无法直接指定毫秒 |
| `--prefill-delayer-kv-high-watermark` | float，`0.9` | 建议 `(0, 1]` | 调低会更早因池使用率高而放行。它不设置 KV 容量，也不跳过内存检查 |

`fill_ratio > 1` 时永远达不到填充目标，`≤ 0` 时通过对齐检查就满足填充条件。`stall_ticks ≤ 0` 让适用的停滞判断立即成立，`ttft_ticks ≤ 0` 会在走到该判断时立即放行。高水位 `≤ 0` 时有候选的 rank 通常直接触发，`> 1` 时正常使用率下难以触发。要关闭功能，去掉总开关最清楚。

### 3.3 每个 rank 上报什么

每轮协商时，各 rank 按下表顺序[打包 6 个 int64 值](python/sglang/srt/managers/prefill_delayer.py#L532)，通过一次 `all_gather_single` 交换状态。每个 rank 根据同一组数据运行 `decide_coalesce()`，得到一致的等待或放行决定。

| 字段 | 含义 | 可能取值 | 受什么影响 |
| --- | --- | --- | --- |
| `prefillable` | 本轮能否尝试 Prefill | `1` 能尝试，`0` 不能 | 通过前置检查并走到协商点就报 1。没有候选、批次已满或缺少请求槽位等可能使调度器提前返回。续块可跳过部分检查 |
| `running` | 本地运行批次的请求数 | 非负整数，例如 0、16 | 取 `running_batch.batch_size()`。完成 Prefill 后转入生成的请求会增加它，完成或撤回会减少它。组内求和用来判断有无 Decode 可做 |
| `pending` | 本地估计还能算多少 Prefill token，按 C 封顶 | 整数 `0…C` | 续块剩余输入、队列中请求的工作量、前缀命中和 C。只统计 `prefillable=1` 的贡献，早退时上报 0 |
| `queue` | 本地等待队列的请求数 | 非负整数，例如 0、3 | 取 `len(waiting_queue)`，受新到达、入批、撤回等影响。续块单独管理，不计入此数。即使 pending 已封顶，队列增长也能重置停滞计数 |
| `partial` | 本轮是否有正在分块的请求待续算 | `1` 有，`0` 无 | 正常协商时检查 `self.chunked_req is not None`。首块未完成后，后续轮次可上报 1。最后一块被接纳后，下一轮不再为该请求置 1 |
| `kv_high` | 本地池使用率是否达到高水位 | `1` 达到或超过，`0` 未达到 | [取相关池使用率的最大值](python/sglang/srt/managers/scheduler_components/pool_stats_observer.py#L116)，包括完整 KV 池、各窗口池，混合 SSM 还可能计入 Mamba 池。与 `kv_high_watermark` 比较后上报布尔值 |

#### 同一条上报记录，数值分别在哪一步取得

第 2 节时序图中的 `get_new_batch_prefill()` 是分界点。进入它时，Scheduler 已经[合并上一批中能转入 Decode 的请求，并过滤已结束的请求](python/sglang/srt/managers/scheduler.py#L4933)。随后按下面的顺序取数。

| 执行位置 | 此时读取或更新的值 | 后续还会重读吗 |
| --- | --- | --- |
| ① [`get_new_batch_prefill()`](python/sglang/srt/managers/scheduler.py#L5047) | 读取池使用率 `token_usage`、`running_batch.batch_size()` 和 `len(waiting_queue)`，保存到本轮执行器 | 本轮协商复用这三个值。此时保存的是使用率数值，稍后才比较高水位 |
| ② [`_get_new_batch_prefill_raw()`](python/sglang/srt/managers/scheduler.py#L5171) | 接回已完成语法约束准备的请求，检查队列、批次和槽位。队列内容可能改变 | 入口保存的 `queue` 不随队列变化。若在这里提前返回，跳到第 ⑤ 步 |
| ③ [`calc_priority()` → `reorder()`](python/sglang/srt/managers/scheduler.py#L5226) | 在本文的最短优先策略下，先查询存储预取进度，更新前缀命中信息，再排序 | 随后的 `pending` 使用此时的队列和命中信息。单纯调换顺序不会改变总工作量 |
| ④ [`negotiate_coalesce()`](python/sglang/srt/managers/scheduler.py#L5250) | 能走到此处就传 `prefillable=1`，计算 `pending` 并检查是否有 `chunked_req`。执行器取出第 ① 步保存的值，用当时的使用率判断 `kv_high` | [打包并交换六项信息](python/sglang/srt/managers/prefill_delayer.py#L591)，每个 rank 得到相同的协商结果。此时还没有构造本轮 Prefill 批次 |
| ⑤ [`finalize()`](python/sglang/srt/managers/prefill_delayer.py#L606) | 如果之前没协商，就用 `prefillable=0、pending=0、partial=0` 和第 ① 步的三个值补做协商，保证其他 rank 有通信对端 | 如果第 ④ 步已经协商过，无论结果是等还是放，都不会再交换一次。此时另记本地是否真的组出了批次 |

**用同一个 rank 看三条容易误判的记录。** 假定 `running=16`、`C=1024`、高水位为 90%。六列依次为 `[prefillable, running, pending, queue, partial, kv_high]`。

| 入口状态与本轮事件 | 实际上报 | 怎样读 |
| --- | --- | --- |
| 入口队列为空，池使用率 70%。第 ② 步有一条语法准备完成的请求入队，输入 1,024，命中 768 | `[1, 16, 256, 0, 0, 0]` | `queue=0` 取自入队前，`pending=256` 取自入队并匹配前缀后。没有续块也可以出现这个组合 |
| 入口队列为空，池使用率 70%。有一条上轮没算完的请求，剩 512 | `[1, 16, 512, 0, 1, 0]` | `queue=0` 的原因变了。续块独立保存，`partial=1` 能把它和上一行区分开 |
| 入口有 3 条排队，池使用率 94%。没有续块、没有可分配的新请求槽位，也未启用抢占 | `[0, 16, 0, 3, 0, 1]` | 在[槽位检查处提前返回](python/sglang/srt/managers/scheduler.py#L5215)，由第 ⑤ 步补报。`pending=0` 表示这轮不贡献填充量，排队工作仍在 |

读日志时，`queue` 回答“进入 Prefill 调度时有多少条在等”，`pending` 回答“协商时这边能贡献多少待算量”，`#new-token` 回答“最终批次实际算了多少”。三者的单位和时点都不同。

### 3.4 什么时候能靠填充率放行

设 `N = params.dp_size`，即这次协商覆盖的 attention DP rank 数。未开启 attention DP 时 N 为 1。`n = num_prefillable` 是其中上报 `prefillable=1` 的 rank 数。**全员就绪就是 n 等于 N，每个 rank 都有机会尝试 Prefill。** 各 rank 不必分别达到 90%，也还没有通过最终的 KV 和 token 预算检查。

```text
本地 pending = min(C, 续块剩余 token + 队列中各请求的估计工作量之和)
组内 P       = 所有 prefillable rank 的 pending 之和
填充放行     = n == N 且 P >= fill_ratio × C × n
```

**为什么不能只按 n 算填充率？** 沿用第 3.1 节的例子。如果只看就绪的 rank，第 1 轮就会得到 `1024 / (1024 × 1) = 100%`，立刻放行又会回到两侧错开的排法。代码先判断对齐，再看填充率。单个 rank 即使积压 10 个 chunk，也只能贡献 1 个 chunk。

| 两个 rank 的 prefillable | 上报 pending | 判断结果（假设没有提前放行且尚未停滞） |
| --- | --- | --- |
| `[1, 0]` | `[1024, 0]` | `n=1 < N=2`，等待 `align`。这一轮根本不比较填充率 |
| `[1, 1]` | `[1024, 512]` | 全员就绪，组内填充率 75%，等待 `fill_wait` |
| `[1, 1]` | `[1024, 896]` | 全员就绪，组内填充率 93.75%，放行 `fill` |

**那么 n 小于 N 能不能放行？能。** 当 `0 < n < N` 时，`fill` 和普通 `stall` 两条路径走不到，但仍可命中下面的 `no_decode`、`kv_high`、`ttft`、`partial` 或 `stall_unaligned`。放行给有候选的 rank 一次尝试机会，其他 rank 不会凭空多出请求。若 `n=0`，返回允许也没有 Prefill 可执行。

### 3.5 代码按什么顺序决定等待或放行

**按优先级从上往下读。第一条命中即返回。**

| 顺序 | 条件 | 本轮决定和 `output_reason` |
| ---: | --- | --- |
| 1 | `n = 0` | 返回允许，原因空，清空等待计数。本轮无候选可以执行 |
| 2 | Decode 间隔还有剩余，且组内有运行请求 | 等待 `interval`，不增加 `hold_ticks` |
| 3 | 组内运行请求总数为 0 | 放行 `no_decode`，无需空等 |
| 4 | 任一 **prefillable** rank 达到高水位 | 放行 `kv_high` |
| 5 | 已累计的 `hold_ticks ≥ ttft_ticks` | 放行 `ttft` |
| 6 | 有续块，且 `hold_ticks ≥ max(1, ttft_ticks // 2)` | 提早放行 `partial`，默认门槛 100 轮 |
| 7 | `0 < n < N` | 若存在既不能 Prefill 又没有运行请求的 rank，且停滞达标，放行 `stall_unaligned`。其余情况等待 `align` |
| 8 | `n = N` 且 `P ≥ fill_ratio × C × N` | 放行 `fill` |
| 9 | 全员就绪，填充未达标，停滞达标 | 放行 `stall` |
| 10 | 以上均未命中 | 等待 `fill_wait` |

三个容易误读的细节来自 [`decide_coalesce()`](python/sglang/srt/managers/prefill_delayer.py#L116)。

- **停滞如何计数。** 组内 P 增长、可 Prefill 的 rank 数变化、组内排队请求总数增长，任一成立就将 `stall` 清零，否则本轮加 1。单纯 token 数下降也可能算停滞。`interval` 期间仍计算 `stall`。
- **等待如何计数。** 只有 `align` 和 `fill_wait` 让 `hold_ticks` 加 1。比较用进入本轮前的数值，放行重置 `hold_ticks` 和 `stall`。例如 `ttft_ticks=3`，连续等完三轮后，下一轮才可能命中 `ttft`。这是组的等待计数，无法保证任一请求的端到端 TTFT。
- **间隔优先级最高的场景。** 上轮有 Prefill 后，`--prefill-decode-interval` 可让出若干轮给 Decode。`coalesce` 接管后，原来调度器侧的 `--prefill-decode-interval-min-bs` 不再参与这个判断。有 Decode 且间隔未过时，即便 KV 已高也要先等。

### 3.6 KV 快满了，为什么反而允许尝试 Prefill

**先问等一轮能换来什么。** KV 充足时，新来的请求能让下一批多算一些 token，值得用一点排队时间换更大的批次。KV 紧张时，继续等往往只能攒到更多排队请求，却未必能把它们一起装进下一批。`kv_high` 让调度器此时停止追求更大的批次，把“现在到底能算多少”交给检查实际容量的 `PrefillAdder`。

#### 队列凑得满，KV 却装不下

沿用双 rank 的 `C=1024`、`fill_ratio=0.9`。全组要达到 `ceil(0.9 × 1024 × 2) = 1844` 个 token。即使 rank 0 已经贡献了上限 1,024，rank 1 仍需至少 **820** 个。现在 rank 1 有一条还要算 512 个 token 的请求，池使用率为 94%。

为便于手算，假设 rank 1 使用普通 KV 池，有 100 页，每页 128 个 token。4 页空闲、2 页可驱逐，其余 94 页正被占用。按[普通池的使用率定义](python/sglang/srt/managers/scheduler_components/pool_stats_observer.py#L276)，`(100 − 4 − 2) / 100 = 94%`。以下假设新增输入都从新页开始，没有额外缓存命中或可复用的页尾空间。

| 选择 | 排队的待算 token | 这批输入至少需要的新增 KV 页 | 当前最多可用 6 页，能否容纳 |
| --- | ---: | ---: | --- |
| 现在尝试已有请求 | 512 | 4 页 | 从输入占用看有机会放下 |
| 继续等，再来 384 个 token | 896 | 7 页 | 即使把 2 页可驱逐缓存全部回收，也放不下全部 896 |

第二行全组的估计填充率已达 `(1024 + 896) / 2048 = 93.75%`，但 rank 1 按当前页数，最多只能再容纳 `6 × 128 = 768` 个新 token。**即使队列再长，768 也达不到要凑的 820。** 上限还没扣除后续生成、对齐及其他预留，因此不能把 768 当作实际准入量。

#### 为什么不干脆一直 Decode，等 KV 降下来

- 如果已有请求即将结束，Decode 确实可能释放 KV。但如果大部分还要生成很久，Decode 反而可能继续申请新页。例如，又有 3 条序列跨过页边界且没有请求结束，可用页从 6 降到 3，刚才还可能完整放下的 512 个 token 现在也放不下了。
- Delayer 只看见 `kv_high` 这一位，无法预测哪条请求会在哪一轮结束。它能选择的是“是否额外等一轮凑批”。越过阈值后，先把本轮机会交给 [Adder 的容量检查](python/sglang/srt/managers/schedule_policy.py#L1360)。能接纳就按允许的规模执行，无法接纳时仍可返回空批次并继续 Decode。
- **放行不会释放 KV。** 真正执行 Prefill 通常还会写入新 KV。高水位是放弃继续凑批的启发式条件，不能保证减少内存占用，也不能替代容量检查。上面“最多 6 页”是帮助理解的算例，`decide_coalesce()` 本身不做页数推算。[ATOM 的设计说明](https://github.com/ROCm/ATOM/blob/68e1b646c25eee7f26a30200a80550377ec709b4/atom/model_engine/prefill_delayer.py#L901-L906) 也把高水位与难以继续扩大批次联系在一起。

#### 为什么一侧达到高水位就能结束全组等待

组内共用一次放行决定。若要求所有 rank 同时达到高水位，KV 已紧张的一侧就得继续等其他卡也变紧张。另一侧的空闲页又不能直接拿来装本侧请求。因此源码检查的是**同一个 rank 同时满足 `prefillable=1` 和 `kv_high=1`**，有一个满足即可。若高水位侧本轮没有候选，放行也无法让它推进 Prefill。

| 假设两边都有 Decode、间隔已过、无其他放行条件 | rank 0 有候选 | rank 1 无候选 | 决策 |
| --- | --- | --- | --- |
| 高水位出现在可尝试的一侧 | 94% | 70% | `kv_high`，让 rank 0 现在尝试准入 |
| 高水位仅出现在没有候选的一侧 | 70% | 94% | `align`，继续等 rank 1 具备条件 |

**调参时看结果。** 若 `kv_high` 多且 `actual_execution=false` 也多，先看有候选那一侧的可用页和准入失败原因。若 `kv_high` 频繁放行小批次，而实际容量一直充足，才有理由在相同流量下试着调高阈值，看吞吐收益能否抵消增加的排队时间。

### 3.7 有续块就每轮都能进 batch 吗

**续块享有优先尝试的顺序，但可能整轮都不执行。** 对照下面三步可以看出平时为什么经常看到它连续入批。

1. **先保留续块。** 上一块已生成部分 KV，请求还保留着 `req_to_token` 行。它[跳过部分空队列和新请求槽位检查](python/sglang/srt/managers/scheduler.py#L5185)，即使没有新请求也有机会继续。
2. **再看本轮是否做 Prefill。** [`negotiate_coalesce()`](python/sglang/srt/managers/scheduler.py#L5250) 在构造 Adder 前执行。若决定等待，直接返回，连 `add_chunked_req()` 都不会调用。通过协商后，传给 Adder 的单轮 Delayer 引用会被清空，因此 Adder 内“续块忽略延迟结果”的注释不能用来推断这里会跳过协商。
3. **最后才尝试入批。** [先调用 `add_chunked_req()`](python/sglang/srt/managers/scheduler.py#L5306)，再处理队列里的新请求。若[内存预算不足或对齐后本轮可算长度为 0](python/sglang/srt/managers/schedule_policy.py#L1830)，续块仍会留到后续轮次。真正加入批次的标志是进入 `can_run_list`。

**为什么提前放行？** 这条请求已经占着部分 KV 和请求行，用户却还没拿到首个 token。若每次切块后都等满普通凑批时限，多段等待可能反复叠加。因此只要组内有续块，就把本次等待的放行门槛缩短到 `max(1, ttft_ticks // 2)`。这是组内共用的 `hold_ticks`，没有为每个续块单独启动计时器。若更早满足 `fill` 等条件，无须等到这个门槛。

例如 `ttft_ticks=8`，rank 0 有续块，rank 1 只做 Decode。假设间隔为 0、无高水位，且状态不变。前 4 轮都是 `align`，进入第 5 轮时 `hold_ticks=4`，命中 `partial`。换成同样大小的新请求，其他条件不变，则要等满 8 轮，在第 9 轮命中 `ttft`。如果全组都没有 Decode，第一轮就会走 `no_decode`。

### 3.8 同一波检索问答请求，填充率从 90% 降到 75% 会更快吗

**先让大家投票。** 现在是第 1 毫秒，两侧都有候选，组内正好填到 75%。把阈值降到 75% 就能立刻开算。谁的首字会更快？整波请求也会更快结束吗？

#### 给两组实验回放完全相同的到达时间

两张卡各有 16 条长输出请求在 Decode，观察期间都不会结束。每侧的 chunk 大小为 1,024，前缀缓存状态固定，槽位和 KV 充足。关闭混合批次、动态预算和 Decode 间隔。三个新请求均只需生成一个 token。为缩短现场推演，取 `ttft_ticks=4、stall_ticks=2`，两组只改 `fill_ratio`。

| 到达时间 | 请求落在哪一侧 | 输入 token | 已命中前缀 | 实际还要算 |
| ---: | --- | ---: | ---: | ---: |
| 0 ms | A，rank 0 | 1,024 | 0 | 1,024 |
| 0.5 ms | B，rank 1 | 8,192 | 7,680 | 512 |
| 1.5 ms | C，rank 1 | 384 | 0 | 384 |

**时间假设**　这里看整轮耗时，和 3.1 节只算局部片段的口径不同。假设一轮 Decode 用 1 ms，A+B 同批用 8 ms，A+B+C 同批用 9 ms，C 单独做 Prefill 用 4 ms。用轮次边界近似调度采样点，轮末产出首字，省略网络、分词和流水线重叠。下面的决策按源码推演，毫秒数仅用于比较这两种排法。

#### 在 1 ms 处分叉

| 时间 | 目标 90% | 目标 75% |
| --- | --- | --- |
| 0 ms | 只有 A，`align`，两边先 Decode 一轮 | 相同 |
| 1 ms | B 已到。`(1024 + 512) / 2048 = 75%`，`fill_wait`，再 Decode 一轮 | 刚好达标，`fill`，A+B 从 1 ms 算到 9 ms |
| 1.5 ms | C 到达，能赶上下一次调度 | C 到达，A+B 已经开算，不能中途加入 |
| 2 ms | B+C 共 896，组内 93.75%，`fill`，A+B+C 从 2 ms 算到 11 ms | A+B 仍在计算 |
| 9～13 ms | 11 ms 时三条请求全部完成 | 9 ms 时 A、B 完成。只剩 rank 1 的 C，rank 0 仍在 Decode。9、10、11、12 ms 连续四次 `align` |
| 13～17 ms | 三条已完成 | 13 ms 进入协商时 `hold_ticks=4`，触发 `ttft`。C 单独算到 17 ms |

**为什么等了两轮还不触发 `stall`？** C 在等的时候，只有 rank 1 就绪。rank 0 仍有 Decode，既不满足 `stall_unaligned` 所需的空闲条件，也走不到全员就绪后的普通 `stall`。所以示例里它一直等到 `ttft`。这里的 4 轮从 9 ms 重新计数，C 在 1.5～9 ms 期间已经经历的等待不在这个计数里。

#### 让听众回到三个用户的视角

首字耗时按“产出首字时间 − 到达时间”计算。

| 观察对象 | 目标 90% | 目标 75% | 调低阈值的影响 |
| --- | ---: | ---: | --- |
| A 的 TTFT | 11 ms | 9 ms | 提前 2 ms |
| B 的 TTFT | 10.5 ms | 8.5 ms | 提前 2 ms |
| C 的 TTFT | 9.5 ms | 15.5 ms | **推迟 6 ms** |
| 含 Prefill 的轮次 | 1 | 2 | 多了一次单侧 Prefill |
| 最后一条完成时刻 | 11 ms | 17 ms | 整波晚 6 ms 结束 |

**再改一个条件，结论会反过来。** 如果 C 根本没来，目标 90% 时从 1 ms 起工作量不再增长，2 ms 时 `stall=1`，3 ms 时 `stall=2`，A+B 才放行，到 11 ms 完成。目标 75% 时仍在 9 ms 完成。这次多等的两轮没换来任何新工作。

选阈值时，先看真实流量中有多少 `fill_wait` 最后等来了更大的 `fill`，又有多少以 `stall` 或 `ttft` 收场。再比较各批的 `#new-token`、单位时间的输出吞吐和分位时延。这个例子说明同一项调参会让不同用户得到相反的结果，三条请求不足以估计线上 P99。

## 4. 第二部分 · Shortest Prefill First 决定顺序和批量

### 4.1 从纯最短优先到按负载调整

默认调度策略是 `fcfs`（先来先服务）。改用 `--schedule-policy shortest-prefill-first` 后，调度器优先考虑未缓存工作量少的请求。持续有短请求到达时，较早排队的长请求可能反复被超过。另一方面，若轻载时一个大批次占住设备，新来的短请求仍然要等到下次调度。

这四个参数让调度器用同一个负载信号做两件事。**积压增加时，能插到前面的短请求越来越少，每轮允许处理的 token 越来越多。** 设计来源见 [上游 PR #51957](https://github.com/sgl-project/sglang/pull/51957)。

```mermaid
flowchart TD
    W["waiting_queue 未缓存输入"] --> B["本 rank 积压 B"]
    L["chunked_req 剩余输入"] --> B
    B --> T["H 和 S 计算分界 T"]
    B --> Q["R 和 D 计算预算 Q"]
    T --> F["工作量小于 T<br/>短的先算，可尝试拼入续块"]
    T --> G["工作量大于等于 T<br/>按到达顺序排在后面"]
    F --> O["得到等待队列顺序"]
    G --> O
    O --> A["通过 Delayer 后由 PrefillAdder 准入"]
    Q --> U["按页对齐<br/>达到 C 就撤销额外上限"]
    U --> A
```

图中两条分支表示数据依赖。实际执行时先由 `calc_priority()` 算分界并排序，`coalesce` 放行后才取预算。没有启用 Delayer 时直接进入预算与准入。

### 4.2 先分清三种 token 数

| 量 | 单位和范围 | 代码口径 |
| --- | --- | --- |
| `w`，排序工作量 | 一条请求，至少 1 token | `max(1, 输入长度 + 已有输出长度 − max(已匹配前缀, 已就绪的存储前缀终点))` |
| `B`，Prefill backlog | 单个 rank，可远大于 `C` | 等待队列中尚需计算的 token 总数，加正在分块的请求剩余量。对已确认的存储命中，扣除未与匹配前缀重叠的部分 |
| `pending`，凑批用估计值 | 单个 rank，最多 `C` | 续块剩余量加等待请求的 `w`，累加到 `C` 即停止。之后再跨 rank 汇总 |

没有外部缓存、没有续块且请求均有未命中 token 时，可以先用 `B = Σw` 理解。使用分层缓存时，已经确认但还在预取途中的存储命中会从 B 中扣掉，排序要等数据就绪才相应减小 w。两个值可能不同。B 也不含将来计划生成的 token 数。

### 4.3 四个参数速查

以下均为 float，显式值必须有限，支持小数。`C` 为本 rank 生效的 chunk 大小，`x = B / C` 表示积压了多少个 chunk。

| 参数 | CLI 默认 → 生效值 | 硬性范围 | 调节作用 |
| --- | --- | --- | --- |
| `--shortest-prefill-boundary-halving-chunks`（H） | `0.0`，关闭这套负载调整 | `H ≥ 0`，开启时 `H > 0` | 超过起点后，每多积压 H 个 chunk，分界减半。H 小则更快转向到达顺序 |
| `--shortest-prefill-boundary-decay-start-chunks`（S） | `None → 2H` | `S ≥ 0` | 起点前分界保持 C。S 大则较长时间保留最短优先，设 0 从出现积压就开始衰减 |
| `--shortest-prefill-budget-min-ratio`（R） | `None → 1/8` | `0 ≤ R ≤ 1` | 空队列的预算基数为 `R × C`。R 越小，轻载时批次可能越小。0 关闭动态预算，1 从一开始就无额外限制 |
| `--shortest-prefill-budget-doubling-chunks`（D） | `None → H` | 显式值 `D > 0` | 每多积压 D 个 chunk，原始预算翻倍。D 越大，恢复到完整 chunk 越慢 |

**组合约束及原因**

- **策略与前缀缓存。** `H > 0` 要求 `--schedule-policy shortest-prefill-first`。该策略依靠前缀匹配计算未缓存工作量，[初始化要求启用前缀缓存](python/sglang/srt/managers/schedule_policy.py#L625)，不能传 `--disable-radix-cache`。
- **分块与页大小。** H、S、D 的单位都依赖 C，且计算积压倍数时要除以 C。必须启用正数 `--chunked-prefill-size`。为使分块边界与 KV 页对齐，常规生成路径还要求每 rank 的 C 能被 `page_size` 整除。
- **总开关。** `H = 0` 时不创建负载调整对象，必须省略 S、R、D，即使显式写 `R=0` 也会被拒绝。若仍选用 `shortest-prefill-first`，基础最短优先继续生效。
- **预算开关。** `R = 0` 时预算已关闭，翻倍周期没有作用，须省略 D。预算生效时 D 出现在指数的分母，必须为正。只研究分界时可设 `H=1、S=2、R=0`。
- **其他策略。** 分界与非零 `--shortest-prefill-aging-factor` 都会改变长短请求的排序，当前实现明确互斥。`--dllm-algorithm` 走独立的组批路径，不能开启 H。`--enable-priority-scheduling` 只支持 `fcfs/lof/lpm`。特殊的 [`bidir_prefix_len ≥ 0` 请求](python/sglang/srt/managers/tokenizer_manager.py#L1964)也会拒绝生效中的动态预算。

**最容易混淆的联动**　只写 `H=1` 会同时得到 `S=2、R=0.125、D=1`。若只把 H 改成 2，省略的 S 和 D 也分别变成 4 和 2。想隔离 H 的影响，要固定 S，并固定 D 或关闭预算。

### 4.4 分界 T 让哪些请求先算

```text
T = C × 2 ^ (−max(0, x − S) / H)          H > 0，^ 表示乘方
w <  T    先排，按 w 升序，同值按进入等待队列的时间排序
w >= T    后排，组内按进入等待队列的时间排序
```

比较用浮点分界，等于分界就进入后一组。实现还把重复前缀等暂时降权标记放在排序键首位。下面假设所有请求都没有被临时降权。

设 `C=1024、H=1、S=2`，甲（1,280）、乙（640）、丙（128）依次到达。括号中都是未缓存 token 数。**在还没执行任何一个请求前**，分别观察两个队列快照。

| 快照 | backlog | 分界 | 短请求组 | 按到达顺序的组 | 完整顺序 |
| --- | ---: | ---: | --- | --- | --- |
| 甲、乙、丙 | 2,048 | 1,024 | 丙、乙 | 甲 | 丙 → 乙 → 甲 |
| 又来丁（1,024） | 3,072 | 512 | 丙 | 甲、乙、丁 | 丙 → 甲 → 乙 → 丁 |

乙的工作量仍为 640。分界从 1,024 降到 512 后，乙和甲同组，较早到达的甲就排到了乙前面。负载继续增大，分界降到 1 或更低时，因 `w ≥ 1`，同一降权等级内的请求全部按到达顺序排。这个机制缓解长请求饥饿，未给每条请求承诺最大等待时长。

**再加一条正在续算的长请求。** 另看一个快照，续块还剩 2,304，队列有 128 和 640 两条，`B=3072、T=512`。本轮可用 1,024 token，页大小 128，不计其他开销。`shortest_prefill_chunk_limit()` 可为 128 的请求预留一页，续块上限变为 896。640 的请求属于到达顺序组，不能与仍在分块的请求拼批。预留还要求候选排在续块之前、能完整放入、至少留一页给续块。没有续块时，后一组仍可正常被接纳。

### 4.5 预算 Q 让这一轮最多算多少

当 `0 < R < 1` 时，原始预算从空队列开始增长，**无需等到 S**。这就是为什么分界还没变，首批 token 数已经变了。

```text
Qraw = R × C × 2 ^ (x / D)
x >= D × log2(1/R)     → Qraw 达到 C，返回 None，撤销这层限制
否则，U = page_size，另有截断对齐要求时取 lcm(page_size, truncation_align_size)
Q = max(U, floor(Qraw / U) × U)
```

当预算生效时，常规非混合批次下，调度器把本轮 `chunked_prefill_size` 和 `max_prefill_tokens` 分别与 Q 取较小值。混合批次会先补回 Decode 行数，再由 Adder 扣除，以免重复占用 Prefill 预算。`None` 只撤销动态预算，常规 chunk、总 token、页、KV 和槽位限制仍在。

**建议在这里停下来让听众算一行。** 令 `C=1024、H=1、S=2、R=1/8、D=1、U=128`，解除额外预算的时点为 `x=3`。

| B（token） | x（chunk） | 分界 T | 原始预算 Qraw | 本轮额外上限 |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 1,024 | 128 | 128，仅展示公式起点 |
| 512 | 0.5 | 1,024 | 约 181 | 128，向下对齐一页 |
| 1,024 | 1 | 1,024 | 256 | 256 |
| 2,048 | 2 | 1,024 | 512 | 512 |
| 2,560 | 2.5 | 约 724 | 约 724 | 640 |
| 3,072 | 3 | 512 | 1,024 | 无，常规 chunk 仍为 1,024 |
| 4,096 | 4 | 256 | 公式值 2,048 | 无 |

同样设置下，一条 512 token 冷请求第一轮只处理 128。若没有其他请求，下一轮的 B 变成 384，要重新算预算。**每轮都重新看积压**，不能把首轮预算简单乘一个固定轮数来预测所有请求。

## 5. 两组同时开启，回到开场题

假设两个 rank 都在 Decode，已通过前置检查，间隔为 0，没有高水位、停滞或等待超时。各有一条冷请求，配置沿用上一表，`fill_ratio=0.9`，没有混合批次。

| 阶段 | rank 0 | rank 1 |
| --- | ---: | ---: |
| 本地积压 B | 1,280 | 896 |
| 排序分界 T | 1,024 | 1,024 |
| 交给 Delayer 的 pending | 1,024 | 896 |
| 预算原始值 | 约 304.4 | 约 234.8 |
| 放行后对齐到 128 的预算 | **256** | **128** |

**答案是可以开始。** 两边都就绪，组内填充率 `(1024 + 896) / (2 × 1024) = 93.75%`，达到目标。即使 rank 1 本地只有 87.5%，也能一起放行。随后各自计算预算。假设其他资源充足、分块只按 128 对齐，两边本轮可分别处理 256 和 128 个 token。

由此可见，**93.75% 描述的是协商时有多少工作在等。实际这一批的预算合计只有 384 token。** 如果日志里 `fill` 很多，设备端却总是小批次，先看动态预算和准入限制，再决定是否调高填充率。反过来，若长期卡在 `align`，调低 `fill_ratio` 也绕不过全员就绪条件。

**现场追问**　把 rank 0 的输入加到 4,096，其他条件不变，会怎样？它上报的 pending 仍封顶在 1,024，组内填充率仍为 93.75%。但 rank 0 的本地积压达到 4 个 chunk，分界降到 256，动态预算上限解除。rank 1 仍受 128 token 的预算限制。跨 rank 一起放行后，两边的实际工作量仍可能相差很大。

## 6. 性能案例：哪些现象已经测到

### 6.1 凑批能否改善吞吐

[上游 PR #51265 的性能记录](https://github.com/sgl-project/sglang/pull/51265) 使用两张 AMD MI355X、DeepSeek-V4.1-Flash、DEP2 和并发 128 的 agentic trace。将已开启的 Delayer 从默认模式切换到 `coalesce` 后，报告吞吐从 229,469 变为 235,185 token/s，约 **+2.5%**，交换测试次序后约 **+2.2%**。

这组结果适合说明“跨 rank 负载不均时值得尝试凑批”。硬件、模型和流量都会影响收益。将它迁移到 Ascend 时，需重新比较同一负载下的吞吐、P99 TTFT 和 P99 ITL，不能把这个百分比当作 NPU 预期值。

### 6.2 Ascend 上实际算了多少 token

工作区保留了 2026-12-10 至 12-11 的两组功能记录，SGLang 版本 `12a4308443`。环境 88 使用 Qwen3-0.6B，A5 使用 Qwen3-8B 并设置 `ASCEND_USE_FIA=1`。均为单卡、`C=1024`、页大小 128、前缀缓存开启、关闭 overlap 和 Delayer。每例重启服务，发送一条固定长度冷请求，两边均通过 **9/9** 项。以下摘取两边一致的实际序列。

| 单条输入 | 配置变化 | 各批实际 `#new-token`，按执行顺序 | 观察 |
| ---: | --- | --- | --- |
| 512 | 仅设 H=1 | `128 × 4` | 轻载时，预算对齐到一页 |
| 3,072 | 仅设 H=1 | `1024 → 512 → 256 × 3 → 128 × 6` | 共 11 批，第一轮解除上限，第二轮 B 降为 2,048，预算重新生效 |
| 1,024 | H=1，R=0.25，D=1 | `512 → 256 → 256` | 同一个请求也会动态改块 |
| 1,024 | H=1，R=0.25，D=2 | `256 × 4` | 仅增大 D，首批由 512 减至 256 |

再看一个只改分界的对照。固定输入 2,048，`S=0、R=0`，H 从 1 改成 2，分界从 256 变成 512，但两次实际都为 `1024 → 1024`。**单请求能验证分界数值和切块，无法验证多请求重排收益。**

原始数据可查 [88 逐例记录](../output/shortest_prefill_npu_88_card9/results/results.jsonl) 和 [A5 逐例记录](../output/shortest_prefill_gsm8k_20261211/a5/functional-fia/results.jsonl)。其中 `batches` 保留了每一轮的 token 数。

### 6.3 Ascend 上有无吞吐变化

以下来自已有的 **GSM8K 精度回归**。同一环境中，两组均为 Qwen3-8B BF16、单卡、5-shot、200 题、temperature 0、最多输出 512 token、随机种子 0、eager Decode，关闭 overlap、Delayer 并跳过服务端预热。基线保留 `shortest-prefill-first`，实验组增加 `H=1、S=2、R=0.125、D=1`。

| 环境及原始指标 | 答对题数 | 整组评测耗时（秒） | 输出吞吐（token/s） |
| --- | ---: | ---: | ---: |
| 88 · [基线](../output/shortest_prefill_gsm8k_20261211/88/accuracy/baseline.json) → [开启](../output/shortest_prefill_gsm8k_20261211/88/accuracy/enabled.json) | 190 → 191 | 69.13 → 35.14 | 347.47 → 687.13 |
| A5 · [基线](../output/shortest_prefill_gsm8k_20261211/a5/accuracy/baseline.json) → [开启](../output/shortest_prefill_gsm8k_20261211/a5/accuracy/enabled.json) | 190 → 192 | 73.91 → 44.38 | 330.87 → 548.92 |

[评测器](python/sglang/test/run_eval.py#L196) 用总生成 token 数除以整组评测耗时得到输出吞吐。两组实验都观察到吞吐升高，值得做专门的服务压测。每个配置只有一份评测记录，且先跑基线，缓存、首次编译、请求到达节奏和生成长度等因素未被独立控制。**不能据此归因到某一个参数、声称稳定提速，或推断 TTFT 和模型精度得到改善。** 本组数据也没有测试 `coalesce`。

## 7. 在 Ascend NPU 上如何使用

### 7.1 启动前先确认四项条件

1. Linux Ascend 主机或容器已安装匹配的 CANN、`torch_npu`、`sgl_kernel_npu`、SGLang CLI 和模型依赖。下例在仓库根目录用 Bash 执行。按实际环境修改模型目录、CANN 脚本、空闲卡号与端口。
2. NPU 使用通用 Scheduler，Ascend 后端负责设备计算。[NPU 默认配置](python/sglang/srt/hardware_backend/npu/utils.py#L163) 选择 `ascend`，页大小未指定时设为 128，chunk 默认还可能随设备内存变化。下面显式指定 chunk 和页，便于复算。
3. [attention DP 配置逻辑](python/sglang/srt/arg_groups/parallel_hook.py#L360) 会将 CLI 的 chunk 大小整除 `attn_dp_size`。例中 `TP=2、attention DP=2、attention CP=1`，`2048 // 2 = 1024`。TP 需能被 `attn_dp_size × attn_cp_size` 整除。本版本独立副本 `--dp-size` 与 `--attn-dp-size` 不能同时大于 1。
4. A5 历史环境因默认 attention 算子未覆盖对应架构，使用 `ASCEND_USE_FIA=1`。只有相同后端条件才需沿用，基线和实验组保持一致。

服务端和压测端在同一台机器的两个终端执行下面的公共准备命令。

```bash
export MODEL_PATH=/models/Qwen3-8B
export ASCEND_ENV_SH=/usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ASCEND_ENV_SH"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export PORT=30000
# 如需复现上述 A5 环境，取消下一行注释
# export ASCEND_USE_FIA=1
sglang serve --help | grep -E 'prefill-delayer|shortest-prefill|attn-dp-size'
```

### 7.2 第一组 · 双卡观察 coalesce

以下是**双卡试验模板**，先在支持该模型、attention DP 和 overlap 的环境验证。使用两张空闲 NPU。例中保留 `shortest-prefill-first` 但不启用动态分界和预算，这样下一步可以做同拓扑的组合对照。初次实验将 Decode 间隔设为 0，便于看清凑批原因。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
sglang serve \
  --model-path "$MODEL_PATH" --device npu --attention-backend ascend \
  --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --random-seed 0 \
  --tp-size 2 --attn-dp-size 2 --chunked-prefill-size 2048 --page-size 128 \
  --schedule-policy shortest-prefill-first --prefill-decode-interval 0 \
  --enable-metrics --enable-metrics-for-all-schedulers \
  --enable-prefill-delayer --prefill-delayer-mode coalesce \
  --prefill-delayer-fill-ratio 0.9 --prefill-delayer-stall-ticks 10 \
  --prefill-delayer-ttft-ticks 200 --prefill-delayer-kv-high-watermark 0.9
```

启动日志应有 `PrefillDelayer coalesce mode`，核对 `dp_size=2`、`chunk=1024` 和最终 `disable_overlap_schedule=False`。用持续流式并发让新请求在已有 Decode 时到达，观察 `align`、`fill_wait` 和 `fill` 的出现频率。只发一条冷请求常会命中 `no_decode`，看不到凑批。

### 7.3 第二组 · 单卡观察分界和预算

先停掉前一个服务或换用空闲端口。下面的服务用于观察策略和做压测。动态分界和预算本身允许 overlap 开启。与双卡示例的性能不可直接横比。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
sglang serve \
  --model-path "$MODEL_PATH" --device npu --attention-backend ascend \
  --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --random-seed 0 \
  --tp-size 1 --chunked-prefill-size 1024 --page-size 128 \
  --enable-metrics --schedule-policy shortest-prefill-first \
  --shortest-prefill-boundary-halving-chunks 1 \
  --shortest-prefill-boundary-decay-start-chunks 2 \
  --shortest-prefill-budget-min-ratio 0.125 \
  --shortest-prefill-budget-doubling-chunks 1
```

若要复现第 6.2 节的 9 个功能用例，先停掉手动服务。运行[现有测试脚本](test/manual/shortest_prefill_npu/run_test.sh)，由它逐例启停服务。脚本使用 `--disable-overlap-schedule` 和 `--skip-server-warmup`，仅适用于这里的单卡功能验证，勿把这些选项直接带到 Delayer 实验。

```bash
export NPU_DEVICES=0
bash test/manual/shortest_prefill_npu/run_test.sh "./spf_results_$(date +%Y%m%d_%H%M%S)"
```

### 7.4 用指标解释一次调度

开启 `--enable-metrics` 后，在服务运行且有流量时查询。多 rank 观察时保留 rank 标签，避免把同一轮上报的多个协商结果误算成多次调度。

```bash
curl -fsS "http://127.0.0.1:$PORT/metrics" |
  grep -E '^sglang:(prefill_delayer_outcomes_total|shortest_prefill_)'
```

| 看哪里 | 能回答什么 |
| --- | --- |
| `sglang:prefill_delayer_outcomes_total` | 按 `input_estimation="coalesce"` 筛选，看 `output_reason`、`output_allow`、`actual_execution`。用同一时间窗的增量比较等待与放行原因 |
| `sglang:prefill_delayer_wait_forward_passes` | 放行且实际成批时记录。`coalesce` 填入先前的 `hold_ticks`，不含 `interval`。本版 `coalesce` 未单独填入等待秒数，`wait_seconds` 不能用作真实 TTFT |
| `sglang:shortest_prefill_backlog_tokens`、`sglang:shortest_prefill_class_boundary_tokens`、`sglang:shortest_prefill_token_budget` | 观察 B、T 和预算。无额外上限时指标显示 C。它们是采样值，不一定与任一日志逐行对应 |
| `Experimental shortest-prefill-first` 和 `Prefill batch` 日志 | 前者抽样打印 `class_boundary`、`backlog`，分界转为整数显示。后者的 `#new-token`、`#cached-token` 和 `#new-seq` 显示实际组批情况。`#pending-token` 的采样时点与排序前 B 不同 |

## 8. 如何证明调参真的有用

### 8.1 从现象选择试验

| 业务现象 | 优先试什么 | 用什么判断 |
| --- | --- | --- |
| 多 rank 经常只有一侧在做 Prefill | 固定请求路由，对比关闭 Delayer 和开启 `coalesce`，观察开启后 `align` 占比 | 相同并发下的输出吞吐、P99 ITL 和 P99 TTFT |
| 有 Decode 时小请求总在等，`fill_wait` 多 | 仅将 `fill_ratio` 从 0.9 降到 0.75。若主要靠 `stall` 放行，另测 `stall_ticks` 从 10 降到 5 | 首字尾延迟是否下降，吞吐是否仍满足目标 |
| `align` 多，其他 rank 持续 Decode | 检查流量偏斜，单独降低 `ttft_ticks`，同时注意续块门槛也减半 | 长等待是否减少，是否又出现严重不均衡 |
| 长请求在持续短流量下排队过久 | 固定 R、D，先减小 S 或 H，使更多中等请求进入到达顺序组 | 按未缓存长度分桶看长请求 P99 TTFT 和短请求 P50 TTFT |
| 短请求常被一个正在执行的大块挡住 | 固定 H、S、D，降低 R，让下次调度更早发生 | 短请求 TTFT、长请求分块轮数和输出吞吐 |
| 单条长请求被切碎，`#new-token` 常只有一页 | 增大 R 或减小 D，或固定分界后用 `R=0` 且省略 D 做对照 | 长请求首字、每批 token 数、老请求的 ITL |

这些数值仅作为试验点。若目标是改善 99 分位首字，先定义业务可接受的吞吐损失和 ITL 上限，再决定保留哪一组。

### 8.2 做四组可归因的对照

在**同一套双卡命令**上固定 `shortest-prefill-first`、overlap、TP、attention DP、C、page、模型、精度、缓存条件和流量。将 7.3 中最后四个参数作为一组添加到 7.2 的命令，保留双卡原有的 `--chunked-prefill-size 2048`。

| 组别 | Delayer | 动态分界与预算 | 用途 |
| --- | --- | --- | --- |
| A | 移除总开关和五项参数 | 四项都省略 | 基础最短优先 |
| B | `coalesce` | 四项都省略 | B 与 A 看凑批 |
| C | 关闭 | H=1，S=2，R=0.125，D=1 | C 与 A 看负载调整 |
| D | `coalesce` | 与 C 相同 | D 与 B 看加预算和分界后的变化，D 与 C 看加凑批后的变化 |

进一步拆分 C 时，用 `H=1、S=2、R=0` 且省略 D 做仅分界组。要比较调度策略本身，再单独加 `fcfs` 基线。

### 8.3 一条可重复的压测命令

在第二个终端完成 7.1 的公共准备。每个配置启动稳定后运行以下命令，`TAG` 随组别和轮次更换。当前仓库的客户端入口是 [`sglang.benchmark.serving`](python/sglang/benchmark/serving.py)。保留流式响应，用 `random-ids` 发送 token ID，避免下载额外数据集。

```bash
set -o pipefail
TAG=A_1
python3 -m sglang.benchmark.serving \
  --backend sglang --host 127.0.0.1 --port "$PORT" --model "$MODEL_PATH" \
  --dataset-name random-ids --tokenize-prompt \
  --random-input-len 2048 --random-output-len 256 --random-range-ratio 0.25 \
  --num-prompts 512 --max-concurrency 32 --request-rate inf \
  --warmup-requests 32 --seed 42 --output-details \
  --output-file "$TAG.jsonl" 2>&1 | tee "$TAG.log"
```

- 此例输入长度为 512～2,048，输出长度目标为 64～256。`inf` 表示尽快发压，最多 32 个并发请求。它适合测高负载表现。另做一组有限请求速率的测试，例如 `--request-rate 5`，实际以能观察到较低 backlog 的速率为准。轻载时才容易看出动态预算差异。
- 每组至少做 3 次，轮换 A/B/C/D 顺序，使用同样的预热流程、种子和初始缓存状态。重复发送同一批 ID 可能引入缓存命中，必要时每轮重启专用测试服务。每轮使用唯一文件名，保留客户端 JSONL、日志和服务端配置。
- 先核对 `completed` 和错误数，再比较 `median_ttft_ms`、`p99_ttft_ms`、`p99_itl_ms`、`p99_tpot_ms`、`output_throughput` 与 `request_throughput` 的多轮中位数。若波动超过 5%，先检查卡上其他任务、缓存与预热。少量请求的 P99 容易受极端样本影响，正式结论应扩大样本并补测真实长短混合流量。

## 9. 收尾与源码索引

**最后让大家回答三个问题。** 如果 `align` 很多，降低填充率就够了吗？如果 `fill` 已放行，本轮一定算满一个 chunk 吗？只改 H，默认的 S 和 D 会不会跟着变？

**答案**　先检查未就绪的 rank。放行后还要受本地预算和准入约束。S、D 未显式设置时分别跟随 `2H` 和 `H`。

| 想现场打开哪段代码 | 入口 |
| --- | --- |
| 默认值、类型和非法组合 | [Delayer 字段](python/sglang/srt/arg_groups/fields/schedule.py#L289) · [最短优先字段](python/sglang/srt/arg_groups/fields/schedule.py#L139) · [参数校验](python/sglang/srt/arg_groups/validation_hook.py#L488) |
| 初始化、主循环、挑选批次 | [init_schedule_policy](python/sglang/srt/managers/scheduler.py#L1682) · [event_loop_overlap](python/sglang/srt/managers/scheduler.py#L2459) · [get_next_batch_to_run](python/sglang/srt/managers/scheduler.py#L4872) |
| 协商与放行 | [单轮入口](python/sglang/srt/managers/scheduler.py#L5047) · [pending 和调用顺序](python/sglang/srt/managers/scheduler.py#L5147) · [状态机](python/sglang/srt/managers/prefill_delayer.py#L116) · [汇总与 finalize](python/sglang/srt/managers/prefill_delayer.py#L522) |
| 积压、排序、预算、续块 | [负载定义](python/sglang/srt/mem_cache/common.py#L183) · [排序与预留](python/sglang/srt/managers/schedule_policy.py#L726) · [分界与预算公式](python/sglang/srt/managers/shortest_prefill_load.py#L33) · [应用预算](python/sglang/srt/managers/scheduler.py#L5269) |
| 日志与指标 | [Delayer 结果](python/sglang/srt/observability/metrics_collector.py#L1594) · [最短优先指标](python/sglang/srt/managers/scheduler_components/metrics_reporter.py#L1449) |
| 可复查的测试 | [协商分支](test/registered/unit/managers/test_prefill_delayer_coalesce.py) · [排序、预留和对齐](test/registered/unit/managers/test_schedule_policy.py#L429) · [预算传入 Adder](test/registered/unit/managers/test_scheduler_held_row_admission.py#L310) · [参数组合](test/registered/unit/server_args/test_server_args.py#L6160) · [NPU 功能测试](test/manual/shortest_prefill_npu/README.md) |

源码链接相对仓库根目录，历史数据链接指向同一工作区的 `../output/`。单独转发这份 Markdown 时，正文中的算例和结果表可独立阅读，时序图与流程图需要支持 Mermaid 的阅读器。
