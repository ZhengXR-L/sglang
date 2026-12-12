# SGLang shortest-prefill 负载自适应参数分析

分析对象（4 个实验性参数）：

| # | 参数 | 简称 |
|---|---|---|
| 1 | `--shortest-prefill-boundary-halving-chunks` | **K**（总开关） |
| 2 | `--shortest-prefill-boundary-decay-start-chunks` | 衰减起点 |
| 3 | `--shortest-prefill-budget-min-ratio` | 预算下限比例 r |
| 4 | `--shortest-prefill-budget-doubling-chunks` | 预算翻倍节奏 D |

> 代码基线：当前工作区（`python/sglang`），文中行号为本地文件行号，随代码演进可能漂移，以符号名为准。

---

## 1. 背景与机制概述

`--schedule-policy shortest-prefill-first` 按"未缓存 token 最少"优先调度。队列中持续涌入短请求时，大请求永远排不上队（TTFT 无穷大，饿死）。

本组参数给该策略加入**两个随积压 B（backlog）自动调节的机制**：

```text
① class boundary（分类边界，随 B 指数下降）
   未缓存 work <  boundary → 短类：按 work 升序调度，可拼进续块 batch
   未缓存 work >= boundary → 大类：按到达时间（FCFS）调度，绝不拼续块
   B 越大 → boundary 越低 → 越多请求归入大类 → 调度退化为 FCFS → 大请求获救

② prefill token budget（批预算，随 B 指数上升）
   本轮 prefill batch 的 token 总量上限 = r·C · 2^(B/D·C)，封顶 C
   B 小 → 批小 → 短请求更快出 TTFT；B 大 → 预算翻倍放开 → 吞吐恢复
```

两个机制**共用同一个 B**，方向相反：boundary 随负载**下降**（保大请求），预算随负载**上升**（降短请求 TTFT）。

---

## 2. 整体代码调用顺序图

### 2.1 启动期 + 每调度 tick 的时序

```mermaid
sequenceDiagram
    autonumber
    participant CLI as ServerArgs
    participant VH as ValidationHook
    participant SCH as Scheduler.__init__
    participant RES as ShortestPrefillLoadScaling.resolve
    participant POL as SchedulerPolicy
    participant MAIN as get_new_batch_prefill
    participant UPD as _update_shortest_prefill_load
    participant SRT as _sort_by_shortest_prefill
    participant TB as token_budget
    participant AD as PrefillAdder

    CLI->>VH: 4 个参数进入校验链 (策略 / 互斥 / 依赖 / 范围)
    VH->>VH: 校验不通过则启动失败
    SCH->>RES: resolve(C, K, decay_start, ratio, doubling)
    RES-->>POL: 冻结常量包 (K=0 时返回 None, 全机制关闭)

    loop 每个调度 tick
        MAIN->>UPD: calc_priority 触发
        UPD->>UPD: B = 等待请求未缓存之和 + 续块剩余
        UPD-->>POL: 写入 shortest_prefill_backlog 与 class_boundary
        MAIN->>SRT: 四元组排序 (短类按 work 升序, 大类按 FCFS)
        MAIN->>TB: prefill_token_budget(B, page_size, align)
        TB-->>MAIN: 返回预算 int, None 表示不限
        MAIN->>MAIN: min() 压低 chunked_prefill_size 与 max_prefill_tokens
        MAIN->>AD: 构造 adder (rem_chunk_tokens, rem_total_tokens)
        AD->>AD: 逐请求扣费, rem 耗尽则 budget_state 停止装批
        MAIN->>MAIN: can_join_continuing_chunk: 大类请求禁止拼续块
    end
```

### 2.2 涉及文件清单

| 阶段 | 文件 | 关键符号 |
|---|---|---|
| 参数定义 | [python/sglang/srt/arg_groups/fields/schedule.py](python/sglang/srt/arg_groups/fields/schedule.py) | 4 个 ServerArgs 字段（L139 起） |
| 启动校验 | [python/sglang/srt/arg_groups/validation_hook.py](python/sglang/srt/arg_groups/validation_hook.py#L488-L535) | 校验钩子 |
| 常量构造 | [python/sglang/srt/managers/shortest_prefill_load.py](python/sglang/srt/managers/shortest_prefill_load.py#L32-L88) | `resolve` / `class_boundary` / `token_budget` |
| 注入策略 | [python/sglang/srt/managers/scheduler.py](python/sglang/srt/managers/scheduler.py#L1698-L1704) | 构造 `SchedulerPolicy` 时调用 resolve |
| B 计算与排序 | [python/sglang/srt/managers/schedule_policy.py](python/sglang/srt/managers/schedule_policy.py#L402-L412) | `calc_priority` → `_update_shortest_prefill_load` → `_sort_by_shortest_prefill` |
| 单请求量 | [python/sglang/srt/mem_cache/common.py](python/sglang/srt/mem_cache/common.py#L183-L195) | `prefill_load_tokens` |
| 预算应用 | [python/sglang/srt/managers/scheduler.py](python/sglang/srt/managers/scheduler.py#L5260-L5276) | 两个 `min()` clamp |
| 装批扣费 | [python/sglang/srt/managers/schedule_policy.py](python/sglang/srt/managers/schedule_policy.py#L1465-L1477) | `PrefillAdder.rem_chunk_tokens` / `budget_state` |
| 续块准入 | [python/sglang/srt/managers/scheduler.py](python/sglang/srt/managers/scheduler.py#L5380-L5386) | `can_join_continuing_chunk` |
| 可观测性 | [python/sglang/srt/managers/schedule_policy.py](python/sglang/srt/managers/schedule_policy.py#L794-L806) | 128 次一打日志；`/v1/loads` 上报 |

---

## 3. 参数总览

| 参数 | 类型 | 默认值 | 换算后的常量（×C） | 一句话语义 |
|---|---|---|---|---|
| boundary-halving-chunks | float | **0.0** | `halving_tokens = K·C` | 总开关 + 边界每 K·C 积压减半 |
| boundary-decay-start-chunks | Optional | None → **2K** | `decay_start_tokens` | 积压未超过它，边界不动 |
| budget-min-ratio | Optional | None → **1/8** | `budget_min_tokens = r·C` | B=0 时的批预算下限 |
| budget-doubling-chunks | Optional | None → **K** | `budget_doubling_tokens = D·C` | 积压每涨 D·C，预算翻倍 |

单位约定：所有 `*_chunks` 都是"**每 DP attention rank 的 chunked prefill size（C）的倍数**"。resolve 时乘以 C 换成 token —— 这使**策略形状与 chunk 大小解耦**（改 C 行为不变），且每个 TP/DP rank 用自己的 C 解析出相同的 token 常量，保证 rank 间批次一致。

---

## 4. 各参数详解

### 4.1 `--shortest-prefill-boundary-halving-chunks`（K，总开关）

| 项 | 内容 |
|---|---|
| 定义 | schedule.py，float |
| 默认值 | 0.0（关闭） |
| 取值范围 | 有限非负；0 = 关闭全部机制 |
| 前置约束 | 必须搭配 `--schedule-policy shortest-prefill-first` 且已启用 `--chunked-prefill-size`（否则 resolve 抛 ValueError） |

**作用**（三重身份）：

1. **总开关**：`K=0` → `resolve()` 返回 `None` → boundary 恒为 ∞（全员短类）、预算恒为 None（不限流），策略退化为纯 shortest-prefill-first。
2. **边界衰减速率**：`class_boundary` 公式中的减半周期（见 5.2）。
3. **默认值来源**：未显式设置另外三个参数时，`decay_start = 2K`、`doubling = K` —— 即只设 K 一个参数，整套机制的"形状"就确定了。

**调参直觉**：K 越大 → 边界减半越慢 → 越晚放弃最短优先（短请求 TTFT 更好，大请求等待更久）；K 越小 → 越快退化成 FCFS。

### 4.2 `--shortest-prefill-boundary-decay-start-chunks`（衰减起点）

| 项 | 内容 |
|---|---|
| 定义 | schedule.py，Optional |
| 默认值 | None → 派生为 **2K**（个 chunk） |
| 取值范围 | 有限非负；设置它之前必须显式设置 K |

**作用**：`class_boundary = C · 2^(−max(0, B − decay_start) / (K·C))` 中的平移量。积压 B ≤ decay_start 时边界恒等于 C——即"比一个 chunk 还小的请求都算短请求"，**轻载时完全保持原策略行为**；超过后每 K·C 积压减半一次。

**调参直觉**：调大 → 更多负载区间保持纯最短优先（适合短请求为主、偶发大请求的场景）；调小（含 0）→ 空队列就开始衰减，更激进地保大请求。

### 4.3 `--shortest-prefill-budget-min-ratio`（预算下限比例 r）

| 项 | 内容 |
|---|---|
| 定义 | schedule.py，Optional |
| 默认值 | None → **1/8** |
| 取值范围 | ∈ (0, 1]；**0 = 显式关闭预算**（`budget_full_backlog` 置 0 → 任何 B 都返回 None）；若同时显式设置了 doubling-chunks，则不允许设为 0 |

**作用**：预算公式 `r·C · 2^(B/D·C)` 的底数，即 B=0 时每个 prefill batch 的 token 上限（r=1/8、C=8192 → 1024 tok）。队列浅时批次被压小，短请求一轮 batch 即可算完进入 decode，TTFT 显著降低；代价是轻载吞吐下降。

**调参直觉**：调小 → 轻载 TTFT 更好但吞吐更低；调大到 1 → 预算恒等于 C，机制失效。

### 4.4 `--shortest-prefill-budget-doubling-chunks`（预算翻倍节奏 D）

| 项 | 内容 |
|---|---|
| 定义 | schedule.py，Optional |
| 默认值 | None → **K** |
| 取值范围 | 有限且 > 0；设置它之前必须显式设置 K；设置了它就不能把 min-ratio 设为 0（预算关闭与恢复节奏矛盾） |

**作用**：预算的指数恢复速率——积压每增加 `D·C` 个 token，预算翻一倍。同时决定**预算解除限流的确切时刻**：

```python
budget_full_backlog = D·C·log₂(1/r)    # B 到这里时公式恰好涨到 C，之后返回 None
# 例：D=2, C=8192, r=1/8 → 16384·3 = 49152
```

**调参直觉**：D 越大 → 预算恢复到 C 越慢、限流区间越长；解除点（full_backlog）与 D 成正比。

---

## 5. 生效的重要逻辑

### 5.1 启动期：resolve() 生成冻结常量包

[shortest_prefill_load.py#L32-L69](python/sglang/srt/managers/shortest_prefill_load.py#L32-L69)：

```python
if not halving_chunks:
    return None                       # K=0 → 一切关闭
if not chunked_prefill_size:
    raise ValueError(... requires chunked prefill)
if decay_start_chunks is None:
    decay_start_chunks = 2 * halving_chunks      # 默认值派生
if budget_min_ratio is None:
    budget_min_ratio = 1 / 8
if budget_doubling_chunks is None:
    budget_doubling_chunks = halving_chunks
# 乘 C 换 token，存入 frozen msgspec 结构体（不可变）
```

`budget_min_ratio=0` 的实现方式是 `budget_full_backlog = ... if budget_min_ratio else 0.0`：把"解除限流点"提前到 0，使任何 B 都命中"已达上限"分支返回 None——用单一公式覆盖"关闭"语义，无需额外开关字段。

### 5.2 运行期：B → boundary → 分类排序 → 续块准入

每 tick 在 `calc_priority`（[schedule_policy.py#L402-L412](python/sglang/srt/managers/schedule_policy.py#L402-L412)）中，排序前先刷新 B（[_update_shortest_prefill_load#L777-L792](python/sglang/srt/managers/schedule_policy.py#L768-L792)）：

```python
backlog = Σ prefill_load_tokens(r.seqlen, r.num_matched_prefix_tokens,
                                waiting_storage_span(...))   # 每个等待请求的未缓存量
        + max(0, 续块请求总长 − prefix_len)                  # 正在进行的 chunk 剩余
self.shortest_prefill_backlog = backlog
self.shortest_prefill_class_boundary = scaling.class_boundary(backlog)
```

单个请求的未缓存量（[prefill_load_tokens](python/sglang/srt/mem_cache/common.py#L183-L195)）= `seqlen − 已命中前缀 − 已确认 storage 命中`（命中缓存不算负载）。B 统计**所有**等待请求（长请求全额计入）——大请求自己就会把 B 抬高，把 boundary 压到比新来的小请求还小，从而关闭"插队通道"。

边界公式（[class_boundary#L71-L74](python/sglang/srt/managers/shortest_prefill_load.py#L71-L74)）：

```python
excess   = max(0, backlog - self.decay_start_tokens)
boundary = self.chunk_tokens * 2.0 ** (-excess / self.halving_tokens)
```

排序键四元组（[_sort_by_shortest_prefill#L752-L766](python/sglang/srt/managers/schedule_policy.py#L742-L766)），Python 按位比较实现两类分割：

```python
(rid in temporary_deprioritized,   # ① 重复前缀请求临时垫底
 by_arrival,                       # ② False<True ⇒ 全部短类在大类之前
 arrived if by_arrival else work,  # ③ 类内：大类比到达时间，短类比 work
 arrived)                          # ④ 打平时先来先服务
```

其中 `by_arrival = _shortest_prefill_work(r) >= boundary`（[#L808-L812](python/sglang/srt/managers/schedule_policy.py#L808-L812)），work = `max(1, 总长+输出−已缓存)`。防饿死的第二道闸：正在续填的 chunk 后面只允许短类请求拼批（[can_join_continuing_chunk#L814-L818](python/sglang/srt/managers/schedule_policy.py#L814-L818)），候选循环遇到第一个大类请求即 break（[scheduler.py#L5380-L5386](python/sglang/srt/managers/scheduler.py#L5380-L5386)）——大请求不会被新的续块无限插队。

决策逻辑图：

```mermaid
flowchart TD
    B["积压 B"] --> CB{"B ≤ decay_start ?"}
    CB -->|"是"| HB["boundary = C（原策略行为）"]
    CB -->|"否"| HC["boundary = C · 2^(-(B-decay_start) / K·C)"]
    HB --> CLS{"work ≥ boundary ?"}
    HC --> CLS
    CLS -->|"否"| S1["短类：work 升序，可拼续块"]
    CLS -->|"是"| S2["大类：FCFS，绝不拼续块"]
    B --> TB2{"B ≥ D·C·log₂(1/r) ?"}
    TB2 -->|"是"| NOCAP["预算 = None，不限流"]
    TB2 -->|"否"| CAP["预算 = r·C·2^(B/D·C)，页对齐取整"]
```

### 5.3 运行期：B → token budget → 批量限流

组 batch 入口 [scheduler.py#L5260-L5276](python/sglang/srt/managers/scheduler.py#L5260-L5276)：

```python
token_budget = self.policy.prefill_token_budget(     # 转发到 scaling.token_budget(B, ...)
    page_size=self.page_size, align=self.truncation_align_size)
if token_budget is not None:
    # The budget counts prefill tokens; the adder takes the decode rows out.
    token_budget += num_mixed_decode_tokens          # mixed chunk 的 decode 行补偿
    chunked_prefill_size = min(chunked_prefill_size, token_budget)   # 续块单切片上限
    max_prefill_tokens   = min(max_prefill_tokens, token_budget)     # 全 batch 总量上限
```

核心公式（[token_budget#L76-L88](python/sglang/srt/managers/shortest_prefill_load.py#L76-L88)）：

```python
if backlog >= self.budget_full_backlog:
    return None                                  # 与公式涨到 C 的点无缝衔接
budget = int(self.budget_min_tokens * 2.0 ** (backlog / self.budget_doubling_tokens))
unit = page_size if align is None else math.lcm(page_size, align)
return max(unit, budget // unit * unit)          # 页对齐向下取整，保底 1 个刻度
```

预算作为"钱包"传入 PrefillAdder（`rem_chunk_tokens` / `rem_total_tokens`）：每装进一个请求或切片扣一次费（[#L1552-L1553](python/sglang/srt/managers/schedule_policy.py#L1552-L1553)），`budget_state()`（[#L1465-L1477](python/sglang/srt/managers/schedule_policy.py#L1465-L1477)）在 `rem_chunk_tokens <= 0` 时返回停止信号——钱包空了本轮 batch 定稿。

### 5.4 一致性与正确性设计

- **rank 不变性**：match 与 storage span 只在 rank 协商一致的点变化；每个 TP/DP rank 用各自的 C 解析常量 → 所有 rank 算出**相同的 B、boundary、budget** → 组出相同的 batch（代码注释见 [schedule_policy.py#L771-L776](python/sglang/srt/managers/schedule_policy.py#L771-L776)）。
- **前缀缓存依赖**：`tree_cache.disable` 时启用 shortest-prefill-first 直接报错（[schedule_policy.py#L632-L635](python/sglang/srt/managers/schedule_policy.py#L632-L635)），work/backlog 的语义依赖前缀命中。
- **boundary 与 budget 同源**：都读同一个 `shortest_prefill_backlog`，一个 tick 内自洽。

### 5.5 可观测性

- 每 128 次排序打一条日志（[#L794-L806](python/sglang/srt/managers/schedule_policy.py#L794-L806)）：
  `Experimental shortest-prefill-first: queue=<n> shortest_uncached=<work> class_boundary=<int> backlog=<B>`
- scaling 对象挂到 metrics reporter（[scheduler.py#L774-L775](python/sglang/srt/managers/scheduler.py#L774-L775)），`/v1/loads` 上报 backlog 与 class boundary（tokenizer_manager.py）。

---

## 6. 参数之间的关系

```text
K（总开关）
 ├── 直接决定边界衰减速率：halving_tokens = K·C
 ├── 未设 decay_start 时派生：decay_start = 2K   （边界形状由 K 决定）
 ├── 未设 doubling 时派生：doubling = K          （预算形状由 K 决定）
 └── K=0 → 其余三个参数全部无效（且校验要求：设它们必须先显式设 K）

r（预算下限）
 ├── 预算地板：budget_min_tokens = r·C
 ├── 预算解除点：full_backlog = D·C·log₂(1/r) —— r 与 D 共同决定限流区间长度
 └── r=0 → 预算关闭（但此时不能设 D）

D（预算节奏）
 ├── 预算恢复速率：每 D·C 积压翻倍
 └── 与 r 一起决定预算上限点

decay_start（衰减起点）
 └── 独立作用于 boundary，与预算机制无关
```

三个关键联动：

1. **方向相反**：boundary 随 B 指数**下降**（0→C→C/2→…→0），budget 随 B 指数**上升**（1024→2048→…→C→不限）。同一积压下，"给大请求让路"与"给短请求提速"同步发生。
2. **互斥参数**：`--shortest-prefill-aging-factor` 是另一种防饿死手段（按等待时间加老化因子），与本组参数**不能同时设置**（启动校验拒绝）——两种哲学二选一：主动老化 vs 负载自适应边界。
3. **与 C 的耦合**：参数单位是 chunk 倍数，运行时乘 C；`dynamic_chunk_sizer` 动态调整续块切片时，clamp 仍以本预算为上限。

---

## 7. 数值示例（C=8192，K=2，其余默认）

启动常量：`halving=16384`、`decay_start=32768(4C)`、`budget_min=1024`、`budget_doubling=16384`、`budget_full_backlog=49152`。

**boundary 随 B**：

| B | boundary |
|---|---|
| ≤ 4C (32768) | 8192（原策略行为） |
| 6C | 4096 |
| 8C | 2048 |
| 10C | 1024 |

**budget 随 B**：

| B | 预算 |
|---|---|
| 0 | 1024 |
| 16384 | 2048 |
| 32768 | 4096 |
| ≥ 49152 | 不限（None） |

**三 tick 模拟**（队列含最早到达的 A=10k，X=4k，Y=6k）：

| tick | B | boundary | 排序结果 | 本轮预算 |
|---|---|---|---|---|
| 1 | 20k（≈2.4C） | 8192 | X→Y→A（全员短类，按 work） | ~2.3k |
| 2 | 40k（4.9C） | ≈6025 | X→**A→Y**（A、Y 换入大类，FCFS：A 先） | ~5.4k |
| 3 | 80k（9.8C） | ≈1113 | **A→X→Y**（几乎全员 FCFS，A 最先跑） | 不限 |

要点：B 只从 20k 涨到 40k，A 的排队位置就从中游跳到第二位——boundary 的指数衰减让"救援"非常灵敏。

---

## 8. 调参指南

| 症状 / 目标 | 调整方向 |
|---|---|
| 大请求仍被饿死 | 调小 K 或 decay-start（更快退化 FCFS） |
| 觉得过早放弃最短优先、短请求 TTFT 变差 | 调大 K 或 decay-start |
| 轻载 TTFT 不够好 | 调小 budget-min-ratio（批更小）；代价是吞吐 |
| 轻载吞吐损失不可接受 | 调大 min-ratio 或直接设 0 关闭预算 |
| 想让限流区间更长/更短 | 调大/调小 budget-doubling-chunks |
| 只想快速启用 | 只设 K=2，其余走默认（decay_start=2K, r=1/8, D=K） |

典型启动命令：

```bash
--schedule-policy shortest-prefill-first \
--chunked-prefill-size 8192 \
--shortest-prefill-boundary-halving-chunks 2
```

---

## 9. 其它重要信息

1. **实验性特性**：日志前缀 "Experimental"，未承诺向后兼容。
2. **NPU 支持**：4 个参数为纯调度器逻辑，代码无任何硬件门控，NPU 上传入不会被拒绝；但 NPU 支持矩阵（`docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx`）只收录了 `--shortest-prefill-aging-factor`（A2/A3），未收录本组参数——属文档未同步/未宣称验证，生产使用前建议实测（观察日志中 `class_boundary/backlog` 是否符合预期）。
3. **依赖链**：shortest-prefill-first → 必须开前缀缓存 + chunked prefill；本组参数 → 必须先满足上述两者。
4. **验证入口**：[validation_hook.py#L488-L535](python/sglang/srt/arg_groups/validation_hook.py#L488-L535) 集中做有限非负、依赖参数先行、互斥（aging-factor / dllm）、预算参数联动校验。
5. **与 aging-factor 的选型**：aging-factor 按"等待时长 × 系数"给大请求提权，适合负载平稳场景；本组参数按"系统总积压"动态切换调度形态，对突发流量响应更灵敏，且不改变短类内部的排序规则。
