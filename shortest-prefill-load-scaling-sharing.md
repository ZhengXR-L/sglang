# SGLang 负载自适应调度分享：最短优先调度（4 参数）+ Prefill Delayer（5 参数）

> 分享对象：
> - 第一部分（最短优先调度）：`--shortest-prefill-boundary-halving-chunks`、`--shortest-prefill-boundary-decay-start-chunks`、`--shortest-prefill-budget-min-ratio`、`--shortest-prefill-budget-doubling-chunks`
> - 第二部分（Prefill Delayer）：`--enable-prefill-delayer`、`--prefill-delayer-mode`、`--prefill-delayer-fill-ratio`、`--prefill-delayer-stall-ticks`、`--prefill-delayer-ttft-ticks`、`--prefill-delayer-kv-high-watermark`
>
> 本文沿用一套贯穿全文的示例配置：**chunk 大小 C = 8192**，`halving-chunks = 2`，其余参数取默认值。第二部分以**新增的 `coalesce` 模式**为主线（4 个新参数仅在该模式生效），默认的 `legacy` 模式仅作对照。

---

## 0. 背景：SGLang 调度的基本知识与流程

### 0.1 两种 batch，两种延迟指标

| 批次类型 | 做什么 | 决定什么指标 |
|---|---|---|
| prefill batch | 一次性并行算完 prompt 的 N 个 token | **TTFT**（首 token 时间） |
| decode batch | 每步每个请求只算 1 个新 token | 吞吐、ITL（token 间隔） |

一个请求必须**先完成全部 prefill** 才能输出第一个 token——所以 prefill 的排队和切片直接决定 TTFT。

### 0.2 一个调度 tick 的流程

Scheduler 是单线程事件循环，每轮 tick 做一次组批：

```text
事件循环 tick
  ├─ 1. 处理上轮结果、回收 KV cache
  ├─ 2. 排序等待队列 waiting_queue        ← 调度策略在这里生效
  │                                       (schedule_policy.calc_priority)
  ├─ 3. 组 prefill 批次                   ← 各种"额度/钱包"在这里扣
  │                                       (PrefillAdder)
  │     3.1 正在续块的长请求先装批
  │     3.2 按排序结果装等待队列里的请求，额度扣完即停
  ├─ 4. 组 decode 批次（running batch）
  └─ 5. 发给模型 runner 执行
```

### 0.3 两个关键额度（本文的主角会改它们）

| 额度 | 含义 |
|---|---|
| `chunked_prefill_size` | **单片**：单个请求每轮最多 prefill 多少 token；超过则切片分多轮（chunked prefill） |
| `max_prefill_tokens` | **总量**：整轮 batch 所有请求的 prefill 加起来不能超过它 |

### 0.4 核心矛盾：FCFS vs 最短优先

- **FCFS（先来后到）**：公平，但短请求可能排在长请求后面陪跑，TTFT 尖峰。
- **shortest-prefill-first（最短优先）**：按"未缓存 token 数"升序调度，短请求 TTFT 最优；但短请求源源不断时，长请求**永远排不上（饥饿）**。
- "未缓存 work"= 请求总长 − 前缀缓存命中（命中缓存的 token 不用重算，不算负载）。

**这四个参数要解决的就是这个二选一：让调度在两者之间按负载自动滑动。**

---

## 1. 参数作用和原理

### 1.1 一句话定位

这四个参数共同控制"负载自适应的最短优先调度"：由**一个信号**（积压 B）驱动**两个机制**，在「最短优先（短请求 TTFT 最优）」和「先来后到（长请求不饿死）」之间自动切换。

```text
                积压 B（每个调度 tick 统计一次）
        = 等待队列里所有请求还没算完的 token 总数
        + 正在续块的请求的剩余 token
                          │
        ┌─────────────────┴──────────────────┐
        ▼                                    ▼
 机制一：类边界（防饿死）               机制二：token 预算（轻载降延迟）
 boundary = 8192·2^(−(B−32768)/16384)  budget = 1024·2^(B/16384)
 B 越大边界越低 →                       B 越大预算越大 →
 长请求进入"按到达"通道                  每轮 prefill 额度放大
        │                                    │
        └─────────────────┬──────────────────┘
                          ▼
    轻载：纯最短优先 + 小批次（保短请求 TTFT）
    重载：趋近 FCFS + 原生批次（保公平与吞吐），全程自动
```

### 1.2 参数总表

| 参数 | 缩写 | 默认值 | 一句话角色 |
|---|---|---|---|
| `--shortest-prefill-boundary-halving-chunks` | K | 0（关闭） | **总开关** + 重载时向 FCFS 让步的速度 |
| `--shortest-prefill-boundary-decay-start-chunks` | — | 2K | 从多深的积压**开始**让步 |
| `--shortest-prefill-budget-min-ratio` | r | 1/8 | 闲时批次有多小（预算地板 = r·C） |
| `--shortest-prefill-budget-doubling-chunks` | D | =K | 拥堵后批次**恢复**到正常大小的速度 |

所有 `*_chunks` 单位都是"每 DP attention rank 的 chunked prefill size 的倍数"，启动时统一乘以 C 换算成 token——**改 chunk 大小时策略形状不变**。

K=2、C=8192 时启动派生出的常量（`ShortestPrefillLoadScaling.resolve()`，[shortest_prefill_load.py](python/sglang/srt/managers/shortest_prefill_load.py)）：

| 常量 | 公式 | 值 | 含义 |
|---|---|---|---|
| `halving_tokens` | K·C | 16384 | 积压每涨 16384，边界减半一次 |
| `decay_start_tokens` | 2K·C | 32768 | 积压没过它之前边界不动 |
| `budget_min_tokens` | r·C = C/8 | 1024 | 队列空时每轮 prefill 上限 |
| `budget_doubling_tokens` | D·C | 16384 | 积压每涨 16384，预算翻一倍 |
| `budget_full_backlog` | D·C·log₂(1/r) | 49152 | 积压到它时预算涨满 8192，之后不限 |

### 1.3 机制一：类边界（防饿死）

**公式**（`class_boundary`，[shortest_prefill_load.py#L71-L74](python/sglang/srt/managers/shortest_prefill_load.py)）：

```python
excess   = max(0, backlog - decay_start_tokens)
boundary = chunk_tokens * 2.0 ** (-excess / halving_tokens)
# 即 boundary = C · 2^(−max(0, B − 32768) / 16384)
```

积压超过 32768 后，每多 16384 token，边界**减半**（"halving"的由来）：

| 积压 B | 边界 |
|---|---|
| ≤ 32768 (4C) | 8192（= C，全员最短优先） |
| 49152 (6C) | 4096 |
| 65536 (8C) | 2048 |
| 81920 (10C) | 1024 |
| 100000 | ≈ 478 |

**作用 1：把等待队列切成两类**。每个请求的"未缓存 work"与边界比较：

- work < 边界 → **短类**：类内按 work 升序，可以拼进续块批次；
- work ≥ 边界 → **大类**：类内按**到达顺序**（FCFS），绝不拼续块。

排序键是一个四元组（[schedule_policy.py#L742-L766](python/sglang/srt/managers/schedule_policy.py)）：

```text
(临时降级标记, 是否大类, 大类按到达 / 短类按 work, 到达时间)
         ↑ 第 2 项把两类分开：False(短类) < True(大类)
```

排序后的队列 = `[短类按 work 从小到大] → [大类按到达从早到晚]`。大类就是给长请求的"排队通道"。

**作用 2：续块拼批准入**。正在续填的长块后面只允许短类请求拼进来凑批（`can_join_continuing_chunk`），候选循环遇到第一个大类请求直接 break——长请求不会被新的续块无限插队。

**作用 3：续块切片让位**（`shortest_prefill_chunk_limit`，[schedule_policy.py#L830-L868](python/sglang/srt/managers/schedule_policy.py)）。正在续块的长请求不在等待队列里（它在 `chunked_reqs` 中），每轮**第一个装批、必有一份切片**；但装批前会把"排在它前面的短请求"的 token 量让出来：

```text
A 的切片上限 = 钱包 − 排在 A 前面的短请求的 token 数（页对齐，保底一页）
```

**动态回升**：排空长请求的过程中 B 持续下降 → 边界持续上升 → 更长的短请求依次翻回短类、恢复拼批资格。FCFS 模式不是冻结的，是随水位逐级放行的平滑梯度：

```text
深积压（边界 < 1k）    → 长请求独占整轮
中积压（边界 1k~8k）   → 长请求切片让位 + 短请求拼批，双线并行
浅积压（边界 = 8192）  → 短请求为主（纯最短优先）
```

### 1.4 机制二：token 预算（轻载降延迟）

**公式**（`token_budget`，[shortest_prefill_load.py#L76-L88](python/sglang/srt/managers/shortest_prefill_load.py)）：

```python
if backlog >= budget_full_backlog:      # B ≥ 49152（涨满了）
    return None                         # 不限流
budget = int(budget_min_tokens * 2.0 ** (backlog / budget_doubling_tokens))
# 即 budget = 1024 · 2^(B/16384)，最后向下取整到页对齐
```

| 积压 B | 预算 |
|---|---|
| 0 | 1024 |
| 16384 | 2048 |
| 32768 | 4096 |
| ≥ 49152 | 不限（公式恰好涨满 8192 = C，"封顶点"就是按这个方程反推出来的） |

**预算怎么生效**（[scheduler.py#L5260-L5276](python/sglang/srt/managers/scheduler.py)）——把两个"钱包"压小：

```text
钱包 B（单片） = chunked_prefill_size ← min(8192, 预算)
钱包 A（总量） = max_prefill_tokens   ← min(原值, 预算)
```

然后装批循环按钱包扣款（[PrefillAdder, schedule_policy.py#L1464-L1553](python/sglang/srt/managers/schedule_policy.py)）：

```text
budget_state() 查钱包 ──空──→ break，batch 定稿
    │没空
装下一个请求：切片 = min(未缓存 token, 钱包 B 余额)
扣款：钱包 A、B 各减切片大小 → 回到循环开头
```

**为什么"越闲越限、越忙越放"**（预算限制的是"每轮装多少"，不是"总共服务多少"）：

| 场景 | 不限（8192） | 限 1k/轮 | 结论 |
|---|---|---|---|
| 队列只有 2 个 4k 请求，GPU 闲 | 两请求塞一轮（8u），TTFT 都是 8u | 请求① 4 小轮（TTFT 4u），请求② 后 4 轮（TTFT 8u） | **总时间一样，队首 TTFT 减半**；闲时攒大批零收益纯延迟代价 |
| 队列堆积且还在涨 | 每轮消化 8k，全力追赶 | 每轮只消化 1k，越积越多 | **忙时唯一目标是吞吐**，限流火上浇油 |

指数形状是负反馈自平衡：到达快 → B 涨 → 预算翻倍追上；到达慢 → B 落 → 预算缩回小轮。系统自动停在"服务速率 ≈ 到达速率"的最浅队列上。

### 1.5 一个信号，两个方向相反的机制

- 边界随 B **下降**（越挤越像 FCFS）——救长请求；
- 预算随 B **上升**（越闲批次越小）——救短请求；
- 共用同一个 B、同一个开关 K，节奏大体同步（D 默认 = K）。

### 1.6 代码地图

| 环节 | 位置 |
|---|---|
| 参数定义 | [arg_groups/fields/schedule.py#L139-L142](python/sglang/srt/arg_groups/fields/schedule.py) |
| 启动校验 | [arg_groups/validation_hook.py#L488-L535](python/sglang/srt/arg_groups/validation_hook.py) |
| resolve：参数 → token 常量 | [managers/shortest_prefill_load.py#L32-L69](python/sglang/srt/managers/shortest_prefill_load.py) |
| 边界公式 / 预算公式 | 同上 L71-L74 / L76-L88 |
| 每 tick 统计积压 B | [managers/schedule_policy.py#L768-L792](python/sglang/srt/managers/schedule_policy.py) |
| 排序分类 / 拼批准入 / 切片让位 | 同上 L742-L766 / L814-L818 / L830-L868 |
| 预算压钱包 + 扣款 | [managers/scheduler.py#L5260-L5276](python/sglang/srt/managers/scheduler.py) + schedule_policy.py L1464-L1553 |
| 策略对象构建 | [managers/scheduler.py#L1698-L1704](python/sglang/srt/managers/scheduler.py) |

---

## 2. 如何使用

### 2.1 最小启动命令（只设总开关，其余用默认）

```bash
python -m sglang.launch_server \
    --model-path <模型> \
    --schedule-policy shortest-prefill-first \
    --chunked-prefill-size 8192 \
    --shortest-prefill-boundary-halving-chunks 2
```

### 2.2 前置条件与约束（启动校验，[validation_hook.py#L488-L535](python/sglang/srt/arg_groups/validation_hook.py)）

- 必须搭配 `--schedule-policy shortest-prefill-first` 且开启 chunked prefill；
- 三个子参数（decay-start / min-ratio / doubling）必须**先显式设置 halving-chunks**；
- halving-chunks 必须是有限非负数；doubling-chunks 为正；设了 doubling 就不能把 min-ratio 设为 0；
- 不能与 `--shortest-prefill-aging-factor` 同用（两者都是防饿死手段）；
- 不支持 dllm。

### 2.3 完整参数示例

```bash
python -m sglang.launch_server \
    --model-path <模型> \
    --schedule-policy shortest-prefill-first \
    --chunked-prefill-size 8192 \
    --shortest-prefill-boundary-halving-chunks 2 \
    --shortest-prefill-boundary-decay-start-chunks 8 \
    --shortest-prefill-budget-min-ratio 0.125 \
    --shortest-prefill-budget-doubling-chunks 2
```

### 2.4 调参速查

| 现象 | 调整 |
|---|---|
| 长请求还是饿死 | K 或 decay-start **调小**（更快/更早让步） |
| 中等负载下短请求 TTFT 明显变差 | K 或 decay-start **调大**（更晚让步） |
| 闲时 GPU 利用率太低、小批次太亏 | min-ratio **调大** |
| 突发流量过后恢复太慢 | doubling-chunks **调小** |
| 只想体验 | 只设 `--shortest-prefill-boundary-halving-chunks 2` |

### 2.5 可观测性

- 每 128 次排序打一条日志：`class_boundary=... backlog=...`，直接观察边界与积压是否符合预期；
- 边界/积压上报 `/v1/loads` 指标接口，可用于 Grafana 监控与告警。

---

## 3. 使用场景与收益例子

### 3.1 目标场景：交互短请求 + 长请求混合流量

典型流量：**交互短请求持续流入**（每轮 1 个，各 1k token）+ 用户**偶尔提交一个 100k 的长请求 A**。引擎每轮（约 100ms）能算 8192 个 prefill token。

三种策略的死法：

| 策略 | 短请求 | 长请求 A |
|---|---|---|
| FCFS | A 在场的 ~13 轮内 TTFT 尖峰到 ~1.3s | ✓ 正常 |
| 纯最短优先 | ✓ 完美（~0.1s） | **饿死直到超时**（1k 永远比 100k 小） |
| 本参数（自适应） | 有界的一次性延迟 | ✓ 有限等待内必完成 |

### 3.2 自适应的完整时间线（C=8192，K=2）

| 时刻 | 积压 B | 边界 | 预算 | 发生什么 |
|---|---|---|---|---|
| t0 | 100000 | ≈478 | 不限 | A 切片 8192 开始跑；1k 短请求 work=1024 ≥ 边界 → 大类，排队等 |
| t1–t2 | 92.8k→85.7k | 645→873 | 不限 | 同上，A 独占 |
| t3 | 78.5k | **1187** | 不限 | **边界越过 1024，1k 短请求翻回短类** |
| t4+ | 递减 | 持续上升 | 不限 | A 切片让位（如 6144），短请求拼批并行；边界升过 2k/4k/6k 时对应请求依次放行 |
| A 排空后 | ≈13k | 8192（弹回） | ≈1792 | 恢复纯最短优先 + 预算生效，短请求 TTFT 回到 ~0.1–0.2s |

要点：

- **救援窗口自动开关**：A 一进场就把 B 顶爆（100k ≫ 32768）→ 边界塌陷 → FCFS 通道；A 一走 → B 掉回 32k 以下 → 边界弹回 8192。无需人工判断。
- **不是二元切换**：排空过程中短请求从第 3 轮起就持续得到服务（拼进 A 的批次），A 每轮必有一份切片。代价是 A 从 ~13 轮变 ~15 轮——有界、可调（由 K 和 decay-start 控制）。
- **极短请求仍被优待**：边界塌到 ~500 而非 0，0.5k 的请求仍可拼进 A 的批次立即服务。

### 3.3 预算机制的收益例子（闲时）

队列里 2 个 4k 请求、GPU 闲着：

- 不限流：两请求塞一轮，这一轮算 8k，**人人等 8u**；
- 预算 1k/轮：请求① 4 个小轮（**TTFT 4u**），请求② 接 4 轮（TTFT 8u）。

总完工时间一样，队首 TTFT 减半——这就是 min-ratio 买到的延迟。13 个 1k 短请求突发时同理：不限 → 首批等 8192 大轮（~8u）；限 → 第一个请求 ~1.8u 就出第一个 token。

### 3.4 适合 / 不适合

**适合：**

- 请求长度差异大的混合流量（交互短请求 + 长文档/批量任务）；
- 负载波动大（闲忙交替），希望一套部署同时优化两种状态；
- 有 prefix cache 也无妨：积压只统计"未缓存"token，命中缓存的请求不虚增负载。

**不适合 / 没意义：**

- 请求长度均匀（边界切不出两类）；
- 纯离线批处理（不在乎 TTFT，FCFS 就够）；
- 积压长期恒定（边界和预算不动，等于固定行为）。

### 3.5 与 aging-factor 的取舍

两者都是防饿死手段且互斥。aging-factor 是请求级的"等越久优先级越高"——被动、行为难预测；本参数组是负载级的全局切换——显式配置、行为可推演、有日志与指标可观测，一般优先选本参数组。

### 3.6 硬件说明（NPU）

实现是纯平台无关的调度器 Python 逻辑，无任何设备门控，NPU（Ascend）上可按通用校验规则启用（NPU 支持矩阵确认 `--chunked-prefill-size` 在 A2/A3 等系列受支持）。注意：NPU 支持矩阵文档尚未列出这 4 个参数，属 experimental 特性，生产使用前建议先在 NPU 上实测验证调度行为。

---

# 第二部分：Prefill Delayer 五个参数

## 4. 背景：Prefill 与 Decode 打架（衔接第一部分）

第一部分解决的是"**一轮装批里装谁**"（排序 + 每轮预算）；本部分解决的是"**这一轮到底装不装 prefill**"：

- 每个 prefill pass 都会拉长当轮 forward 时间，decode 批的所有请求 ITL 跟着抖一次；
- 队列里只有一两个小请求时，单开一个 prefill pass GPU 利用率极低；
- DP attention 下要求各 rank 步调一致，某 rank 频繁插入小 prefill 会打乱全局节奏。

**Prefill Delayer 的思路**：主动把 prefill 扣住若干 pass，等排队请求攒成大批再一起放行——用**可预算**的 TTFT 代价换更大的 prefill 批和更规整的 prefill/decode 节奏（决策表源自 ATOM 论文）。

与第一部分的关系：delayer 统计的组内工作量 `_shortest_prefill_work`（总长 − 前缀缓存命中）与最短优先排序的 work **同源**；协商发生在 `calc_priority` 排队**之后**。一句话分工：**最短优先决定"谁先装"，delayer 决定"这轮装不装"**。两者共用 `chunked_prefill_size`（C）。

## 5. 参数作用和原理

### 5.1 一句话定位

coalesce 模式下，每个 forward pass 排队后做一次 DP 组级协商，跑一张 10 行决策表回答"本 pass 建不建 prefill 批"：

```text
每 pass 协商（所有 DP rank 各自执行，读同一张组状态表 → 决策必然一致）
  ├─ 0. 全组没活干              → 放行（空转直通）
  ├─ 1. decode 保护间隔未到期   → 扣住（一票否决；不计入等待）
  ├─ 2. 全组没有 decode 在跑    → 放行（没有保护对象，空等纯亏）
  ├─ 3. 某可建批 rank KV ≥ 0.9  → 放行（内存压力）        ★kv-high-watermark
  ├─ 4. 已扣满 200 pass         → 放行（绝对上限）        ★ttft-ticks
  ├─ 5. 有在途长块且扣满 100    → 放行（在途请求半价）
  ├─ 6. 有 rank 缺席            → 空转 rank 超时放行 / 继续等对齐
  ├─ 7. 组 pending ≥ 0.9×C×n   → 放行（凑批目标达成）    ★fill-ratio
  ├─ 8. 连续 10 pass 无进展     → 放行（无进展看门狗）    ★stall-ticks
  └─ 9. 否则                    → 扣住（本轮只跑 decode，队列原封不动）
```

### 5.2 参数总表

| 参数 | 默认值 | 生效模式 | 一句话角色 |
|---|---|---|---|
| `--enable-prefill-delayer` | `False` | 两者 | **总开关**，不开则其余全部无效 |
| `--prefill-delayer-mode` | `legacy` | 两者 | 决策引擎：`legacy`（启发式触发）或 `coalesce`（凑批协商，本文主线） |
| `--prefill-delayer-fill-ratio` | `0.9` | 仅 coalesce | **凑批目标**：组 pending 攒满 `ratio × C × 可建批数` 就放行 |
| `--prefill-delayer-stall-ticks` | `10` | 仅 coalesce | **无进展看门狗**：连续 N pass 组工作量没增长就放行 |
| `--prefill-delayer-ttft-ticks` | `200` | 仅 coalesce | **绝对上限**：扣住最多 N pass 必放行（顺带决定"半价"阈值 = N/2） |
| `--prefill-delayer-kv-high-watermark` | `0.9` | 仅 coalesce | **内存压力必放**：任一可建批 rank KV 用量达标立即放行 |

### 5.3 每 pass 协商流程

```text
每个 forward pass（每个 DP rank）
  ├─ calc_priority 排队（前缀命中数新鲜）
  ├─ 统计本 rank pending：在途长块剩余 + 队列逐个累加，封顶 C
  ├─ 打包 6 列状态 [prefillable, running, pending, queue, partial, kv_high]
  ├─ all-gather 组状态表（设备侧 group：CUDA=NCCL / NPU=HCCL；否则 CPU gloo）
  ├─ 各 rank 跑同一张表 → 同一决策（确定性锁步）
  └─ 放行 → 建 prefill 批，并布防 decode 保护间隔
      扣住 → 本轮只跑 decode（update_running_batch），新请求继续排队
```

### 5.4 逐参数原理

**① `--prefill-delayer-fill-ratio`（凑批目标）**——决策表第 7 行，唯一生效点 [prefill_delayer.py#L177-L178](python/sglang/srt/managers/prefill_delayer.py)：

```python
group_pending >= fill_ratio * chunk * num_prefillable   # 只统计可建批 rank，每 rank pending 截断到 C
```

- pending 口径 = 原始输入 + 已生成 − 前缀命中（只算真实工作，命中缓存的请求不虚增门槛）；
- 默认 0.9 留 10% 余量：避免精确凑满导致长时间"差一点点"干等；
- 调大（→1.0）批更大但 TTFT 变长；调小放行更勤但批碎。设 >1 会使 fill 永不触发（全靠兜底）。

**② `--prefill-delayer-stall-ticks`（无进展看门狗）**——决策表第 6/8 行。"有进展"= 组 pending 变多 / 可建批 rank 数变化 / 队列变长，**decode 继续跑不算进展**。两个释放点：

- `stall`：全员对齐但凑不满 fill，且连续 N pass 无进展 → 放行现有工作；
- `stall_unaligned`：有 rank 缺席且其中有**空转 rank**（无 prefill 也无 decode，只能等天降请求）→ 放行其余 rank。
- 与 ttft 的区别：stall 是**进展感知**上限——新请求持续进来就永远清零；慢流量场景 stall 先触发。

**③ `--prefill-delayer-ttft-ticks`（绝对上限）**——决策表第 4/5 行。等待计数 `hold_ticks`：align/fill_wait 扣住时 +1，interval 保护不计，任何放行清零，**新工作到来不清零**。两个释放点：

- `ttft`：扣满 200 pass 无条件放行——TTFT 最坏情况的保险丝；
- `partial`：组内有在途长块（chunked_req）且扣满 **200/2=100** pass 就放——该请求前缀 KV 已占住、首 token 还没出，在途时间全额计入 TTFT，等待预算减半。

**④ `--prefill-delayer-kv-high-watermark`（内存压力必放）**——决策表第 3 行，所有压力门里优先级最高。为什么 KV 快满了反而要立刻放行：

1. KV 快满时 decode 批已无法再扩，凑批收益拿不到，继续扣纯属空转；
2. 放行 prefill 需要给输入分配 KV——扣到 100% 连 prefill 都进不来，下一轮 decode 直接触发 retract（在跑请求被逐出、KV 全丢、重付 prefill），代价远大于现在放行；
3. 请求只有走完 prefill→decode→finish 才归还 KV，让排队的请求进来是减压第一步。
- 注意与 legacy 的 `token_usage_low_watermark` 方向相反：legacy 是"KV 富余就别扣"，coalesce 是"KV 告急就赶紧放"。

**⑤ `--prefill-delayer-mode`（引擎选择）**：`legacy`（默认）看引擎忙不忙（decode 槽位余量、队列长度）决定要不要扣 prefill，超时 30 pass / 5000ms 兜底；`coalesce` 看攒了多少工作量（fill 目标 + 三重兜底）。coalesce 下 delayer **接管** `--prefill-decode-interval`（scheduler 侧间隔清零，改为决策表第 1 行的状态机）。两者都做跨 rank 协商，区别在协商后怎么决策。

### 5.5 参数关系：目标 + 三道兜底 + 一票否决

```text
enable + mode（总开关） → interval（一票否决：先保护 decode）
                        → kv_high / ttft / partial / stall（兜底：不许再等）
                        → fill_ratio（目标：理想路径）
```

| 参数 | 读的计数器 | 计数条件 | 清零条件 |
|---|---|---|---|
| `ttft_ticks` | `hold_ticks` | 扣住（align/fill_wait） | 任何放行；interval 不计；新工作不清零 |
| `stall_ticks` | `stall` | 组工作量无增长 | 任何放行或工作量增长 |
| `kv_high` / `fill_ratio` | 无计数器，纯状态比较 | — | — |

调参联动：`fill_ratio ↑` → fill 更难触发 → stall/ttft 成为主力释放者；`ttft_ticks` 变化会同步平移 partial 半价阈值；`kv_high_watermark` 需给单次 admission（≈C）留余量。

### 5.6 代码地图

| 环节 | 位置 |
|---|---|
| 参数定义（6 个） | [arg_groups/fields/schedule.py#L289-L356](python/sglang/srt/arg_groups/fields/schedule.py) |
| 决策表 `decide_coalesce`（纯函数） | [managers/prefill_delayer.py#L116-L181](python/sglang/srt/managers/prefill_delayer.py) |
| 参数装配 `CoalesceParams` / 状态 `CoalesceState` | 同上 [L93-L115](python/sglang/srt/managers/prefill_delayer.py)、L184-L280 |
| 每 pass 打包 + all-gather + 协商 | 同上 [L522-L569](python/sglang/srt/managers/prefill_delayer.py) |
| scheduler 创建 delayer（前置校验） | [managers/scheduler.py#L1711-L1740](python/sglang/srt/managers/scheduler.py) |
| 每 pass 协商调用点（扣住则不建批） | 同上 [L5250-L5258](python/sglang/srt/managers/scheduler.py) |
| pending 统计 / 空手入组 / 间隔布防 | 同上 [L5147-L5157](python/sglang/srt/managers/scheduler.py)、L1634-L1665 |
| 扣住时 decode 路径 | 同上 [L5818-L5916](python/sglang/srt/managers/scheduler.py)（update_running_batch） |
| metrics 定义 | [observability/metrics_collector.py#L1340-L1370](python/sglang/srt/observability/metrics_collector.py) |

---

## 6. 如何使用

### 6.1 最小启动命令

```bash
python -m sglang.launch_server \
    --model-path <模型> \
    --chunked-prefill-size 8192 \
    --prefill-decode-interval 4 \
    --enable-prefill-delayer \
    --prefill-delayer-mode coalesce
```

只设 mode，其余用默认（fill=0.9 / stall=10 / ttft=200 / kv_high=0.9）。

### 6.2 前置条件与约束

- `--enable-prefill-delayer` 必须开启；decode-only 引擎（如 PD 分离的 D 侧）不创建 delayer；
- **mode 默认 legacy**——不显式设 `--prefill-delayer-mode coalesce`，本文 4 个新参数全部无效；
- coalesce 要求 `chunked_prefill_size > 0`（启动 assert）；
- coalesce 下 `--prefill-decode-interval` 归 delayer 所有，含义变为决策表第 1 行的保护窗口；
- 4 个新参数之间无互斥校验；`ttft_ticks` 隐式决定 partial 半价阈值，调它时留意。

### 6.3 完整参数示例

```bash
python -m sglang.launch_server \
    --model-path <模型> \
    --chunked-prefill-size 8192 \
    --prefill-decode-interval 4 \
    --enable-prefill-delayer \
    --prefill-delayer-mode coalesce \
    --prefill-delayer-fill-ratio 0.9 \
    --prefill-delayer-stall-ticks 10 \
    --prefill-delayer-ttft-ticks 200 \
    --prefill-delayer-kv-high-watermark 0.9
```

### 6.4 调参速查

| 现象 / 目标 | 调整 |
|---|---|
| decode ITL 尖刺仍频繁（fill 放行太勤） | `fill-ratio` 调大，或 `--prefill-decode-interval` 调大 |
| 队列静止时 TTFT 长、metrics 里 `stall` 占比高 | `stall-ticks` 调小 或 `fill-ratio` 调小 |
| 最坏 TTFT 尖刺超预期 | `ttft-ticks` 调小（顺带收紧 partial 半价阈值） |
| 频繁 retract、`kv_high` 占比高 | `kv-high-watermark` 调小，或 `chunked-prefill-size` 调小 |
| 最大化吞吐、可容忍 TTFT | `fill-ratio` 调到 1.0，`stall-ticks` / `ttft-ticks` 调大 |
| 想退回旧行为 | `--prefill-delayer-mode legacy`（4 个新参数自动失效） |

### 6.5 可观测性

`--enable-metrics` 后看三个指标（[metrics_collector.py#L1340-L1370](python/sglang/srt/observability/metrics_collector.py)）：

- `sglang:prefill_delayer_outcomes_total`（按 `output_reason` 计数）——**解读**：`fill` 为主 = 按设计工作；`stall`/`ttft` 为主 = 兜底成了主力，考虑调低 fill-ratio 或检查流量稀疏度；`kv_high` 为主 = 内存是瓶颈；`interval` 为主 = decode 保护窗口偏大；
- `sglang:prefill_delayer_forward_passes` / `sglang:prefill_delayer_wait_seconds`——被放行的 prefill 实际等了多久（调参前后对比 TTFT 代价）。

---

## 7. 使用场景与收益例子

### 7.1 目标场景：DP 多卡、decode 为主、prefill 小而频繁

典型服务：多卡 DP attention 部署，稳态并发 decode 占满 GPU；用户请求持续到达但单个不长（几 k token）。这类负载下 prefill 单独开批利用率低、还反复打断 decode——正是凑批收益最大的地方。

### 7.2 凑批收益的数字例子（C=8192，DP=4，fill=0.9）

组门槛 = 0.9 × 8192 × 4 ≈ **29.5k token**。流量：每 rank 平均每 2 pass 到达 1 个 2k 请求，稳定并发 decode 64 路。

| | 不开 delayer | 开 coalesce |
|---|---|---|
| 放行时机 | 每来一个 2k 就开一小批 | 攒约 15 个 2k（组 30k）一起放 |
| prefill 批利用率 | ~25%（2k/8k） | ~90%（每 rank ≈7.4k ≈ 0.9C） |
| decode 被打断频率 | 每 1~2 pass 一次 ITL 尖刺 | 每 7~8 pass 一次，且每次是满批高利用率 |
| prefill pass 数量 | 15 个小 pass | 1 个大批 pass（固定开销摊薄） |
| DP 步调 | 各 rank 各插各的 | 全员同一 pass 一起 prefill，节奏规整 |
| TTFT 代价 | 无 | 平均多等 3~4 pass（约 0.3~0.4s @100ms/pass）；上界由 stall=10 / ttft=200 锁死 |

### 7.3 兜底参数各自的救援例子

- **stall-ticks（10）**：流量渐停，队列剩 3 个 2k 请求永远凑不满 29.5k——若没有看门狗它们会被无限扣住；连续 10 pass 无进展后强制放行；
- **stall_unaligned**：DP=4 中 rank3 的请求全部跑完且无新流量（空转），其余 3 个 rank 干等凑全员——10 pass 后放弃等它，3 个 rank 先走；
- **ttft-ticks（200）**：流量持续小水滴进，fill 一直"差一点点"——无论有没有进展，扣满 200 pass 必放；
- **partial（100）**：一个 50k 长请求正在切片续跑（前缀 KV 已占、还没出首 token），chunk 之间的空窗最多等 100 pass 就放行续块；
- **kv-high（0.9）**：decode 输出持续把 KV 顶到 90%——立即放行排队 prefill，避免扣到 100% 后 retract（在跑请求 KV 全丢、重付 prefill）。

### 7.4 适合 / 不适合

**适合：**

- DP attention 多卡、decode 占比高、prefill 到达频繁且单请求偏小（凑批收益最大）；
- 对 decode ITL 平稳性敏感的交互负载；
- prefill/decode 混合负载希望 decode 批不被频繁打断。

**不适合 / 没意义：**

- prefill 到达稀疏（本来就少，凑批无收益，只剩 TTFT 代价）；
- 单请求长度 ≥ C（一个请求就凑满门槛，无需等待）；
- 纯离线批处理（不在乎 ITL 与批形状）；
- decode-only 引擎（delayer 不创建）。

### 7.5 与第一部分参数的叠加

两者分属不同层，可同时启用：预算/边界影响"一轮装多少、按什么顺序装"，delayer 影响"哪一轮装"。注意一个交互：第一部分的预算把闲时每轮压小 → 队列排空变慢 → pending 维持高位 → fill 更容易凑满 → 放行更勤。两者都有 TTFT 代价，叠加启用时按 6.5 的指标观察两边的贡献再分别调参。

### 7.6 legacy 还是 coalesce？

| | legacy（默认） | coalesce |
|---|---|---|
| 决策依据 | 引擎忙不忙（decode 槽位 / 队列长度触发） | 攒了多少工作量（fill 目标 + 兜底表） |
| 兜底 | 单一 30 pass 超时 + 5000ms | kv_high / stall / ttft / partial 四道，各有语义 |
| 适用 | 非 DP 场景、只想"忙时别插队" | DP 组级凑批、要求 TTFT 代价可预算可观测 |

### 7.7 硬件说明（NPU）

决策逻辑（决策表、状态机、metrics）为纯平台无关的 Python/CPU 代码，NPU 上行为一致。唯一设备相关路径是协商用的 all-gather 通道：走**设备侧 group** 时后端随平台——CUDA 为 NCCL，**Ascend NPU 为 HCCL**（`SGLANG_ZBAL_LOCAL_MEM_SIZE > 0` 时为 zbal）；CPU 侧路径（gloo）与设备无关。注意 env 名 `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` 中的 "NCCL" 是历史命名，实际语义是"设备侧 gather"。属 experimental 特性，NPU 生产使用前建议先实测。
