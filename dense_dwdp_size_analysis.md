# `--dense-dwdp-size` 参数分析

> 分析对象：SGLang 中 Kimi-K3 专用的显存优化参数 `--dense-dwdp-size`（旧名 `--kda-dwdp-size`，已废弃）。
> 涉及代码：`python/sglang/srt/arg_groups/`、`python/sglang/srt/layers/communication/dense_dwdp/`、`python/sglang/srt/models/kimi_k3.py`。

## 0. TL;DR

一句话：**在 Kimi-K3 的 PD prefill + attention DP 部署里，把 attention、shared expert、latent MoE、router 的稠密权重按 N 切成 1/N 存在每个 rank 上（省显存），前向每层开始前再用 copy engine 把组员的分片经 NVLink 临时拉回、拼成完整权重（用带宽换显存）。**

- 它是"权重分片 + 按层预取"机制，不是集合通信：通信本体是跨进程显存映射（VMM）上的点对点拷贝；
- 只服务 prefill 大 batch 场景，decode 服务器直接禁止启用；
- 仅 Kimi-K3 支持，且与一堆并行/加载配置存在硬约束（见 §3）。

## 1. 参数定位：解决什么问题

Kimi-K3 是 hybrid 模型（KDA attention + MLA + latent MoE），在 PD 分离部署的 prefill 节点上通常开 attention DP：每个 rank 持有**不同的 token**。这带来一个矛盾——

- token 是 DP 的（各 rank 不同），所以**激活不需要复制**；
- 但 dense 权重（attention 投影、shared expert 等）每层每 rank 都要用**完整的**，常规做法是每个 rank 都存一份全量。

`--dense-dwdp-size N` 的思路：既然各 rank 的 token 互不重叠、而权重是同一样东西，那就让权重也"数据并行"——**每个 rank 只存权重的 1/N**，前向用到某层时，把 N 份分片临时拼回完整权重，算完释放。N 个 rank 组成一个 DWDP 组，组内成员满足：

- **dp 不同**：token 互不重叠（凑齐 N 份才等于完整权重）；
- **attn_tp 相同**：本地权重形状完全一致（分片才切得齐）。

代价是每层前向要拉取 N-1 份分片，通过双 slot 预取流水与计算重叠来遮掩（见 §5.6）。

## 2. 参数定义

| 项 | 值 | 位置 |
|---|---|---|
| CLI 名称 | `--dense-dwdp-size` | — |
| 旧名（已废弃） | `--kda-dwdp-size`（DeprecatedAliasStoreAction 自动转发） | [server_args.py L481-L489](python/sglang/srt/server_args.py#L481-L489) |
| 默认值 | `None`（不启用） | [fields/parallel.py L276-L284](python/sglang/srt/arg_groups/fields/parallel.py#L276-L284) |
| 类型 | `Optional[int]` | 同上 |
| 官方 help | "DWDP group size for eligible attention, shared expert, latent MoE and router weights. Each rank keeps 1/N and prefetches peer shards over NVLink on NVIDIA GPUs or through CANN VMM on Ascend NPUs. Kimi-K3 PD prefill with attention DP only; must divide the attention-DP size." | 同上 |
| 互斥参数 | `--shared-experts-dwdp-size`（tp_only 变体，见 §7） | [parallel_hook.py L318-L321](python/sglang/srt/arg_groups/parallel_hook.py#L318-L321) |

含义：`N` = DWDP 组大小 = 权重切分份数。每个 rank 常驻显存从"全量"降为"1/N 分片 + 2 个 slot（临时拼装区）"。

## 3. 取值范围与约束（启动期全部强校验）

入口 [handle_dense_dwdp](python/sglang/srt/arg_groups/parallel_hook.py#L313-L327) → [_validate_dwdp](python/sglang/srt/arg_groups/parallel_hook.py#L355-L406)。任何一条不满足直接 `ValueError`，启动失败：

| # | 约束 | 原因 |
|---|---|---|
| 1 | `--disaggregation-mode prefill`（仅 PD prefill） | decode 服务器每步都要重新 gather 全部权重，错误信息估算"K3 attention TP 1、N=8 时每 rank 约 54 GB/步"，得不偿失 |
| 2 | `N >= 2` 且 `N` 整除 `--tp-size` | 组员必须从 TP rank 网格里整除切出 |
| 3 | `--attn-dp-size > 1` 且 `N` 整除 attention-DP 大小 | 没有 attention DP 就没有"token 互不重叠"的组员 |
| 4 | 不支持 `--attn-cp-size > 1` | CP 下 token 本来就切了，与 DP 组员前提冲突 |
| 5 | 不支持 pipeline parallelism（`pp_size > 1`） | — |
| 6 | `--load-format` 不能是 remote / remote_instance / ipc_cache 等 | 分片靠模型自己的 `load_weights` 填充，这些格式绕过 shard loader |
| 7 | `--weight-cache-mode off` | 权重缓存会跳过 shard loader |
| 8 | 仅 Kimi-K3（`is_kimi_k3`） | 模型代码里的注册/绑定/hook 都是 K3 专用 |
| 9 | prefill/decode 都不能用 FULL CUDA graph（须 breakable 或 disabled） | gather 发生在 graph 段之间，FULL graph 里无法插 |

## 4. 整体代码调用顺序图

### 4.1 启动期（每进程一次）

```mermaid
sequenceDiagram
    participant C as CLI / ServerArgs
    participant H as parallel_hook 校验
    participant K as kimi_k3 模型层
    participant M as DwdpWeights manager
    participant S as ShardStore store
    Note over C,S: 启动期 · 每进程执行一次
    C->>C: 解析 dense-dwdp-size N（默认 None 不启用）
    C->>H: handle_dense_dwdp（L313）
    H->>H: _validate_dwdp 逐项校验（L355，见 §3 表格）
    Note over H: 任一不满足 → ValueError，启动失败
    H-->>C: 校验通过
    C->>K: load_model 构造模型
    K->>M: DenseDwdp.__init__（L3768-3834）
    M->>M: shard_group_layout 分组（layout L114）
    M->>M: dist.new_group 建组内子通信域
    M->>M: 创建 4 个 DwdpWeights 家族
    loop 每个分片层构造
        K->>M: KDA bind_pair（L2472）/ shared bind_pair（L794）当场绑定
        K->>M: MLA register（L3141）/ latent register（L875）记候选
    end
    K->>M: build()（所有层构造完）
    M->>M: commit_registered 三道闸门（L133）
    M->>M: _bind_entries 绑定（L243）
    M->>S: map_shards（store L70）
    Note over S: cuMemCreate 可共享分配 → gloo 交换 handle → 映射组员分片
    C->>K: load_weights 加载 checkpoint
    K->>S: weight_loader → store.load 只写自己的 1/N（store L157）
    K->>S: post_load_weights → finish_load（kimi_k3 L4468）
    S->>S: check_loaded + sync + 组内 barrier（store L216）
    Note over S,M: barrier 之后才允许运行期互相拉取分片
```

### 4.2 运行期（每层前向循环）

```mermaid
sequenceDiagram
    participant F as 模型 forward (kimi_k3)
    participant M as DenseDwdp/DwdpWeights
    participant P as SlotPrefetcher (copy stream)
    participant G as 组员分片 (peers)
    F->>M: on_layer_start(k)
    M->>M: release(k-1) + wait(k)
    M->>P: issue(k+1) 预取下一层
    P->>G: copy_unit(k+1) 轮转拉各组员 1/N
    G-->>P: 拷入 slot[(k+1)%2] 并 record ready
    Note over F: —— 计算 k 层 ——
    F->>F: GEMM 读 slot[k%2] 里的完整权重
    opt token 数 ≥ 8193
        F->>M: on_attn_end(k)
        M->>M: 提前释放 slot + wait_issued
    end
```

运行期 hook 的挂接点在 [kimi_k3.py forward L3614-L3648](python/sglang/srt/models/kimi_k3.py#L3614-L3648)：`tp_split` 且未走 layernorm-SP 时 `on_layer_start` 在 attention 前调用；`waits_for_issued` 为真时 `on_attn_end` 在 attention 后、MoE 前调用。

## 5. 重要逻辑详解

### 5.1 分组：`shard_group_layout`（layout.py L114-L135）

输入 TP 组的 rank 列表、`attn_tp`、`N(group_size)`、本 rank 的 `tp_rank`，输出"组员名单 / 我在哪个组 / 组内第几位"：

```python
dp_size = len(ranks) // attn_tp          # attention-DP 大小
groups_per_slice = dp_size // group_size  # 每个 attn_tp 列切成几组
members[a][g][i] = ranks[(g*N+i)*attn_tp + a]
my_group   = attn_tp_rank * groups_per_slice + dp_rank // N   # 哪个组
group_rank = dp_rank % N                                      # 组内第几位
```

**例**：`tp=8, attn_tp=2, N=2` → 网格按 `tp_rank = dp*2 + a` 排布，members = `[[0,2],[4,6],[1,3],[5,7]]`。rank 6：`dp=3, a=0` → `my_group = 0*2 + 3//2 = 1`，`group_rank = 3%2 = 1`，即组 `members[1] = [4,6]` 的第 1 位，组员 = 自己 + rank 4（dp 不同、attn_tp 相同 ✓）。

同文件还有 tp_only 变体的 [tp_replica_group_layout](python/sglang/srt/layers/communication/dense_dwdp/layout.py#L99-L111)（按 TP 顺序连续切组，见 §7）。

### 5.2 注册与绑定：`bind_pair` vs `register`（manager.py）

两者最终都走到 [_bind_entries](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L243-L342)（建布局 → 建 store → 重定向 `weight.data` → 改写 `weight_loader`），区别只在**何时绑定、失败怎么办**：

| | `bind_pair`（L203） | `register`（L120） |
|---|---|---|
| 语义 | 这层**必须**进 DWDP | 这层**想**进 DWDP |
| 绑定时机 | 构造该层时当场 | 所有层构造完，`build()` 统一审 |
| 失败 | `ValueError` 启动失败 | 跳过（单投影或整族），照常启动 |

四个权重家族的接入点（kimi_k3.py）：

| 家族 | 接入方式 | 投影 | 位置 |
|---|---|---|---|
| kda | `bind_pair`（硬性） | `fused_qkvg_proj`(col) + `o_proj`(row) | [L2472](python/sglang/srt/models/kimi_k3.py#L2472) |
| shared | `bind_pair`（meta device 构造） | gate_up(col, merged) + down(row) | [L794](python/sglang/srt/models/kimi_k3.py#L794) |
| mla | `register`（候选） | o_proj(row) / g_proj(col) / q_b_proj(col) / indexer.wq_b(replicated) | [L3141](python/sglang/srt/models/kimi_k3.py#L3141) |
| latent | `register`（候选 + `on_bind` 回调） | routed down/up/gate | [L875](python/sglang/srt/models/kimi_k3.py#L875) |

关键子逻辑：

- [_proj_blocks](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L82-L118)：把投影 kind 翻译成切法——量化投影直接拒绝；`row` 优先行切（gather 走 1D 连续拷贝），切不动退化列切；`col` merged 按 `len(output_sizes)` 个输出块各切 N 份；结果 `row_blocks≥1`=行切、`0`=列切、`None`=不可切。
- [commit_registered](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L133-L201) 三道闸门：①家族要求的层号全部注册过；②每层投影清单（schema）一致；③逐投影逐层可切且 dtype 统一。闸门 3 是**投影级**放弃：`skipped` 名单打日志，其余照常提交。
- `on_bind` 回调把实际提交名单回传模型层——latent 家族据此设置 `_latent_dwdp` 标志，决定 MoE 前向走不走 DWDP 路径（kimi_k3.py L891-L895、L945）。

### 5.3 切分布局：`UnitLayout` 与 `ShardStore`（layout.py / store.py）

- [UnitLayout](python/sglang/srt/layers/communication/dense_dwdp/layout.py#L44)：把该层所有参与投影压成一个 slot 布局。每段偏移按 `ALIGN = 128` 元素对齐（layout.py L10）；`row_blocks>0` 的投影按行切 N 份，`=0` 按列切 N 份；行切份起点公式 `first_row(piece, rank) = (block*N + rank) * rows`。
- [ShardStore](python/sglang/srt/layers/communication/dense_dwdp/store.py#L31)：每家族一个，持有 `NUM_SLOTS = 2` 个 slot（manager.py L36）——slot 是"一个层完整权重的暂存区"，双份用于预取流水（§5.6）。`param_view(u, i)`（store.py L64）返回 slot 内某参数的视图，绑定后 `weight.data` 就指向它，**GEMM 代码零改动**。

### 5.4 加载：每 rank 只写自己的 1/N

绑定后 `weight_loader` 被改写成两级切分：第一级按 TP 语义切（`row` 切列、`col` 切行、merged 按 shard_id 块内切行），第二级在 [store.load](python/sglang/srt/layers/communication/dense_dwdp/store.py#L157-L189) 里按 `group_rank` 切（行切块写 `first_row` 起的区间、列切块写属于自己的列段）。checkpoint 每个权重到来时，本 rank 只落盘属于自己的 1/N。

随后 [finish_load](python/sglang/srt/layers/communication/dense_dwdp/store.py#L216-L227)：`check_loaded` 校验每块区间恰好覆盖完整（不重不漏）→ `torch.cuda.synchronize` → 组内 `dist.barrier`。**barrier 之后才允许开始互相拉取**——这是正确性前提。

### 5.5 VMM 跨进程映射：`map_shards`（store.py L70-L130）

通信的"物理层"，五步：

1. 本 rank 分片用 `cuMemCreate` 分配为**可共享**显存；
2. handle 经 DWDP 组的子通信域（gloo）发给组员；
3. 收到组员 handle 后 `import_and_map_alloc` 映射进本进程虚拟地址；
4. 得到 `peers[r]`——"组员 r 的 1/N 分片在本进程可直接读的指针"；
5. barrier（§5.4）兜底后才可拉取。

NPU 上对应 [hardware_backend/npu/dense_dwdp_vmm.py](python/sglang/srt/hardware_backend/npu/dense_dwdp_vmm.py) 的 CANN VMM 实现。

### 5.6 前向流水：wait / issue 与双 slot 重叠

每层前向（[DwdpWeights.on_layer_start](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L388-L403)）：

1. **release(k-1)**：上一层 kernel 已 enqueue，其 slot 空闲，在计算流 record consumed event；
2. **wait(k)**：计算流等 copy 流上"slot k%2 拷完"的 ready event（未发出过则当场同步发，兜底）；
3. **issue(k+1)**（`nxt % NUM_SLOTS != k % NUM_SLOTS` 时）：把下一层的拷贝发到专用 copy stream，与当前层计算**重叠**；
4. GEMM 直接读 slot。

拷贝本体 [copy_unit](python/sglang/srt/layers/communication/dense_dwdp/store.py#L258-L267) 执行 build 时预编译的 [_build_ops](python/sglang/srt/layers/communication/dense_dwdp/store.py#L229-L256)：

- 行切份额 → 1D 连续拷贝（copy engine，不占 SM）；
- 列切份额 → `cuMemcpy2DAsync` strided 拷贝（免 kernel）；
- 源地址是 `peers[src_rank]` 的映射视图——**这就是全部的"通信"**；
- 拉取顺序按 [copy_ops](python/sglang/srt/layers/communication/dense_dwdp/layout.py#L44) 轮转 `[(rank+i)%n ...] + [rank]`——先拉别人的最后拉自己的，全员同序 → 天然错峰，没有单一 peer 热点。

大 batch 时（[`_PURE_TP_WAIT_MIN_TOKENS = 8193`](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L37)，[waits_for_issued](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L513-L514)），attention 结束后调 [on_attn_end](python/sglang/srt/layers/communication/dense_dwdp/manager.py#L405-L414)：attention 家族权重读完即**提前释放 slot**，并 `wait_issued` 在进入 MoE all-to-all 前收尾拷贝，避免 NVLink 拷贝流量与 all-to-all 抢带宽。

## 6. 显存账与性能权衡

以 N=4、某分片层完整权重 64 MB 为例：

| | 不用 DWDP | 用 DWDP |
|---|---|---|
| 每 rank 常驻 | 64 MB × 全部分片层 | 16 MB shard + 2 × 64 MB slot（全家族共享） |
| 每层每步通信 | 0 | 拉 3 × 16 MB（peer）+ 本地 16 MB，走 copy stream |
| 换来什么 | — | 分片层显存约省 75%，可换更长上下文 / 更大 prefill batch |

`finish_load` 会打印汇总日志：`shard X GB + 2 slots Y GB per rank instead of Z GB replicated`，可直接核对收益。

适用判断：

- **划算**：PD prefill 大 batch、长序列——prefill 每层 GEMM 时间远大于一次分片拉取，且拉取与计算重叠；
- **不适用**：decode（校验直接禁止，错误信息给出量化理由：attention TP 1、N=8 时每 rank 每步约 54 GB 重 gather）。

## 7. tp_only 变体：`--shared-experts-dwdp-size`

同参数族的另一个用法（与 `--dense-dwdp-size` 互斥，parallel_hook.py L318-L321）：

- 分组改用 [tp_replica_group_layout](python/sglang/srt/layers/communication/dense_dwdp/layout.py#L99-L111)：按 TP 顺序连续切组（`tp_rank//N, tp_rank%N`），**不要求 attention DP**，但要求 EP all-to-all MoE 后端且 `--shared-experts-tp-size 1`；
- 绑定时强制 out_proj 列切，[tp_views](python/sglang/srt/layers/communication/dense_dwdp/store.py#L137-L156) 可把分片视图绑成 TP 投影——**直接读分片做标准 TP GEMM，decode 也能用，零每步 gather**；
- 前向侧 `after_gather` / `_wait_min_tokens` 的判定差异见 kimi_k3.py L3632-L3635 与 manager.py L456。

选择建议：想让 shared expert 在 decode 也省显存 → tp_only 变体；想对 attention 家族整体省显存的 prefill 部署 → 本参数。

## 8. 关键不变式与易错点

1. **组员必须 dp 不同且 attn_tp 相同**——否则凑不出完整权重或形状对不齐。`shard_group_layout` 的组表构造顺序（先 `a` 后 `g`）与 `my_group` 的展平公式必须一致。
2. **一个家族一份 store、所有层共用 slot 布局**——所以 commit_registered 要求 schema 一致；单层缺注册会拖垮整个家族。
3. **barrier 前不得拉取**——拉早了读到的是未写完的垃圾数据。
4. **改权重 loader 的时候想两级切分**——TP 级切分在 loader 闭包里，DWDP 级切分在 `store.load` 里，别混在一起。
5. **FULL CUDA graph 不可用**是硬约束：gather 必须能插在 graph 段之间。
6. slot 是**暂存区不是持久完整权重**——内容每层轮换，不要在任何跨层状态里持有对 slot 的引用。

## 9. 附录：关键文件索引

| 文件 | 角色 |
|---|---|
| [arg_groups/fields/parallel.py L276-L284](python/sglang/srt/arg_groups/fields/parallel.py#L276-L284) | 参数定义、默认值、help |
| [arg_groups/parallel_hook.py L313-L406](python/sglang/srt/arg_groups/parallel_hook.py#L313-L406) | 启动期校验 |
| [server_args.py L481-L489](python/sglang/srt/server_args.py#L481-L489) | 旧名 `--kda-dwdp-size` 废弃别名 |
| [layers/communication/dense_dwdp/layout.py](python/sglang/srt/layers/communication/dense_dwdp/layout.py) | 对齐常量、UnitLayout/Piece/CopyOp、两种分组函数 |
| [layers/communication/dense_dwdp/store.py](python/sglang/srt/layers/communication/dense_dwdp/store.py) | ShardStore：VMM 映射、两级切分加载、copy ops、finish_load |
| [layers/communication/dense_dwdp/prefetch.py](python/sglang/srt/layers/communication/dense_dwdp/prefetch.py) | SlotPrefetcher：copy stream 上的 release/wait/issue |
| [layers/communication/dense_dwdp/manager.py](python/sglang/srt/layers/communication/dense_dwdp/manager.py) | DwdpWeights：注册/绑定/commit/前向 hook；DenseDwdp 门面 |
| [models/kimi_k3.py](python/sglang/srt/models/kimi_k3.py) | 四家族接入点、forward hook、build、finish_load 调用 |
| [hardware_backend/npu/dense_dwdp_vmm.py](python/sglang/srt/hardware_backend/npu/dense_dwdp_vmm.py) | Ascend NPU 的 CANN VMM 实现 |
| docs/docs/advanced_features/server_arguments.mdx | 用户侧文档条目 |

### 启用示例（示意）

```bash
python -m sglang.launch_server \
  --model-path <kimi-k3-checkpoint> \
  --disaggregation-mode prefill \
  --tp-size 16 \
  --enable-dp-attention ...          # 确保 attention-DP 大小能被 N 整除
  --dense-dwdp-size 4
```

> 注：`N` 需同时满足 ≥2、整除 `--tp-size`、整除 attention-DP 大小，且不能用 FULL CUDA graph；启动期有逐项报错提示。
