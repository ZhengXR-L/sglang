# Prefill delayer coalesce 模式 NPU 端到端验证报告

## 结论: PASS
- 全部阶段通过

## 被测代码版本
- 仓库: `/home/lzx/workspace/sglang`，提交: `6cab390896`

## 关键配置
- 模型: `/mnt/share/weight/Qwen3-8B`
- 硬件: Ascend NPU，卡号 `0,1`，tp=2，attn_dp=2
- 端口: 30000，chunked_prefill_size=16384
- 负载: waves=4, concurrency=4, interval=5s

## 阶段结果

| 阶段 | fill/stall/ttft/kv | 参数回显 | 期望reason命中 | sanity | 请求成功 | TTFT p50/max(s) | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p_ticks | 0.900/2/5/0.900 | 一致 | stall | PASS | 16/16 | 0.337/0.791 | PASS |
| p_fill | 0.100/10/200/0.900 | 一致 | fill | PASS | 16/16 | 0.981/8.714 | PASS |
| p_kv | 0.900/10/200/0.003 | 一致 | kv_high | PASS | 16/16 | 0.302/1.231 | PASS |

## 逐阶段 outcome reason 计数

- **p_ticks**（期望 any-of: stall,ttft,stall_unaligned）: =2620, fill_wait=12, interval=8, no_decode=10, stall=8
- **p_fill**（期望 any-of: fill）: =2421, align=386, fill=10, interval=32, no_decode=12
- **p_kv**（期望 any-of: kv_high）: =2370, fill_wait=12, interval=16, kv_high=8, no_decode=10, stall=2

## sanity 输出摘录

- p_ticks | `Hello, who are you?` → `I'm a student who is interested in learning about the history of the United Stat`
- p_ticks | `What is 17 * 23? Answer with the number ` → `What is 17 * 23? Answer with the number only. Okay, let me figure out 17 multipl`
- p_fill | `Hello, who are you?` → `I'm a student who is interested in learning about the history of the United Stat`
- p_fill | `What is 17 * 23? Answer with the number ` → `What is 17 * 23? Answer with the number only. Okay, let me figure out 17 multipl`
- p_kv | `Hello, who are you?` → `I'm a student who is interested in learning about the history of the United Stat`
- p_kv | `What is 17 * 23? Answer with the number ` → `What is 17 * 23? Answer with the number only. Okay, let me figure out 17 multipl`
