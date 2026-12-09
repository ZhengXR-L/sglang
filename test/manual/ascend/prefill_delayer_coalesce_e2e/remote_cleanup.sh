#!/usr/bin/env bash
# 清理容器内残留的 sglang 服务/unittest 进程（覆盖两种启动入口），
# 并等待 HBM 释放（下一个服务若在旧服务 HBM 未释放时初始化，KV 池会被压到极小）。
pkill -f "sglang serve" 2>/dev/null || true
pkill -f "sglang.launch_server" 2>/dev/null || true
pkill -f "sglang::" 2>/dev/null || true
pkill -f "unittest.*gsm8k" 2>/dev/null || true
pkill -f "run_case.py" 2>/dev/null || true
sleep 3
pkill -9 -f "sglang serve" 2>/dev/null || true
pkill -9 -f "sglang.launch_server" 2>/dev/null || true
pkill -9 -f "sglang::" 2>/dev/null || true
pkill -9 -f "unittest.*gsm8k" 2>/dev/null || true
sleep 8
echo "remaining:"
ps -ef | grep -E "sglang|unittest" | grep -v grep | head -6 || true
exit 0
