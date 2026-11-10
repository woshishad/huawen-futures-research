#!/usr/bin/env bash
set -euo pipefail
cd /mnt/e/量化/华闻期货/05_代码/运行根目录
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
V43_PY=/home/pc/miniconda3/envs/quant-research-wsl/bin/python
V43_LOG=/mnt/e/量化/华闻期货/06_运行日志/v43
V43_OUT=/mnt/e/量化/华闻期货/04_实验结果/v43_传统机器学习十秒三任务
"$V43_PY" research_v43/test43.py > "$V43_LOG/tests.log" 2>&1
"$V43_PY" -u research_v43/train43.py windows > "$V43_LOG/windows.log" 2>&1
"$V43_PY" -u research_v43/train43.py early > "$V43_LOG/models_early.log" 2>&1
"$V43_PY" -u research_v43/backtest43.py early > "$V43_LOG/backtests_early.log" 2>&1
"$V43_PY" -u research_v43/train43.py final > "$V43_LOG/models_final.log" 2>&1
"$V43_PY" -u research_v43/backtest43.py final > "$V43_LOG/backtests_final.log" 2>&1
"$V43_PY" -u research_v43/audit43.py > "$V43_LOG/audit.log" 2>&1
"$V43_PY" -u research_v43/report43.py > "$V43_LOG/report.log" 2>&1
echo 'V43 COMPLETE'
