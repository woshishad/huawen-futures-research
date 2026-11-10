#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
quant_python=/home/pc/miniconda3/envs/quant-research-wsl/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
"$quant_python" research_v42/run42.py early
"$quant_python" research_v42/evaluate42.py early > ../../06_运行日志/v42/evaluate_early.log 2>&1
"$quant_python" research_v42/strategy42.py early > ../../06_运行日志/v42/strategy_early.log 2>&1
"$quant_python" research_v42/run42.py final
"$quant_python" research_v42/evaluate42.py final > ../../06_运行日志/v42/evaluate_final.log 2>&1
"$quant_python" research_v42/strategy42.py final > ../../06_运行日志/v42/strategy_final.log 2>&1
