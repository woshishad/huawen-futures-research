# research_v53：无人工持仓期限的预测反向退出

本版本沿用 v49 的五日冻结预测模型，只研究建仓后的退出管理。它去掉
5/10/20 分钟等人工持仓上限，也不设置固定止盈；保留 1000 元净止损、
连续反向预测确认和收盘前两秒的市场边界平仓。每次委托一手，实际持仓与
待开仓合计最多十手。

训练日为 `2026-06-15/16/17/18/22`，只用 `2026-06-18` 和
`2026-06-22` 的时间前推结果选择规则；`2026-06-23/24` 共用同一个含五日
样本的冻结模型。23/24 已参与过历史研究，因此报告标为历史开发验证，不是
完全未见样本。

运行顺序：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  /home/pc/miniconda3/envs/quant-research-wsl/bin/python test53.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  /home/pc/miniconda3/envs/quant-research-wsl/bin/python run53.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  /home/pc/miniconda3/envs/quant-research-wsl/bin/python audit53.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
  /home/pc/miniconda3/envs/quant-research-wsl/bin/python report53.py
```

`run53.py` 先在 18/22 日对 15 组退出规则和两个入场净收益门槛做选择，
冻结后再回放 23/24，并从头重放基础、每边一跳和 500ms 延迟场景。选择失败
时 `selection_frozen.json` 的 `official` 为 `cash`，不会把测试期最少亏损的
规则事后改成推荐方案。

主要文件：

- `04_实验结果/v53_无时间限制预测持仓/plan.json`：日期、成本、标签和输入哈希；
- `training_ranking.csv`、`internal_selected_stress.csv`：训练选择及压力结果；
- `final_results.csv`、`frozen_summary.csv`：冻结回测和逐日摘要；
- `audit.json`：独立执行器、逐行情账本、前缀因果、容量和成本检查；
- `../../02_研究文档/v53/无时间限制预测持仓退出报告.md`：结论和限制。

