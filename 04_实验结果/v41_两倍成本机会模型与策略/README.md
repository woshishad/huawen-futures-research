# v41 两倍成本机会模型与策略

[完整报告](../../02_研究文档/v41/两倍成本门槛模型与策略测试报告.md) · [全部结果Excel](两倍成本门槛_全部模型与策略测试.xlsx) · [全部模型汇总](model_summary.csv) · [独立审计](audit.json)

所有策略均要求原始与校准后预测的净收益空间 >= 2 × 当前已知全部成本。净收益已扣价差及固定120元，不重复扣费。

`model_summary.csv`和`early_selected_final.csv`展示提前选定的结果；`strategies_early/final.csv`保留所有组合，包括零交易。`runs/`为逐策略成交与日结果；`predictions/`、`models/`保留新训练产物；`model_plan.json`、`selection.json`、`strategy_selection.json`记录依次冻结过程。所有日期均为已研究样本。
