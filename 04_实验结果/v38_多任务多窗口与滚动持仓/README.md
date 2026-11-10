# v38 结果入口

[完整报告](../../02_研究文档/v38/第三十八版多任务多窗口与滚动持仓研究.md) · [Excel](多任务多窗口_预测与策略完整实验.xlsx)

45个模型包、515因子、8个完整历史窗口；全部结果已经核验。详细结论以报告为准，正式策略仍为空仓。

补充：[5至10秒标签说明](../../02_研究文档/v38/补充_5至10秒标签与覆盖成本机会.md) · [统计Excel](label_5to10_study/5至10秒标签与覆盖成本统计.xlsx) · [合约跳值与成本口径](../../02_研究文档/v38/成本单位_一跳与半跳的金额.md)。新增标签独立存放于`label_5to10_study`，未修改原v38模型。

- `models/`：训练模型和校准参数。
- `predictions/`：所有合格时点的预测，包含无未来有效标签时点。
- `runs/`：逐手账本、每日结果和哈希。
- `curves/`：最终候选及压力测试的账户净值。
- `plan.json`、`model_selection.json`、`execution_plan.json`、`selection.json`、`ablation_plan.json`：分阶段冻结。
- `economic_gate_diagnostics.csv`：无交易原因及预测范围。
- `conditional_accuracy.csv`：方向与成本联合正确率。
- `audit.json`：独立核验范围。
