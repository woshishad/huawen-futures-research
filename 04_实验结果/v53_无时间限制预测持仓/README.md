# v53 无人工持仓期限的结果

[完整报告](../../02_研究文档/v53/无时间限制预测持仓退出报告.md) · [独立审计](audit.json) · [训练排名](training_ranking.csv)

本目录保存 v53 的冻结回放、训练选择和独立审计。正式准入结果为 `cash`：两套事先冻结规则在 2026-06-23/24 的基础成本、每边一跳和 500ms 场景均未达到正收益要求。

日期口径：训练 2026-06-15、16、17、18、22；规则选择只使用 2026-06-18、22；23、24 共用一个冻结模型。后两日曾参与历史研究，不能称为完全未见样本。

| 文件 | 用途 |
|---|---|
| `plan.json` | 实验约定、成本、策略列表和输入哈希 |
| `training_ranking.csv` | 18/22 训练期账户回放排名 |
| `internal_selected_stress.csv` | 训练期冻结候选的两种压力场景 |
| `selection_frozen.json` | 冻结选择及 `official=cash` 记录 |
| `final_results.csv` | 90 组冻结账户回放的逐场景结果 |
| `frozen_summary.csv` | 两套冻结规则的基础/压力汇总 |
| `frozen_daily_summary.csv` | 逐日手数、单手收益和浮动回撤 |
| `model_metrics_all.csv` | 沿用 v49 冻结输入的全部 `ALL` 模型指标 |
| `paired_78_36_results.csv` | 22 日固定入场点反事实诊断，不可相加成账户收益 |
| `audit.json` | 独立执行器、账本、前缀因果和十手容量核验 |
| `runs/` | 每个规则和场景的逐笔、逐日、净值曲线 |
| `paired/` | 固定入场点逐笔诊断 |

复现入口见 [research_v53](../../05_代码/运行根目录/research_v53/README.md)。
