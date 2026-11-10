# 历史盈利复现结果

2026-09-22：旧版 22—24 日 +2,000 元已复现；只统计 23—24 日为 +1,140 元，当前 v47 为 +740 元。新旧固定费用均为 120 元，价差通过 bid/ask 成交另行体现。

旧信号换新执行器后为 +760 元：一次因价差扩大而撤销的委托占用了 20 秒提交间隔，阻止旧策略重试，少成交原盈利 380 元的一笔。当前信号放入两套执行器均为 +740 元；这属于固定信号的解释性对照，不是新策略选参。

|文件|内容|
|---|---|
|[replay_summary.csv](replay_summary.csv)|21 次回放，各自日期、手数、净收益、单手收益与浮动回撤|
|[daily_results.csv](daily_results.csv)|含压力场景的逐日成绩|
|[base_trades_comparison.csv](base_trades_comparison.csv)|旧五笔、新三笔成交，精确纳秒及北京时间|
|[old_entries_new_gate_diagnosis.csv](old_entries_new_gate_diagnosis.csv)|旧开仓时刻的当前概率与规则门槛|
|[cancelled_order_spacing_evidence.csv](cancelled_order_spacing_evidence.csv)|撤单、价差恢复、20 秒间隔证据|
|[direction_metrics.csv](direction_metrics.csv)|方向准确率与训练多数类基准|
|[opportunity_metrics.csv](opportunity_metrics.csv)|当前区间机会准确率、负类基准与评分阈值|
|[regression_metrics.csv](regression_metrics.csv)|旧收益融合及当前波动率的 RMSE／R²|
|[model_reproduction.json](model_reproduction.json)|旧方向／融合重算范围和训练日期|
|[plan.json](plan.json)|固定复现范围、输入文件哈希|
|[audit.json](audit.json)|成交核对、独立账本、历史文件完整性结果|
|[runs](runs/)|各次成交、逐行情净值、逐日 CSV，以及使用新执行器时的委托日志|
|[reproduction.log](reproduction.log)|本次运行日志|

`slip1` 是每边合计 1 跳，`latency500` 是 500ms 延迟，分别完整重放。旧 `fixed60` 三日每边一跳结果是 +900 元；旧 `confirm120` 是 +1,700 元，不能混用。

[完整对照报告](../../02_研究文档/v47/历史2000元与当前740元复现对照.md) · [代码与命令](../../05_代码/运行根目录/diagnostics_v47_reproduction/README.md)
