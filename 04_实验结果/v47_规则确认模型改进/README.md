# v47 规则确认模型改进结果

本目录保存 v47 的全量回放、逐笔成交、逐单日志、逐行情净值和审计结果。v47 复用 v45 的冻结 `M1_routed`，只在前五天内部前推结果上选择规则和退出参数，23、24 日使用同一个冻结模型。

修正后的主诊断候选为 `H3_vote3_cost250`：验证两日开仓 1/2 手，基准成本净收益 +740 元；训练期为 0/10/4 手、−580 元，正式策略仍为 `cash`。零成交结果不算盈利。

关键文件：

- `validation_base_summary.csv`：基准成本逐候选汇总。
- `validation_results.csv`：基准、每边一跳、500ms 延迟完整回放。
- `validation_rule_accuracy.csv`：规则确认后的方向准确率和覆盖率。
- `internal_admission.csv`：训练期准入检查。
- `before_validation_freeze.json`：验证前冻结的候选和正式策略状态。
- `audit.json`：独立盘口成交、订单状态、延迟和逐行情账本核验。
- `legacy_before_zero_neutral_fix/`：修正零值投票口径前的历史诊断留档，不用于当前结论。
