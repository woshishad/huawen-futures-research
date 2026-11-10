# v39运行记录

- `data.log`：十秒标签重算并逐点对齐原14.27%研究。
- `train39_early.log`、`neural39_early.log`：前两折CPU/GPU训练。
- `train39_final.log`、`neural39_final.log`：冻结选择后最终训练。
- `resources_early.csv`、`resources_final.csv`：实际CPU/GPU资源10秒采样。
- `evaluate_early.log`、`evaluate_final.log`：固定分母精确率、召回率、早期选择和最终结果。
- `strategy_early.log`、`strategy_final.log`：固定十秒及60/120秒持仓回测。
- `audit_verified.log`：最终通过的独立标签、模型、识别计数和账户核验。
- `audit.log`：初次重建早期选择时的浮点 round-trip 精度失败；不涉及模型、预测、阈值或策略改动。
- `report.log`：Excel、报告和图生成。

训练成功前的初稿失败与修正归档在结果目录`pretraining_correction`，不属于已完成实验。最终方案严格冻结，无输入变更放行例外。
