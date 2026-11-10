# v37 运行日志

- `labels.log`：三种政策、双侧执行净收益标签。
- `train_early.log`、`train_final.log`：历史拟合与校准，先早期选参后最终模型拟合。
- `evaluate_early.log`、`evaluate_final.log`：324早期与182最终/压力回放。
- `behavior_tests.log`：5项行为测试，包含48组单手标签与账户比较。
- `reference_tests.log`：144组随机行情双执行器比较。
- `audit.log`：模型全量复现、720真实标签方向、506账本、25账户与净值核验。
- `study.log`、`report.log`：配对、逐手证据、报告和Excel。

首次标签生成被计划序列化校验拦截，原日志为 `labels_initial_serialization.log`。元组转JSON列表导致比较失败，发生在新标签与模型训练之前；仅修正JSON规范化。原计划及修正记录保留，参数和输入哈希不变。
