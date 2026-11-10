# v38 运行记录

使用`quant-research-wsl`，CPU两个六线程进程与RTX5060Ti GPU进程并行。`completion_early.json`与`completion_final.json`记录训练进程成功退出；`resources_*.csv`为10秒间隔实测资源记录。

- `trees38_*.log`与`neural38_*.log`：CPU和GPU训练、实际轮数及时间验证曲线。
- `evaluate_early.log`：576次早期回放与冻结选择。
- `evaluate_final.log`：45次冻结最终及压力回放。
- `ablation_early.log`、`ablation_final.log`：42次补充持仓管理对照，方案在查看最终评价之前冻结，不用于重新选策略。
- `audit_full_cuda.log`：最终通过的独立核验，45模型包、1,301,130个重算预测点、663份账本、75独立最终执行和净值重建。
- `audit.log`、`audit_recheck.log`：最初数值复算差异留痕。原因是审计初次未设置训练时的TF32模式，以及随后抽样改变了GPU批次形状。最终恢复相同精度设置和原始完整批次重算后通过，未放宽比较误差门槛，未更改模型、预测、策略或冻结选择。
- `report.log`：报告与Excel生成结果。
- `opportunity_5to10.log`：补充5至10秒固定期限、事后报价上限和预设止盈止损标签统计；474项独立单手回放核验通过。成本继续沿用开平各半跳，合约跳值与题面口径的区别另有说明。

特征/标签准备与最初8项行为测试通过终端执行，未假称存在对应原始运行日志。准备阶段的文件哈希与先特征后标签顺序见结果目录`features_ready.json`、`labels_ready.json`和`plan.json`。
