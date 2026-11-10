# v40 十秒内盈利机会标签

- [最终模型、识别与回测报告](最终实验报告.md)：已完成45次模型拟合、每折融合及最终24组策略/压力回测。
- `final_summary.json` / `completion_audit.json`：本轮结论及模型、预测、逐笔对账与文件哈希。
- `signal_diagnostics_final.csv`：同一信号分别评估有无机会、方向是否选对及波动率过滤。
- `model_comparison.csv` / `training_summary.csv`：各模型和输入时间窗口的实际结果。
- `selected_final.csv` / `strategies_final.csv`：早期冻结门槛的最终评分与全部策略回测。
- [口径、比例及限制](../../02_研究文档/v40/十秒内盈利机会标签说明.md)
- `labels.parquet`：新标签及未来辅助诊断，共180,512个决策点；未知为NaN。
- `opportunity_rates.csv`：逐日、全部、最后三日及13秒因果锚点的新旧对照。
- `新增机会样例.csv`：旧固定10秒无盈利、新窗口有机会的样例。
- `plan.json` / `labels_ready.json` / `audit.json`：配置、输入输出哈希及核验。
- `split_audit.csv`：训练、校准与预测日期隔离及各目标有效样本数。
- [代码和读取方式](../../05_代码/运行根目录/research_v40/README.md)

现已完成新标签上的重训和回测；六组基准策略均亏损，正式选择为空仓。`audit.json`中的`models_retrained=false`记录的是此前标签审计阶段，最终模型阶段以`completion_audit.json`为准。最高收益、首次盈利、标签有效性等未来字段不用于实时输入或开仓筛选。
