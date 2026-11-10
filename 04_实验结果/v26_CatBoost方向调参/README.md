# v26 CatBoost方向调参结果

本轮调整v21方向模型的学习率、轮数、深度、L2和分箱；收益融合、原完整60秒GRU及振幅模型保持冻结。七日均为历史研究样本，后三日只是不参与本轮参数选择，不是全新独立测试。

|内容|文件|
|---|---|
|中文报告|[完整报告](../../02_研究文档/v26/第二十六版CatBoost方向调参与轮数验证报告.md)|
|40组参数×2时间折|[early_scores.csv](early_scores.csv)、[参数排名](parameter_ranking.csv)|
|冻结选择|[模型选择](model_selection.json)、[前日策略资格](frozen_selection.json)|
|最终方向与逐日得分|[direction_scores.csv](direction_scores.csv)|
|策略收益|[strategy_results.csv](strategy_results.csv)、[逐日](daily_strategy.csv)、[多空](side_strategy.csv)|
|成本压力|[动态重新撮合](stress_results.csv)、[固定成交成本](fixed_fill_costs.csv)|
|概率与块配对|[probability_bins.csv](probability_bins.csv)、[paired_blocks.csv](paired_blocks.csv)|
|入场与旧盈利对照|[候选方向概率](entry_direction_diagnostics.csv)、[成交集合对照](same_trade_comparison.csv)|
|训练资源|[resources.csv](resources.csv)、[hardware.json](hardware.json)|
|图表|[调参曲线](tuning_curves.png)、[方向与策略](direction_and_strategy.png)|
|核验|[数据质量](data_quality.json)、[独立审计](audit.json)、[交付核验](交付核验.json)|
|复现|[冻结计划](plan.json)、[本轮最终清单](本轮最终清单.json)、[代码](../../05_代码/运行根目录/research_v26/README.md)|

`models`保存完整训练路径及训练行索引，`curves`保存定期损失和检查点得分，`predictions`保存每个声明轮数的全域预测，`signals`与`trades`保留因果信号及逐笔成交。同一路径不同轮数通过`ntree_end`读取，已验证等价于同参数单独训练至该轮数。前两折损失每250轮记录一次，含首轮和末轮；最终折训练损失逐轮保存。
