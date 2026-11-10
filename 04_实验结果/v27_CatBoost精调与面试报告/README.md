# v27 CatBoost方向精调与面试报告

学习率0.010～0.040、步长0.005；树深3～8；轮数500～1000、步长100。共252组前推配置，参数仅由6月17/18日确定，再评价22～24日，保留7日反复研究的限制。

|内容|入口|
|---|---|
|两页面试报告|[可编辑Word](../../01_研究总览/面试研究报告/期货短周期预测与交易研究_面试报告.docx)、[PDF预览](../../01_研究总览/面试研究报告/期货短周期预测与交易研究_面试报告.pdf)|
|精调说明|[实验说明](../../02_研究文档/v27/第二十七版CatBoost精调实验说明.md)|
|全部参数评分|[两折504条得分](early_scores.csv)、[252组排名](parameter_ranking.csv)|
|模型选择|[冻结选择](model_selection.json)、[最终选中模型及打分](selected_models.csv)|
|方向指标|[后三日及逐日](direction_scores_final.csv)|
|策略结果与压力|[全部结果](strategy_results_final.csv)、[逐日](daily_strategy_final.csv)、[多空](side_strategy_final.csv)|
|逐笔预测|[trade_predictions_final.csv](trade_predictions_final.csv)|
|费用敏感性|[固定成交成本](fixed_fill_costs_final.csv)|
|盈利组合的模型组件|[收益组件得分](retained_component_scores.csv)|
|计算资源|[resources.csv](resources.csv)、[完成记录](complete.json)|
|核验|[独立审计](audit.json)、[交付与两页核验](交付核验.json)、[清单](本轮最终清单.json)|
|复现|[冻结计划](plan.json)、[代码说明](../../05_代码/运行根目录/research_v27/README.md)|

`models`保存所有训练路径；`curves`保存每100轮损失及全部声明轮数得分。`predictions`保存选中模型完整预测，旧对照从v26只读复用。`signals`与`trades`保存原规则融合的因果信号和逐笔执行。`rendered`保存报告逐页图片及PDF文字核验。
