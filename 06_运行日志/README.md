# 运行日志

<!-- v39-current -->
最新：[v39运行记录](v39/README.md)，CPU/GPU训练、早期选择、最终识别、回测及独立核验。
<!-- /v39-current -->

最新v38：[运行记录](v38/README.md)、[CPU早期训练](v38/trees38_early.log)、[GPU早期训练](v38/neural38_early.log)、[CPU最终训练](v38/trees38_final.log)、[GPU最终训练](v38/neural38_final.log)、[回测](v38/evaluate_final.log)、[最终核验](v38/audit_full_cuda.log)、[报告](v38/report.log)。45模型包、663账本、75独立最终回放，GPU原批次全量预测复算；10秒采样算力记录已保存。

此前v37：[运行记录](v37/README.md)、[新标签](v37/labels.log)、[早期训练](v37/train_early.log)、[最终训练](v37/train_final.log)、[早期回测](v37/evaluate_early.log)、[最终及压力](v37/evaluate_final.log)、[核验](v37/audit.log)、[报告](v37/report.log)。12次新拟合、506回放、6模型包复现、720标签方向核验、25独立账户及净值重建。[结果入口](../04_实验结果/v37_经济目标与盈亏结构优化/README.md)。

最新v36：[运行记录](v36/README.md)、[早期回测](v36/early.log)、[最终回测](v36/final.log)、[16项行为测试](v36/behavior_tests.log)、[120组随机对照](v36/reference_tests.log)、[首次未平仓断言](v36/audit_initial_incomplete.log)、[独立核验](v36/audit.log)、[报告](v36/report.log)。1,898份账本核验，52次完整候选独立复演与净值重建，另复演30次未完整平仓并排除有效收益比较。[结果入口](../04_实验结果/v36_十手双向逐点加仓/README.md)。

最新v34：[完整流水线](v34/pipeline.log)、[树模型早期路径](v34/trees_early.log)、[网络早期曲线](v34/neural34.py_early.log)、[选模](v34/select34.py_run.log)、[最终树重训](v34/trees_final.log)、[最终网络重训](v34/neural34.py_final.log)、[早期回测](v34/evaluate34.py_early.log)、[最终回测](v34/evaluate34.py_final.log)、[独立审计](v34/audit.log)、[报告](v34/report.log)。新76模型包、186份预测、364次最终独立回放与936份现金账本核验通过。[结果入口](../04_实验结果/v34_低学习率增轮调参/README.md)。

历史v33：[特征与标签准备](v33/prepare33.py_run.log)、[网络训练](v33/neural33.py_early.log)、[最终重训](v33/neural33.py_final.log)、[早期回测](v33/evaluate33.py_early.log)、[最终回测](v33/evaluate33.py_final.log)、[独立审计](v33/audit.log)、[结果报告](v33/report.log)。10项测试、24个模型包复现、112次最终独立回放和288份现金账本检查通过；图表已完成目视检查。[结果入口](../04_实验结果/v33_438因子多窗口八秒目标/README.md)。

历史v32：[特征工程](v32/features32.py_run.log)、[标签构造](v32/labels32.py_run.log)、[前推训练](v32/train32.py_early.log)、[最终重训](v32/train32.py_final.log)、[早期回测](v32/evaluate32.py_early.log)、[最终回测](v32/evaluate32.py_final.log)、[独立审计](v32/audit.log)、[报告](v32/report.log)。[10项测试](v32/test32.py_run.log)及全部420次最终事件复演通过。首次计划序列化和空账本核验异常分别留在v32目录，修正未改变已训练模型或策略选择。

历史v31：[完整流水线](v31/pipeline.log)、[独立审计](v31/audit.log)、[因子离场边界修正与重跑](v31/correction.log)、[报告与Excel](v31/report.log)。180个新模型包已完成，审计通过12项测试、2,020个标签方向样本、100次独立事件回放和3,321份现金账本检查。[结果入口](../04_实验结果/v31_全实验新成本复查/README.md)。

历史v29：[新成本回测](v29/回测.log)、[独立审计](v29/独立审计.log)、[10项测试](v29/tests.log)、[新标签评分](v29/重建标签评分.log)、[两页报告与附件](v29/报告.log)。[首次边界审计](v29/首次边界审计.log)检出小数跳数相减漏触发恰好2跳移动止盈；修正为金额比较并重算通过。

此前：[v27训练](v27/training.log)、[Word生成](v27/report.log)、[v28回测及首次配对异常](v28/训练与回测.log)、[独立复演](v28/独立审计.log)、[评分附件](v28/报告与评分附件.log)。异常仅为CSV浮点价格断言，已留痕修正并完成配对与审计。

原来散落在项目根目录的 `train_*.log` 与 `audit_*.log` 已原样集中到这里。日志对应当时实验状态，不作为当前结论入口。

v26日志：[运行说明](v26/运行说明.md)、[训练终端捕获](v26/训练终端捕获.log)、[4项测试](v26/tests.log)、[独立核验](v26/audit.log)、[成交集合对照](v26/study.log)、[图表报告](v26/report.log)。结果见[v26入口](../04_实验结果/v26_CatBoost方向调参/README.md)。

v25日志：[收益标签与窗口](v25/prepare.log)、[LSTM训练与策略](v25/training_and_strategy.log)、[独立核验](v25/audit.log)、[收益和长历史诊断](v25/study.log)、[5项测试](v25/tests.log)、[图表与汇总](v25/report.log)。结果见[v25入口](../04_实验结果/v25_长历史LSTM净收益/README.md)。

v24日志：[标签与输入](v24/prepare.log)、[GPU训练和前日调参](v24/training_and_strategy.log)、[独立审计](v24/audit.log)、[配对与历史依赖](v24/study.log)、[多尺度模型](v24/multiscale.log)、[规则融合](v24/fusion.log)、[8项测试](v24/tests.log)、[报告图表](v24/report.log)。结果见[v24入口](../04_实验结果/v24_完整序列与因子离场/README.md)。

v23日志：[策略回测](v23/策略回测.log)、[独立审计](v23/独立审计.log)、[配对与压力](v23/配对与压力.log)、[7项测试](v23/tests.log)、[报告生成](v23/报告生成.log)。结果见[v23入口](../04_实验结果/v23_短预测独立长退出/README.md)。

v22日志：[训练与回测](v22/训练与回测.log)、[独立审计](v22/独立审计.log)、[空间诊断与压力](v22/空间诊断与压力.log)、[门槛与期限诊断](v22/门槛与期限诊断.log)、[8项测试](v22/tests.log)、[报告生成](v22/报告生成.log)。[诊断首次索引异常](v22/门槛与期限诊断首次索引异常.log)和[图表首次索引异常](v22/报告生成首次索引异常.log)保留，修复均在拟合后诊断/报告脚本，未改冻结模型和策略。结果见[v22入口](../04_实验结果/v22_多空空间风险过滤/README.md)。

v21日志：[训练与回测](v21/训练与回测.log)、[独立审计](v21/独立审计.log)、[过滤诊断与压力](v21/过滤诊断与压力.log)、[固定成交成本与片段诊断](v21/成交成本与片段诊断.log)、[6项测试](v21/tests.log)、[报告生成](v21/报告生成.log)。结果见[v21入口](../04_实验结果/v21_方向波动联合过滤/README.md)。

v20日志：[窗口回测](v20/窗口回测.log)、[同入场配对与压力](v20/配对与压力.log)、[独立审计](v20/独立审计.log)、[8项测试](v20/tests.log)、[报告生成](v20/报告生成.log)。移动止盈3跳浮点边界在正式冻结前修正，[首次测试失败](v20/测试首次边界失败.log)保留。结果见[v20入口](../04_实验结果/v20_短标签长持仓/README.md)。

v19日志：[训练与评价](v19/训练与评价.log)、[诊断与压力](v19/诊断与压力.log)、[独立审计](v19/独立审计.log)、[报告生成](v19/报告生成.log)。报告汇总首次因空仓胜率NaN序列化失败，修复为空值后生成成功；[首次日志](v19/报告生成首次异常.log)保留，未影响模型或预测。结果见[v19入口](../04_实验结果/v19_稳定融合验证/README.md)。

各轮结果目录内的分任务日志、耗时表仍留在该实验内部，避免破坏检查点和相对引用。原代码的同名日志路径在兼容运行目录中可访问。

历史目录迁移及测试记录见 [整理记录](../07_整理记录/README.md)。随后 v16 新训练记录见 [运行摘要](v16/运行摘要.md)与[逐轮训练损失](v16/神经网络逐轮训练.csv)；逐轮数据从保存模型导出，首次完整终端转录未保留。

v17因子诊断日志：[多空全因子画像](v17/profile.log)、[机会富集与规则回测](v17/check.log)、[事件前对照](v17/robustness.log)、[独立核验](v17/audit.log)、[单元测试](v17/tests.log)。结果见[v17入口](../04_实验结果/v17_盈利机会画像/README.md)。

v18融合实验日志：[训练与评价](v18/训练与评价.log)、[融合诊断](v18/融合诊断.log)、[独立审计](v18/独立审计.log)、[单元测试](v18/tests.log)、[首次求解器异常](v18/首次异常.log)。运行异常和修复均保留，结果见[v18入口](../04_实验结果/v18_规则模型融合/README.md)。
