# v30 ABCD新成本训练与持仓价值

A新成本净收益模型：2笔、-2,140元；C叠加8秒方向：8笔、-1,760元。B持仓价值退出在原入场下5笔、+2,000元；固定开仓退出影响+0元，重入影响+0元。

45次新拟合：7种参数/因子配置×3个时间折×2个预测任务＋3个持仓价值回归；500–1000轮。
成本相关36因子更新，180,512行政策标签；76,593条相关的假设持仓状态。保持旧版本结果不变。

## 结果入口

- `frozen_selection.json` / `holding_selection.json`：前期选择；`evaluation_freeze.json`：后续评价前的代码、选择和原输入哈希。
- `prediction_scores.csv` / `model_comparison.csv`：全部新模型预测评分与常数基线。
- `strategy_early.csv` / `strategy_final.csv`：A/C全部组合；正收益的事后组合不冒充提前选定方案。
- `D_factor_comparison.csv`：相同C/60秒/0跳门槛下的因子对照。
- `holding_strategy_final.csv` / `holding_pairs_final.csv`：B完整交易和固定开仓退出归因；A/C接B时统一用60秒保护，与其固定60秒单独比较。
- `daily_final.csv` / `holding_daily_final.csv`：逐日损益。
- `trades/`：逐笔原生bid/ask、开平费用/滑点、触发和成交时间、盯市回撤、报价间隔。
- `audit.json`：32次独立选定策略复演、568个政策标签、453个持仓标签检查；8项测试见日志。
- [两页报告与评分附件](../../01_研究总览/面试研究报告_ABCD/README.md)。

## 复现

代码：`05_代码/运行根目录/research_v30`；环境：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。
顺序：prepare30 → train30 early；holding30 prepare → holding30 train_early → holding30 early；evaluate30 early；冻结选择后train30 final → holding30 train_final → evaluate30 final → holding30 final → test30 → audit30 → report30。
训练锚点每秒首条，按日平衡；最长实际标签完成时间与10秒隔离均检查。盈利分类头只用于独立评分，A/C开仓直接使用净收益回归值，不重复扣费。
`finish30.py`用于本轮训练续跑；重新独立研究请另建版本，不覆盖本轮证据。
