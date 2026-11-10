# v34 低学习率与增加轮数

复用 v33 已冻结的438因子、完整历史窗口、8秒方向和新成本净收益率标签、训练与评价样本。11条树模型参数路径、66个轮数配置；18个序列网络学习率/预算配置。旧v33模型作为对照。

运行位置：`/mnt/e/量化/华闻期货/05_代码/运行根目录`。环境：`quant-research-wsl`。

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python research_v34/run34.py
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python research_v34/audit34.py
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python research_v34/report34.py
PYTHONDONTWRITEBYTECODE=1 python research_v34/finalize34.py
```

先做行为测试，然后CPU三进程拟合树模型路径，GPU顺序拟合网络。17/18日分别选择方向准确率、LogLoss、净收益RMSE的家族赢家，加入原模型和预注册增轮控制，冻结后才重训22–24日模型。策略执行和筛选门槛继承v33。

完整前缀模型保存一次，各预注册轮数有独立预测和评分。模型包数量不同于参数候选数量；复用的旧基准不会记作新训练。网络40轮是上限，实际选定轮数、早停过程和重新拟合过程分别保存。

[实验方案](../../../02_研究文档/v34/低学习率增轮调参方案.md) · [实验结果](../../../02_研究文档/v34/低学习率增轮调参结果.md) · [完整Excel](../../../04_实验结果/v34_低学习率增轮调参/低学习率增轮_方向净收益与回测.xlsx)
