# v43：十秒内 1.5 倍成本机会与十手滚动策略

[方案](../../../02_研究文档/v43/实验方案.md) · [结果](../../../04_实验结果/v43_传统机器学习十秒三任务/README.md)

保留全部 515 因子，在一分钟内选择附加观测窗口，重新训练 11 类传统机器学习模型及两类融合。成本目标是十秒**内**双侧最大空间是否超过 1.5 倍成本，方向目标是十秒末三分类，波动目标是未来十秒整段 RV。多空实际和待成交合计最多十手，每个订单恰好一手，逐手独立退出。

从本文件上级运行根目录执行：

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=/home/pc/miniconda3/envs/quant-research-wsl/bin/python
$PY research_v43/test43.py
$PY research_v43/train43.py windows
$PY research_v43/train43.py early
$PY research_v43/backtest43.py early
$PY research_v43/train43.py final
$PY research_v43/backtest43.py final
$PY research_v43/audit43.py
$PY research_v43/report43.py
```

原始因子与报价只读复用，不覆盖历史实验。训练以任务检查点续跑，复用前验证文件哈希。最终模型训练必须在策略选择文件冻结之后，避免以最后三日反馈选择参数。重复运行会保留已有模型结果；改变模型设计应另建版本。RBF 模型使用训练期 PCA 和最多 5000 样本，其他模型用全部两秒因果样本；未来推断覆盖所有因子可计算时点。

`common43.py` 是数据和费用契约；`data43.py` 是标签与因果窗口；`models43.py` 训练、校准和融合；`execution43.py` 为逐笔多手撮合；`backtest43.py` 负责早期选择和冻结评价；`audit43.py` 直接核对报价、标签、模型和成交；`report43.py` 生成报告、图表和 Excel。
