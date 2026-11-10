# v18 运行说明

本轮复用v16的CatBoost与完整60秒GRU时间前推预测，接入v17启发的状态规则和当前盘口响应。全部结果已归档到[结果入口](../../../04_实验结果/v18_规则模型融合/README.md)，旧版不重写。

在 `05_代码/运行根目录` 使用现有 `quant-research-wsl` 环境：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python research_v18/run18.py
PYTHONDONTWRITEBYTECODE=1 python research_v18/study18.py
PYTHONDONTWRITEBYTECODE=1 python research_v18/audit18.py
PYTHONDONTWRITEBYTECODE=1 python research_v18/report18.py
PYTHONDONTWRITEBYTECODE=1 python research_v18/finalize18.py
```

`run18.py`先准备输入，再完成18日早期评价、冻结选择，最后拟合并评价22～24日。已完成模型按计划和文件哈希复用。三个进程、每任务最多5线程；本轮复用GPU训练的GRU预测，不重训GPU网络。

逻辑回归的L-BFGS在此环境发生段错误后改为liblinear，原计划及修订均保留。不要删除 `runtime_amendment.json`。最后三日只用于报告，不自动成为下一轮选参依据。

仅运行测试：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s research_v18 -p 'test*.py' -v
```

8项测试覆盖多空独立规则、未来行隔离、标签白名单、时间边界、时间块权重及止盈后延迟成交。`audit18.py`另做原始报价标签和逐笔策略复演。
