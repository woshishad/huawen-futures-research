# v26 CatBoost方向调参

基于v21的8秒方向三分类，保留原440个因果输入、规则融合收益信号、振幅过滤和60秒退出。8组学习率/深度/正则/分箱参数，各观察250/500/1000/2000/3000轮，使用6月17/18日前推分数选模，最后评价22/23/24日。所有7日已参与研究，不称独立未见测试。

输入为当前440列历史统计因子；策略中原GRU仍读取完整60秒每条快照438因子。本轮不改为新的序列模型，不重新训练旧收益融合和振幅模型。

运行目录：`05_代码/运行根目录`，Python环境：`quant-research-wsl`。

```bash
PYTHONDONTWRITEBYTECODE=1 python research_v26/test26.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v26/run26.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v26/audit26.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v26/study26.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v26/report26.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v26/finalize26.py
```

训练支持经过哈希核对的检查点恢复。冻结后的训练/策略脚本不得修改；新诊断另写脚本。原基线需逐概率和逐交易复现。

- `common26.py`：计划、输入和严格时序划分、选模规则。
- `run26.py`：3进程各6线程训练，保存模型、定期损失及检查点预测。
- `evaluate26.py`：原策略对照、逐日/多空结果、成本压力与概率诊断。
- `audit26.py`：独立计算指标、重建预测、标签抽检及标量报价回放。
- `study26.py`：原收益候选处的方向概率、基准成交集合对照，不重新选参数。
- `report26.py`：图表和中文报告，仅读取已冻结结果。
- `finalize26.py`：交付检查和本轮清单。

[报告](../../../02_研究文档/v26/第二十六版CatBoost方向调参与轮数验证报告.md) · [结果](../../../04_实验结果/v26_CatBoost方向调参/README.md)
