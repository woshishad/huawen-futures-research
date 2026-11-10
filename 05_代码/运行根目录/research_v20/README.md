# v20 短标签与长持仓

模型仍预测8秒原政策结果，复用冻结输出；只研究策略持有期限和退出规则。
5个期限为8、15、30、60、120秒，净止盈2跳/止损10跳；另加60秒移动止盈，浮盈4跳激活、从已观察峰值回撤3跳退出，止损仍10跳。

原始正净入场与历史99分位排名入场分开报告。排名门槛不表示长周期净期望为正，不读取当天完整分布。

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v20 -p 'test*.py' -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v20/run20.py
```

6种退出政策并行解析。每个候选时点仅由当前分数和过去门槛选出，长周期结果不回流模型训练。所有已研究日期仍非独立未见验证。

本轮已完成。后续步骤为 `audit20.py`（独立标量复演）、`study20.py`（同入场分解、动态压力和固定成交时刻成本冲击）、`report20.py`（图表与汇总）、`finalize20.py`（归档校验）。阅读[报告](../../../02_研究文档/v20/第二十版短标签与长持仓验证报告.md)不需要重新回测。

`execution20.py`在整数跳动网格上计算峰值回撤，止盈止损触发后仍另加延迟；缺失退出阻止后续交易。普通与移动止盈均在已知交易时段结束前发出退出指令。计划冻结训练/执行来源，训练后增加的审计及报告代码由最终清单冻结。
