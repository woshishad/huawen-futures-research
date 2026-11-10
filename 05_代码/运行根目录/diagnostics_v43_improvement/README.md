# v43 改进诊断

只读v43及历史报价，不修改已有模型、标签、策略和回测。诊断包括同样本期限/成本门槛、不同概率候选频率、实际成交与机会标签关系、退出归因。所有后三日分析均为事后开发诊断，不称新增独立验证。

在运行根目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python diagnostics_v43_improvement/diagnose.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python diagnostics_v43_improvement/report.py
```
