# v47 规则确认模型改进

v47 复用 v45 的冻结 `M1_routed`，在方向和机会概率之后加入 `hard`、`vote3` 两种因果规则确认，并比较成本匹配退出和历史 60 秒止盈止损结构。规则因子来自当前行的 `features_5s.npy`；零值按中性处理，不计入投票。

在运行目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v47/test47.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v47/run47.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v47/audit47.py
```

报告位于 `02_研究文档/v47/规则确认模型改进报告.md`，结果位于 `04_实验结果/v47_规则确认模型改进`。`run47.py` 只在前五天内部前推结果上选参数；23、24 日使用同一个冻结 v45 模型。正式策略只有在内部三日盈利且两个压力场景均通过时才会离开 `cash`。
