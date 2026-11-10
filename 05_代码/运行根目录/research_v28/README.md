# v28 持仓期间滚动预测退出

复用v27原250轮与两种前日选优方向模型，比较6种退出：60/120秒固定止盈止损、即时反向、反向持续2秒、120秒移动止盈和移动止盈加反向确认。

在兼容运行目录使用 `quant-research-wsl` 环境：

```bash
PYTHONDONTWRITEBYTECODE=1 python research_v28/test28.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v28/run28.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v28/audit28.py
PYTHONDONTWRITEBYTECODE=1 python research_v27/study27.py
PYTHONDONTWRITEBYTECODE=1 python research_v27/report27.py
PYTHONDONTWRITEBYTECODE=1 python research_v28/report28.py
```

报告渲染沿用 `research_v27/Dockerfile.render` 的本地LibreOffice镜像。全部预测评分Excel使用openpyxl，Word使用python-docx，PDF检查使用PyMuPDF。渲染后运行 `research_v27/finalize27.py` 和 `research_v28/finalize28.py`。

首次固定入场汇总因CSV小数读回差异停止；`implementation_correction.json`记录纯断言容差修正，冻结交易规则未变，最初代码另存 `*_initial.py`。原训练/回放日志保留失败及此前已完成的全策略结果；继续完成的配对和独立审计见对应文件。

- [完整研究说明](../../../02_研究文档/v28/第二十八版持仓滚动预测退出研究.md)
- [结果索引](../../../04_实验结果/v28_持仓滚动方向退出/README.md)
- [两页面试报告](../../../01_研究总览/面试研究报告/README.md)
