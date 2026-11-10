# v17 运行说明

本轮做八秒盈利机会的因子诊断，复用已有438因子和盘口执行口径。既有v16冻结文件只读。结果直接写入[分类目录](../../../04_实验结果/v17_盈利机会画像/README.md)。

在 `05_代码/运行根目录` 使用 `/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，设置 `PYTHONDONTWRITEBYTECODE=1`。以下顺序已经运行完毕，重复运行会重新生成本轮产物及清单；无需重训v16。

1. `prepare17.py`：冻结输入、前四日/后三日划分，对齐严格8秒标签。
2. `profile17.py`：两CPU进程、每进程限制4线程，分别计算多空438因子画像和发现期选择。
3. `check17.py`：16个冻结单条件与2个固定交集的机会富集及实际回测。
4. `robust17.py`：仅事件前对照和期限敏感性，不改变冻结候选与阈值。
5. `audit17.py`：独立盘口重算、匹配检查、因子统计和逐笔成交复演。
6. `report17.py`：生成报告、图表、盈利时点全部因子明细。
7. `finalize17.py`：运行5项测试，独立核验补充敏感性与导出、旧版完整性，冻结本轮清单。

只运行测试：`PYTHONDONTWRITEBYTECODE=1 python research_v17/test17.py -v`。

本轮不训练模型；GPU不参与秩统计。计划中的7个交易日都曾参与研发，`independent_unseen=false`。不得把机会窗口内的最优报价用于实际平仓或信号过滤。
