# v24 可复现入口

在本运行根目录使用 `/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，每次加 `PYTHONDONTWRITEBYTECODE=1`。训练需要支持当前 GPU 的 PyTorch CUDA 环境，依赖沿用现有研究环境。

执行顺序为 `test24.py`、`prepare24.py`、`run24.py`、`audit24.py`、`study24.py`、`multiscale24.py`、`augment24.py`、`report24.py`、`finalize24.py`。`run24.py` 按前日预测冻结模型和策略后才训练最后一折。`multiscale24.py` 为独立冻结的回顾性跟进方案，`augment24.py` 为固定阈值规则融合；不能误写为原方案预先计划的比较。

完成交付后不应直接重跑覆盖冻结结果；需要新实验时建立新版本目录。旧公共代码、数据和历史权重全部只读引用。`test24.py` 单独重跑不改研究产物。

`common24.py` 保存方案与历史保护哈希；`prepare24.py` 建立标签、完整样本和亏损归因；`model24.py` 训练序列模型；`execution24.py` 实现因果离场；`audit24.py` 独立逐事件复算；`study24.py` 分解退出和新增入场；`report24.py` 生成图表和统计表。

[结果](../../../04_实验结果/v24_完整序列与因子离场/README.md) · [报告](../../../02_研究文档/v24/第二十四版完整序列与因子离场实验报告.md) · [日志](../../../06_运行日志/v24/)
