# v25 运行说明

使用本机环境 `/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，运行前加 `PYTHONDONTWRITEBYTECODE=1`。当前运行位置为本文件父目录的上一层，即 `05_代码/运行根目录`。

实验顺序：`test25.py` → `prepare25.py` → `run25.py` → `audit25.py` → `study25.py` → `report25.py` → `finalize25.py`。GPU训练需PyTorch CUDA及支持当前显卡的环境；共享数据、因子和费用模块保持只读。

`common25.py`冻结方案并定义完整300秒窗口；`prepare25.py`生成明确退出政策下的净收益标签；`model25.py`实现LSTM/GRU多任务预测；`run25.py`仅用前日选择模型及门槛。`audit25.py`用独立引擎复算成交及标签，`study25.py`完成收益尾部、同域模型和长历史依赖诊断。

已归档结果不应覆盖重跑；新设定请用新版本目录。单独运行 `test25.py` 不改研究产物。

[结果入口](../../../04_实验结果/v25_长历史LSTM净收益/README.md) · [报告](../../../02_研究文档/v25/第二十五版长历史LSTM与净收益预测报告.md) · [日志](../../../06_运行日志/v25/)
