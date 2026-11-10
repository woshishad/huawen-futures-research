# v46 通道突破三组对照

G1仅通道事件；G2叠加机会与幅度筛选；G3再加入方向确认。复用v45五日拟合模型，23／24日同一冻结预测。30秒通道排除当前秒，按原始报价生成事件后映射到共同预测域。

用户追加要求的止盈止损选择包括12组净止盈／额外止损预算。先在训练池G1选择共同退出，固定后选择G2门槛，G3复用；另比较各组单独优化退出。所有选择只用训练池17／18／22日前推回放。

执行器在本目录隔离保存v44机制的改造版，接收外部通道方向，取消模型预测退出，增加逐单记录和日亏停开时取消待开单；每张一手、实际与待开仓不超过十手。数值测试、独立通道及账本审计分别实现。

在兼容运行目录使用现有环境：

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v46/test46.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v46/run46.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v46/audit46.py
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v46/report46.py
```

研究结果位于`04_实验结果/v46_通道突破三组对照`，报告位于`02_研究文档/v46`。新参数实验应另建版本，不修改验证前冻结的交易代码和配置。
