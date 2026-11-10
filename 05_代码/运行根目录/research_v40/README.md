# v40 十秒内盈利机会标签

预测目标改为在当前发起的一次开仓后、决策时点后10秒以内，是否曾有正净收益报价。主任务是多头、空头、任一方向三个二分类，多空可以同时为1；同时训练第10秒方向、窗口最大净收益率、未来一分钟振幅/波动率、已有仓位继续持有十秒价值等辅助任务。

在`05_代码/运行根目录`运行：

```bash
/home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v40 -p 'test*.py' -v
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v40/report40.py
```

当前标签、早期筛选和策略冻结文件均已存在；不要重新运行`data40.py`或覆盖早期选择。上面第二条只核对已有产物并生成完成报告。结果见[最终实验报告](../../../04_实验结果/v40_十秒内盈利机会标签/最终实验报告.md)。

完整执行链为`run40.py early` → `evaluate40.py early` → `strategy40.py early` → `run40.py final` → `evaluate40.py final` → `strategy40.py final` → `report40.py`。训练检查点按哈希复用；改变标签、参数或模型设计应使用新的实验目录，不能覆盖冻结结果。`run40.py`并行运行CPU树模型和CUDA序列模型，写日志与资源记录；当前完成的训练是直接启动两个工作脚本，没有完整资源采样日志。

- `labels40.py`：纯标签实现；输入价格以跳计，收益以元/手计。只计算到决策后10秒，100ms开仓延迟、手续费20元、开平各半跳，往返固定120元及报价内含价差。
- `data40.py`：在全部七日重建、与v38独立路径统计逐值对账、用原始报价抽样核对首次盈利时间，并输出旧新同分母对照。
- `common40.py`：`load()`返回metadata、labels、full_metadata、原515因子矩阵；用`meta.factor_row`映射因子，`BINARY`仅包含新机会标签。`split()`沿用三折日期、因果2秒锚点及时间隔离，适用于下一轮训练。
- `test40.py`：短暂盈利、手续费、双向机会、边界、延迟、量不足、缺失、跨时段、时间戳精度等行为测试。
- `test_pipeline40.py`：冻结评分筛选、缺失评分报错、双向逐手成本/容量/延迟的回归测试。
- `train40.py` / `neural40.py`：5种树模型与10种GPU序列模型，过去校准集早停和概率校准。
- `evaluate40.py` / `metrics40.py`：机会、选对方向、净收益及波动率门槛评分；最终只应用早期选择。
- `strategy40.py` / `execution40.py`：最多10手双向独立仓位、共享报价量、逐手成本、延迟及动态退出。
- `report40.py`：核对所有训练检查点、24组逐笔账单及冻结选择，输出方向/时机分解和完整报告。

```python
# 在运行根目录执行；训练代码应读取此接口，不复用v39的旧标签名字。
import sys
sys.path.insert(0, 'research_v40')
from common40 import BINARY, load, split
meta, labels, full, factors = load()
fit, calibration, prediction, boundary = split(meta, labels, 'final')
target = BINARY[0]
train_rows = fit[labels[target].iloc[fit].notna().to_numpy()]
x = factors[meta.factor_row.iloc[train_rows].to_numpy()]
y = labels[target].iloc[train_rows].to_numpy()
# 预测使用prediction中的所有候选行，不用未来标签是否可得来筛选。
```

`last_ns`包括完整10秒及见证报价；最大收益、首次盈利和有效性等字段只用于目标/诊断，不能喂入特征。未知标签保持NaN。已确认不能成交的开仓计0；已成交但无任何可平仓量计未知。任一侧未知时`either`也保守计未知，统计分母明确列出。

这里的机会指未来存在的可平仓报价空间，没有对事后最佳平仓时刻施加指令延迟；实际策略按当时可见报价触发、延迟成交后评价。v40模型重训及回测已完成；v39历史模型仍对应固定时点目标。原始`plan.json`和`audit.json`仅描述标签阶段，模型采用单独的`model_plan.json`，完成核验采用`completion_audit.json`。
