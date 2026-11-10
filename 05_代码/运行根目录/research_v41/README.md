# v41 净盈利至少达到全部成本两倍

用户确认的口径：`预测净盈利 >= 2 × (当前买卖价差 + 开平手续费 + 双边滑点)`。每手SC价差1跳时已知成本220元，预测净盈利要求至少440元。原始预测及历史校准后预测都必须过门槛；机会概率与方向过滤只能增加限制。

未来标签为当前发起开仓后至决策后10秒内，是否曾出现达到门槛的有效平仓报价。复用已核验的v40多空路径最大净收益，重建两倍成本二分类标签。该空间目标不等于已经兑现的收益，所有策略均用延迟、共享盘口量与实际退出规则回放。

23种配置、三折共69个新模型包，另有树/网络等权融合。8种CPU配置涵盖CatBoost、LightGBM、XGBoost、ExtraTrees和线性；15种GPU配置涵盖多窗口GRU、TCN、LSTM、注意力与MLP。输入为当前438/515/筛选96因子，或每条快照的515因子完整历史窗口（最长120秒）。这轮复测主要历史模型族，没有遍历全部旧版参数网格或300秒样本域。

8种退出 × 0/30/120秒发单间隔 × 3种入场方式 × 24组预测，在前两折和后三日分别回放；每个模型前两折选定的代表方案再做滑点、延迟及1手上限压力测试。所有组合都保留严格两倍成本门槛，包括零交易结果。

在`05_代码/运行根目录`执行：

```bash
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v41/data41.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v41/test41.py
bash research_v41/run_all.sh
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v41/audit41.py
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v41/report41.py
```

`model_plan.json`冻结模型、标签、输入及执行代码哈希，模型与回放有检查点。代码或输入变化应新建版本，不应覆盖冻结结果。`audit41.py`与`report41.py`在训练后完成，审计保存自身代码哈希。

数据顺序：15～16日训练预测17日，15～17日预测18日，15～18日预测22～24日。早停与校准只读历史最后20%；按所有目标最晚结束时间加10秒及历史窗口120秒隔离。未知标签只从拟合/评分排除，所有预测日候选点均生成预测。七日均参与过研究，结果不代表独立未见样本或线上收益。

- `data41.py`：标签、成本与辅助目标完成时间。
- `train41.py`、`neural41.py`：CPU与GPU训练，历史校准、原始及校准后预测。
- `metrics41.py`：统一两倍成本硬门槛和机会识别评分。
- `evaluate41.py`：只在前两折挑选融合及概率阈值。
- `strategy41.py`、`execution41.py`：逐手策略和事件成交。
- `reference41.py`：独立事件队列实现；新增两倍成本止盈及移动止盈。
- `test41.py`：门槛、未知标签、退出延迟、辅助目标隔离与64组双执行器行为对照。
- `audit41.py`：模型重载预测、逐信号/逐成交门槛、费用和盘口量、所有有入场意图策略独立回放。
- `report41.py`：中文报告、完整Excel、CSV及图形。
