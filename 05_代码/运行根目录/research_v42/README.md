# v42 一倍固定往返成本的净收益门槛

本次“一倍成本”按手续费20元与双边滑点100元合计120元定义，要求扣完成本后预测净收益再达到120元。当前价差已在可成交净收益内，不重复扣减。与v41“两倍含价差全部成本”独立。

`labels42.py`从v40已审计的窗口最大净收益生成新机会标签，未知仍为NaN，不复制旧首次盈利时间。`metrics42.py`的`entry_cost1`要求所选方向的原始与校准后净收益都≥120元，并同时满足独立方向模型、机会概率和预测波动率条件。

在运行根目录使用指定环境：

```bash
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v42/test42.py
# labels.parquet已存在时仅验证一致性，不重建v40。
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v42/data42.py
bash research_v42/run_all.sh
/home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v42/report42.py
```

CPU双进程与单GPU训练并行，先完成17/18日两折选择，再训练最终三日。`model_plan.json`冻结代码、输入和门槛；报告/测试脚本另记完成哈希。训练失败时检查日志，不能修改已产生模型结果的冻结配置后继续混跑。

每个有效点可开一手的0秒间隔版本与30/120秒间隔对照均保留，最多10手双向独立仓位，每日最多20次开仓。四种退出包括120元净收益止盈的动态方案，十秒预测窗口不等于全部仓位十秒强平。

报告：[实验结果说明](../../../04_实验结果/v42_一倍固定成本净收益门槛/实验结果说明.md)。这些日期曾参与研究，不是全新未见数据。
