# v39 十秒统一标签

[完整报告](../../02_研究文档/v39/第三十九版十秒标签与盈利机会识别.md) · [Excel](十秒标签_盈利机会识别与回测.xlsx)

旧八秒方向、收益和继续价值全部在本版改成十秒并重训；原八秒版本保留。标签机会定义为固定十秒可执行净盈利，不是事后最高收益。

`selected_final.csv`为冻结阈值识别率，`recognition_final.csv`为全部阈值诊断，`recognized_point_evidence.parquet`保留命中/误报和未知标签逐点证据。`runs/`、`curves/`保存账户回测。`plan.json`、`selection.json`、`strategy_selection.json`为分阶段冻结。`pretraining_correction/`保存成功拟合前的初稿修正证据。
