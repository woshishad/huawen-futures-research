# v39 十秒目标重训

使用`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，在兼容运行根目录执行：

```bash
python research_v39/test39.py
python research_v39/data39.py
python research_v39/run39.py early
python research_v39/evaluate39.py early
python research_v39/strategy39.py early
python research_v39/run39.py final
python research_v39/evaluate39.py final
python research_v39/strategy39.py final
python research_v39/audit39.py
python research_v39/report39.py
```

输入复用v38已冻结515因子。所有预测输出中的八秒目标替换为十秒，60秒空间目标保留。输出3类方向概率、6个连续回归目标、3个二分类盈利概率。模型与阈值只在June17/18选择，June22/23/24仅评价。主识别指标为选对盈利方向的命中数/固定真实机会总数，未知标签不得当作亏损。

CPU两进程各6线程与单GPU进程同时运行。树模型5种，序列10种；每种三折共45个包。复用v38序列骨架、索引器和执行定义，保存新模型、新预测、新执行引擎与核验记录，旧冻结文件不修改。与旧版同名模型是重训的十秒版本，不能将新旧准确率差称为同一个目标提升。

独立`reference39.py`重算持仓管理，最小持仓失效检查从八秒改为十秒；`test39.py`含评分固定分母/选错方向/未知标签的反例，以及50组随机双执行器回放。
