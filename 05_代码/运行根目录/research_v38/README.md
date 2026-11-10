# v38 多任务、多窗口与滚动持仓

在运行根目录使用 `/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。旧版代码和冻结产物不覆盖。

```bash
python research_v38/data38.py
python research_v38/test38.py
python research_v38/run38.py early
python research_v38/evaluate38.py early
python research_v38/ablation38.py freeze
python research_v38/run38.py final
python research_v38/evaluate38.py final
python research_v38/ablation38.py early
python research_v38/ablation38.py final
python research_v38/audit38.py
python research_v38/report38.py
```

第一次准备数据前冻结研究定义和模型代码。早期预测选择完成后冻结执行代码与全部策略参数；最后冻结最终候选。补充退出消融只依赖早期结果，必须在读取最终指标与收益之前冻结。

CPU训练使用两个工作进程，每个六线程，GPU同时训练完整因子快照序列。GPU先对唯一快照投影再索引历史窗口，保留全部快照。每个任务独立标签掩码，早停与校准严格使用更早日期。八秒方向和八秒净收益率保持独立输出；一分钟振幅/RV以及持仓增量价值另行预测。

正式策略是否交易取决于早期门槛。只方向或省略正净收益门槛的对照都属于诊断，不得把事后收益较好的一项追认为正式选择。每天10至20笔指已成交开仓手数，非未来最优机会排名。

独立`reference38.py`用事件堆与预测前缀重算，核对共享盘口量、十手总额、每日预算、间隔、反向和预测未兑现退出。`audit38.py`另重建账本净值和成本。树模型每包抽样64个预测点；GPU模型采用原始TF32精度与批次形状全量重算，避免改变计算模式造成数值差异。
