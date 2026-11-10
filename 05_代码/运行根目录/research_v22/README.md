# v22 多空空间与风险过滤

固定8秒标签及原方向/净收益信号，预测每个方向的净MFE均值、MFE的80%分位和MAE的80%分位。所有目标使用延迟入场和对手价、额外滑点及手续费；假设在快照时刻发出平仓指令，成交也经过延迟，严格限定在决策后8秒内。

目标极值是训练/诊断用的事后空间上界，不作为真实成交收益。MAE描述这批可延迟退出报价中的不利空间；不保证覆盖所有瞬时盯市风险或60秒风险。80%分位不是正期望收益，也不保证已经校准。

五个冻结对照：v21方向、v21方向+总振幅、方向+MFE均值>0、方向+MFE q80>=1净跳、后者再加MAE q80<=10净跳。复用四种原信号及8/60秒退出，18个小树模型包、80次基准回放。原完整60秒全438因子GRU输出保持复用，新模型只读同440项因果输入。

运行位置与环境：

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v22 -p 'test*.py' -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v22/run22.py
```

三进程并发、每任务5线程。每阶段结束后再推进下一阶段；18日提前保存选择，随后拟合最后一折，不按后三日结果重选模型。原七日已反复用于研发，后续结果均为 `independent_unseen=false`，不部署实盘。

本轮已完成，新增过滤全部零成交；预测误差与部分机会排序有所改善，但没有形成可交易增量。拟合后的全域诊断显示60秒政策盈利点约96%在前8秒无正净空间，短标签不能等同短期回本要求。见[报告](../../../02_研究文档/v22/第二十二版多空空间风险与期限错位研究报告.md)及[结果导航](../../../04_实验结果/v22_多空空间风险过滤/README.md)。

训练后的复现步骤如下。审计与压力脚本可并发；期限诊断、图表、人工编写报告及最终清单按依赖完成。脚本会写结果，浏览已冻结产物无需重跑。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v22/audit22.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v22/study22.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v22/diagnose22.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v22/report22.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v22/finalize22.py
```

`prepare22.py`由训练入口调用；核心5个Python文件在拟合前冻结。后加入的审计、压力、期限诊断、报告和最终核验脚本不重选策略。期限诊断需要全域结果，不能直接把v20候选子集缓存当作全域。首次诊断与图表索引异常日志均保留。

`report22.py`生成两张图及JSON/CSV汇总，报告正文与导航另行编写；`finalize22.py`须在文档和日志完成后执行，终端输出不要重定向进正在被清单哈希的日志。
