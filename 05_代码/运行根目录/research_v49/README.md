# v49 复现

Python：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，建议设 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3`，小GRU使用可用CUDA。

顺序：`labels49.py`；`models49.py` 与 `neural49.py` 生成各折；`run49.py` 完成训练选择、冻结、政策匹配重训和最终回放；`funnel49.py`、`broad49.py` 做训练诊断；`paths49.py` 重建完整路径图册；`audit49.py`；`report49.py`。

最终模型缓存只作复用，不应删去冻结记录后根据后两日重选参数。初始草稿的四日划分已被用户本轮五日约定覆盖，新文件保留历史草稿。`run49.py` 选择仅使用22日，额外宽池研究发生在主实验之后、只用于训练诊断；不提升或替换冻结策略。

路径文件使用当前可执行bid/ask清算净值，未知轨迹截尾，5/8/10/30/60/120秒取当时最近且不超过2秒的已知报价。图从成交时计时，政策超时从决策时计时。纳秒时间以int64保存，Excel转字符串。非重叠字段指决策间隔至少120秒，不代表统计独立。

报告路径补充：`stack49.augmented(policy,'2026-06-18')` 产生仅在17日折外训练的融合；将18与22日拼接后调用 `paths49.study`；宽池用 `broad49.broader` 生成。所有这些支持分析仍限训练池，不产生新测试策略。

旧执行器通过函数调用复用，不运行任何历史脚本的main，不修改历史模型与结果。所有回放均通过独立执行器和逐行情现金/浮动净值核验。
