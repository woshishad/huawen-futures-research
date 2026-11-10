# v23 短预测与独立长退出

预测标签维持8秒，新策略不要求8秒内回本或平仓。复用既有方向模型及完整60秒GRU，比较纯方向、相对历史活跃波动、CatBoost/GRU历史排名；原规则正净方向分支只作控制。

主政策固定60秒上限、净止盈2跳、净止损10跳；30/120秒和60秒移动止盈为敏感性。实际bid/ask加双边滑点、费用及100ms延迟。一手单仓，禁止跨会话借价。波动75%分位只用前一可用日的前推预测，不参考当前日未来标签。无新模型训练。

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v23 -p 'test*.py' -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v23/run23.py
```

五入场×四退出×两阶段共40次基准回放；主政策只在18日按冻结条件选择，之后评价后三日。全部七日反复研发，`independent_unseen=false`。

本轮已完成40次基准、60次压力及196次同入场配对。16个新增最终组合全亏，纯方向主政策12笔中10笔实际持仓超过8秒，净亏8,660元。结果不支持仅靠延长持仓或取消短期净门槛获得盈利。

[完整报告](../../../02_研究文档/v23/第二十三版短预测与独立长退出验证报告.md) · [结果导航](../../../04_实验结果/v23_短预测独立长退出/README.md)

训练后依赖的预测已经存在；本轮回测后的运行顺序如下，审计与配对压力可并发。所有脚本会写结果，浏览旧档无需重跑。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v23/audit23.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v23/study23.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v23/report23.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v23/finalize23.py
```

`common23.py`、`run23.py`、`test23.py`在基准执行前冻结；执行器沿用已冻结v20。后加审计、配对压力、报告与交付代码不重新选策略。`report23.py`生成图表和机器可读汇总，正文与导航另行编写；最后执行核验，终端输出不要重定向入被最终清单哈希的文件。
