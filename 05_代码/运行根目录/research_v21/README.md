# v21 方向与波动联合过滤

新增8秒三分类方向模型与8秒峰谷振幅回归。振幅是波动空间代理，不能等同单向可兑现盈利。
保留原净收益/高分入场，四组对照为原信号、方向确认、方向+过去振幅、方向+预测振幅。
预测振幅须超过当前价差+双边滑点+手续费折合跳数，再加1跳；方向概率>0.5。
固定8秒和60秒退出，均净止盈2跳、止损10跳。所有模型/门槛按历史拟合，无随机切分。

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v21 -p 'test*.py' -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v21/run21.py
```

复用438个因果因子和原完整60秒GRU输出；仅增加过去8秒振幅/RV两列。新标签缺失只限制模型拟合与指标，不作为开仓过滤。

本轮已完成6个模型包、64次基准和96次压力回放，最后三日规则+方向60秒为3笔+560元，加预测振幅为2笔+340元。早期选择仍为空仓，波动门槛的尾部可靠性差、交易样本少且对成本敏感。见[报告](../../../02_研究文档/v21/第二十一版方向与波动联合过滤验证报告.md)及[结果导航](../../../04_实验结果/v21_方向波动联合过滤/README.md)。

训练后的运行顺序如下，所有命令在上述运行根目录执行。`audit21.py`和`study21.py`可独立并发；其余按依赖顺序执行。脚本会写结果，不要为浏览已冻结结果随意重跑。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v21/audit21.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v21/study21.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v21/diagnose21.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v21/report21.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v21/finalize21.py
```

`prepare21.py`由训练入口调用；模型及信号代码在训练前冻结。后加的审计、固定成交成本/片段诊断、报告与交付脚本只解释既有结果，不重选策略。报告正文及各级导航由本轮编写，`report21.py`生成两张图与机器可读汇总；最终冻结必须在文档及日志写完以后执行，终端输出不要重定向进正在被清单哈希的文件。

按每折两个任务、每任务5线程训练；压力池3进程。复用GPU已经完成的60秒全因子GRU分数。`models`、`predictions`、`signals`、逐笔成交、日志及SHA256清单完整保留，不覆盖v20及更早版本。
