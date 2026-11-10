# v45 固定5/2划分

训练日期：2026-06-15、16、17、18、22。验证与回测：2026-06-23、24。详见项目根目录AGENTS.md及`01_研究总览/实验划分约定.md`。

从运行根目录执行：

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v45/experiment45.py
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v45/audit45.py
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v45/report45.py
```

复用v43/v44的因果特征、标签和前五天内的历史折外预测；最终方向/RV/机会模型重新拟合全部五个训练日，不复用旧最终模型作两日验证预测。稀疏模型必须达到投影梯度收敛标准。

历史预测虽然来自前推模型，内部策略阈值由三个训练日共同选择，所以内部策略回放属于训练期选参，不能当成最后验证成绩。验证报告仅含23、24日，同一模型同时覆盖两日。
