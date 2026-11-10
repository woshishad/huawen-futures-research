# v19 稳定融合验证

复用 v16 的 CatBoost 与完整60秒GRU前推输出，使用 v18 已核验的政策净收益标签。
实验计划在 `run19.py` 首次运行、任何训练前写入结果目录 `plan.json` 并冻结输入与源码哈希。

```bash
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
PYTHONDONTWRITEBYTECODE=1 /home/pc/miniconda3/envs/quant-research-wsl/bin/python -m unittest discover -s research_v19 -p 'test*.py' -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=5 /home/pc/miniconda3/envs/quant-research-wsl/bin/python research_v19/run19.py
```

三进程、每进程至多五个数值线程；GPU基础模型输出直接复用。本轮不搜索参数或改变退出规则。
七个交易日均已研究，属于历史前推验证，不能宣称独立未见测试。

本轮已完成，不需为阅读结果重新运行训练。训练后依次为 `study19.py`（诊断与压力）、`audit19.py`（独立复核）、`report19.py`（汇总与图表）、`finalize19.py`（交付冻结）。报告正文单独保存于[v19研究文档](../../../02_研究文档/v19/第十九版稳定融合与收益一致性验证报告.md)。

`plan.json`冻结训练前源码；训练后新增的诊断/审计/报告源码在最终清单中冻结。旧v16～v18及改进诊断的399项文件与清单逐项保留。报告生成首次因NaN序列化失败，修正为JSON null后成功，首次错误日志保留；训练代码、参数和保存预测不受影响。
