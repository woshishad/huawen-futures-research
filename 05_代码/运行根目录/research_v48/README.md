# v48 四日训练与旧新模型融合

按用户本轮覆盖要求：15—18 日训练，22—24 日使用同一冻结模型回测。保留旧版方向与学习型收益融合；当前任务分工模型重新做四日拟合，新增逻辑回归融合，再比较五种入场方案。历史版本不改写。

在项目根目录依次运行：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /home/pc/miniconda3/envs/quant-research-wsl/bin/python 05_代码/运行根目录/research_v48/train48.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /home/pc/miniconda3/envs/quant-research-wsl/bin/python 05_代码/运行根目录/research_v48/run48.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /home/pc/miniconda3/envs/quant-research-wsl/bin/python 05_代码/运行根目录/research_v48/audit48.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /home/pc/miniconda3/envs/quant-research-wsl/bin/python 05_代码/运行根目录/research_v48/report48.py
```

|脚本|用途|
|---|---|
|common48.py|冻结范围、输入哈希、四日锚点与时间清洗|
|train48.py|六个当前模型包重训；仅17／18日前推预测校准；后三日只生成预测|
|fusion48.py|双模型同时间戳拼接、融合层时间切分、带梯度证据的正则逻辑回归|
|run48.py|19个内部候选、提前冻结五组代表、44次含压力重放|
|audit48.py|重载预测、日期检查、融合梯度复算、独立账本及信号前缀检查|
|report48.py|中文报告、15页签Excel及旧机会保留诊断|

不使用 v45 五日模型的权重；复用当前结构和历史前推模型来重建四日版本。旧上游 CatBoost／GRU 预测仍使用历史缓存，不重训网络。融合层输出自己的十秒方向与十秒区间机会，旧八秒概率仅作为特征。

全部组统一旧版单手执行：TP净200、SL净1000、60秒上限；固定费用120元、bid/ask报价、基准100ms。每边一跳及500ms都完整重放。预先选定候选不能根据后三日结果重新排序后当作选模成功。

[研究报告](../../../02_研究文档/v48/四日训练旧新模型融合回测报告.md) · [结果入口](../../../04_实验结果/v48_四日训练旧新模型融合/README.md)
