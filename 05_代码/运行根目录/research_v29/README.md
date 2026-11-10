# v29 新成本完整重放

用户题设开20平0、每次0.5跳滑点。独立 `Costs` 数据类负责现金成本，`Execution`保留原撮合与风控；滑点不取整进报价，不改旧成本源码和冻结模型。

在兼容运行根目录、`quant-research-wsl`环境运行：

```bash
PYTHONDONTWRITEBYTECODE=1 python research_v29/test29.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v29/run29.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v29/score29.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v29/audit29.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v29/report29.py
```

Word以 `quant-v27-office:local` 本地镜像离线渲染，生成逐页图片后执行 `python research_v29/finalize29.py`。文档依赖python-docx、openpyxl及PyMuPDF，已有模型加载使用原量化环境。

`run29`先评价18日并冻结退出选择，再回放后三日；`audit29`用独立事件撮合和独立单仓状态机验证全部270组合、逐笔现金成本及402个标签侧。`score29`只重建目标评价旧模型，不训练新模型。

- [当前结果](../../../04_实验结果/v29_半跳滑点开20平0/README.md)
- [新成本两页报告](../../../01_研究总览/面试研究报告_新成本/README.md)
