# v27方向精调与两页面试报告

本轮仅精调v21方向CatBoost。42条学习率/树深路径，每条观察500/600/700/800/900/1000轮，252组配置两折时间前推；最终只评价前日准确率与LogLoss选中的模型，并复用旧250轮及v26两个深度6对照。

当前440列因果输入和8秒标签不变，原收益融合继续包含完整60秒GRU。原0.5方向门槛、振幅分支及60秒退出不调参；所有7日已反复研究，不称独立未见测试。

运行于 `05_代码/运行根目录`，环境 `quant-research-wsl`：

```bash
PYTHONDONTWRITEBYTECODE=1 python -u research_v27/run27.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v27/audit27.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v27/report27.py
PYTHONDONTWRITEBYTECODE=1 python -u research_v27/finalize27.py
```

训练使用3个进程，每个6线程。保存全部84条早期训练路径及曲线、504条评分；早期所有检查点预测可从模型用`ntree_end`重建，不重复保存数百份快照。选中模型的完整预测另存Parquet。

报告依赖python-docx，PDF/图片核验依赖PyMuPDF。`Dockerfile.render`提供LibreOffice Writer及中文字体，只用于本地渲染，不发送文档到外部服务；最终核验在渲染后运行。

- [实验结果](../../../04_实验结果/v27_CatBoost精调与面试报告/README.md)
- [实验说明](../../../02_研究文档/v27/第二十七版CatBoost精调实验说明.md)
- [两页面试Word](../../../01_研究总览/面试研究报告/期货短周期预测与交易研究_面试报告.docx)
