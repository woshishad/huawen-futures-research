# v44 历史前推改进实验

结果：`04_实验结果/v44_多期限标签与成本匹配改进`。报告：`02_研究文档/v44`。使用Python环境 `/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，从本目录的上一级运行。

`data44.py`建标签，`train44.py early/features/final`分阶段训练；`backtest44.py S1/L1/L2/F1/M1 early/final`逐阶段回放；`ensemble44.py`构建小组合；`matched44.py`固定规则的因子对照；`audit44.py`独立核验；`report44.py`生成Excel、Markdown、图表。

`run44.py`是初次顺序执行器。用户要求继续未收敛稀疏模型后，使用`finish44.py`完成修订分支、回测与交付。结果目录保存初次与修订冻结记录；不要直接重写旧冻结文件。模型与回放有检查点，正式报告只引用结果目录中的当前模型，superseded目录只保留调试/未收敛历史。

稀疏模型先尝试SAGA追加迭代，最终使用`sparse44.py`的等价弹性惩罚多分类逻辑回归约束求解，继承旧模型系数继续优化；只有投影梯度≤1e-5才写检查点。其结果用独立SAGA小数据解核对。行为测试20项。所有日期曾被研究，不能把本轮历史前推称为新增未见数据测试。
