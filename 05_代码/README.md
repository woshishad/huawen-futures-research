# 代码与运行说明

当前 [research_v53](运行根目录/research_v53/README.md)：取消固定持仓时间，逐条新预测更新连续反向和持仓状态；实际与待开仓最多10手，每张一手；独立账户回放、账本、容量和前缀审计。沿用v49五日冻结模型，参数仅训练池选定。以下为历史版本。

v52 目前只有期限/容量实验代码草稿，缺少 `audit52.py`、`report52.py` 和归档结果；运行状态见[资料说明](../02_研究文档/v52/十手持仓期限实验资料状态.md)，不能作为已完成回测引用。

本轮最新 [research_v48](运行根目录/research_v48/README.md)：按新要求四日训练、三日回测；六个基础包重训、旧新预测逻辑回归融合、五组策略及44次回放、日期与收敛审计。此前五／二版本保持历史原样。

最新 [research_v47](运行根目录/research_v47/README.md)：复用v45冻结模型，增加`hard`／`vote3`规则确认、历史60秒止盈止损、54份回放和独立账本审计。旧代码保留。

[research_v46](运行根目录/research_v46/README.md)：30秒因果通道、三组预测筛选对照、训练池止盈止损选参、66份回放、独立通道与账本审计。

<!-- v43-current -->
本轮 v43 已完成：515 因子、5 秒附加窗口、十秒内 1.5 倍成本双侧机会、33 个基础模型包及融合、多空与待成交合计最多十手，每笔委托一手。没有候选通过早期准入条件，正式研究结论为空仓。提前选定诊断候选后三日 3 手、净损益 -860 元。

[查看 v43 完整交付](运行根目录/research_v43/README.md)
<!-- /v43-current -->

<!-- v39-current -->
最新：[research_v39](运行根目录/research_v39/README.md)，十秒方向、双侧净收益、双侧继续价值与三头盈利概率；45模型包、冻结阈值、真实回放及独立核验完成。
<!-- /v39-current -->

最新 [research_v38](运行根目录/research_v38/README.md)扩展515因子，使用八档完整窗口与多任务预测，CPU并行加GPU训练CatBoost/LightGBM/GRU/TCN，早期选择融合及任务路由；45模型包、663回放、独立复演和Excel已完成。保持八秒预测、60/120秒管理，新增持仓增量价值和每日20笔上限；正式策略仍为空仓。

此前 [research_v37](运行根目录/research_v37/README.md)训练60/120秒政策净收益和盈利分类，比较438/64因子、时间校准、三种盈亏结构及十手双向执行。12次新拟合、506回放、独立复演、成本压力及完整账本已完成。

最新 [research_v36](运行根目录/research_v36/README.md)允许每个合格预测点加一手、多空合计十手、双向持仓、每手独立成本和风控；比较反向全平/最新一手，统一共享盘口量，完成1,898次回放、候选独立复演及报告。

此前 [research_v35](运行根目录/research_v35/)复用v34冻结预测，改为8秒方向只负责入场、持仓后滚动预测退出，并按新成本比较固定8秒、60/120秒、止盈止损、反向确认和移动止盈；[research_v34](运行根目录/research_v34/README.md)在v33相同因子、标签和样本上调低学习率、增加轮数。

此前 [research_v33](运行根目录/research_v33/README.md)恢复438项因子，在0/30/60/120秒完整历史窗口上按特征工程→8秒方向/净收益率标签→前推训练→固定8秒策略回测顺序重建实验。

历史 [research_v32](运行根目录/research_v32/README.md)按特征工程、5至10秒方向/净收益标签、前推训练、匹配期限策略回测顺序重建实验。

此前 [research_v31](运行根目录/research_v31/README.md)逐版复查全部核心方向：新成本因子与标签、基础树/历史树/完整序列网络重训、规则与历史预测回放、原v29/v30精确复演、独立核验、报告及Excel。

此前 [research_v30](运行根目录/research_v30/)研究ABCD新成本训练与持仓价值；[research_v29](运行根目录/research_v29/README.md)以独立现金成本层实现开20平0、每次半跳滑点，复用原预测并完整重放。

此前 [research_v27](运行根目录/research_v27/README.md)负责252组精调与两页Word；[research_v28](运行根目录/research_v28/README.md)负责旧成本预测平仓、独立事件复演和全部评分Excel。
此前 [research_v26](运行根目录/research_v26/README.md)：v21方向CatBoost的250至3000轮、学习率/深度/正则调参，两折前推选模，原规则融合策略配对；[报告](../02_研究文档/v26/第二十六版CatBoost方向调参与轮数验证报告.md)。前轮[research_v25](运行根目录/research_v25/README.md)保留完整120/300秒LSTM与双侧净收益目标。

## 为什么有运行根目录

历轮代码以 `Path(__file__).resolve().parents[1]` 找项目根目录，彼此引用旧目录名，冻结清单也记录旧相对路径。为保留代码字节与审计依据，源代码整体置于 `运行根目录/`，数据、结果、报告、日志通过这里的相对软链接访问。大文件的唯一实体仍在分类目录中。

旧报告中的项目根目录现在应理解为：

```bash
conda activate quant-research-wsl
cd '/mnt/e/量化/华闻期货/05_代码/运行根目录'
```

代码使用的 `output_v15` 实际指向 `04_实验结果/v15`，`sc(1)` 指向 `03_数据/原始行情/sc(1)`。不要删除兼容软链接，也不要只搬走一个版本，否则跨版本输入与冻结清单会失效。

## 代码职责

|位置|用途|
|---|---|
|[research_v37](运行根目录/research_v37/README.md)|经济标签、拟合与历史校准、正净收益入场、风控结构、压力、模型/标签/成交核验及报告|
|[research_v36](运行根目录/research_v36/README.md)|十手双向逐点加仓、逐手风控、全平逐手配对、独立执行器、Excel账本与报告|
|[research_v35](运行根目录/research_v35/)|单手动态退出历史对照，固定原入场逐笔比较|
|[research_v34](运行根目录/research_v34/README.md)|最新低学习率增轮：76新模型包、936次回测、原版配对及独立审计|
|[research_v33](运行根目录/research_v33/README.md)|438因子多窗口八秒目标：24个模型包、288次回测、独立审计与报告|
|[research_v32](运行根目录/research_v32/README.md)|短周期实验：110特征、六期限涨跌/净收益标签、90模型包、独立事件复演|
|[research_v31](运行根目录/research_v31/README.md)|逐版复查、180个模型配置折、规则/历史预测回放、独立审计与全部结果报告|
|[research_v23](运行根目录/research_v23/README.md)|独立长退出：取消短期回本门槛、方向/相对波动/排名入场、持仓窗口配对与成本压力|
|[research_v22](运行根目录/research_v22/README.md)|多空空间/风险预测：延迟成交标签、均值及分位树、门槛瓶颈和短长窗口诊断|
|[research_v21](运行根目录/research_v21/README.md)|方向与波动联合过滤：8秒方向/振幅树、原模型信号配对、8/60秒退出、尾部与成本诊断|
|[research_v20](运行根目录/research_v20/README.md)|短标签长持仓：冻结8秒模型，延长退出、历史排名入场、同入场分解与成本压力|
|[research_v19](运行根目录/research_v19/README.md)|稳定融合实验：精简输入、原始分数、时间分离校准、收益一致性与规则消融|
|[diagnostics_v18_improvement](运行根目录/diagnostics_v18_improvement/diagnose.py)|冻结模型的分数漂移、系数贡献、标签期限及尾部校准诊断，不训练模型|
|[research_v18](运行根目录/research_v18/README.md)|规则与原模型分数融合、时间前推、退出政策对照与逐笔核验|
|[research_v17](运行根目录/research_v17/README.md)|八秒盈利点与438因子画像、对照敏感性、18规则及独立核验|
|[research_v16](运行根目录/research_v16/)|密集采样、完整全因子GRU、诊断、审计及报告，结果直接归档v16|
|[research_v15](运行根目录/research_v15/)|完整 438 因子历史窗口、四树模型、回测与审计历史对照|
|[research_v14](运行根目录/research_v14/)|原始字段历史窗口、复用树模型实现|
|[research_v13](运行根目录/research_v13/)|图像启发的因果因子、事件规则|
|[research_v12](运行根目录/research_v12/)|结构诊断、权重与校准实验|
|[research_v11](运行根目录/research_v11/)|预测分解、路径执行、短历史补充、深度组合|
|`research_v6`～`research_v10`|历史净收益、模型、策略与成本实验|
|[src](运行根目录/src/)|早期管线、质量检查、因子、绘图|
|[tests](运行根目录/tests/)|早期单元测试；新版本另有本目录测试|
|[diagnostics_v10](运行根目录/diagnostics_v10/)|八秒事后盈利机会与漏判诊断|
|[strategy_v1](运行根目录/strategy_v1/)|早期预测转策略及费用修正|
|[benchmark_v6.py](运行根目录/benchmark_v6.py)|第六版持有/空仓基准的原始实现|
|[requirements.txt](运行根目录/requirements.txt)|原依赖记录，保持原文，非本次重建的环境锁文件|

已有 Conda Python：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`。

v23已完成40次基准、60次压力和196次同入场配对。入口 `research_v23/run23.py`；独立核验 `audit23.py`、归因与压力 `study23.py`、汇总图表 `report23.py`、交付冻结 `finalize23.py`。3进程并行回放，无新模型训练；7项测试验证取消短期回本及8秒平仓约束。

v22已完成18个模型包、80次基准及120次压力回放。入口 `research_v22/run22.py`；独立审计 `audit22.py`、压力及成交诊断 `study22.py`、门槛/期限诊断 `diagnose22.py`、图表汇总 `report22.py`、最终核验 `finalize22.py`。3个CPU任务并行、每任务5线程；未来标签完整性和填单结果不用于过滤实际信号。

v21已完成6个模型包、64次基准和96次压力回放。入口 `research_v21/run21.py`；独立审计 `audit21.py`、压力诊断 `study21.py`、固定成本与片段核对 `diagnose21.py`、图表汇总 `report21.py`、交付冻结 `finalize21.py`。每折两个模型任务并发、各5线程，复用已有完整60秒GRU输出。

v20已完成120次基准回放和180次压力重撮合，不训练新模型。入口 `research_v20/run20.py`；独立审计 `audit20.py`、配对压力 `study20.py`、图表汇总 `report20.py`、交付冻结 `finalize20.py`。

v19已完成8个模型折。入口为 `research_v19/run19.py`，诊断、审计与报告为 `study19.py`、`audit19.py`、`report19.py`，归档为 `finalize19.py`。三CPU进程复用原完整60秒GRU预测，结果不覆盖旧版。

v18已完成12个融合模型折，运行顺序为 `run18.py`、`study18.py`、`audit18.py`、`report18.py`、`finalize18.py`，见[本轮说明](运行根目录/research_v18/README.md)。复用原GRU预测，不重复训练GPU网络；基模型历史输入仍为完整60秒438因子。

v17不训练新模型，依次执行 `prepare17.py`、`profile17.py`、`check17.py`、`robust17.py`、`audit17.py`、`report17.py`、`finalize17.py`，完整步骤见[本轮说明](运行根目录/research_v17/README.md)。本轮已完成，无需为查看结果重新运行。

v16 已完成 12 折训练。入口为 `research_v16/run16.py`；诊断、审计、报告依次为 `study16.py`、`audit16.py`、`report16.py`。新单元测试用 `PYTHONDONTWRITEBYTECODE=1 python research_v16/test16.py`。旧冻结结果未改写；v16 的重复运行核对计划和检查点后复用已完成模型。

## 只测试，不训练

在上述运行目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python research_v15/test15.py
PYTHONDONTWRITEBYTECODE=1 python research_v14/test14.py
PYTHONDONTWRITEBYTECODE=1 python research_v13/test13.py
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s research_v12 -p 'test*.py'
PYTHONDONTWRITEBYTECODE=1 python research_v11/test11.py
```

这五组共 48 项现有测试，覆盖完整历史取值、未来扰动隔离、窗口缺行、容量拒绝与多空延迟成交等。禁写字节码可以避免改动被迁移清单保存的原 `__pycache__` 文件。

训练入口仍是 `research_v15/run15.py`，但本次整理没有调用。报告、审计、finalize 脚本通常会写回旧产物，不应为检查路径而随意重跑。需要后续研究时另建版本，保留当前冻结结果。

## 路径兼容的边界

旧相对脚本路径在新运行目录中可用；旧文中写死的 `cd '/mnt/e/量化/华闻期货'` 必须改成上面的目录。`.vscode` 保留在项目根部，未改用户编辑器设置。归档中的运行根目录 README 指向旧入口原文，只供存证；日常请读项目最外层的新 README。

兼容方案依赖 WSL/Linux 符号链接。跨机器复制或压缩时应保留整个项目的相对路径和链接，不要把运行目录里的链接展开成重复的几十 GB 文件。Windows 原生工具不一定识别 WSL 链接，优先从 WSL/VS Code 打开。
