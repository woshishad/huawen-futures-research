# v50 复现与口径

解释用户提出的“60%曾盈利，能否靠离场挣钱”，固定v49原始信号，仅比较建仓后规则。

Python：`/home/pc/miniconda3/envs/quant-research-wsl/bin/python`，运行时建议 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3`。

顺序：`run50.py` → `diagnose50.py` → `ideal50.py` → `report50.py`。第一次run冻结plan，在18/22训练前推信号上选定73组×2种门槛的类别赢家，再冻结23/24回放。重跑仅复现固定实验，不允许根据测试结果改参数。所有输出写入v50，历史输入通过SHA256保护。

common50政策中的take/stop/arm/back单位为CNY，经effective转换成历史执行器所需ticks；stop=None表示无价格止损，仍有期限退出。first_positive用0.01元阈值表达严格>0，在当前100元跳动及120元成本下通常首次为80元。timeout从决策时间计；先前机会统计从入场时间计，精确差异在逐笔纳秒列中保留。

run50的paired是同一候选的独立反事实退出对照，允许互相重叠，不能累加当可实现账户收益。真实账户由simulate处理占仓、撤单、冷却和日内停开。所有账户由独立执行器和逐行情账本验证；诊断截掉平仓后行情验证前缀因果性。ideal50仅训练期解释零平仓延迟，不参与选参，不是所有策略收益上限。

model预测分数描述v49原退出，换退出没有重新训练该分数；本实验隔离退出效果，不能把分数叫做每套新退出规则的校准期望。原模型5/8/10秒区间机会标签、五日训练/两日冻结口径保留。

## 恢复预测反向的完整实验

继续运行 `reverse50.py` → `audit_reverse50.py` → `report_reverse50.py`。输出在v50的“加入预测反向提前平仓”子目录。恢复历史v35的p_opposite>0.5即时或连续2秒确认规则，既有价格止损、止盈、期限继续生效。反向读取每条新方向预测，不能只传入被选作入场的点。`run50.replay`及`paired`新增可选observations和destination，原默认行为不变。旧价格对照146次训练结果复用，新增292次反向训练回放；所有选择仍仅使用训练池18/22。
