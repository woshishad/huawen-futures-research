"""Readable exit findings and an indexed workbook of historical prediction scores."""
from common28 import *
import re
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill,Alignment

DELIVERY=WORKSPACE/'01_研究总览/面试研究报告'
NAMES={'fixed60':'原60秒止盈止损','reverse60':'60秒＋即时反向平仓','fixed120':'120秒止盈止损',
       'confirm120':'120秒＋反向持续2秒','trail120':'120秒移动止盈','follow120':'移动止盈＋反向持续2秒'}


def diagnostics():
    books=joblib.load(ROOT/OLD['books_path']);records=[];paths=[]
    for mid in models():
        obs=forecast(mid,'final')
        trades=pd.read_csv(OUT/'trades'/f'{mid}_fixed60_final_base.csv')
        for r in trades.itertuples(index=False):
            g=obs[(obs.session_id==r.session_id)&(obs.ts_ns>r.entry_ns)&(obs.ts_ns<r.trigger_ns)].copy()
            qt,bid,ask,_,_=book_arrays(books[r.session_id]);start=None;last=None;longest=0.;hits=0
            for p in g.itertuples(index=False):
                t=int(p.ts_ns);i=int(np.searchsorted(qt,t,side='right')-1)
                fresh=i>=0 and t-int(qt[i])<=1_000_000_000
                opposite=float(p.p_up if r.direction==-1 else p.p_down)
                if not fresh or last is None or t-last>1_000_000_000:start=None
                if fresh and opposite>.5:
                    hits+=1
                    if start is None:start=t
                    longest=max(longest,(t-start)/1e9)
                else:start=None
                last=t if fresh else None
                mark=(bid[i]-EX.slip_ticks if r.direction==1 else ask[i]+EX.slip_ticks)*TICK
                net=r.direction*(mark-r.entry_price)/TICK*TICK_VALUE-r.fee_cny
                paths.append(dict(model=mid,decision_ns=r.decision_ns,observation_ns=t,seconds_since_entry=(t-r.entry_ns)/1e9,
                    p_down=p.p_down,p_flat=p.p_flat,p_up=p.p_up,opposite_probability=opposite,
                    quote_fresh=fresh,executable_mtm_before_exit_delay=net))
            records.append(dict(model=mid,decision_ns=r.decision_ns,observations=len(g),reverse_observations=hits,
                longest_reverse_seconds=longest,holding_seconds=r.holding_seconds,original_net=r.net_cny))
    csv(OUT/'持仓预测覆盖诊断.csv',pd.DataFrame(records));csv(OUT/'持仓期间预测与净值.csv',pd.DataFrame(paths))


def workbook():
    root=WORKSPACE/'04_实验结果'
    pattern=re.compile(r'预测指标|预测得分|模型.*得分|多空净收益预测得分|预测模型比较|模型比较|冻结.*预测比较|'
        r'^预测结果\.csv$|^前推比较\.csv$|^搜索比较\.csv$|^前推选型对照\.csv$|组合验证排行榜|全部模型参数搜索|'
        r'^early_scores\.csv$|^direction_scores.*\.csv$|^parameter_ranking\.csv$')
    initial=root/'v01/metrics.json'
    sources=[(initial,pd.DataFrame([dict(phase=phase,**values) for phase,values in read(initial)['classification'].items()]))]
    for p in sorted(root.rglob('*.csv')):
        if any(x in p.parts for x in ['curves','trades','predictions','signals','models']):continue
        if p.stat().st_size>5_000_000 or not pattern.search(p.name):continue
        frame=pd.read_csv(p)
        if len(frame):sources.append((p,frame))
    records=[];target=DELIVERY/'全部实验模型评分与选择.xlsx'
    selection_sources=sorted(set(root.rglob('*selection.json')))
    selection_rows=[]
    def flatten(value,prefix,source):
        if isinstance(value,dict):
            for key,item in value.items():flatten(item,f'{prefix}.{key}' if prefix else key,source)
        elif isinstance(value,list):
            for i,item in enumerate(value):flatten(item,f'{prefix}[{i}]',source)
        else:selection_rows.append(dict(来源=str(source.relative_to(WORKSPACE)),字段=prefix,保存值=value))
    for path in selection_sources:flatten(read(path),'',path)
    with pd.ExcelWriter(target,engine='openpyxl') as writer:
        pd.DataFrame([
            ['主报告','期货短周期预测与交易研究_面试报告.docx，仅两页'],
            ['评分含义','准确率越高越好；LogLoss、MAE、RMSE越低越好；AP衡量稀有事件排序，不是交易胜率。'],
            ['跨版本比较','不同标签、样本域、费用和任务不可混为总分排名；每张原表保留原列和来源。'],
            ['历史边界','v01至v05包含过时费用或执行假设，仅保留研究轨迹；不得采用其收益作当前盈利证据。'],
            ['正式结论','七日均参与过研发，没有独立未见样本；保留历史盈利对照，正式研究决定为空仓。'],
            ['选择方式','v27用6月17/18两折选方向模型；v28用18日比较退出。之后才回放22/23/24。'],
            ['重复结果','同一交易被不同模型或退出政策重复复现，不能累加为独立盈利。'],
            ['附件范围','逐张收录历轮保存的预测评分/选型汇总表；未新增模型的版本保留相应策略说明。'],
        ],columns=['项目','说明']).to_excel(writer,sheet_name='阅读说明',index=False)
        pd.read_csv(V27/'模型组件与评分.csv').to_excel(writer,sheet_name='盈利组合全部预测组件',index=False)
        pd.read_csv(V27/'selected_models.csv').to_excel(writer,sheet_name='本轮方向选择',index=False)
        pd.DataFrame(selection_rows).to_excel(writer,sheet_name='各轮冻结选择与参数',index=False)
        pd.read_csv(OUT/'strategy_results_final.csv').to_excel(writer,sheet_name='平仓探索与成本压力',index=False)
        pd.read_csv(OUT/'paired/summary.csv').to_excel(writer,sheet_name='固定开仓配对',index=False)
        for i,(p,frame) in enumerate(sources,1):
            version=p.relative_to(root).parts[0];sheet=f'{i:02d}_{version.split("_")[0]}_{p.stem}'[:31]
            frame.to_excel(writer,sheet_name=sheet,index=False)
            records.append(dict(工作表=sheet,实验版本=version,评分行数=len(frame),
                原表=str(p.relative_to(WORKSPACE)),SHA256=digest(p),
                口径='旧成本或执行假设，仅历史参考' if version[:3] in ['v01','v02','v03','v04','v05'] else '见原表任务、样本域及阶段列；非独立未见测试'))
        pd.DataFrame(records).to_excel(writer,sheet_name='历史评分索引',index=False)
    wb=load_workbook(target)
    wb._sheets.insert(1,wb._sheets.pop(wb.sheetnames.index('历史评分索引')))
    for ws in wb:
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='19574B')
        for col in ws.columns:
            letter=col[0].column_letter
            width=max(len(str(c.value or '')) for c in list(col)[:120])
            ws.column_dimensions[letter].width=min(65,max(14,width+2))
        if ws.title=='阅读说明':
            ws.column_dimensions['B'].width=95
            for row in ws.iter_rows(min_row=2):
                row[1].alignment=Alignment(wrap_text=True,vertical='top');ws.row_dimensions[row[0].row].height=32
    index=wb['历史评分索引']
    for row in index.iter_rows(min_row=2):
        row[0].hyperlink=f"#'{row[0].value}'!A1";row[0].style='Hyperlink'
    wb.save(target)
    csv(OUT/'全部实验评分来源索引.csv',pd.DataFrame(records))
    check=load_workbook(target,read_only=True,data_only=True)
    for r in records:assert check[r['工作表']].max_row==r['评分行数']+1
    result=dict(file=str(target.relative_to(WORKSPACE)),source_tables=len(records),source_rows=sum(r['评分行数'] for r in records),
                selection_files=len(selection_sources),selection_fields=len(selection_rows),
                sheets=len(check.sheetnames),sources={str(p.relative_to(WORKSPACE)):digest(p) for p in [*[p for p,_ in sources],*selection_sources]})
    check.close();dump(OUT/'评分附件核验.json',result)


def main():
    diagnostics();workbook()
    results=pd.read_csv(OUT/'strategy_results_final.csv');base=results[results.stress.eq('base')]
    audit=read(OUT/'audit.json');paired=pd.read_csv(OUT/'paired/summary.csv')
    lines=['# 持仓期间滚动预测平仓研究','',
        '结论：可以将预测用于平仓，但本轮没有改善原历史盈利对照。8秒方向预测不等于持有一两分钟的收益预测，也不等于最优平仓价预测。','',
        '## 实验设置','',
        '复用v27冻结的3种方向模型和原收益入场信号：原250轮、前日准确率选中的深度5/0.03/700轮、前日LogLoss选中的深度6/0.015/900轮。',
        '每次新预测只读当前及过去因子；持空看上涨概率、持多看下跌概率，反向概率超过0.5触发平仓。另一分支要求反向连续2秒，预测间隔超过1秒或条件不满足则重新计时；报价超过1秒未更新时不触发模型退出。',
        '比较60秒/120秒固定退出、即时反向、持续确认、移动止盈及其组合。净止损10跳；固定止盈2跳；移动止盈达2跳后回撤2跳。价格止损/止盈与预测同刻触发时，价格风控优先。所有触发仍经过延迟和下一可用报价撮合。',
        '开平各1跳滑点、100ms延迟、往返280元费用；压力为500ms延迟、每边再加1跳、往返再加40元。单手单仓、冷却2秒、日内限笔数和亏损控制沿用原规则。',
        '先在18日冻结退出选择，再回放22～24日；18日三种模型的最优退出都是fixed60，但仍亏1,620/640/1,620元，未通过盈利条件。全部七日早已用于研究，结果不是独立未见测试。','',
        '## 后三日完整策略','',
        '|方向模型|退出规则|笔数|模型平仓次数|净收益元|最大盯市回撤元|',
        '|---|---|---:|---:|---:|---:|']
    for r in base.itertuples(index=False):lines.append(f'|{r.model}|{NAMES[r.policy]}|{r.trades}|{r.model_exits}|{r.net_cny:+,.0f}|{r.mtm_drawdown:,.0f}|')
    lines+=['','## 平仓到底有没有帮助','',
        '固定原模型3次开仓：即时反向退出把+560元变为-40元，平仓作用为-600元；完整重放多出一笔+220元，最终4笔+180元。不能把新增交易收益算成原持仓的平仓改善。',
        '6月24日14:04:18的空单，原持仓30.51秒净赚220元；新模型在持仓约8秒时提示上涨（概率59.79%），提前退出净亏380元。该信号可能捕捉短期回摆，却提前中断后续盈利行情。',
        '深度5模型的即时反向退出也有单笔少亏500元，但另两笔分别少赚600元和少赚100元，固定开仓合计反而差200元；完整策略从-1,000元变为-1,580元。不能只挑保护成功的个案。',
        '持续2秒确认在基准实验中没有触发新的模型退出，因此“同原结果”不能证明确认规则有效。逐笔预测覆盖及最长反向连续时长见诊断表。移动止盈原3笔净收益依次-480、+620、+120元，合计+260元；存在让盈利扩大的个案，也存在浮盈回吐及成交延迟损失。','',
        '## 保留的历史盈利组合与成本边界','',
        '主报告只重点展示原收益CatBoost＋完整60秒GRU＋规则Ridge融合，再加方向CatBoost确认、60秒净止盈止损的3笔+560元组合；它是历史研究对照，未成为事前验证合格的上线策略。振幅/持仓期/模型变体很多会重复覆盖同一行情，不能声称所有正收益表格都是不同的独立成功。',
        '保持原成交时刻，每边再加1跳使+560变为-40元；若按增加后的成本重新触发退出并完整撮合，则为-2,240元。500ms延迟为-140元，往返额外40元重新撮合为-280元。区分固定成交扣费与规则随成本变化后的重放。','',
        '## 后续研究建议','',
        '开仓模型判断是否值得承担一整笔交易成本；平仓模型应比较“现在平掉”与“再持有若干秒”的增量可执行收益，并考虑当前仓位、已持有时长、净浮盈和回撤。开仓手续费已发生，是沉没成本，不应在每次持仓判断时再扣一遍。',
        '后续可用5/10/30秒继续持有相对立即平仓的净价差作标签，分别输出继续持有的收益与下行风险，并保留硬止损、最长持仓和迟滞确认。需要新的交易日验证；本轮没有训练该持仓价值模型，不能将方向反转规则称作已学会最优退出。','',
        '## 核验与文件','',
        f"10项执行测试通过；独立事件引擎重放{audit['strategy_replays']}种策略/压力组合、{audit['trade_records']}条跨组合成交、{audit['paired_entries']}条固定开仓配对，{audit['protected_files']}项历史文件哈希未变。成交记录包含重复，不能视为独立样本数。",
        '首次配对汇总因CSV价格小数解析差异中断，已将同价断言改为1e-10容差；不改策略或选参，原计划和修正记录均保留。','',
        '[结果入口](../../04_实验结果/v28_持仓滚动方向退出/README.md) · [两页Word](../../01_研究总览/面试研究报告/期货短周期预测与交易研究_面试报告.docx) · [全部评分附件](../../01_研究总览/面试研究报告/全部实验模型评分与选择.xlsx)']
    (DOC/'第二十八版持仓滚动预测退出研究.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(OUT/'summary.json',dict(baseline_net=560,immediate_reverse_net=180,same_entry_reverse_net=-40,
        trailing_net=260,confirmation_model_exits=0,independent_unseen=False,production_policy='cash'))
    print(read(OUT/'summary.json'));print(read(OUT/'评分附件核验.json')['source_tables'])


if __name__=='__main__':main()
