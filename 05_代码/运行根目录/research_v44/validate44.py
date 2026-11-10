"""Final signal provenance, workbook/CSV reconciliation and local-link checks."""
from common44 import *
from backtest44 import frames,specifications,apply_ev
import openpyxl,re,zipfile

def main():
    meta,y,z=load();books=joblib.load(ROOT/OLD['books_path']);cache={};bookcache={};n=0
    reference=read(OUT/'label_selection.json')['selected']['id']
    for cp in (OUT/'runs').glob('*.json'):
        r=read(cp)['result'];t=pd.read_parquet(cp.with_suffix('.parquet'))
        if not len(t):continue
        tag=(r['model'],r['phase'],r['mode']=='matched_control')
        if tag not in cache:
            cfg=next(c for c in specifications(r['stage']) if c['id']==r['model']);f,_=frames(cfg,r['phase'],meta,y,z)
            maps=read(OUT/'checkpoints'/f"{reference if tag[2] else r['model']}_{r['phase']}_policy.json")['maps'];cache[tag]=apply_ev(f,maps).set_index('ts_ns')
        p=cache[tag];fixed=220 if r['stress']=='slip1' else 120
        for row in t.itertuples():
            f=p.loc[row.decision_ns];winner=int(np.argmax(f[['p_down','p_flat','p_up']].to_numpy(float)));side='long' if row.direction==1 else 'short'
            assert winner==(2 if row.direction==1 else 0) and f[['p_down','p_flat','p_up']].iloc[winner]>=r['direction_p']
            assert f['p_cost_'+side]>=r['cost_p']
            if r['require_ev']:assert f['ev_'+side]>0
            if row.session_id not in bookcache:bookcache[row.session_id]=book_arrays(books[row.session_id])
            qt,bid,ask,bv,av=bookcache[row.session_id];ix=np.searchsorted(qt,row.trigger_ns)
            if row.exit_reason in ['stop_loss','take_profit']:
                assert qt[ix]==row.trigger_ns;mark=bid[ix] if row.direction==1 else ask[ix];value=row.direction*(mark-row.entry_ticks)*100-fixed
                assert value<=-row.stop_cny if row.exit_reason=='stop_loss' else value>=row.take_cny
            if row.exit_reason=='reverse_prediction':
                f=p.loc[int(row.exit_prediction_ns)];op=f.p_down if row.direction==1 else f.p_up;assert op>=.55 and int(row.exit_prediction_ns)==row.trigger_ns
            if row.exit_reason=='weak_edge':
                f=p.loc[int(row.exit_prediction_ns)];assert row.trigger_ns-row.entry_ns>=10*NS
                assert f['ev_'+side]+(ask[ix]-bid[ix])*100+fixed<=0
            n+=1
    complete=read(OUT/'completion.json');book=Path(complete['workbook']);report=Path(complete['report'])
    with zipfile.ZipFile(book) as archive:assert archive.testzip() is None
    wb=openpyxl.load_workbook(book,read_only=True,data_only=True);sheets={ws.title:ws.max_row-1 for ws in wb.worksheets}
    for sheet,csvfile in [('每步每模型总表','step_model_summary.csv'),('各模型预测准确率','all_prediction_metrics.csv'),('逐日手数收益回撤','all_daily_results.csv'),('所有回放含压力','all_replays.csv')]:
        f=pd.read_csv(OUT/csvfile);assert sheets[sheet]==len(f)
        ws=wb[sheet];headers=[c.value for c in next(ws.iter_rows())];assert headers==f.columns.tolist()
        actual=list(ws.values)
        for j,col in enumerate(f):
            if pd.api.types.is_numeric_dtype(f[col]) and not pd.api.types.is_bool_dtype(f[col]):
                a=np.array([row[j] if isinstance(row[j],(int,float)) else np.nan for row in actual[1:]],float);b=f[col].to_numpy(float);np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-9,equal_nan=True)
    dates=wb['逐笔交易'];headers=[c.value for c in next(dates.iter_rows())]
    for row in list(dates.values)[1:]:
        for j,c in enumerate(headers):
            if c.endswith('_ns') and row[j] is not None:assert isinstance(row[j],str) and row[j].isdigit()
    wb.close();links=0
    for f in [report,DOC/'实验与验收口径.md',OUT/'README.md']:
        for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if link.startswith(('http','#')):continue
            assert (f.parent/link).exists(),(f,link);links+=1
    sparse=pd.read_csv(OUT/'sparse_convergence.csv');assert sparse.converged.all() and (sparse.projected_gradient<=sparse.tolerance).all()
    assert len(list((OUT/'models').glob('*.joblib')))==24
    assert len(list((OUT/'runs').glob('*.json')))==374
    dump(OUT/'source_manifest.json',{str(p.relative_to(WORKSPACE)):digest(p) for p in Path(__file__).parent.glob('*.py')})
    result=dict(passed=True,signal_trigger_trade_checks=n,workbook_sheets=sheets,spreadsheet_csv_numbers_reconciled=True,nanosecond_timestamps_stored_as_text=True,local_links_checked=links,converged_sparse_folds=len(sparse),report_hash=digest(report),workbook_hash=digest(book),new_model_bundles=24,new_replays=374)
    dump(OUT/'delivery_validation.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
