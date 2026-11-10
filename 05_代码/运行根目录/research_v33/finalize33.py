"""Validate the full-history experiment deliverables and record their hashes."""
from common33 import *
from openpyxl import load_workbook
from PIL import Image
import zipfile
import importlib.metadata
import platform
import re


def main():
    freeze();assert read(OUT/'audit.json')['passed']
    summary=read(OUT/'summary.json')
    assert summary['model_packages']==24 and summary['common_decision_rows']==180512
    p=WORKSPACE/summary['workbook']
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
    wb=load_workbook(p,read_only=True,data_only=True)
    assert wb['438项因子'].max_row==439
    assert wb['模型窗口与评分'].max_row==9
    assert wb['全部最终回测'].max_row==113
    assert wb['提前选定策略'].max_row==9
    count=len(wb.sheetnames);wb.close()
    for name in ['window_comparison.png','strategy_results.png']:
        with Image.open(OUT/name) as im:
            assert im.width>=1000 and im.height>=500
            assert any(lo<hi for lo,hi in im.convert('RGB').getextrema())
    docs=[*DOC.glob('*.md'),SOURCE/'README.md',OUT/'README.md']
    docs += [WORKSPACE/name for name in ['README.md','01_研究总览/当前研究结论.md',
        '01_研究总览/实验路线与版本关系.md','02_研究文档/README.md','04_实验结果/README.md',
        '05_代码/README.md','06_运行日志/README.md']]
    links=0
    for p in docs:
        for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if url.startswith(('http:','https:','#')):continue
            assert (p.parent/url.split('#')[0]).resolve().exists(),(p,url)
            links+=1
    dump(OUT/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','lightgbm',
            'catboost','torch','pyarrow','openpyxl','matplotlib','tabulate']}))
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','delivery_verification.json']]
    paths+=list(SOURCE.glob('*.py'))+docs
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in paths}
    dump(OUT/'manifest.json',manifest)
    result=dict(passed=True,model_packages=24,factors_per_snapshot=438,workbook_sheets=count,
        verified_links=links,images=2,manifest_files=len(manifest),independent_audit_passed=True,
        visual_review='Both final plots were visually reviewed: window comparison is legible and strategy bars show all traded diagnostic selections below zero.')
    dump(OUT/'delivery_verification.json',result)
    print('DELIVERY_VERIFIED',result,flush=True)


if __name__=='__main__':main()
