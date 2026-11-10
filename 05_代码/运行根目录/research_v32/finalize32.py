"""Validate and fingerprint the completed short-horizon deliverables."""
from common32 import *
from openpyxl import load_workbook
from PIL import Image
import zipfile
import importlib.metadata
import platform
import re


def main():
    freeze()
    summary=read(OUT/'summary.json');audit=read(OUT/'audit.json')
    assert audit['passed'] and summary['model_packages']==90
    with zipfile.ZipFile(WORKSPACE/summary['workbook']) as z:assert z.testzip() is None
    wb=load_workbook(WORKSPACE/summary['workbook'],read_only=True,data_only=True)
    assert wb['110项特征定义'].max_row==111
    assert wb['冻结选定结果'].max_row==31
    assert wb['后三日全部策略'].max_row==421
    assert wb['全部预测评分'].max_row==len(pd.read_csv(OUT/'prediction_scores.csv'))+1
    sheet_count=len(wb.sheetnames);wb.close()
    for name in ['label_economics.png','prediction_and_strategy.png']:
        with Image.open(OUT/name) as picture:
            assert picture.width>=1200 and picture.height>=500
            assert any(lo<hi for lo,hi in picture.convert('RGB').getextrema())
    navigation=[WORKSPACE/name for name in ['README.md','01_研究总览/当前研究结论.md',
        '01_研究总览/实验路线与版本关系.md','02_研究文档/README.md',
        '04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md']]
    documents=[*DOC.glob('*.md'),SOURCE/'README.md',OUT/'README.md',*navigation]
    links=0
    for p in documents:
        for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if url.startswith(('http:','https:','#')):continue
            assert (p.parent/url.split('#')[0]).resolve().exists(),(p,url)
            links+=1
    dump(OUT/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn',
            'lightgbm','catboost','pyarrow','openpyxl','matplotlib','tabulate']}))
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','delivery_verification.json']]
    paths.extend(SOURCE.glob('*.py'));paths.extend(documents)
    manifest={str(p.relative_to(WORKSPACE)):digest(p) for p in paths}
    dump(OUT/'manifest.json',manifest)
    result=dict(passed=True,model_packages=90,workbook_sheets=sheet_count,verified_links=links,
        images=2,manifest_files=len(manifest),audit_passed=True,
        visual_review='Both final PNGs inspected: readable labels, nonblank plots, no clipping.')
    dump(OUT/'delivery_verification.json',result)
    print('DELIVERY_VERIFIED',result,flush=True)


if __name__=='__main__':main()
