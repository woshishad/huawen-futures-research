"""Verify report artifacts and freeze a reproducible delivery manifest."""
from common34 import *
from openpyxl import load_workbook
from PIL import Image
import importlib.metadata
import platform
import re
import zipfile


def main():
    freeze(); summary = read(OUT / 'summary.json'); audit = read(OUT / 'audit.json')
    assert audit['passed'] and audit['early_model_selection_reproduced']
    assert summary['early_new_packages'] == 58
    models = list((OUT / 'models').glob('*.joblib'))
    assert len(models) == summary['early_new_packages'] + summary['final_new_packages']
    assert len(models) == audit['new_model_packages']
    workbook = WORKSPACE / summary['workbook']
    with zipfile.ZipFile(workbook) as z: assert z.testzip() is None
    wb = load_workbook(workbook, read_only=True, data_only=True)
    assert wb['选定模型与原版配对'].max_row == 25
    assert wb['早期参数排名'].max_row == 93
    assert wb['全部最终与压力回测'].max_row == summary['final_replays']+1
    sheet_count = len(wb.sheetnames); wb.close()
    for name in ['tuning_curves.png', 'paired_final_results.png']:
        with Image.open(OUT / name) as im:
            assert im.width >= 1000 and im.height >= 500
            assert any(lo < hi for lo, hi in im.convert('RGB').getextrema())
    review = read(OUT / 'visual_review.json'); assert review['passed']
    prior_preserved = 0
    for name, expected in read(prior.OUT / 'manifest.json').items():
        if name.startswith(('04_实验结果/v33_', '05_代码/运行根目录/research_v33/', '02_研究文档/v33/')):
            assert digest(WORKSPACE / name) == expected, name
            prior_preserved += 1
    docs = [*DOC.glob('*.md'), SOURCE / 'README.md', OUT / 'README.md']
    docs += [WORKSPACE / name for name in ['README.md', '01_研究总览/当前研究结论.md',
        '01_研究总览/实验路线与版本关系.md', '02_研究文档/README.md', '04_实验结果/README.md',
        '05_代码/README.md', '06_运行日志/README.md']]
    links = 0
    for p in docs:
        for url in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            if url.startswith(('http:', 'https:', '#')): continue
            assert (p.parent / url.split('#')[0]).resolve().exists(), (p, url)
            links += 1
    dump(OUT / 'environment.json', dict(python=platform.python_version(), platform=platform.platform(),
        packages={n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scikit-learn',
        'lightgbm', 'catboost', 'torch', 'pyarrow', 'openpyxl', 'matplotlib', 'tabulate']}))
    paths = [p for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json', 'delivery_verification.json']]
    paths += list(SOURCE.glob('*.py')) + docs
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in paths}
    dump(OUT / 'manifest.json', manifest)
    verification = dict(passed=True, new_model_packages=len(models), reused_v33_packages=24,
        early_configurations=92, workbook_sheets=sheet_count, verified_links=links,
        images=2, visual_review_passed=True, prior_v33_preserved_files=prior_preserved,
        manifest_files=len(manifest), independent_audit_passed=True)
    dump(OUT / 'delivery_verification.json', verification)
    print('DELIVERY_VERIFIED', verification, flush=True)


if __name__ == '__main__': main()
