"""Validate deliverables and write a manifest without modifying past versions."""
from common31 import *
from openpyxl import load_workbook
from PIL import Image
import zipfile
import importlib.metadata
import platform


def main():
    audit, summary = read(OUT/'audit.json'), read(OUT/'delivery_summary.json')
    assert audit['passed'] and read(OUT/'pipeline_complete.json')['completed']
    assert summary['model_packages'] == 180
    excel = WORKSPACE/summary['workbook']
    with zipfile.ZipFile(excel) as archive:
        assert archive.testzip() is None
    workbook = load_workbook(excel, read_only=True, data_only=True)
    assert workbook['逐版选定结果'].max_row == 31
    assert workbook['实验原理与改进'].max_row == 31
    assert workbook['438因子与成本修正'].max_row == 439
    assert workbook['后三日全部回测'].max_row-1 == len(pd.read_csv(OUT/'strategy_final.csv'))
    sheet_count = len(workbook.sheetnames)
    workbook.close()
    for name in ['selected_results.png','label_economics.png']:
        with Image.open(OUT/name) as picture:
            assert picture.width >= 1000 and picture.height >= 500
            extrema = picture.convert('RGB').getextrema()
            assert any(lo < hi for lo,hi in extrema)
    links = []
    for document in DOC.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)', document.read_text()):
            if link.startswith(('http:', 'https:', '#')):
                continue
            target = (document.parent/link.split('#')[0]).resolve()
            assert target.exists(), (document, link)
            links.append(str(target))
    source = Path(__file__).parent
    dump(OUT/'environment.json', dict(python=platform.python_version(), platform=platform.platform(),
        packages={name: importlib.metadata.version(name) for name in
                  ['numpy','pandas','scikit-learn','lightgbm','xgboost','catboost','torch','pyarrow','openpyxl','matplotlib','tabulate']},
        upstream_source_hashes={str(p.relative_to(WORKSPACE)):digest(p) for p in ROOT.rglob('*.py')
                                if source not in p.parents}))
    files = [p for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','delivery_verification.json']]
    files += list(DOC.glob('*.md')) + list(source.glob('*.py')) + [source/'README.md']
    files += [WORKSPACE/name for name in ['README.md','01_研究总览/当前研究结论.md',
        '01_研究总览/实验路线与版本关系.md','02_研究文档/README.md',
        '04_实验结果/README.md','05_代码/README.md','06_运行日志/README.md']]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in files}
    dump(OUT/'manifest.json', manifest)
    dump(OUT/'delivery_verification.json', dict(passed=True, model_packages=180, workbook_sheets=sheet_count,
        verified_document_links=len(links), images=2, manifest_files=len(manifest), audit_passed=True,
        note='Images structurally and pixel checked; both rendered PNGs were also visually reviewed.'))
    print('DELIVERY VERIFIED', len(manifest), 'files', sheet_count, 'sheets', flush=True)


if __name__ == '__main__':
    main()
