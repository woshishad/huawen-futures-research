"""Verify late sensitivity outputs and exports, then freeze v17 artifacts."""

from common17 import *
import re
import subprocess
from PIL import Image


def verify_past_controls(d, values):
    full = pd.read_csv(OUT / "全部因子仅事件前画像.csv")
    selected = pd.read_csv(OUT / "仅事件前对照敏感性.csv")
    pairs_checked, effects_checked = 0, 0
    for side in SIDES:
        pairs = pd.read_parquet(OUT / f"仅事件前匹配_{side}.parquet")
        episode_values = []
        for episode, group in pairs.groupby("episode", sort=True):
            assert group.positive_row.nunique() == 1 and 1 <= len(group) <= 3
            a = d.iloc[int(group.positive_row.iloc[0])]
            assert a[f"episode_first_{side}"] and a[f"episode_{side}"] == episode
            times = np.sort(group.control_ns.to_numpy(np.int64))
            assert (np.diff(times) >= 8_000_000_000).all()
            scores = []
            for r in group.itertuples():
                b = d.iloc[r.control_row]
                assert r.positive_ns == a.ts_ns and r.control_ns == b.ts_ns
                assert a.trade_date == b.trade_date == r.date
                assert a.session_id == b.session_id
                assert a.spread_bin == b.spread_bin and a.vol_bin == b.vol_bin
                assert b.label_resolved and not b[f"opportunity_{side}"]
                assert 8_000_000_000 < a.ts_ns - b.ts_ns <= 300_000_000_000
                positives = d.loc[d.session_id.eq(a.session_id) & d[f"opportunity_{side}"], "ts_ns"]
                assert (abs(positives - b.ts_ns) > 8_000_000_000).all()
                x = values[int(a.factor_row)].astype(np.float64)
                y = values[int(b.factor_row)].astype(np.float64)
                scores.append(np.sign(x - y))
                pairs_checked += 1
            episode_values.append((a.trade_date, np.mean(scores, axis=0)))
        for phase, dates in [(day, [day]) for day in DATES] + [("discovery", DISCOVERY), ("check", CHECK)]:
            rows = [x for day, x in episode_values if day in dates]
            expected = np.mean(rows, axis=0)
            saved = full[full.side.eq(side) & full.phase.eq(phase)].set_index("factor").reindex(FEATURES)
            assert len(saved) == len(FEATURES) and saved.matched_episodes.eq(len(rows)).all()
            np.testing.assert_allclose(saved.past_only_effect, expected, atol=1e-12)
            for r in selected[selected.side.eq(side) & selected.phase.eq(phase)].itertuples():
                np.testing.assert_allclose(r.past_only_effect, expected[FEATURES.index(r.factor)], atol=1e-12)
            effects_checked += len(FEATURES)
    return dict(past_control_pairs=pairs_checked, past_factor_effects=effects_checked)


def verify_sensitivity(d, values):
    table = pd.read_csv(OUT / "期限与成交口径敏感性.csv")
    count = 0
    for rule in read(OUT / "规则条件.json")["rules"]:
        selected = np.ones(len(d), dtype=bool)
        for c in rule["conditions"]:
            x = values[d.factor_row, FEATURES.index(c["factor"])]
            selected &= x >= c["threshold"] if c["direction"] == "high" else x <= c["threshold"]
        for r in table[table.rule.eq(rule["id"])].itertuples():
            strict = r.horizon == "decision8"
            valid = d.trade_date.isin(CHECK) & (d.label_resolved if strict else d.hold8_resolved)
            if r.filled_only:
                valid &= d.entry_allowed
            picked = valid & selected
            y = d[f"opportunity_{rule['side']}" if strict else f"hold8_opportunity_{rule['side']}"]
            assert r.samples == int(valid.sum()) and r.selected == int(picked.sum())
            expected = [y[valid].mean(), y[picked].mean()]
            np.testing.assert_allclose([r.baseline, r.opportunity_rate], expected, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(r.lift, expected[1] / expected[0], atol=1e-12, equal_nan=True)
            count += 1
    assert count == len(table) == 72
    return count


def verify_export(d, values):
    positive = d[d.opportunity_long | d.opportunity_short].reset_index(drop=True)
    saved = pd.read_parquet(OUT / "盈利时点全部438因子.parquet")
    assert saved.ts_ns.is_unique and len(saved) == len(positive) == 2336
    assert list(saved.columns[-438:]) == FEATURES
    expected = np.asarray(values[positive.factor_row])
    np.testing.assert_array_equal(saved[FEATURES].to_numpy(), expected)
    for column in ("ts_ns", "trade_date", "session_id", "entry_ns", "best_net_long", "best_net_short", "opportunity_long", "opportunity_short"):
        pd.testing.assert_series_equal(saved[column], positive[column], check_dtype=False)
    times = pd.to_datetime(saved.ts_ns, unit="ns", utc=True).dt.tz_convert("Asia/Shanghai").astype(str)
    assert times.eq(saved["北京时间"]).all()
    csv_saved = pd.read_csv(OUT / "盈利时点全部438因子.csv", dtype={"ts_ns": str, "entry_ns": str})
    np.testing.assert_array_equal(csv_saved.ts_ns, saved.ts_ns.astype(str))
    np.testing.assert_array_equal(csv_saved[FEATURES].to_numpy(dtype=np.float32), expected)
    descriptions = pd.read_csv(OUT / "438因子说明.csv")
    assert descriptions["因子"].tolist() == FEATURES and descriptions["含义"].notna().all()
    assert not descriptions["因子"].eq(descriptions["含义"]).any()
    return len(saved)


def main():
    assert read(OUT / "audit.json")["status"] == "通过"
    plan = read(OUT / "plan.json")
    for name, expected in {**plan["inputs"], **plan["code"]}.items():
        assert digest(ROOT / name) == expected, name
    assert read(OUT / "robustness_note.json")["frozen_selection_hash"] == digest(OUT / "冻结候选因子.json")
    result = subprocess.run([sys.executable, "research_v17/test17.py", "-v"], cwd=ROOT,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), text=True, capture_output=True)
    output = result.stdout + result.stderr
    (LOG / "tests.log").write_text(output, encoding="utf-8")
    assert result.returncode == 0, output
    test_count = int(re.search(r"Ran (\d+) tests?", output).group(1))
    dump(OUT / "单元测试结果.json", dict(passed=True, count=test_count, output=output))
    d, values = load()
    checks = verify_past_controls(d, values)
    checks["sensitivity_rows"] = verify_sensitivity(d, values)
    checks["exported_opportunity_rows"] = verify_export(d, values)
    print(checks, flush=True)
    documents = list(SOURCE.glob("*.md")) + list(DOC.glob("*.md")) + list(OUT.glob("*.md"))
    documents += [WORKSPACE / name for name in ("README.md", "01_研究总览/当前研究结论.md",
                  "01_研究总览/实验路线与版本关系.md", "02_研究文档/README.md", "04_实验结果/README.md",
                  "05_代码/README.md", "06_运行日志/README.md")]
    targets = []
    for path in documents:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if not target.startswith(("http://", "https://", "#")):
                targets.append((path, (path.parent / target.split("#")[0]).resolve()))
    for path in OUT.glob("*.png"):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
            assert min(image.size) > 500 and pixels.std() > 10, path
    protected = 0
    for name, expected in plan["protected"].items():
        assert digest(WORKSPACE / name) == expected
        for old, old_digest in read(WORKSPACE / name).items():
            assert digest(WORKSPACE / old) == old_digest, old
            protected += 1
    summary = read(OUT / "summary.json")
    trades = pd.read_csv(OUT / "因子条件诊断回测.csv")
    assert summary["features"] == 438 and summary["diagnostic_rules"] == 18
    assert (trades.net_cny < 0).all() and (trades.gross_cny < 0).all()
    assert not summary["independent_unseen"] and summary["production_policy"] == "cash"
    for source, target in targets:
        assert target.exists() or target in (OUT / "交付核验.json", OUT / "本轮最终清单.json"), (str(source), str(target))
    dump(OUT / "交付核验.json", dict(passed=True, tests=test_count, local_links=len(targets), **checks,
         independent_audit_passed=True, protected_v16_files=protected, independent_unseen=False))
    files = [p for folder in (SOURCE, DOC, LOG, OUT) for p in folder.rglob("*")
             if p.is_file() and p.name != "本轮最终清单.json" and "__pycache__" not in p.parts]
    manifest = {str(p.relative_to(WORKSPACE)): digest(p) for p in sorted(files)}
    dump(OUT / "本轮最终清单.json", manifest)
    for source, target in targets:
        assert target.exists(), (str(source), str(target))
    for name, expected in manifest.items():
        assert digest(WORKSPACE / name) == expected, name
    print(dict(status="通过", archive_files=len(manifest), tests=test_count, local_links=len(targets),
               protected_v16_files=protected), flush=True)


if __name__ == "__main__":
    main()
