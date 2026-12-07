import hashlib
import json
import math
import re
from pathlib import Path

import httpx
import pytest
from helpers import run_fixture

from repertoire import character, openings, preparation, vulnerabilities
from repertoire.report.generate import generate
from repertoire.report.sections import gap_section
from repertoire.report_insights import analyze, move_decomposition


def test_move_gain_components_sum_even_when_the_database_move_hurts():
    result = move_decomposition(dict(reference_score=0.5, move_database_score=0.4, move_score=0.6))
    assert result == pytest.approx(dict(database_move_gain_pp=-10, continuation_gain_pp=20, total_gain_pp=10))
    assert (
        move_decomposition(dict(reference_score=0.5, move_database_score=None, move_score=0.6))['total_gain_pp'] is None
    )


def test_gap_section_renders_equivalent_gap_reach_without_priority_table():
    metrics = dict(equivalent_gap_reach=math.sqrt(0.1), gaps=[], unresolved_mass=0)
    scope = dict(id='overall', positions=[], gap_coverage=metrics)
    text = '\n'.join(gap_section(scope))
    assert 'Equivalent gap reach' in text
    assert '31.6%' in text
    assert 'Gaps driving repeat encounters' not in text


def test_cached_insights_preserve_scores_cache_and_source_and_reject_stale_inputs(tmp_path, monkeypatch):
    saved, cache = run_fixture(tmp_path, monkeypatch, common_entry=True)
    path = tmp_path / 'white.json'
    for name, module in [
        ('vulnerabilities', vulnerabilities),
        ('preparation', preparation),
        ('character', character),
        ('openings', openings),
    ]:
        path.with_suffix(f'.{name}.json').write_text(json.dumps(module.analyze(path, cache)))
    preserved = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [path, *cache.glob('*.json')]}
    source = Path(saved['manifest']['input_path'])
    source_before = source.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError('network forbidden')

    monkeypatch.setattr(httpx.Client, 'request', forbidden)
    result = analyze(path, cache)
    again = analyze(path, cache)
    assert result['scopes'] == again['scopes']
    assert result['manifest']['network_requests'] == 0
    for scope in result['scopes']:
        for sources in scope.get('entry_opening_sources', {}).values():
            assert sum(r['share'] for r in sources) == pytest.approx(1.0)
        for row in scope['moves'].values():
            lo, hi = row['local_drop_interval_pp']
            assert -100 <= lo <= hi <= 100
            if row.get('total_gain_pp') is not None:
                assert row['database_move_gain_pp'] + row['continuation_gain_pp'] == pytest.approx(row['total_gain_pp'])
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in preserved.items())
    assert source.read_bytes() == source_before
    source.write_bytes(source_before + b'\n')
    with pytest.raises(ValueError, match='PGN changed since scoring'):
        analyze(path, cache)
    source.write_bytes(source_before)
    data = path.with_suffix('.preparation.json')
    d = json.loads(data.read_bytes())
    d['manifest']['report_sha256'] = 'stale'
    data.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='belongs to a different score snapshot'):
        analyze(path, cache)


def test_summary_is_narrow_and_new_insights_and_entry_explanations_are_visible(complete):
    path, _ = complete
    generate([path])
    full = (path.parent / 'report.md').read_text(encoding='utf-8')
    summary = (path.parent / 'summary.md').read_text(encoding='utf-8')
    for header in summary.splitlines():
        if header.startswith('| ') and not header.startswith('| ---'):
            assert len(header.strip('|').split('|')) <= 10
    assert '<details>' not in summary
    assert '**Score uncertainty**' not in summary and 'Evidence and definitions' not in summary
    assert '### Score uncertainty' not in full + summary
    assert 'combined-score-uncertainty' not in full
    assert '### Score and evidence limits' in full
    assert (
        summary.index('| Repertoire |')
        < summary.index('## White repertoire')
        < summary.index('### Where preparation ends')
        < summary.index('### Chapters (')
    )
    assert 'Branch score spread' in full and 'Move gain and preparation gain' in full
    page = (path.parent / 'chapters' / 'W1.md').read_text(encoding='utf-8')
    assert 'Where this chapter starts' in page
    assert '## Exact first-entry positions' not in page
    assert page.index('## Where this chapter starts') < page.index('## Where preparation ends')
    assert '95%:' in full
    anchors = set(re.findall(r'<a id="([^"]+)"', full))
    assert all(a in anchors for a in re.findall(r'\]\(report.md#([^)]+)\)', summary))
