import json
import re
from pathlib import Path
from types import SimpleNamespace

import chess
import httpx
import pytest
from helpers import cache_row, data, graph, position

from repertoire import coverage
from repertoire import score as cli
from repertoire.character import analyze as character
from repertoire.engine import analyze as engine
from repertoire.evals import Evaluation, Store
from repertoire.openings import analyze as openings
from repertoire.preparation import analyze as preparation
from repertoire.ratings import analyze as ratings
from repertoire.report.generate import generate
from repertoire.report_insights import analyze as report_insights
from repertoire.transpositions import study_transposition_checks
from repertoire.vulnerabilities import analyze as vulnerabilities


def _check_links(directory: Path) -> None:
    pages = list(directory.rglob('*.md'))
    anchors = {p.resolve(): set(re.findall(r'<a id="([^"]+)"></a>', p.read_text(encoding='utf-8'))) for p in pages}
    for page in pages:
        for target in re.findall(r'\]\(([^)\s]+)\)', page.read_text(encoding='utf-8')):
            if target.startswith('https://'):
                continue
            name, _, anchor = target.partition('#')
            destination = (page.parent / name).resolve() if name else page.resolve()
            assert destination.exists(), (page, target)
            assert not anchor or anchor in anchors[destination], (page, target)


def _evaluation(cp: int, line: str = 'e2e4') -> Evaluation:
    return Evaluation(depth=30, knodes=1, pvs=[{'cp': cp, 'line': line}], source='export', retrieved_at='2026-10-05')


def _score_and_companions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pgn_text: str,
    tables: dict[str, dict],
    *,
    color: str = 'white',
    config: dict | None = None,
    with_evals: dict[str, Evaluation] | None = None,
    eval_store_path: Path | None = None,
) -> tuple[Path, Path, dict]:
    monkeypatch.setattr(httpx.Client, 'request', lambda *a, **k: pytest.fail('no network'))
    pgn = tmp_path / f'{color}.pgn'
    pgn.write_text(pgn_text, encoding='utf-8')
    g = graph(tmp_path, pgn_text)
    cache = tmp_path / 'cache'
    cache.mkdir(exist_ok=True)
    for k, node in g.nodes.items():
        if k in tables:
            cache_row(cache, k, tables[k])
        elif chess.Board(k + ' 0 1').turn == (color == 'white'):
            cache_row(cache, k, data(50, 0, 50))
        else:
            moves = list(node.edges) or [
                next(m.uci() for m in sorted(chess.Board(k + ' 0 1').legal_moves, key=lambda m: m.uci()))
            ]
            cache_row(cache, k, data(50, 0, 50, [(m, 50 // len(moves), 0, 50 // len(moves)) for m in moves]))
    if with_evals and eval_store_path is not None:
        with Store(eval_store_path) as store:
            for k, ev in with_evals.items():
                store.put(k, ev)
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps(config or {}), encoding='utf-8')
    args = SimpleNamespace(
        config=str(cfg_path),
        pgn=str(pgn),
        color=color,
        output=str(tmp_path / color),
        command='run',
        cache=str(cache),
        offline=True,
        refresh=False,
        prior=[0.5] * 3,
        sparse_threshold=30,
        tolerance=1,
    )
    cli.analyze(args)
    path = tmp_path / f'{color}.json'
    for name, fn in [
        ('vulnerabilities', vulnerabilities),
        ('preparation', preparation),
        ('character', character),
        ('ratings', ratings),
        ('openings', openings),
        ('insights', report_insights),
        ('engine', engine),
    ]:
        path.with_suffix(f'.{name}.json').write_text(json.dumps(fn(path, cache)))
    coverage.run(path, cache)
    return path, cache, json.loads(path.read_text(encoding='utf-8'))


def test_prepared_transpositions_hubs_and_report_placement(tmp_path, monkeypatch, evaluation_store):
    """Verify prepared transpositions, transposition hubs, engine/insights attachment, and report ordering."""
    # Hub A (strong): 1.e4 c6 2.d4 d5 3.exd5 (db=60%, cxd5 4.Bd3 -> 70%)
    #   Route A1 (primary, 70%): 1.e4 c6 2.d4 d5 3.exd5
    #   Route A2 (non-primary, 20%): 1.e4 d5 2.exd5 c6 (db=45%) 3.d4 -> Hub A (+15% move, +10% prep = +25%)
    # Hub B (costly): 1.e4 e5 2.Nc3 Nf6 3.Bc4 (40%)
    #   Route B1 (primary, 6%): 1.e4 e5 2.Nc3 Nf6 3.Bc4
    #   Route B2 (non-primary, 4%): 1.e4 Nf6 2.Bc4 e5 (db=55%) 3.Nc3 -> Hub B (-15% total)
    pgn_text = '\n\n'.join(
        [
            '[ChapterURL "https://lichess.org/study/test/c1"]\n[ChapterName "Caro"]\n\n'
            '1. e4 c6 2. d4 d5 3. exd5 cxd5 4. Bd3 *',
            '[ChapterURL "https://lichess.org/study/test/c1b"]\n[ChapterName "CaroTwoKnights"]\n\n'
            '1. e4 c6 2. d4 d5 3. Nc3 *',
            '[ChapterURL "https://lichess.org/study/test/c2"]\n[ChapterName "Scandi"]\n\n'
            '1. e4 d5 2. exd5 c6 3. d4 { Transposes } *',
            '[ChapterURL "https://lichess.org/study/test/c3"]\n[ChapterName "Vienna"]\n\n1. e4 e5 2. Nc3 Nf6 3. Bc4 *',
            '[ChapterURL "https://lichess.org/study/test/c4"]\n[ChapterName "Alekhine"]\n\n'
            '1. e4 Nf6 2. Bc4 e5 3. Nc3 { Transposes } *',
        ]
    )
    tables = {
        position('e4'): data(
            500, 0, 500, [('c7c6', 350, 0, 350), ('d7d5', 100, 0, 100), ('e7e5', 30, 0, 30), ('g8f6', 20, 0, 20)]
        ),
        position('e4 c6 d4'): data(500, 0, 500, [('d7d5', 500, 0, 500)]),
        position('e4 c6 d4 d5 exd5'): data(600, 0, 400, [('c6d5', 600, 0, 400)]),
        position('e4 c6 d4 d5 exd5 cxd5 Bd3'): data(700, 0, 300),
        position('e4 d5 exd5'): data(450, 0, 550, [('c7c6', 450, 0, 550)]),
        position('e4 e5 Nc3'): data(300, 0, 300, [('g8f6', 300, 0, 300)]),
        position('e4 Nf6 Bc4'): data(220, 0, 180, [('e7e5', 220, 0, 180)]),
        position('e4 e5 Nc3 Nf6 Bc4'): data(400, 0, 600),
    }
    evals = {
        position('e4 d5 exd5 c6'): _evaluation(60),
        position('e4 c6 d4 d5 exd5'): _evaluation(40),
        position('e4 Nf6 Bc4 e5'): _evaluation(50),
        position('e4 e5 Nc3 Nf6 Bc4'): _evaluation(10),
    }
    path, _, _ = _score_and_companions(
        tmp_path,
        monkeypatch,
        pgn_text,
        tables,
        config={'policy': {position('e4 c6 d4 d5'): 'e4d5'}},
        with_evals=evals,
        eval_store_path=evaluation_store,
    )
    vuln = json.loads(path.with_suffix('.vulnerabilities.json').read_text(encoding='utf-8'))
    trans = vuln['overall']['transpositions']
    prep = {r['move_san']: r for r in trans['prepared']}
    assert set(prep) == {'d4', 'Nc3'}
    d4_row = prep['d4']
    assert d4_row['cross_chapter'] is True
    assert d4_row['source_chapters'] == ['c2']
    assert d4_row['primary_chapters'] == ['c1']
    assert d4_row['reach'] == pytest.approx(0.20)
    assert d4_row['move_change_pp'] == pytest.approx(15.0)
    assert d4_row['preparation_change_pp'] == pytest.approx(10.0)
    assert d4_row['change_pp'] == pytest.approx(d4_row['move_change_pp'] + d4_row['preparation_change_pp'])
    assert d4_row['weighted_change_pp'] == pytest.approx(0.20 * 25.0)
    nc3_row = prep['Nc3']
    assert nc3_row['change_pp'] == pytest.approx(-15.0)

    hubs = {h['position']: h for h in trans['hubs']}
    caro_hub = hubs[position('e4 c6 d4 d5 exd5')]
    assert caro_hub['incoming_routes'] == 2
    assert caro_hub['reach'] == pytest.approx(0.90)
    assert caro_hub['primary_reach'] == pytest.approx(0.70)
    assert caro_hub['transposition_reach'] == pytest.approx(0.20)
    assert caro_hub['reused_own_moves'] == 1  # 4. Bd3
    assert trans['comment_warnings'] == []
    assert trans['redundant_lines'] == []

    generate([path])
    full = (tmp_path / 'report.md').read_text(encoding='utf-8')
    summary = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    c2_page = (tmp_path / 'chapters' / 'W3.md').read_text(encoding='utf-8')
    assert full.index('### Engine view') < full.index('### Transpositions') < full.index('### Effort and value')
    assert (
        c2_page.index('## Engine view') < c2_page.index('## Transpositions') < c2_page.index('## Equivalent gap reach')
    )
    assert '#### Transposition hubs' in full
    assert '#### Cross-chapter transpositions' in full
    assert '#### Prepared transpositions' in full
    assert '**Best prepared transpositions**' in full
    assert '**Costly prepared transpositions**' in full
    assert 'engine loss' in full
    assert '95%:' in full
    assert 'Study consistency warnings' not in full
    assert 'Transposition warnings' not in summary
    _check_links(tmp_path)


def test_comment_warnings_and_redundant_lines(tmp_path):
    """Verify comment warning rules, typo matching, negation exclusion, and redundant-subtree classification."""
    pgn_text = '\n\n'.join(
        [
            '[ChapterURL "https://lichess.org/study/test/c1"]\n[ChapterName "ClosedMain"]\n\n'
            '1. e4 c5 2. Nc3 Nc6 3. g3 Nf6 4. Bg2 d6 5. h3 g6 6. Nge2 Bg7 *',
            '[ChapterURL "https://lichess.org/study/test/c2"]\n[ChapterName "ClosedAlt"]\n\n'
            # Converges at 1.e4 c5 2.Nc3 d6 3.g3 Nc6 4.Bg2 Nf6 with conflicting 5.Nge2
            '1. e4 c5 (1... e5 2. Nc3 Nc6 3. g3 { Tranposes } 3... Nf6 4. Bg2) '
            '(1... e6 2. d4 d5 3. Nd2 dxe4 4. Nxe4 { Transposes to the Rubinstein. } 4... Nd7) '
            '(1... Nf6 2. Nc3 e6 3. g3 { Avoid transposing into a French. } 3... d5) '
            '(1... b6 2. d4 Bb7 { Transposes }) '
            '2. Nc3 (2. c3 Nf6 3. e5 Nd5 4. d4 cxd4 5. cxd4 d6 6. Nf3) '
            '2... d6 3. g3 Nc6 4. Bg2 Nf6 5. Nge2 g6 6. d3 Bg7 *',
            '[ChapterURL "https://lichess.org/study/test/c3"]\n[ChapterName "Bridge"]\n\n'
            # Clean 1-move agreeing bridge into c1 (5.h3 leaf): NOT redundant
            '1. e4 c5 (1... d6) 2. Nc3 (2. d4 cxd4 3. c3 Nf6 4. e5 Nd5 5. cxd4 d6 6. Nf3) '
            '2... d6 3. g3 Nf6 4. Bg2 Nc6 5. h3 *',
            '[ChapterURL "https://lichess.org/study/test/c4"]\n[ChapterName "QGD"]\n\n'
            '1. d4 d5 2. c4 (2. Nf3 c6 3. c4 { Transposes }) '
            '2... e6 (2... Nf6 3. Nf3 e6 4. Nc3 Be7 { Transposes }) 3. Nf3 Nf6 4. Nc3 Be7 { Transposes } *',
            '[ChapterURL "https://lichess.org/study/test/c5"]\n[ChapterName "Slav"]\n\n'
            '1. d4 d5 2. c4 c6 3. Nf3 { Transposes } *',
        ]
    )
    g = graph(tmp_path, pgn_text)
    cw, rl = study_transposition_checks(tmp_path / 'fixture.pgn', (), True, g, {}, {})
    by_reason = {(r['reason'], r['chapter']): r for r in cw}
    assert ('no_match', 'c2') in by_reason
    assert ('unanswered_target', 'c4') in by_reason
    assert ('continues_after_comment', 'c2') in by_reason
    assert by_reason[('continues_after_comment', 'c2')]['continuation_coverage'] == 'unique'
    # Opponent-turn shared endpoint (after 3.Nc3 in Slav) must NOT warn
    assert not any(r['chapter'] == 'c5' for r in cw)
    # Negated and descriptive continuing comments must NOT warn
    assert not any('Avoid transposing' in r['comment'] or 'Rubinstein' in r['comment'] for r in cw)

    rl_by_pos = {r['position']: r for r in rl}
    conflict_pos = position('e4 c5 Nc3 Nc6 g3 Nf6 Bg2 d6')
    assert conflict_pos in rl_by_pos
    assert rl_by_pos[conflict_pos]['has_conflict'] is True
    assert rl_by_pos[conflict_pos]['relation'] == 'divergent'
    # c3's 1-move agreeing 5.h3 leaf bridge must be ignored; only c1 and c2 remain
    assert rl_by_pos[conflict_pos]['chapters'] == ['c1', 'c2']
    # Identical subtree at 1.e4 c5 2.c3 Nf6 3.e5 Nd5 4.d4 cxd4 (in c2 and c3)
    ident_pos = position('e4 c5 c3 Nf6 e5 Nd5 d4 cxd4')
    assert ident_pos in rl_by_pos
    assert rl_by_pos[ident_pos]['relation'] == 'identical'
    assert rl_by_pos[ident_pos]['has_conflict'] is False
    assert rl_by_pos[ident_pos]['redundant_moves'] == 3  # cxd4, d6, Nf3

    # Verify exclusion hides the excluded branch so c2/c3 identical duplicate disappears
    excl = f"c3:{position('e4 c5 d4 cxd4 c3 Nf6 e5')}:f6d5"
    _, rl_excl = study_transposition_checks(tmp_path / 'fixture.pgn', [excl], True, g, {}, {})
    assert ident_pos not in {r['position'] for r in rl_excl}

    # Verify disjoint opponent replies at a shared position are NOT flagged as redundant
    disjoint_pgn = '\n\n'.join(
        [
            '[ChapterURL "https://lichess.org/study/test/d1"]\n[ChapterName "D1"]\n\n'
            '1. e4 c5 2. Nc3 Nc6 3. g3 g6 4. Bg2 Bg7 *',
            '[ChapterURL "https://lichess.org/study/test/d2"]\n[ChapterName "D2"]\n\n'
            '1. e4 c5 2. Nc3 d6 3. g3 Nc6 4. Bg2 Nf6 5. d3 *',
        ]
    )
    disjoint_dir = tmp_path / 'disjoint'
    disjoint_dir.mkdir()
    gd = graph(disjoint_dir, disjoint_pgn)
    _, rl_disjoint = study_transposition_checks(disjoint_dir / 'fixture.pgn', (), True, gd, {}, {})
    assert rl_disjoint == []


def test_alternatives_show_order_sensitive_sources_and_summary_warnings(tmp_path, monkeypatch):
    """Same-chapter competing moves via different move orders render exact routes and summary warnings."""
    pgn_text = (
        '[ChapterURL "https://lichess.org/study/test/w8"]\n[ChapterName "Closed Sicilian"]\n\n'
        '1. e4 c5 2. Nc3 Nc6 (2... d6 3. g3 Nc6 4. Bg2 Nf6 5. Nge2 g6) '
        '3. g3 Nf6 4. Bg2 d6 5. h3 g6 *'
    )
    tables = {
        position('e4 c5 Nc3'): data(550, 0, 450, [('b8c6', 300, 0, 200), ('d7d6', 200, 0, 200)]),
        position('e4 c5 Nc3 Nc6 g3'): data(550, 0, 450, [('g8f6', 300, 0, 200)]),
        position('e4 c5 Nc3 Nc6 g3 Nf6 Bg2'): data(550, 0, 450, [('d7d6', 300, 0, 200)]),
        position('e4 c5 Nc3 d6 g3'): data(550, 0, 450, [('b8c6', 300, 0, 200)]),
        position('e4 c5 Nc3 d6 g3 Nc6 Bg2'): data(550, 0, 450, [('g8f6', 300, 0, 200)]),
        position('e4 c5 Nc3 Nc6 g3 Nf6 Bg2 d6 h3'): data(650, 0, 350, [('g7g6', 300, 0, 100)]),
        position('e4 c5 Nc3 Nc6 g3 Nf6 Bg2 d6 h3 g6'): data(650, 0, 350),
        position('e4 c5 Nc3 Nc6 g3 Nf6 Bg2 d6 Nge2'): data(450, 0, 550, [('g7g6', 100, 0, 200)]),
        position('e4 c5 Nc3 Nc6 g3 Nf6 Bg2 d6 Nge2 g6'): data(450, 0, 550),
    }
    path, _, saved = _score_and_companions(tmp_path, monkeypatch, pgn_text, tables)
    [alt] = saved['alternatives']
    by_san = {o['san']: o for o in alt['options']}
    assert by_san['h3']['sources'] == [{'chapter': 'w8', 'path': ['e4', 'c5', 'Nc3', 'Nc6', 'g3', 'Nf6', 'Bg2', 'd6']}]
    assert by_san['Nge2']['sources'] == [
        {'chapter': 'w8', 'path': ['e4', 'c5', 'Nc3', 'd6', 'g3', 'Nc6', 'Bg2', 'Nf6']}
    ]

    generate([path])
    full = (tmp_path / 'report.md').read_text(encoding='utf-8')
    summary = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert 'via [1. e4 c5 2. Nc3 Nc6 3. g3 Nf6 4. Bg2 d6]' in full
    assert 'via [1. e4 c5 2. Nc3 d6 3. g3 Nc6 4. Bg2 Nf6]' in full
    assert '<summary>Transposition warnings (1)</summary>' in summary
    assert '[All transposition details and warnings](report.md#white-transpositions-issues)' in summary
    assert 'own-move conflict' in full
    _check_links(tmp_path)


def test_continues_after_comment_coverage_and_rendering(tmp_path):
    """Verify covered, partial, and unique continuation coverage labels on bare transposition comments."""
    from repertoire.report.links import Chapters

    pgn_text = '\n\n'.join(
        [
            '[ChapterURL "https://lichess.org/study/test/m1"]\n[ChapterName "Main"]\n\n'
            # Covers 1.c4 e5 2.g3 Nf6 3.Nc3 Bb4, and partially covers 1.d4 Nf6 2.c4 e6 3.Nc3 Bb4 -> O-O
            '1. c4 e5 2. g3 Nf6 3. Nc3 Bb4 *',
            '[ChapterURL "https://lichess.org/study/test/m2"]\n[ChapterName "PartialBase"]\n\n'
            '1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. e3 O-O 5. Bd3 *',
            '[ChapterURL "https://lichess.org/study/test/m3"]\n[ChapterName "Covered"]\n\n'
            '1. g3 e5 2. c4 Nf6 3. Nc3 { Transposes } 3... Bb4 *',
            '[ChapterURL "https://lichess.org/study/test/m4"]\n[ChapterName "Partial"]\n\n'
            '1. d4 e6 2. c4 Nf6 3. Nc3 Bb4 4. e3 { Transposes } 4... O-O (4... c5 5. Bd3) *',
            '[ChapterURL "https://lichess.org/study/test/m5"]\n[ChapterName "Unique"]\n\n'
            '1. e4 e5 2. Nc3 Nc6 3. g3 { Transposes } 3... Nf6 *',
        ]
    )
    g = graph(tmp_path, pgn_text)
    cw, _ = study_transposition_checks(tmp_path / 'fixture.pgn', (), True, g, {}, {})
    by_ch = {r['chapter']: r for r in cw if r['reason'] == 'continues_after_comment'}
    assert by_ch['m3']['continuation_coverage'] == 'covered'
    assert by_ch['m4']['continuation_coverage'] == 'partial'
    assert by_ch['m5']['continuation_coverage'] == 'unique'

    from repertoire.report.sections import _comment_warning_issue

    refs = Chapters(
        {
            'color': 'white',
            'chapters': [{'id': c['id'], 'name': c['name'], 'url': c['url']} for c in g.chapters],
        }
    )
    assert 'already covered elsewhere (safe to prune)' in _comment_warning_issue(by_ch['m3'], refs)
    assert 'partly unique to this branch (check before pruning)' in _comment_warning_issue(by_ch['m4'], refs)
    assert 'unique to this branch (likely a stray comment)' in _comment_warning_issue(by_ch['m5'], refs)
