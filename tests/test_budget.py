import io
import json
from types import SimpleNamespace

import chess.pgn
import httpx
import pytest
from helpers import cache_row, data, graph, position

from repertoire import budget, build
from repertoire import score as cli
from repertoire.board_cache import position_of
from repertoire.context import AnalysisContext
from repertoire.graph import chapter_ids, parse_games

# 1...d6 and 1...Nf6 both reach the Pirc position after 2.d4, which only the Pirc chapter answers (3.Nc3); the
# Alekhine chapter ends there. 2.Bc4 is a side variation that loses to 2.Nf3.
CHAPTERS = (
    '[ChapterURL "https://lichess.org/study/test/pirc"]\n[ChapterName "Pirc"]\n\n'
    '1. e4 d6 2. d4 Nf6 3. Nc3 *\n\n'
    '[ChapterURL "https://lichess.org/study/test/alekhine"]\n[ChapterName "Alekhine"]\n\n'
    '1. e4 Nf6 2. d4 d6 *\n\n'
    '[ChapterURL "https://lichess.org/study/test/open"]\n[ChapterName "Open games"]\n\n'
    '1. e4 { [%cal Ge2e4] main idea } e5 2. Nf3 $1 { develops } (2. Bc4 { rare idea }) *'
)
PIRC = position('e4 d6 d4 Nf6')


def score(tmp_path, monkeypatch, replies, extra_tables=None):
    """Score the chapters offline, with the given reply counts after 1.e4 and custom tables elsewhere."""
    monkeypatch.setattr(httpx.Client, 'request', lambda *a, **k: pytest.fail('Budget analysis must stay offline'))
    g = graph(tmp_path, CHAPTERS)
    cache = tmp_path / 'cache'
    cache.mkdir(exist_ok=True)
    tables = {
        position('e4'): [(m, n // 2, 0, n - n // 2) for m, n in replies.items()],
        position('e4 d6 d4'): [('g8f6', 50, 0, 50)],
        position('e4 Nf6 d4'): [('d7d6', 40, 0, 60)],
        position('e4 e5 Nf3'): [('b8c6', 60, 0, 40), ('d7d6', 30, 0, 10)],
        position('e4 e5 Bc4'): [('g8f6', 20, 0, 80)],
        position('e4 d6 d4 Nf6 Nc3'): [('g7g6', 70, 0, 30)],
    }
    if extra_tables:
        tables.update(extra_tables)
    for k in [*g.nodes, position('e4 e5 Bc4')]:
        rows = tables.get(k, [])
        totals = [sum(r[i] for r in rows) for i in (1, 2, 3)] if rows else [50, 0, 50]
        cache_row(cache, k, data(*totals, rows))
    config = tmp_path / 'config.json'
    config.write_text('{}')
    cli.analyze(
        SimpleNamespace(
            config=str(config),
            pgn=str(tmp_path / 'fixture.pgn'),
            color='white',
            output=str(tmp_path / 'white'),
            command='run',
            cache=str(cache),
            offline=True,
            refresh=False,
            prior=[0.5] * 3,
            sparse_threshold=30,
            tolerance=1,
        )
    )
    return tmp_path / 'white.json', cache


def chess_games(text):
    stream, games = io.StringIO(text), []
    while (game := chess.pgn.read_game(stream)) is not None:
        games.append(game)
    return games


def test_value_pruning_prefers_high_gain_lines_over_low_gain_frequent_lines(tmp_path, monkeypatch):
    # Open games (1...e5) is 90% reach with +14.3pp gain (64.3% vs 50% -> +12.9pp overall for 1 move).
    # Pirc (1...d6, 5% reach) and Alekhine (1...Nf6, 5% reach) both reach 3.Nc3 (70% vs 50% -> +1pp each).
    # Cutting down to 2 moves keeps {start (1.e4), 1...e5 (2.Nf3)} and cuts the two 5% branches.
    path, cache = score(tmp_path, monkeypatch, {'e7e5': 900, 'd7d6': 50, 'g8f6': 50})
    result = budget.Budget(AnalysisContext(path), cache)
    assert len(result.decisions) == 5

    level = result.level(2)
    row = result.row(level)
    assert (row['decisions'], row['dropped']) == (2, 3)
    assert position('e4 e5') in result.kept(level)
    assert position('e4 d6') in level.cut and position('e4 Nf6') in level.cut and PIRC in level.cut
    assert row['leaving_earlier'] == pytest.approx(0.1)
    assert row['marginal_cost_pp'] is not None and row['marginal_cost_pp'] > 0

    details = result.details(level)
    assert {c['position']: c['decisions_dropped'] for c in details['cuts']} == {
        position('e4 d6'): 2,
        position('e4 Nf6'): 1,
    }
    # The cuts' costs add up exactly to the change in score.
    assert sum(c['cost_pp'] for c in details['cuts']) == pytest.approx(-row['change_pp'])
    assert all(c['cost_per_move_pp'] == pytest.approx(c['cost_pp'] / c['decisions_dropped']) for c in details['cuts'])

    # Kept moves are monotonically non-decreasing across budgets.
    kept = [result.row(result.level(b))['decisions'] for b in (1, 2, 3, 4, 5, None)]
    assert kept == sorted(kept)

    # Now flip the value: make 1...e5 2.Nf3 score 50% (zero gain) despite 90% reach,
    # while 1...d6 2.d4 Nf6 3.Nc3 scores 85% (+35pp gain on 5% reach -> +1.75pp!).
    # Value-per-move pruning at budget=3 must cut 1...e5 (0 gain!) and KEEP 1...d6 -> 3.Nc3!
    flipped = tmp_path / 'flipped'
    flipped.mkdir()
    path2, cache2 = score(
        flipped,
        monkeypatch,
        {'e7e5': 900, 'd7d6': 50, 'g8f6': 50},
        extra_tables={
            position('e4 e5 Nf3'): [('b8c6', 50, 0, 50)],
            position('e4 d6 d4 Nf6 Nc3'): [('g7g6', 85, 0, 15)],
        },
    )
    res2 = budget.Budget(AnalysisContext(path2), cache2)
    lv2 = res2.level(4)
    kept2 = res2.kept(lv2)
    assert position('e4 e5') not in kept2
    assert position('e4 d6') in kept2 and position('e4 Nf6') in kept2 and PIRC in kept2
    lv3 = res2.level(3)
    kept3 = res2.kept(lv3)
    assert position('e4 e5') not in kept3 and PIRC in kept3


def test_trimmed_pgn_keeps_comments_drops_lost_alternatives_and_leaves_the_source(tmp_path, monkeypatch):
    path, cache = score(tmp_path, monkeypatch, {'e7e5': 900, 'd7d6': 50, 'g8f6': 50})
    source = tmp_path / 'fixture.pgn'
    original = source.read_bytes()
    value = budget.run(path, cache, 2)
    text = (tmp_path / 'trimmed' / 'white-2-moves.pgn').read_text(encoding='utf-8')
    assert source.read_bytes() == original
    assert '{ [%cal Ge2e4] main idea }' in text and '$1' in text and '{ develops }' in text
    assert '[ChapterName "Open games"]' in text
    # The lost side variation and the cut lines are gone.
    assert 'Bc4' not in text and 'rare idea' not in text and 'Nc3' not in text and 'd6' not in text
    assert value['at_budget']['never_reached'] == 1
    assert value['validation']['trimmed_pgn_reproduces_repertoire']
    # The Alekhine chapter keeps only 1.e4, which the Pirc chapter before it already has.
    assert value['at_budget']['pgn']['chapters_left_out'] == ['alekhine']
    assert [g.headers['ChapterName'] for g in chess_games(text)] == ['Pirc', 'Open games']

    full = budget.run(path, cache, 250)
    assert not (tmp_path / 'trimmed' / 'white-2-moves.pgn').exists()
    every = (tmp_path / 'trimmed' / 'white-250-moves.pgn').read_text(encoding='utf-8')
    assert 'Nc3' in every and 'Bc4' not in every
    assert full['levels'][-1]['dropped'] == 0


def test_kept_line_recorded_only_below_a_cut_moves_to_a_route_that_reaches_it(tmp_path, monkeypatch):
    # 1...d6 is rare (2%) and 1...Nf6 common (28%): at budget=4, cutting 1...d6 drops only 1 move for tiny loss,
    # keeping 1...Nf6 2.d4 d6 and 3.Nc3 (which was recorded only in the Pirc chapter after 1...d6).
    path, cache = score(tmp_path, monkeypatch, {'e7e5': 700, 'd7d6': 20, 'g8f6': 280})
    value, text = budget.analyze(path, cache, 4)
    assert [m['position'] for m in value['at_budget']['pgn']['moved']] == [PIRC]
    games = {g.headers['ChapterName']: g for g in chess_games(text)}
    alekhine = games['Alekhine'].accept(chess.pgn.StringExporter(headers=False, comments=False))
    assert alekhine.startswith('1. e4 Nf6 2. d4 d6 3. Nc3')
    assert 'd6 2. d4' not in games['Pirc'].accept(chess.pgn.StringExporter(headers=False))
    # Read back and scored from scratch, the trimmed PGN gives the trimmed repertoire's score.
    trimmed = tmp_path / 'rescored'
    trimmed.mkdir()
    (trimmed / 'fixture.pgn').write_text(text, encoding='utf-8')
    (trimmed / 'config.json').write_text('{}')
    cli.analyze(
        SimpleNamespace(
            config=str(trimmed / 'config.json'),
            pgn=str(trimmed / 'fixture.pgn'),
            color='white',
            output=str(trimmed / 'white'),
            command='run',
            cache=str(cache),
            offline=True,
            refresh=False,
            prior=[0.5] * 3,
            sparse_threshold=30,
            tolerance=1,
        )
    )
    rescored = json.loads((trimmed / 'white.json').read_text())['overall']
    row = next(r for r in value['levels'] if r['budget'] == 4)
    assert rescored['raw_empirical_score'] == pytest.approx(row['score']['raw_empirical_score'], abs=1e-12)


def test_budget_validation_legacy_rejection_and_ladder():
    assert budget.budget_from_config({}) == budget.DEFAULT_BUDGET == 250
    assert budget.budget_from_config({'move_budget': 400}) == 400
    for bad in (0, -5, 'many', True, 2.5):
        with pytest.raises(ValueError, match='move_budget'):
            budget.budget_from_config({'move_budget': bad})
    for legacy in ('coverage_goal', 'critical_coverage'):
        with pytest.raises(ValueError, match=legacy):
            budget.budget_from_config({legacy: 300})
    assert budget.budgets(250, 900) == [100, 150, 200, 250, 300, 400, 500, 600, None]
    assert budget.budgets(275, 900) == [100, 150, 200, 250, 275, 300, 400, 500, 600, None]
    assert budget.budgets(250, 5) == [250, None]
    assert budget.budgets(2, 5) == [2, None]


def test_pinned_lines_survive_tight_budget_with_their_routes(tmp_path, monkeypatch):
    # Pinning PIRC (1.e4 d6 2.d4 Nf6) forces 3.Nc3 and at least one route (2.d4) to remain kept even at budget=3.
    path, cache = score(tmp_path, monkeypatch, {'e7e5': 900, 'd7d6': 50, 'g8f6': 50})
    value, text = budget.analyze(path, cache, budget=3, keep=[{'path': ['e4', 'd6', 'd4', 'Nf6']}])
    assert 'Nc3' in text
    assert [p['position'] for p in value['at_budget']['pinned']] == [PIRC]
    assert value['validation']['trimmed_pgn_reproduces_repertoire']
    assert value['validation']['costs_reproduce_change']


def test_chapter_ids_match_the_graph(tmp_path):
    text = '1. e4 *\n\n1. d4 *\n\n[ChapterURL "https://lichess.org/study/x/same"]\n\n1. c4 *\n\n'
    text += '[ChapterURL "https://lichess.org/study/x/same"]\n\n1. Nf3 *'
    games = chess_games(text)
    assert chapter_ids(games, {'2'}) == ['1', None, 'same', 'same-copy-3']
    assert [c['id'] for c in parse_games(chess_games(text), {'2'}).chapters] == ['1', 'same', 'same-copy-3']


def test_changing_budget_keep_or_notations_reruns_only_budget_and_render(tmp_path, monkeypatch):
    monkeypatch.setattr(httpx.Client, 'request', lambda *a, **k: pytest.fail('Batch must stay offline'))
    text = '1. e4 e5 2. Nf3 Nc6 *\n\n1. d4 d5 2. c4 e6 *'
    white, black = tmp_path / 'white.pgn', tmp_path / 'black.pgn'
    white.write_text(text)
    black.write_text(text)
    cache = tmp_path / 'cache'
    cache.mkdir()
    for k, n in graph(tmp_path, text).nodes.items():
        size = 100 // max(1, len(n.edges))
        cache_row(cache, k, data(50, 0, 50, [(m, size // 2, 0, size // 2) for m in n.edges]))
    configs = {color: tmp_path / f'{color}.config.json' for color in ('white', 'black')}
    for path in configs.values():
        path.write_text('{"policy": {}}')

    def run():
        return build.build(
            white,
            black,
            white_config=configs['white'],
            black_config=configs['black'],
            directory=tmp_path / 'data',
            cache=cache,
            offline=True,
        )

    run()
    assert (tmp_path / 'trimmed' / 'white-250-moves.pgn').is_file()
    score_bytes = (tmp_path / 'data' / 'white.json').read_bytes()

    configs['white'].write_text('{"policy": {}, "move_budget": 1}')
    changed = run()
    assert {s['step'] for s in changed['steps'] if s['status'] == 'built'} == {'white.budget', 'render'}
    assert (tmp_path / 'data' / 'white.json').read_bytes() == score_bytes
    assert (tmp_path / 'trimmed' / 'white-1-moves.pgn').is_file()
    assert not (tmp_path / 'trimmed' / 'white-250-moves.pgn').exists()
    assert json.loads((tmp_path / 'data' / 'white.json').read_text())['manifest']['configuration'] == {'policy': {}}
    report = (tmp_path / 'report.md').read_text(encoding='utf-8')
    assert '[white-1-moves.pgn](trimmed/white-1-moves.pgn)' in report and '**1 move** (your budget)' in report
    assert '[Trimmed PGN](trimmed/white-1-moves.pgn)' in (tmp_path / 'summary.md').read_text(encoding='utf-8')

    configs['white'].write_text(json.dumps({'policy': {}, 'move_budget': 1, 'keep': [{'path': ['e4', 'e5']}]}))
    pinned = run()
    assert {s['step'] for s in pinned['steps'] if s['status'] == 'built'} == {'white.budget', 'render'}
    assert (tmp_path / 'data' / 'white.json').read_bytes() == score_bytes

    configs['white'].write_text(
        json.dumps({'policy': {}, 'move_budget': 1, 'keep': [{'path': ['e4', 'e5']}], 'trimmed_pgn_notations': True})
    )
    notated = run()
    assert {s['step'] for s in notated['steps'] if s['status'] == 'built'} == {'white.budget', 'render'}
    assert (tmp_path / 'data' / 'white.json').read_bytes() == score_bytes
    assert position_of(position('e4')) == position('e4')


def test_trimmed_pgn_notations_applies_managed_nags_and_preserves_other_nags(tmp_path, monkeypatch, evaluation_store):
    from repertoire.evals import Store
    from repertoire.report.bundle import load
    from repertoire.report.links import bundle_refs
    from repertoire.report.sections import budget_section

    monkeypatch.setattr(httpx.Client, 'request', lambda *a, **k: pytest.fail('Must stay offline'))
    pgn_text = (
        '[ChapterURL "https://lichess.org/study/test/main"]\n[ChapterName "Main"]\n\n'
        '1. e4 $14 e5 $6 2. Nc3 $1 Nf6 3. Bc4 $1 Nxe4 *\n'
    )
    g = graph(tmp_path, pgn_text)
    cache = tmp_path / 'cache'
    cache.mkdir()
    for k, _n in g.nodes.items():
        if k == position('e4'):
            cache_row(cache, k, data(50, 0, 50, [('e7e5', 50, 0, 50)]))
        elif k == position('e4 e5 Nc3'):
            cache_row(cache, k, data(50, 0, 50, [('g8f6', 50, 0, 50)]))
        elif k == position('e4 e5 Nc3 Nf6 Bc4'):
            cache_row(cache, k, data(50, 0, 50, [('f6e4', 50, 0, 50)]))
        else:
            cache_row(cache, k, data(50, 0, 50))

    with Store(evaluation_store) as store:
        store.put(
            position(''),
            {
                'depth': 30,
                'knodes': 10,
                'pvs': [{'cp': 70, 'line': 'e2e4'}, {'cp': -50, 'line': 'd2d4'}],
                'source': 'export',
                'retrieved_at': 'now',
            },
        )
        store.put(
            position('e4'),
            {'depth': 30, 'knodes': 10, 'pvs': [{'cp': 70, 'line': 'c7c5'}], 'source': 'export', 'retrieved_at': 'now'},
        )
        store.put(
            position('e4 e5'),
            {
                'depth': 30,
                'knodes': 10,
                'pvs': [{'cp': 260, 'line': 'g1f3'}],
                'source': 'export',
                'retrieved_at': 'now',
            },
        )
        store.put(
            position('e4 e5 Nc3'),
            {
                'depth': 30,
                'knodes': 10,
                'pvs': [{'cp': 225, 'line': 'g8f6'}],
                'source': 'export',
                'retrieved_at': 'now',
            },
        )
        store.put(
            position('e4 e5 Nc3 Nf6'),
            {
                'depth': 30,
                'knodes': 10,
                'pvs': [{'cp': 225, 'line': 'f1c4'}],
                'source': 'export',
                'retrieved_at': 'now',
            },
        )
        store.put(
            position('e4 e5 Nc3 Nf6 Bc4'),
            {
                'depth': 30,
                'knodes': 10,
                'pvs': [{'cp': 225, 'line': 'b8c6'}],
                'source': 'export',
                'retrieved_at': 'now',
            },
        )
        store.put(
            position('e4 e5 Nc3 Nf6 Bc4 Nxe4'),
            {
                'depth': 30,
                'knodes': 10,
                'pvs': [{'cp': 370, 'line': 'd1e2'}],
                'source': 'export',
                'retrieved_at': 'now',
            },
        )

    cfg = tmp_path / 'config.json'
    cfg.write_text('{}')
    cli.analyze(
        SimpleNamespace(
            config=str(cfg),
            pgn=str(tmp_path / 'fixture.pgn'),
            color='white',
            output=str(tmp_path / 'white'),
            command='run',
            cache=str(cache),
            offline=True,
            refresh=False,
            prior=[0.5] * 3,
            sparse_threshold=30,
            tolerance=1.0,
        )
    )
    path = tmp_path / 'white.json'

    off_value, off_text = budget.analyze(path, cache, budget=100, notations=False)
    assert off_value['at_budget']['pgn']['notations']['enabled'] is False
    assert '$4' not in off_text and '$14' in off_text

    on_value, on_text = budget.analyze(path, cache, budget=100, notations=True)
    assert on_value['validation']['trimmed_pgn_reproduces_repertoire'] is True
    nstats = on_value['at_budget']['pgn']['notations']
    assert nstats == {
        'enabled': True,
        'applied': True,
        'added': 2,
        'updated': 1,
        'removed': 1,
        'unchanged': 1,
        'preserved_unverified': 1,
        'nodes_changed': 4,
    }
    parsed = chess.pgn.read_game(io.StringIO(on_text))
    assert parsed is not None
    nodes = []
    cur = parsed
    while cur.variations:
        cur = cur.variations[0]
        nodes.append((cur.move.uci(), set(cur.nags)))
    assert nodes == [
        ('e2e4', {1, 14}),
        ('e7e5', {4}),
        ('b1c3', set()),
        ('g8f6', set()),
        ('f1c4', {1}),
        ('f6e4', {2}),
    ]
    path.with_suffix('.budget.json').write_text(json.dumps(on_value))
    bundle = load([path], strict=False)[0]
    bud_md = '\n'.join(budget_section(bundle, bundle_refs(bundle), 10))
    assert 'Engine move evaluation notations (!, !?, ?!, ?, ??) were applied to the trimmed PGN' in bud_md


def test_apply_move_notations_preserves_existing_good_move_between_5_and_10_pp():
    from repertoire.budget import apply_move_notations
    from repertoire.evals import Evaluation

    g_annotated = chess.pgn.read_game(io.StringIO('1. e4 $1 e5 *\n'))
    g_plain = chess.pgn.read_game(io.StringIO('1. e4 e5 *\n'))
    assert g_annotated is not None and g_plain is not None

    evals = {
        position(''): Evaluation(
            depth=30,
            knodes=10,
            pvs=[{'cp': 40, 'line': 'e2e4'}, {'cp': -40, 'line': 'd2d4'}],
            source='export',
            retrieved_at='now',
        ),
        position('e4'): Evaluation(
            depth=30,
            knodes=10,
            pvs=[{'cp': 40, 'line': 'e7e5'}],
            source='export',
            retrieved_at='now',
        ),
        position('e4 e5'): Evaluation(
            depth=30,
            knodes=10,
            pvs=[{'cp': 40, 'line': 'g1f3'}],
            source='export',
            retrieved_at='now',
        ),
    }

    stats_annotated = apply_move_notations([g_annotated], evals)
    assert stats_annotated['unchanged'] == 2 and stats_annotated['nodes_changed'] == 0
    assert chess.pgn.NAG_GOOD_MOVE in g_annotated.variations[0].nags

    stats_plain = apply_move_notations([g_plain], evals)
    assert stats_plain['unchanged'] == 2 and stats_plain['nodes_changed'] == 0
    assert chess.pgn.NAG_GOOD_MOVE not in g_plain.variations[0].nags


def test_apply_move_notations_interesting_move_upgrade_and_preservation():
    from repertoire.budget import apply_move_notations
    from repertoire.evals import Evaluation

    g = chess.pgn.read_game(io.StringIO('1. e4 $5 e5 $6 2. Nc3 $5 Nf6 $5 *\n'))
    assert g is not None
    evals = {
        position(''): Evaluation(
            depth=30, knodes=10, pvs=[{'cp': 20, 'line': 'e2e4'}], source='export', retrieved_at='now'
        ),
        position('e4'): Evaluation(
            depth=30, knodes=10, pvs=[{'cp': 20, 'line': 'c7c5'}], source='export', retrieved_at='now'
        ),
        position('e4 e5'): Evaluation(
            depth=30, knodes=10, pvs=[{'cp': 100, 'line': 'g1f3'}], source='export', retrieved_at='now'
        ),
        position('e4 e5 Nc3'): Evaluation(
            depth=30, knodes=10, pvs=[{'cp': 20, 'line': 'b8c6'}], source='export', retrieved_at='now'
        ),
        position('e4 e5 Nc3 Nf6'): Evaluation(
            depth=30, knodes=10, pvs=[{'cp': 160, 'line': 'f1c4'}], source='export', retrieved_at='now'
        ),
    }
    db_gains = {
        (position('e4'), 'e7e5'): (7.0, 3.5),
    }
    stats = apply_move_notations([g], evals, db_gains=db_gains)
    assert stats['updated'] == 2 and stats['unchanged'] == 2 and stats['nodes_changed'] == 2
    n1 = g.variations[0]
    n2 = n1.variations[0]
    n3 = n2.variations[0]
    n4 = n3.variations[0]
    assert set(n1.nags) == {chess.pgn.NAG_SPECULATIVE_MOVE}
    assert set(n2.nags) == {chess.pgn.NAG_SPECULATIVE_MOVE}
    assert set(n3.nags) == {chess.pgn.NAG_SPECULATIVE_MOVE}
    assert set(n4.nags) == {chess.pgn.NAG_MISTAKE}


def test_chapter_budget_scores_overall_impact_and_report_sections(tmp_path, monkeypatch):
    from repertoire.report.generate import generate

    path, cache = score(tmp_path, monkeypatch, {'e7e5': 900, 'd7d6': 50, 'g8f6': 50})
    value = budget.run(path, cache, 2)
    by_id = {c['id']: c for c in value['at_budget']['chapters']}

    # Open games (1...e5, 90% reach) is completely kept at budget=2: score unchanged, 0% leaving earlier.
    open_ch = by_id['open']
    assert open_ch['kept'] == open_ch['decisions']
    assert open_ch['leaving_earlier'] == pytest.approx(0.0)
    assert open_ch['change_pp'] == pytest.approx(0.0)
    assert open_ch['overall_impact_pp'] == pytest.approx(0.0)
    assert open_ch['score']['raw_empirical_score'] == pytest.approx(
        open_ch['levels'][-1]['score']['raw_empirical_score'], abs=1e-12
    )

    # Pirc (1...d6, 5% reach) has its entry position cut at budget=2: 100% of chapter games leave earlier,
    # scoring its entry database baseline (50%) instead of the full chapter score (70%), for -1.0pp overall impact.
    pirc_ch = by_id['pirc']
    assert pirc_ch['leaving_earlier'] == pytest.approx(1.0)
    assert pirc_ch['score']['raw_empirical_score'] == pytest.approx(0.5)
    assert pirc_ch['levels'][-1]['score']['raw_empirical_score'] == pytest.approx(0.7)
    assert pirc_ch['change_pp'] == pytest.approx(-20.0)
    assert pirc_ch['overall_impact_pp'] == pytest.approx(-1.0)
    assert [r['kept'] for r in pirc_ch['levels']] == sorted(r['kept'] for r in pirc_ch['levels'])

    # Render full report + chapter pages and verify all new tables and columns.
    generate([path], tmp_path / 'report.md', tmp_path / 'summary.md', strict=False)
    main_md = (tmp_path / 'report.md').read_text(encoding='utf-8')
    assert '| Move budget | Your moves | Games leaving prep earlier | Score | Change | Marginal value |' in main_md
    assert 'pp/move' in main_md
    assert '| Line | Reach | Moves dropped | Cost | Cost per move |' in main_md
    assert '| Chapter | Moves kept | Share kept | New repertoire score | Overall impact |' in main_md
    assert '50.0%<br>-20.0%' in main_md

    pirc_md = (tmp_path / 'chapters' / 'W1.md').read_text(encoding='utf-8')
    assert '[Move budget](#white-chapter-1-budget)' in pirc_md
    assert '## Move budget' in pirc_md
    assert '| Move budget | Chapter moves | Games leaving prep earlier | Score | Change |' in pirc_md
    assert '**Where preparation now ends at 2 moves**' in pirc_md
    assert '[Overall move budget](../report.md#white-budget)' in pirc_md
    assert '[white-2-moves.pgn](../trimmed/white-2-moves.pgn)' in pirc_md

    alekhine_md = (tmp_path / 'chapters' / 'W2.md').read_text(encoding='utf-8')
    assert '## Move budget' in alekhine_md
    assert 'left out of the trimmed PGN' in alekhine_md


def test_repetition_loop_kept_or_cut_as_a_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(httpx.Client, 'request', lambda *a, **k: pytest.fail('Must stay offline'))
    # Loop: 1.e4 e5 2.Nc3 Qf6 3.Nd5 Qd8 4.Nc3 returns to 1.e4 e5 2.Nc3.
    pgn_text = (
        '[ChapterURL "https://lichess.org/study/test/loop"]\n[ChapterName "Loop"]\n\n'
        '1. e4 e5 2. Nc3 Qf6 3. Nd5 Qd8 4. Nc3 *\n'
    )
    g = graph(tmp_path, pgn_text)
    cache = tmp_path / 'cache'
    cache.mkdir()
    tables = {
        position('e4'): [('e7e5', 50, 0, 50)],
        position('e4 e5 Nc3'): [('d8f6', 50, 0, 50), ('g8f6', 50, 0, 50)],
        position('e4 e5 Nc3 Qf6 Nd5'): [('f6d8', 50, 0, 50), ('f6c6', 30, 0, 70)],
    }
    for k in g.nodes:
        rows = tables.get(k, [])
        totals = [sum(r[i] for r in rows) for i in (1, 2, 3)] if rows else [50, 0, 50]
        cache_row(cache, k, data(*totals, rows))
    cfg = tmp_path / 'config.json'
    cfg.write_text('{}')
    cli.analyze(
        SimpleNamespace(
            config=str(cfg),
            pgn=str(tmp_path / 'fixture.pgn'),
            color='white',
            output=str(tmp_path / 'white'),
            command='run',
            cache=str(cache),
            offline=True,
            refresh=False,
            prior=[0.5] * 3,
            sparse_threshold=30,
            tolerance=1,
        )
    )
    path = tmp_path / 'white.json'
    for b in (1, 2, 3, 10):
        value, _text = budget.analyze(path, cache, budget=b)
        assert value['validation']['costs_reproduce_change']
        assert value['validation']['trimmed_pgn_reproduces_repertoire']
