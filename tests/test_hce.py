import json

import chess
import pytest
from helpers import position

from repertoire.board_cache import canonical
from repertoire.evals import Evaluation, Store
from repertoire.hce import (
    HceEntry,
    HceStore,
    HceTermValues,
    _owner_factor_values,
    _summarize_scope,
    analyze,
    classify_leaf,
    game_phase,
    parse_eval_output,
    resolve_quiet_target,
    see_score,
)
from repertoire.report.bundle import load
from repertoire.report.generate import generate
from repertoire.report.links import bundle_refs
from repertoire.report.sections import engine_section, hce_profile_section, hce_resolved

SAMPLE_SF16_STDOUT = """\
info string classical evaluation enabled
 Contributing terms for the classical eval:
+------------+-------------+-------------+-------------+
|    Term    |    White    |    Black    |    Total    |
|            |   MG    EG  |   MG    EG  |   MG    EG  |
+------------+-------------+-------------+-------------+
|   Material |  ----  ---- |  ----  ---- | -0.27 -0.06 |
|  Imbalance |  ----  ---- |  ----  ---- |  0.00  0.00 |
|      Pawns |  0.25 -0.01 |  0.12 -0.02 |  0.13  0.01 |
|    Knights | -0.14 -0.14 | -0.11 -0.11 | -0.03 -0.03 |
|    Bishops |  0.02 -0.37 | -0.22 -0.39 |  0.23  0.02 |
|      Rooks |  0.10  0.02 |  0.05  0.00 |  0.05  0.02 |
|     Queens |  0.00  0.00 |  0.00  0.00 |  0.00  0.00 |
|   Mobility |  0.77  1.37 |  0.71  1.30 |  0.06  0.06 |
|King safety |  0.02 -0.14 |  0.42 -0.07 | -0.40 -0.07 |
|    Threats |  0.49  0.54 |  0.15  0.17 |  0.35  0.37 |
|     Passed |  0.00  0.00 |  0.00  0.00 |  0.00  0.00 |
|      Space |  0.21  0.00 |  0.19  0.00 |  0.02  0.00 |
|   Winnable |  ----  ---- |  ----  ---- |  0.00  0.03 |
+------------+-------------+-------------+-------------+
|      Total |  ----  ---- |  ----  ---- |  0.15  0.36 |
+------------+-------------+-------------+-------------+

Classical evaluation   +0.15 (white side)
Final evaluation       +0.13 (white side)
Final evaluation: none (in check)
"""


def _make_entry(
    *,
    ks_w: float = 0.2,
    ks_b: float = 0.3,
    mob_w: float = 0.6,
    mob_b: float = 0.5,
    kn_w: float = 0.0,
    kn_b: float = 0.0,
    bi_w: float = 0.1,
    bi_b: float = 0.0,
    rk_w: float = 0.05,
    rk_b: float = 0.0,
    qn_w: float = 0.0,
    qn_b: float = 0.0,
    th_w: float = 0.2,
    th_b: float = 0.1,
    sp_w: float = 0.15,
    sp_b: float = 0.1,
    pw_w: float = 0.1,
    pw_b: float = 0.05,
    ps_w: float = 0.0,
    ps_b: float = 0.0,
    mat: float = 0.0,
    imb: float = 0.0,
    phase: float = 1.0,
) -> HceEntry:
    def tv(w: float | None, b: float | None, tot: float) -> HceTermValues:
        return HceTermValues(white_mg=w, white_eg=w, black_mg=b, black_eg=b, total_mg=tot, total_eg=tot)

    return HceEntry(
        status='ok',
        phase=phase,
        classical_cp=(ks_w - ks_b) + (mob_w - mob_b),
        terms={
            'Material': tv(None, None, mat),
            'Imbalance': tv(None, None, imb),
            'Pawns': tv(pw_w, pw_b, pw_w - pw_b),
            'Knights': tv(kn_w, kn_b, kn_w - kn_b),
            'Bishops': tv(bi_w, bi_b, bi_w - bi_b),
            'Rooks': tv(rk_w, rk_b, rk_w - rk_b),
            'Queens': tv(qn_w, qn_b, qn_w - qn_b),
            'Mobility': tv(mob_w, mob_b, mob_w - mob_b),
            'King safety': tv(ks_w, ks_b, ks_w - ks_b),
            'Threats': tv(th_w, th_b, th_w - th_b),
            'Passed': tv(ps_w, ps_b, ps_w - ps_b),
            'Space': tv(sp_w, sp_b, sp_w - sp_b),
            'Winnable': tv(None, None, 0.0),
        },
        engine_id='Stockfish 16',
    )


def test_parse_eval_output_handles_classical_table_and_in_check():
    pos_ok = position(
        'e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4 exf4 Nxf4 Nxf4 Bxf4'
    )
    pos_check = position('e4 f6 d4 g5 Qh5+')
    parsed = parse_eval_output(SAMPLE_SF16_STDOUT, [pos_ok, pos_check])
    ok = parsed[pos_ok]
    assert ok['status'] == 'ok'
    assert ok['classical_cp'] == pytest.approx(0.15)
    assert ok['terms']['King safety']['white_mg'] == pytest.approx(0.02)
    assert ok['terms']['King safety']['black_mg'] == pytest.approx(0.42)
    assert ok['terms']['King safety']['total_mg'] == pytest.approx(-0.40)
    assert ok['terms']['Material']['white_mg'] is None
    assert ok['terms']['Material']['total_mg'] == pytest.approx(-0.27)
    assert 0.8 < ok['phase'] <= 1.0
    assert parsed[pos_check]['status'] == 'in_check'
    assert parsed[pos_check]['terms'] == {}


def test_classify_leaf_filters_checks_pending_recaptures_and_winning_captures():
    # Completed recapture 13. Bxf4 is quiet for Black.
    after_bxf4 = position(
        'e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4 exf4 Nxf4 Nxf4 Bxf4'
    )
    before_bxf4 = position(
        'e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4 exf4 Nxf4 Nxf4'
    )
    assert classify_leaf(after_bxf4, before_bxf4, 'c1f4') == 'quiet'

    # Ordinary opening pawn tension (1. e4 d5 -> exd5 has SEE = 0 because Qd8 defends d5) stays quiet.
    scandi = position('e4 d5')
    assert see_score(chess.Board(scandi + ' 0 1'), chess.Move.from_uci('e4d5')) == 0
    assert classify_leaf(scandi, position('e4'), 'd7d5') == 'quiet'

    # In check is excluded.
    assert classify_leaf(position('e4 f6 d4 g5 Qh5+')) == 'in_check'

    # Pending recapture (after 11...exf4, White can recapture on f4) is excluded.
    before_exf4 = position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4')
    after_exf4 = position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4 exf4')
    assert classify_leaf(after_exf4, before_exf4, 'e5f4') == 'pending_recapture'

    # Undefended piece hung to a capture (1. e4 e5 2. Nf3 Qh4 -> Nxh4 has SEE > 0) is excluded.
    hung_queen = position('e4 e5 Nf3 Qh4')
    assert classify_leaf(hung_queen, position('e4 e5 Nf3'), 'd8h4') == 'tactical_capture'


def test_owner_factor_values_combines_piece_activity_and_flips_for_black():
    entry = _make_entry(
        ks_w=0.10, ks_b=0.50, mob_w=0.70, mob_b=0.60, bi_w=0.20, bi_b=-0.10, rk_w=0.10, rk_b=0.05, mat=-0.25
    )
    white_grouped, _ = _owner_factor_values(entry, True)
    black_grouped, _ = _owner_factor_values(entry, False)

    # White piece activity: own = 0.70 + 0.20 + 0.10 = 1.00, opp = 0.60 - 0.10 + 0.05 = 0.55, net = +0.45.
    assert white_grouped['piece_activity'] == pytest.approx((1.00, 0.55, 0.45))
    assert white_grouped['king_safety'] == pytest.approx((0.10, 0.50, -0.40))
    assert white_grouped['material_psqt'] == (None, None, pytest.approx(-0.25))

    # Black swaps own/opp and flips net signs.
    assert black_grouped['piece_activity'] == pytest.approx((0.55, 1.00, -0.45))
    assert black_grouped['king_safety'] == pytest.approx((0.50, 0.10, 0.40))
    assert black_grouped['material_psqt'] == (None, None, pytest.approx(0.25))


def test_bimodal_chapter_summary_captures_p10_p90_and_extremes():
    p_calm = position('e4 e5 Nf3 Nc6 Bc4 Bc5 O-O Nf6 d3 d6')
    p_sharp = position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 h5')
    p_check = position('e4 e5 Qh5 g6 Qxe5+')
    scope = dict(
        id='ch1',
        stops=[
            dict(
                position=p_calm,
                parent_position=position('e4 e5 Nf3 Nc6 Bc4 Bc5 O-O Nf6 d3'),
                move='d7d6',
                type='deviation',
                line='1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5 4.O-O Nf6 5.d3 d6',
                reach=0.70,
                score=0.55,
            ),
            dict(
                position=p_sharp,
                parent_position=position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3'),
                move='h7h5',
                type='deviation',
                line='1.e4 e5 2.Nc3 Nc6 3.g3 Nf6 4.Bg2 Bc5 5.Nge2 d6 6.h3 h5',
                reach=0.25,
                score=0.60,
            ),
            dict(
                position=p_check,
                parent_position=position('e4 e5 Qh5 g6'),
                move='h5e5',
                type='deviation',
                line='1.e4 e5 2.Qh5 g6 3.Qxe5+',
                reach=0.05,
                score=0.90,
            ),
        ],
    )
    entries = {
        p_calm: _make_entry(ks_w=0.40, ks_b=0.40, mob_w=0.60, mob_b=0.55),
        p_sharp: _make_entry(ks_w=-0.50, ks_b=0.30, mob_w=0.20, mob_b=0.70),
    }
    summary = _summarize_scope(scope, True, entries, board_flags={}, overall_means={'king_safety': 0.10})
    assert summary['status'] == 'resolved'
    assert summary['quiet_coverage'] == pytest.approx(0.95)
    assert summary['excluded_in_check_reach'] == pytest.approx(0.05)
    ks = summary['factors']['king_safety']
    assert ks['net']['p10'] == pytest.approx(-0.80)
    assert ks['net']['p90'] == pytest.approx(0.00)
    assert ks['own']['p10'] == pytest.approx(-0.50)
    assert ks['own']['p90'] == pytest.approx(0.40)
    assert ks['delta_vs_overall'] == pytest.approx(ks['net']['mean'] - 0.10)
    assert summary['extremes']['exposed_king'][0]['position'] == p_sharp
    assert summary['extremes']['safest_king'][0]['position'] == p_calm


def test_resolve_quiet_target_walks_pv_to_quiet_horizon_and_handles_fallbacks():
    # Even when ply 0 is quiet, PV walk advances to ply >= 6 (using Chess960 castling UCI normalization too).
    start = position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 g6')
    pv_line = 'g1e2 f8g7 e1h1 d7d6 h2h3 c8e6'
    ev = Evaluation(depth=30, knodes=100, pvs=[{'cp': 31, 'line': pv_line}], source='export', retrieved_at='2026-10-05')
    tgt, src, plies, pv_san = resolve_quiet_target(start, position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2'), 'g7g6', True, ev)
    assert src == 'pv' and plies == 6
    assert pv_san == 'Nge2 Bg7 O-O d6 h3 Be6'
    assert tgt == position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 g6 Nge2 Bg7 O-O d6 h3 Be6')

    # Pending recapture at ply 0 is resolved by walking down the PV.
    before_exf4 = position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4')
    after_exf4 = position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2 Bc5 Nge2 d6 h3 O-O O-O Be6 Kh2 d5 exd5 Nxd5 d3 Qd7 f4 exf4')
    recap_ev = Evaluation(
        depth=30,
        knodes=100,
        pvs=[{'cp': 20, 'line': 'e2f4 d5f4 c1f4 a7a6 d1d2 a8d8'}],
        source='export',
        retrieved_at='2026-10-05',
    )
    tgt2, src2, plies2, _ = resolve_quiet_target(after_exf4, before_exf4, 'e5f4', True, recap_ev)
    assert src2 == 'pv' and plies2 == 6 and tgt2 is not None

    # Forced checkmate along the PV is excluded as pv_terminal.
    mate_start = position('e4 f6 d4 g5')
    mate_ev = Evaluation(
        depth=30, knodes=100, pvs=[{'mate': 1, 'line': 'd1h5'}], source='export', retrieved_at='2026-10-05'
    )
    tgt3, src3, _, _ = resolve_quiet_target(mate_start, position('e4 f6 d4'), 'g7g5', True, mate_ev)
    assert tgt3 is None and src3 == 'pv_terminal'

    # Without a cloud eval, quiet leaf falls back to ply 0.
    tgt4, src4, plies4, pv_san4 = resolve_quiet_target(start, position('e4 e5 Nc3 Nc6 g3 Nf6 Bg2'), 'g7g6', True, None)
    assert tgt4 == start and src4 == 'leaf' and plies4 == 0 and pv_san4 == ''


def test_hce_store_round_trip_and_read_only(tmp_path):
    path = tmp_path / 'hce.sqlite'
    pos = canonical(chess.Board())
    entry = _make_entry(phase=game_phase(chess.Board()))
    with HceStore(path) as store:
        store.put_many({pos: entry})
        assert store.count() == 1
    with HceStore(path, read_only=True) as store:
        loaded = store.read([pos])
        assert loaded[pos]['engine_id'] == 'Stockfish 16'
        assert loaded[pos]['terms']['King safety']['white_mg'] == pytest.approx(0.2)


def test_hce_stage_and_report_rendering_with_and_without_store(tmp_path, monkeypatch, evaluation_store):
    from types import SimpleNamespace

    from helpers import cache_row, data, graph

    from repertoire import budget, character, engine, openings, preparation, ratings, report_insights, vulnerabilities
    from repertoire import score as scoring

    pgn = '[Event "Test: Vienna"]\n[ChapterURL "https://lichess.org/study/test/ch1"]\n\n1. e4 e5 2. Nc3 *\n'
    graph(tmp_path, pgn)
    cache = tmp_path / 'cache'
    cache.mkdir()
    cache_row(cache, position(''), data(50, 0, 50, [('e2e4', 50, 0, 50)]))
    cache_row(cache, position('e4'), data(50, 0, 50, [('e7e5', 50, 0, 50)]))
    cache_row(
        cache,
        position('e4 e5 Nc3'),
        data(
            55,
            0,
            45,
            [
                ('g8f6', 35, 0, 25),
                ('b8c6', 20, 0, 20),
            ],
        ),
    )
    path = tmp_path / 'white.json'
    args = SimpleNamespace(
        command='run',
        pgn=str(tmp_path / 'fixture.pgn'),
        color='white',
        config=None,
        output=str(path.with_suffix('')),
        cache=str(cache),
        offline=True,
        refresh=False,
        prior=[0.5, 0.5, 0.5],
        sparse_threshold=30,
        tolerance=1.0,
    )
    scoring.analyze(args)
    for name, mod in (
        ('vulnerabilities', vulnerabilities),
        ('preparation', preparation),
        ('character', character),
        ('ratings', ratings),
        ('openings', openings),
        ('insights', report_insights),
        ('engine', engine),
        ('hce', None),
    ):
        result = analyze(path, cache) if mod is None else mod.analyze(path, cache)
        path.with_suffix(f'.{name}.json').write_text(json.dumps(result), encoding='utf-8')
    budget.run(path, cache)

    # Without an HCE store, HCE is unresolved and omitted from reports.
    empty = analyze(path, cache)
    assert empty['status'] == 'unresolved_evidence'
    bundle = load([path], require_complete=True)[0]
    assert not hce_resolved(bundle)

    # Add a cloud PV for one stop and leave the other as a quiet leaf fallback.
    pos_nf6 = position('e4 e5 Nc3 Nf6')
    pv_moves = 'g2g3 b8c6 f1g2 f8c5 g1e2 d7d6'
    pv_target = position('e4 e5 Nc3 Nf6 g3 Nc6 Bg2 Bc5 Nge2 d6')
    with Store(evaluation_store) as cloud_store:
        cloud_store.put(
            pos_nf6,
            Evaluation(
                depth=30, knodes=100, pvs=[{'cp': 25, 'line': pv_moves}], source='export', retrieved_at='2026-10-05'
            ),
        )

    store_path = tmp_path / 'populated-hce.sqlite'
    monkeypatch.setattr('repertoire.hce.STORE', store_path)
    entries = {
        pv_target: _make_entry(ks_w=-0.35, ks_b=0.35, mob_w=0.30, mob_b=0.55),
        position('e4 e5 Nc3 Nc6'): _make_entry(ks_w=0.35, ks_b=0.25, mob_w=0.70, mob_b=0.50),
    }
    with HceStore(store_path) as store:
        store.put_many(entries)

    hce_data = analyze(path, cache)
    assert hce_data['status'] == 'resolved'
    overall_hce = hce_data['scopes'][0]
    assert overall_hce['pv_reach'] == pytest.approx(0.60)
    assert overall_hce['leaf_fallback_reach'] == pytest.approx(0.40)
    assert overall_hce['mean_pv_plies'] == pytest.approx(6.0)
    path.with_suffix('.hce.json').write_text(json.dumps(hce_data), encoding='utf-8')

    # Render full report, summary, and chapter pages (verifying all internal anchors and links).
    generate([path])
    loaded = load([path], require_complete=True)[0]
    assert hce_resolved(loaded)
    refs = bundle_refs(loaded)
    assert hce_profile_section(loaded, refs, loaded['vulnerabilities']['overall'], 'overall')
    sec = '\n'.join(engine_section(loaded, refs, 10, anchor='white-engine'))
    assert 'Positional profile where preparation ends (Stockfish 16 HCE)' in sec
    assert 'along the engine PV' in sec
    assert 'PV: g3 Nc6 Bg2 Bc5 Nge2 d6' in sec
    assert 'Most exposed own king' in sec
    assert 'Lowest piece activity' not in sec
    assert 'Chapter positional profiles' in sec
    assert '80%:' in sec
    assert 'You ' in sec and 'Opp ' in sec

    # Summary stays clean (no HCE tables added).
    summary_md = (path.parent / 'summary.md').read_text(encoding='utf-8')
    assert 'Stockfish 16 HCE' not in summary_md

    # Full report and chapter pages contain HCE profiles and glossary definition.
    full_md = (path.parent / 'report.md').read_text(encoding='utf-8')
    assert '<a id="def-hce"></a>' in full_md
    assert 'Positional profile where preparation ends (Stockfish 16 HCE)' in full_md
    ch_pages = list((path.parent / 'chapters').glob('W*.md'))
    assert ch_pages
    assert any(
        'Positional profile where preparation ends (Stockfish 16 HCE)' in p.read_text(encoding='utf-8')
        for p in ch_pages
    )
