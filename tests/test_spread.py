import itertools
import math

import pytest
from helpers import data, graph, position

from repertoire.preparation import Evaluator, chess_facts, stopping_rows
from repertoire.report.format import spread_display
from repertoire.report_insights import branch_score_spread
from repertoire.sharpness import recursive_wdl, summarize
from repertoire.spread import assert_outcomes, mixture, recursive_spread, stopping_counts, variance_bounds


def test_same_outcome_volatility_can_hide_very_different_reply_spreads():
    uniform = mixture([(0.5, stopping_counts([50, 0, 50], True))] * 2)
    uneven = mixture([(0.5, stopping_counts([90, 0, 10], True)), (0.5, stopping_counts([10, 0, 90], True))])
    assert uniform['mean_score'] == uneven['mean_score'] == 0.5
    assert uniform['outcome_variance'] == pytest.approx(uneven['outcome_variance'])
    assert uniform['variance'] == 0
    assert uneven['standard_deviation'] == pytest.approx(0.4)
    assert uneven['variance'] + uneven['within_stop_outcome_variance'] == pytest.approx(0.25)


@pytest.mark.parametrize('color', [True, False])
def test_recursion_includes_deeper_spread_even_when_immediate_scores_agree(tmp_path, color):
    if color:
        g = graph(tmp_path, '1. e4 e5 2. Nf3 Nc6 3. Bb5 *')
        parent, deep = position('e4'), position('e4 e5 Nf3')
        evidence = {
            parent: data(50, 0, 50, [('e7e5', 25, 0, 25), ('c7c5', 25, 0, 25)]),
            deep: data(50, 0, 50, [('b8c6', 45, 0, 5), ('d7d6', 5, 0, 45)]),
            position('e4 e5 Nf3 Nc6 Bb5'): data(90, 0, 10),
        }
    else:
        g = graph(tmp_path, '1. e4 c5 2. Nf3 Nc6 3. d4 *')
        parent, deep = position('e4 c5'), position('e4 c5 Nf3 Nc6')
        evidence = {
            g.roots[0]: data(50, 0, 50, [('e2e4', 50, 0, 50)]),
            parent: data(50, 0, 50, [('g1f3', 25, 0, 25), ('b1c3', 25, 0, 25)]),
            deep: data(50, 0, 50, [('d2d4', 5, 0, 45), ('f1b5', 45, 0, 5)]),
            position('e4 c5 Nf3 Nc6 d4'): data(10, 0, 90),
        }
    evaluator = Evaluator(g, color, evidence, chess_facts(g, color, evidence))
    evaluator.evaluate({g.roots[0]: 1.0})
    result = recursive_spread(evaluator)
    root, local = result[g.roots[0]], result[parent]
    assert root['variance'] == local['variance'] == pytest.approx(0.08)
    assert local['immediate_standard_deviation'] == pytest.approx(0.0)
    assert local['future_variance'] == pytest.approx(0.08)
    assert root['standard_deviation'] == pytest.approx(math.sqrt(0.08))
    assert result[deep]['immediate_variance'] == pytest.approx(0.16)
    for k, outcomes in recursive_wdl(evaluator).items():
        assert_outcomes(result[k], summarize(outcomes))
    gaps = ('e4 c5', 'e4 e5 Nf3 d6') if color else ('e4 c5 Nc3', 'e4 c5 Nf3 Nc6 Bb5')
    assert all(position(moves) not in evidence for moves in gaps)


def test_transpositions_reuse_values_and_recursive_spread_matches_stop_ledger(tmp_path):
    g = graph(tmp_path, '1. Nf3 d5 2. g3 Nf6 3. Bg2 *\n\n1. g3 Nf6 2. Nf3 d5 3. Bg2 *')
    evidence = {k: data(60, 0, 40, [(m, 60, 0, 40) for m in n.edges]) for k, n in g.nodes.items()}
    shared = position('Nf3 d5 g3 Nf6 Bg2')
    evidence[shared] = data(50, 0, 50, [('c7c5', 45, 0, 5), ('e7e6', 5, 0, 45)])
    evaluator = Evaluator(g, True, evidence, chess_facts(g, True, evidence), {g.roots[0]: {'g1f3': 0.4, 'g2g3': 0.6}})
    evaluator.evaluate({g.roots[0]: 1.0})
    values = recursive_spread(evaluator)
    assert len(values) == len(evaluator.values)
    assert values[shared]['immediate_standard_deviation'] == pytest.approx(0.4)
    assert values[g.roots[0]]['standard_deviation'] == pytest.approx(0.4)
    lines = {k: ' '.join(n.path) for k, n in g.nodes.items()}
    ledger = stopping_rows(evaluator, {g.roots[0]: 1.0}, None, lines)
    assert branch_score_spread(ledger)['variance'] == pytest.approx(values[g.roots[0]]['variance'])


def test_entry_and_color_mixtures_include_between_mean_variance():
    a, b = stopping_counts([100, 0, 0], True), stopping_counts([0, 0, 100], True)
    result = mixture([(0.5, a), (0.5, b)])
    assert result['standard_deviation'] == 0.5
    assert result['outcome_variance'] == 0.25
    assert result['within_stop_outcome_variance'] == 0


def test_zero_data_is_unresolved_and_residual_does_not_claim_complete_reply_spread(tmp_path):
    g = graph(tmp_path, '1. e4 *')
    k = position('e4')
    evidence = {k: data(60, 0, 40, [('e7e5', 40, 0, 10)])}
    evaluator = Evaluator(g, True, evidence, chess_facts(g, True, evidence))
    evaluator.evaluate({g.roots[0]: 1.0})
    values = recursive_spread(evaluator)
    assert values[k]['reply_distribution_coverage'] == 0.5
    assert values[k]['immediate_standard_deviation'] is None
    assert values[k]['standard_deviation'] == pytest.approx(0.2)
    evidence[k] = data(0, 0, 0)
    evaluator = Evaluator(g, True, evidence, chess_facts(g, True, evidence))
    evaluator.evaluate({g.roots[0]: 1.0})
    unresolved = recursive_spread(evaluator)[k]
    assert unresolved['variance'] is None
    # Nothing is known after the move, so its games could stop anywhere: from no spread to an even win/loss split.
    assert unresolved['standard_deviation_bounds'] == pytest.approx([0, 0.5])
    assert (
        mixture([(0.5, stopping_counts([0, 0, 0], True)), (0.5, stopping_counts([1, 0, 0], True))])['variance'] is None
    )


def stop_variance(stops):
    mean = sum(p * s for p, s in stops)
    return sum(p * (s - mean) ** 2 for p, s in stops)


def test_unresolved_spread_is_bounded_by_where_unresolved_games_could_stop():
    known = [(0.25, 0.6), (0.25, 0.4)]
    low, high = variance_bounds(
        [sum(p for p, _ in known), sum(p * s for p, s in known), sum(p * s * s for p, s in known)]
    )
    assert [low, high] == pytest.approx([0.005, 0.13])
    # The extremes are reached: every unresolved game at the resolved mean, or split between losses and wins.
    assert stop_variance([*known, (0.5, 0.5)]) == pytest.approx(low)
    assert stop_variance([*known, (0.25, 1.0), (0.25, 0.0)]) == pytest.approx(high)
    # Any other placement of the unresolved half stays between them.
    for values in itertools.product([0.0, 0.3, 0.5, 0.9, 1.0], repeat=2):
        assert low - 1e-12 <= stop_variance([*known, *((0.25, v) for v in values)]) <= high + 1e-12
    # A resolved half that always loses is spread most by the unresolved half always winning.
    assert variance_bounds([0.5, 0.0, 0.0]) == pytest.approx([0.0, 0.25])


def test_mixtures_carry_spread_bounds_and_display_them():
    resolved = mixture([(0.5, stopping_counts([100, 0, 0], True)), (0.5, stopping_counts([0, 0, 100], True))])
    assert resolved['moments'] == pytest.approx([1.0, 0.5, 0.5]) and 'standard_deviation_bounds' not in resolved
    partial = mixture([(0.5, stopping_counts([0, 0, 0], True)), (0.5, stopping_counts([1, 0, 0], True))])
    assert partial['moments'] == pytest.approx([0.5, 0.5, 0.5])
    assert partial['standard_deviation_bounds'] == pytest.approx([0.0, 0.5])
    assert partial['outcome_variance_bounds'] == pytest.approx([0.0, 0.25])
    assert partial['branch_share_bounds'] == pytest.approx([0.0, 1.0])
    # Bounds mix through further levels, such as chapter entries and the two colors.
    outer = mixture([(0.5, partial), (0.5, resolved)])
    assert outer['moments'] == pytest.approx([0.75, 0.5, 0.5])
    assert outer['outcome_variance_bounds'][0] <= outer['outcome_variance_bounds'][1]
    assert 0.0 <= outer['branch_share_bounds'][0] <= outer['branch_share_bounds'][1] <= 1.0
    assert spread_display(outer, False) == '{:.1f}% to {:.1f}% (bounds)'.format(
        *(100 * math.sqrt(v) for v in variance_bounds([0.75, 0.5, 0.5]))
    )
    assert spread_display(resolved, False) == '50.0%'


@pytest.mark.parametrize('fixed', [0.0, 0.5, 1.0])
def test_terminal_scores_have_no_branch_or_outcome_variance(fixed):
    result = stopping_counts([0, 0, 0], False, fixed)
    assert result['variance'] == result['outcome_variance'] == 0
