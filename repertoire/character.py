"""Cache-only preparation reuse, reply predictability and boundary board profiles."""

import math
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import cast

import chess
import numpy as np

from .attribution import enrich
from .board_cache import STARTING_POSITION, children, fen_number, position_of, route_line, san, turn
from .context import DEFAULT_CACHE, AnalysisContext, selected_policy, stage_main
from .evaluate import Route, Weights, better_route, by_position
from .explorer import counts
from .gaps import distribution as gap_distribution
from .model import score
from .preparation import Evaluator, Evaluators, chess_facts, position_lines, stopping_rows
from .schema import JsonObject, Position
from .sharpness import recursive_wdl, scope_outcomes, stopping_wdl
from .sharpness import summarize as summarize_outcomes
from .status import Status

DEFAULT_GAMES = (10, 50, 100, 500)
FEATURE_LABELS = {
    f'{side}_{feature}': f'{owner}: {label}'
    for side, owner in [('own', 'Our side'), ('opponent', 'Opponent')]
    for feature, label in [
        ('isolated', 'at least one isolated pawn'),
        ('doubled', 'at least one doubled pawn file'),
        ('passed', 'at least one passed pawn'),
        ('isolated_d_pawn', 'isolated d-pawn'),
        ('bishop_pair', 'bishop pair'),
    ]
}


def entropy(probabilities: Iterable[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def exposure(probability: float, games: int) -> float:
    """Stable probability of at least one encounter in independent games."""
    if not 0 <= probability <= 1 or games < 0:
        raise ValueError('Invalid encounter probability or game count')
    if games == 0:
        return 0.0
    if probability == 1:
        return 1.0
    return -math.expm1(games * math.log1p(-probability))


def reuse_metrics(decisions: Sequence[JsonObject], games: Sequence[int] = DEFAULT_GAMES) -> JsonObject:
    if len({(r['position'], r['move']) for r in decisions}) != len(decisions):
        raise ValueError('Duplicate canonical decisions would inflate reuse')
    encounters = sum(r['reach'] for r in decisions)
    curve: list[JsonObject] = []
    for n in games:
        distinct = sum(exposure(r['reach'], n) for r in decisions)
        total = n * encounters
        curve.append(
            dict(
                games=n,
                expected_encounters=total,
                expected_distinct_decisions=distinct,
                expected_unseen_decisions=len(decisions) - distinct,
                expected_repeat_encounters=total - distinct,
                fraction_of_reachable_decisions_seen=distinct / len(decisions) if decisions else None,
            )
        )
    return dict(
        reachable_distinct_decisions=len(decisions),
        expected_encounters_per_game=encounters,
        curve=curve,
        decisions=sorted(decisions, key=lambda r: (-r['reach'], r['position'], r['move'])),
    )


def predictability_metrics(
    evaluator: Evaluator, reach: Mapping[Position, float], lines: Mapping[Position, str]
) -> JsonObject:
    rows: list[JsonObject] = []
    opportunities = recorded_opportunities = bits = sparse_opportunities = 0.0
    for k, mass in by_position(reach).items():
        if mass <= 0 or evaluator.facts[k]['turn'] == evaluator.color or evaluator.facts[k]['outcome'] is not None:
            continue
        opportunities += mass
        data = evaluator.evidence[k]
        total = sum(counts(data))
        observed = [(r['uci'], sum(counts(r))) for r in data['moves'] if sum(counts(r))]
        recorded = sum(n for _, n in observed)
        coverage = recorded / total if total else 0.0
        h = entropy(n / recorded for _, n in observed) if recorded else None
        replies = sorted(
            [
                dict(move=m, san=san(k, m), observations=n, probability_given_recorded_reply=n / recorded)
                for m, n in observed
            ],
            key=lambda r: (-r['observations'], r['move']),
        )
        weighted = mass * coverage
        recorded_opportunities += weighted
        bits += weighted * (h or 0)
        sparse_opportunities += weighted * (recorded < evaluator.sparse)
        rows.append(
            dict(
                position=k,
                line=lines[k],
                reach=mass,
                observations=total,
                recorded_reply_observations=recorded,
                recorded_fraction=coverage,
                entropy_bits=h,
                effective_replies=2**h if h is not None else None,
                entropy_contribution_bits=weighted * (h or 0),
                sparse=recorded < evaluator.sparse,
                replies=replies,
            )
        )
    mean = bits / recorded_opportunities if recorded_opportunities else None
    return dict(
        expected_opponent_opportunities=opportunities,
        expected_recorded_reply_opportunities=recorded_opportunities,
        recorded_reply_coverage=recorded_opportunities / opportunities if opportunities else None,
        mean_entropy_bits=mean,
        effective_replies=2**mean if mean is not None else None,
        expected_reply_information_bits=bits,
        sparse_recorded_opportunity_fraction=sparse_opportunities / recorded_opportunities
        if recorded_opportunities
        else None,
        positions=sorted(rows, key=lambda r: (-r['entropy_contribution_bits'], -r['reach'], r['position'])),
    )


def _pawn_properties_from_squares(own_pawns: list[int], enemy_pawns: list[int], color: bool) -> dict[str, bool]:
    files = {s & 7 for s in own_pawns}
    isolated = [s for s in own_pawns if ((s & 7) - 1) not in files and ((s & 7) + 1) not in files]
    doubled = len(files) < len(own_pawns)
    if color:
        enemy_max = [-1] * 8
        for e in enemy_pawns:
            ef, er = e & 7, e >> 3
            if er > enemy_max[ef]:
                enemy_max[ef] = er
        passed = any(
            enemy_max[s & 7] <= (s >> 3)
            and ((s & 7) == 0 or enemy_max[(s & 7) - 1] <= (s >> 3))
            and ((s & 7) == 7 or enemy_max[(s & 7) + 1] <= (s >> 3))
            for s in own_pawns
        )
    else:
        enemy_min = [8] * 8
        for e in enemy_pawns:
            ef, er = e & 7, e >> 3
            if er < enemy_min[ef]:
                enemy_min[ef] = er
        passed = any(
            enemy_min[s & 7] >= (s >> 3)
            and ((s & 7) == 0 or enemy_min[(s & 7) - 1] >= (s >> 3))
            and ((s & 7) == 7 or enemy_min[(s & 7) + 1] >= (s >> 3))
            for s in own_pawns
        )
    return dict(
        isolated=bool(isolated),
        doubled=doubled,
        passed=passed,
        isolated_d_pawn=any((s & 7) == 3 for s in isolated),
    )


def board_fingerprint(position: Position, color: bool) -> tuple[dict[str, str], dict[str, bool]]:
    categories, features = _board_fingerprint(position, color)
    return dict(categories), dict(features)


@lru_cache(maxsize=32768)
def _board_fingerprint(
    position: Position, color: bool
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, bool], ...]]:
    placement = position.split(' ', 1)[0]
    wp: list[int] = []
    bp: list[int] = []
    wq = wr = wb = wn = 0
    bq = br = bb = bn = 0
    wk_file: int | None = None
    bk_file: int | None = None
    rank = 7
    file = 0
    for ch in placement:
        if ch == '/':
            rank -= 1
            file = 0
        elif '1' <= ch <= '8':
            file += ord(ch) - 48
        else:
            if ch == 'P':
                wp.append((rank << 3) | file)
            elif ch == 'p':
                bp.append((rank << 3) | file)
            elif ch == 'N':
                wn += 1
            elif ch == 'n':
                bn += 1
            elif ch == 'B':
                wb += 1
            elif ch == 'b':
                bb += 1
            elif ch == 'R':
                wr += 1
            elif ch == 'r':
                br += 1
            elif ch == 'Q':
                wq += 1
            elif ch == 'q':
                bq += 1
            elif ch == 'K':
                wk_file = file
            elif ch == 'k':
                bk_file = file
            file += 1
    wp.sort()
    bp.sort()
    own_pawns, opp_pawns = (wp, bp) if color else (bp, wp)
    own = _pawn_properties_from_squares(own_pawns, opp_pawns, color)
    opponent = _pawn_properties_from_squares(opp_pawns, own_pawns, not color)
    own_q, opp_q = (wq > 0, bq > 0) if color else (bq > 0, wq > 0)
    own_kf, opp_kf = (wk_file, bk_file) if color else (bk_file, wk_file)

    def wing(kf: int | None) -> str:
        if kf is None:
            return 'missing'
        return 'queenside' if kf <= 2 else 'kingside' if kf >= 5 else 'central'

    w0, w1 = wing(own_kf), wing(opp_kf)
    king_relation = (
        'opposite wings'
        if (w0 == 'queenside' and w1 == 'kingside') or (w0 == 'kingside' and w1 == 'queenside')
        else 'same wing'
        if w0 == w1 and w0 in ('queenside', 'kingside')
        else 'at least one central king'
    )
    white_mat = f'Q{wq} R{wr} B{wb} N{wn} P{len(wp)}'
    black_mat = f'Q{bq} R{br} B{bb} N{bn} P{len(bp)}'
    own_mat, opp_mat = (white_mat, black_mat) if color else (black_mat, white_mat)
    w_skel = ' '.join(chess.SQUARE_NAMES[s] for s in wp) or 'none'
    b_skel = ' '.join(chess.SQUARE_NAMES[s] for s in bp) or 'none'
    categories = (
        (
            'queens',
            'both queens'
            if own_q and opp_q
            else 'own queen only'
            if own_q
            else 'opponent queen only'
            if opp_q
            else 'no queens',
        ),
        ('king_placement', king_relation),
        ('total_pawns', str(len(wp) + len(bp))),
        ('total_rooks', str(wr + br)),
        ('material', f'Own {own_mat} / Opponent {opp_mat}'),
        ('pawn_structure', f'White: {w_skel}; Black: {b_skel}'),
    )
    own_bp = wb >= 2 if color else bb >= 2
    opp_bp = bb >= 2 if color else wb >= 2
    features = (
        ('own_isolated', own['isolated']),
        ('own_doubled', own['doubled']),
        ('own_passed', own['passed']),
        ('own_isolated_d_pawn', own['isolated_d_pawn']),
        ('opponent_isolated', opponent['isolated']),
        ('opponent_doubled', opponent['doubled']),
        ('opponent_passed', opponent['passed']),
        ('opponent_isolated_d_pawn', opponent['isolated_d_pawn']),
        ('own_bishop_pair', own_bp),
        ('opponent_bishop_pair', opp_bp),
    )
    return categories, features


def position_profile(stops: Sequence[JsonObject], color: bool) -> JsonObject:
    mass = sum(r['reach'] for r in stops)
    categories: defaultdict[str, defaultdict[str, float]]
    features: defaultdict[str, float]
    examples: dict[tuple[str, str], JsonObject]
    categories, features, examples = defaultdict(lambda: defaultdict(float)), defaultdict(float), {}
    for row in stops:
        cats, flags = board_fingerprint(row['position'], color)
        for name, value in cats.items():
            categories[name][value] += row['reach']
            previous = examples.get((name, value))
            # The most likely example; exact ties go to the first line, so the choice is independent of traversal order.
            if previous is None or (-row['reach'], row['line'], row['position']) < (
                -previous['reach'],
                previous['line'],
                previous['position'],
            ):
                examples[name, value] = row
        for name, flag in flags.items():
            features[name] += row['reach'] * flag
    distributions = (
        {
            name: [
                dict(
                    value=value,
                    probability=p / mass,
                    example_line=examples[name, value]['line'],
                    example_position=examples[name, value]['position'],
                )
                for value, p in sorted(values.items(), key=lambda item: (-item[1], item[0]))
            ]
            for name, values in categories.items()
        }
        if mass
        else {}
    )
    return dict(
        scope_mass=mass,
        distributions=distributions,
        features={name: p / mass for name, p in features.items()} if mass else {},
        distinct_pawn_structures=len(categories['pawn_structure']),
        effective_pawn_structures=2 ** entropy(p / mass for p in categories['pawn_structure'].values())
        if mass
        else None,
    )


def position_reach_rows(
    evaluator: Evaluator,
    starts: Weights,
    reach: Mapping[Position, float],
    lines: Mapping[Position, str],
    wdl_values: dict[Position, np.ndarray] | None = None,
) -> list[JsonObject]:
    """Canonical reached boards, including the first unprepared opponent reply.

    Inside a repetition loop a board's reach adds up its occurrences, and its score and outcomes are the
    reach-weighted mean over them.
    """
    if wdl_values is None:
        wdl_values = recursive_wdl(evaluator)
    routes: dict[Position, Route] = {}
    for k, route in evaluator.routes(starts, replies=True).items():
        position = position_of(k)
        if position not in routes or better_route(route, routes[position]):
            routes[position] = route

    def line(k: Position) -> str:
        # Each route keeps its own full-move number: transposed routes can differ in length.
        _, root, moves = routes[k]
        root = position_of(root)
        text, position, _ = route_line(root, fen_number(evaluator.graph.nodes[root].fen), moves)
        if position != k:
            raise AssertionError('Repertoire route does not reach its board')
        prefix = '' if lines[root] == '(PGN root)' else lines[root]
        return (prefix + ' ' + text).strip() or '(PGN root)'

    nodes: dict[Position, list[Position]] = {}
    for k, mass in reach.items():
        if mass > 0:
            nodes.setdefault(position_of(k), []).append(k)

    def mixture(values: Mapping[Position, np.ndarray], group: list[Position]) -> np.ndarray:
        if len(group) == 1:
            return values[group[0]]
        total = sum(reach[n] for n in group)
        return sum((reach[n] * values[n] for n in group), np.zeros(len(values[group[0]]))) / total

    rows: dict[Position, JsonObject] = {}
    for k, group in nodes.items():
        mass = reach[group[0]] if len(group) == 1 else sum(reach[n] for n in group)
        if evaluator.facts[k]['outcome'] is not None:
            kind = 'terminal'
        elif any(s.kind == 'unresolved_distribution' for s in evaluator.stops[group[0]]):
            kind = 'unresolved_distribution'
        elif evaluator.facts[k]['turn'] == evaluator.color and not evaluator.graph.nodes[k].edges:
            kind = 'theory_leaf'
        else:
            kind = 'own_move' if evaluator.facts[k]['turn'] == evaluator.color else 'opponent_reply'
        sample, source = evaluator.database_counts(k)
        value = mixture(evaluator.values, group)
        rows[k] = dict(
            position=k,
            line=line(k),
            reach=mass,
            to_move='white' if evaluator.facts[k]['turn'] else 'black',
            kind=kind,
            is_starting_position=k == STARTING_POSITION,
            repertoire_score=float(value[0]) if value[1] == 0 else None,
            repertoire_score_bounds=[float(value[0]), float(value[0] + value[1])],
            outcomes=summarize_outcomes(mixture(wdl_values, group)),
            database_score=score(sample, evaluator.color) if sample is not None else None,
            games=sum(sample) if sample is not None else None,
            games_source=source,
            counts_white_draw_black=sample,
        )
    # The cached parent table supplies both the reply and its probability. No
    # evidence for the reached child board, or for its next moves, is requested.
    deviation_wdl: dict[Position, np.ndarray] = {}
    origins: dict[tuple[Position, str], JsonObject] = {}
    for node, mass in reach.items():
        if mass <= 0:
            continue
        k = position_of(node)
        for move, probability, kind, sample, fixed in evaluator.stops[node]:
            if kind != 'deviation' or probability <= 0:
                continue
            target = children(k)[cast(str, move)]
            assert target not in evaluator.graph.nodes
            row = rows.setdefault(
                target,
                dict(
                    position=target,
                    line=line(target),
                    reach=0.0,
                    to_move='white' if turn(target) else 'black',
                    kind='terminal' if fixed is not None else 'unprepared_reply',
                    is_starting_position=target == STARTING_POSITION,
                    unprepared_origins=[],
                    repertoire_score=None,
                    database_score=0.0,
                    games=0,
                    games_source='parent_move_rows',
                    counts_white_draw_black=[0, 0, 0],
                ),
            )
            branch_reach = mass * probability
            database_score = fixed if fixed is not None else score(sample, evaluator.color)
            assert database_score is not None  # a positive reply probability has observations
            row['reach'] += branch_reach
            row['database_score'] += branch_reach * database_score
            local_wdl = stopping_wdl(sample, evaluator.color, fixed)
            deviation_wdl.setdefault(target, np.zeros(4))
            deviation_wdl[target] += branch_reach * local_wdl
            if (k, cast(str, move)) in origins:
                # The same reply at another occurrence inside a repetition loop: its games are counted once.
                origins[k, cast(str, move)]['reach'] += branch_reach
                continue
            row['games'] += sum(sample)
            row['counts_white_draw_black'] = [a + b for a, b in zip(row['counts_white_draw_black'], sample)]
            origins[k, cast(str, move)] = dict(
                parent_position=k,
                move=move,
                reach=branch_reach,
                database_score=database_score,
                games=sum(sample),
                counts_white_draw_black=sample,
            )
            row['unprepared_origins'].append(origins[k, cast(str, move)])
    for row in rows.values():
        if row.get('unprepared_origins'):
            row['database_score'] /= row['reach']
            row['outcomes'] = summarize_outcomes(deviation_wdl[row['position']] / row['reach'])
        if row['reach'] > 1 + 1e-10 and row['position'] not in evaluator.loops:
            raise AssertionError('Canonical position revisited in an acyclic graph')
        row['reach'] = min(1.0, row['reach'])
    return sorted(rows.values(), key=lambda r: (-r['reach'], len(r['line'].split()), r['line'], r['position']))


def scope_metrics(
    evaluator: Evaluator,
    starts: Weights,
    lines: dict[Position, str],
    games: Sequence[int] = DEFAULT_GAMES,
    entry_probability: float | None = 1.0,
    wdl_values: dict[Position, np.ndarray] | None = None,
) -> JsonObject:
    """Character metrics for one scope. `wdl_values` is a WDL table for this evaluator to extend and reuse."""
    reach = evaluator.reaches(starts)
    value = evaluator.evaluate(starts)
    # Occurrences of a decision inside a repetition loop are added up.
    encounters: dict[tuple[Position, str], float] = {}
    for node, mass in reach.items():
        k = position_of(node)
        if mass <= 0 or evaluator.facts[k]['turn'] != evaluator.color:
            continue
        # A move into a third occurrence ends the game, but it is still a move you play.
        moves = [(e.move, e.probability) for e in evaluator.edges[node]]
        moves += [(s.move, s.probability) for s in evaluator.stops[node] if s.move]
        for move, p in moves:
            probability = mass * p
            encounters[k, move] = encounters[k, move] + probability if (k, move) in encounters else probability
    decisions: list[JsonObject] = []
    for (k, move), probability in encounters.items():
        if probability > 1 + 1e-10 and k not in evaluator.loops:
            raise AssertionError('Decision revisited in an acyclic graph')
        decisions.append(dict(position=k, move=move, san=san(k, move), line=lines[k], reach=min(1.0, probability)))
    reuse = reuse_metrics(decisions, games)
    if not math.isclose(reuse['expected_encounters_per_game'], value[2], abs_tol=1e-10):
        raise AssertionError('Own-decision reach does not reproduce prepared depth')
    stops = stopping_rows(evaluator, starts, None, lines)
    profiles = {'all': position_profile(stops, evaluator.color)}
    for kind in sorted({r['type'] for r in stops}):
        profiles[kind] = position_profile([r for r in stops if r['type'] == kind], evaluator.color)
    unknown = sum(r['reach'] for r in stops if r['type'] == 'unresolved_distribution')
    wdl_values = recursive_wdl(evaluator, wdl_values)
    positions = position_reach_rows(evaluator, starts, reach, lines, wdl_values)
    gaps = gap_distribution(evaluator, starts, entry_probability)
    unanswered = {
        r['position']: r['reach']
        for r in positions
        if r['to_move'] == ('white' if evaluator.color else 'black')
        and r['kind'] in ('theory_leaf', 'unprepared_reply')
    }
    first_gaps = {r['position']: r['reach'] for r in gaps['gaps']}
    if set(unanswered) != set(first_gaps) or any(
        not math.isclose(mass, first_gaps[k], abs_tol=1e-10) for k, mass in unanswered.items()
    ):
        raise AssertionError('Unanswered position reach must equal canonical first-gap reach')
    return dict(
        positions=positions,
        outcomes=scope_outcomes(evaluator, starts, wdl_values),
        gap_coverage=gaps,
        reuse=reuse,
        predictability=predictability_metrics(evaluator, reach, lines),
        position_profiles=profiles,
        stopping_outcomes=stops,
        unresolved_opponent_distribution_mass=unknown,
        validation=dict(
            resolved_score=float(value[0]),
            unresolved_score_mass=float(value[1]),
            stopping_mass=sum(r['reach'] for r in stops),
            depth_reproduced=True,
            unanswered_reach_matches_first_gaps=True,
        ),
    )


def analyze(path: str | Path, cache: str | Path = DEFAULT_CACHE, games: Sequence[int] = DEFAULT_GAMES) -> JsonObject:
    analysis = AnalysisContext(path)
    graph, color, manifest = analysis.graph, analysis.color, analysis.manifest
    evidence = analysis.read_evidence(cache)
    facts = chess_facts(graph, color, evidence)
    lines = position_lines(graph)
    scopes = analysis.scopes()
    evaluators = Evaluators(
        graph, color, evidence, facts, selected_policy(manifest), manifest['sparse_threshold'], manifest['root_weights']
    )
    wdl_tables: dict[Evaluator, dict[Position, np.ndarray]] = {}  # one WDL table per shared evaluator
    for scope in scopes:
        expected = scope.pop('score')
        if not scope['starts']:
            scope['status'] = Status.UNRESOLVED_ENTRY_WEIGHTS
            continue
        evaluator = evaluators(scope['chapter'])
        wdl_values = wdl_tables.setdefault(evaluator, {})
        scope.update(scope_metrics(evaluator, scope['starts'], lines, games, scope['entry_probability'], wdl_values))
        validation = scope['validation']
        for actual, desired in [
            (validation['resolved_score'], expected['resolved_contribution']),
            (validation['unresolved_score_mass'], expected['unresolved_mass']),
        ]:
            if not math.isclose(actual, desired, abs_tol=1e-10):
                raise AssertionError('Character report did not reproduce saved scope score')
        depth = expected.get('prepared_depth', {}).get('expected_moves')
        if depth is not None and not math.isclose(depth, scope['reuse']['expected_encounters_per_game'], abs_tol=1e-10):
            raise AssertionError('Character report did not reproduce saved prepared depth')
        scope['status'] = (
            Status.UNRESOLVED_OPPONENT_DISTRIBUTION
            if scope['unresolved_opponent_distribution_mass']
            else Status.RESOLVED
        )
    analysis.require_source('character analysis')
    result: JsonObject = dict(
        color=analysis.saved['color'],
        scopes=scopes,
        manifest=analysis.companion_manifest(
            games=list(games),
            source_pgn_unchanged=True,
            outcome_definition='Owner-relative WDL propagated through the exact score policy and '
            'stopping rules, including transpositions, cached parent-row '
            'deviations and weighted first entries. Missing outcomes remain '
            'unresolved.',
            sharpness_definition='400 * (W + D/4 - (W + D/2)**2), normalized outcome variance on a '
            '0-100 scale. Mix WDL before calculating sharpness; no priors or new '
            'API requests.',
            gap_definition='First unanswered own-turn board under the selected policy, including '
            'cached opponent replies after prepared endpoints and all exact '
            'transpositions. Aggregate first-exit mass by board before '
            'sqrt(sum(p**2)); unknown distributions remain bounded.',
            weighted_gap_definition='Chapter entry probability multiplied by conditional equivalent gap '
            'reach. Entry weights and comparison policy match the chapter score. '
            'Overlapping chapters and shared gap boards make these weights '
            'non-additive.',
        ),
    )
    return enrich(result, graph)


def compact(report: JsonObject) -> JsonObject:
    """Drop `stopping_outcomes` when writing to disk; `preparation.json` already stores identical `stops`."""
    scopes = report.get('scopes')
    if not isinstance(scopes, list):
        return report
    return dict(
        report,
        scopes=[{k: v for k, v in scope.items() if k != 'stopping_outcomes'} for scope in scopes],
    )


def main() -> None:
    def configure(parser: ArgumentParser) -> None:
        parser.add_argument('--games', nargs='+', type=int, default=list(DEFAULT_GAMES))

    def options(parser: ArgumentParser, args: Namespace) -> dict[str, list[int]]:
        if any(n <= 0 for n in args.games):
            parser.error('Games must be positive')
        return dict(games=sorted(set(args.games)))

    stage_main('character', analyze, __doc__, configure, options)


if __name__ == '__main__':
    main()
