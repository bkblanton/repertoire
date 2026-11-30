"""Report sections shared by the full report, the summary and the chapter pages."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from ..board_cache import children, san
from ..preparation import line_text
from ..schema import JsonObject
from ..stats import cell
from ..status import Status
from .bundle import Bundle, scope_by_id
from .derive import (
    combined_overall,
    exit_points,
    non_sparse_rows,
    position_contributions,
    unanswered_position,
    visible_positions,
)
from .format import (
    _display,
    bounded,
    bounded_delta_per_depth,
    bounded_delta_points,
    bounded_depth,
    bounded_score,
    centipawn_equivalent,
    count,
    delta_per_depth_bounds,
    elo_equivalent,
    engine_mean,
    escape,
    evidence_date,
    gap_percentage,
    headline_delta,
    interval_cell,
    line,
    move_reach_label,
    number,
    opponent_rating,
    pawns,
    percentage,
    plies,
    population_text,
    position_reach_label,
    rating_cell,
    rating_difference,
    reach_cell,
    score_bounds,
    score_points,
    span,
    spread_display,
    weighted,
)
from .links import Chapters, analysis_url, bundle_refs, exit_reply, linked_line
from .markdown import Cell, SourceCell, about, drop_uniform, section, table
from .tables import (
    opening_table,
    own_move_table,
    position_contribution_table,
    position_games,
    position_label,
    reply_table,
)


def overview(bundles: Sequence[Bundle], headline_only: bool = False) -> list[str]:
    """Headline rows; the delta keeps its CP translation and Elo uses one fewer decimal than scores."""
    elo_digits = max(0, _display.get()['digits'] - 1)

    def elo_text(value: float | None) -> str:
        return 'unavailable' if value is None else number(value, elo_digits, signed=True)

    def elo_cell(score: float | None, base: float | None, bounds: list[float] | None) -> str:
        values = [elo_equivalent(v, base) for v in bounds or []]
        if score is None and values and all(v is not None for v in values):
            return bounded(None, cast('list[float]', values), elo_text)
        return elo_text(elo_equivalent(score, base))

    rows: list[list[Cell]] = []
    for b in bundles:
        r = b['report']
        o = r['overall']
        base = r.get('starting_position_reference', {}).get('owner_score')
        score, bounds = o.get('raw_empirical_score'), score_bounds(o)
        rows.append(
            [
                r['color'].title(),
                percentage(base),
                bounded(score, bounds),
                headline_delta(score, base, bounds)
                + '<br>Per depth '
                + bounded_delta_per_depth(score, base, bounds, o.get('prepared_depth')),
                elo_cell(score, base, bounds),
                number(o.get('prepared_depth', {}).get('expected_answers'), 1),
                spread_display(o.get('branch_score_spread'), False),
                len(r['chapters']),
            ]
        )
    combined = combined_overall(bundles)
    if combined and 'unavailable' not in combined:
        score, base, bounds = (
            combined[field] for field in ('repertoire_score', 'starting_baseline', 'repertoire_score_bounds')
        )
        combined_depth: JsonObject = {
            'expected_answers': combined['expected_prepared_depth'],
            'answer_bounds': combined.get('expected_prepared_depth_bounds'),
        }
        rows.append(
            [
                '**Combined**',
                percentage(base),
                bounded(score, bounds),
                headline_delta(score, base, bounds)
                + '<br>Per depth '
                + bounded_delta_per_depth(score, base, bounds, combined_depth),
                elo_cell(score, base, bounds),
                number(combined['expected_prepared_depth'], 1),
                spread_display(combined.get('branch_score_spread'), False),
                combined['chapters'],
            ]
        )
    headers = [
        'Repertoire',
        'Starting baseline',
        'Repertoire score',
        'Delta<br>Per depth',
        'Elo equivalent',
        'Prepared depth (opponent moves answered)',
        'Score spread',
        'Chapters',
    ]
    if headline_only:
        columns = (0, 1, 2, 3, 4, 5)
        headers = [headers[i] for i in columns]
        rows = [[row[i] for i in columns] for row in rows]
    return table(headers, rows)


def overview_notes(bundles: Sequence[Bundle]) -> str:
    text = (
        'Delta is the repertoire score minus the database score from the starting '
        'position, in percentage points; its cp and Elo equivalents put it on familiar scales but are not engine '
        'evaluations or rating forecasts. '
    )
    combined = combined_overall(bundles)
    if combined:
        if 'unavailable' in combined:
            text += 'Combined score unavailable: ' + combined['unavailable'] + '. '
        else:
            text += 'Combined gives White and Black equal weight (50% each). '
    return text + (
        'Prepared depth counts the opponent moves you answer from preparation before it ends, so both colors are '
        f'measured the same way. {about("score", "Definitions")}.'
    )


def snapshot_notes(bundles: Sequence[Bundle]) -> list[str]:
    text: list[str] = []
    for b in bundles:
        r = b['report']
        color = r['color'].title()
        if not b['current_source']:
            state = 'has changed' if Path(r['manifest']['input_path']).exists() else 'is missing'
            text += [
                f'**{color} snapshot notice:** the source PGN {state}. These results '
                'describe the saved analysis, not the current PGN.',
                '',
            ]
        timestamp = r['manifest'].get('created_at', 'date unavailable')
        try:
            timestamp = datetime.fromisoformat(timestamp).astimezone(UTC).strftime('%Y-%m-%d %H:%M UTC')
        except ValueError:
            pass
        text += [
            f"{color}: scored {timestamp}; database evidence retrieved {evidence_date(r)}. {population_text(r)}",
            '',
        ]
        if b['unavailable']:
            text += [
                f"**{color} analysis pending:** " + '; '.join(f'{k}: {v}' for k, v in b['unavailable'].items()) + '.',
                '',
            ]
    return text


def gap_section(
    scope: JsonObject | None,
    level: str = '###',
    refs: Chapters | None = None,
    top: int = 10,
    anchor: str | None = None,
) -> list[str]:
    metrics = (scope or {}).get('gap_coverage')
    if not metrics:
        return [
            *section(f'{level} Equivalent gap reach', anchor),
            'Unavailable; regenerate the cache-only character analysis.',
            '',
        ]
    text = [
        *section(f'{level} Equivalent gap reach', anchor),
        f'**{gap_percentage(metrics)}**: the reach of a single gap that would repeat as often as all of your '
        f'first gaps together. Lower means gaps are rarer or more spread out. {about("gap-reach")}.',
        '',
    ]
    if metrics.get('unresolved_mass', 0):
        text += [
            f"First-gap reach is unresolved for {percentage(metrics['unresolved_mass'])} of games in this scope. "
            'The displayed range bounds the missing response data; it is not a sampling confidence interval.',
            '',
        ]
    priorities = (scope or {}).get('gap_priorities', {})
    positions = {r['position']: r for r in (scope or {}).get('positions', [])}
    selected = priorities.get('priorities', [])[:top]
    if selected and refs is not None:
        refs = refs.for_scope(cast(JsonObject, scope).get('id'))
        rows: list[list[str]] = []
        for priority in selected:
            row = positions[priority['position']]
            rows.append(
                [
                    refs.position_cell(row),
                    refs.sources(row),
                    percentage(priority['reach']),
                    percentage(priority['repeat_probability_share']),
                    percentage(row.get('database_score')),
                    position_games(row),
                    rating_cell(row.get('opponent_rating')),
                ]
            )
        text += [
            '**Gaps driving repeat encounters**',
            '',
            *table(
                [
                    'First-gap position',
                    'Chapter source',
                    position_reach_label(cast(JsonObject, scope)),
                    'Repeat-gap share',
                    'Database score',
                    'Games',
                    'Opponent rating',
                ],
                rows,
            ),
            f"These {len(selected)} gaps account for "
            f"**{percentage(selected[-1]['cumulative_repeat_probability_share'])}** "
            f"of repeat-gap probability ({priorities['share_basis']}). "
            f"{about('gap-priorities', 'Gap priority definition')}.",
            '',
        ]
    return text


def branch_spread_section(scope: JsonObject | None, level: str = '###', anchor: str | None = None) -> list[str]:
    spread = (scope or {}).get('branch_score_spread')
    if not spread:
        return []
    return [
        *section(f'{level} Branch score spread', anchor),
        'How much expected scores differ between the branches of your preparation, including later replies. '
        'Outcome volatility also counts how much game results vary once preparation ends. '
        f'{about("spread")}.',
        '',
        *table(
            ['Measure', 'Value'],
            [['Total branch spread', spread_display(spread, False)]]
            + [
                [name, bounded(spread.get(field), spread.get(f'{field}_bounds'))]
                for name, field in (
                    ('Between stopping positions', 'between_position_deviation'),
                    ('Between arrival cohorts at the same position', 'within_position_deviation'),
                )
            ]
            + [
                [
                    'Outcome volatility (0%-100%)',
                    bounded(
                        4 * spread['outcome_variance'] if spread.get('outcome_variance') is not None else None,
                        [4 * b for b in spread['outcome_variance_bounds']]
                        if spread.get('outcome_variance_bounds')
                        else None,
                    ),
                ],
                [
                    'Branch share of outcome variance',
                    percentage(spread['variance'] / spread['outcome_variance'])
                    if spread.get('outcome_variance') and spread.get('variance') is not None
                    else bounded(None, spread['branch_share_bounds'])
                    if spread.get('branch_share_bounds')
                    else 'n/a',
                ],
            ],
        ),
    ]


def character_section(
    scope: JsonObject | None, refs: Chapters, top: int, level: str = '###', anchor: str | None = None
) -> list[str]:
    if not scope or 'reuse' not in scope:
        return []
    refs = refs.for_scope(scope.get('id'))
    reuse, p = scope['reuse'], scope['predictability']
    profile = scope['position_profiles']['all']
    text = [
        *section(f'{level} Preparation, replies, and resulting positions', anchor),
        f"**{reuse['reachable_distinct_decisions']:,} distinct own decisions**, "
        f"**{number(p['effective_replies'], 1)} effective opponent replies**, and "
        f"**{number(profile['effective_pawn_structures'], 1)} effective pawn structures** where preparation ends. "
        f"Reply data cover {percentage(p['recorded_reply_coverage'])} of reached opponent opportunities; "
        f"{percentage(p['sparse_recorded_opportunity_fraction'])} of recorded opportunities have sparse samples.",
        '',
    ]
    text += table(
        ['Games entering this scope', 'Distinct decisions encountered', 'Still unseen', 'Repeat encounters'],
        [
            [
                f"{row['games']:,}",
                number(row['expected_distinct_decisions'], 1),
                number(row['expected_unseen_decisions'], 1),
                f"{row['expected_repeat_encounters']:,.0f}",
            ]
            for row in reuse['curve']
        ],
    )
    text += ['Opponent positions with the widest choice of replies, weighted by reach:', '']
    text += table(
        [
            'Position',
            'Chapter source',
            'Reach',
            'Effective replies',
            'Most common reply',
            'Games',
            'Opponent rating',
        ],
        [
            [
                refs.position_cell(r),
                refs.sources(r),
                percentage(r['reach']),
                number(r['effective_replies'], 1),
                _common_reply(r['replies'][0]) if r['replies'] else 'unavailable',
                count(r['recorded_reply_observations']) + (' *' if r['sparse'] else ''),
                opponent_rating(r.get('opponent_rating')),
            ]
            for r in p['positions'][:top]
        ],
    )
    text += ['The positions where preparation ends:', '']
    features: list[list[str]] = []
    for name in ('queens', 'king_placement'):
        features.extend(
            [escape(r['value']).capitalize(), percentage(r['probability'])]
            for r in profile['distributions'].get(name, [])
        )
    from ..character import FEATURE_LABELS

    features.extend([FEATURE_LABELS[name], percentage(value)] for name, value in profile['features'].items())
    text += table(['Feature', 'Share of stopping positions'], features)
    text += table(
        ['Stopping type', 'Probability'],
        [
            [kind.replace('_', ' ').capitalize(), percentage(sub['scope_mass'])]
            for kind, sub in scope['position_profiles'].items()
            if kind != 'all'
        ],
    )
    text += table(
        ['Frequent pawn structure', 'Share', 'Example route', 'Chapter source', 'Example opponent rating']
        + (['Group opponent rating'] if scope.get('id') != 'overall' else []),
        [
            [
                escape(r['value']),
                percentage(r['probability']),
                linked_line(r['example_line'], r.get('example_position'), refs.color),
                refs.sources(
                    {'position': r.get('example_position'), 'chapter_attribution': r.get('example_chapter_attribution')}
                ),
                opponent_rating(r.get('opponent_rating')),
            ]
            + ([opponent_rating(r.get('group_opponent_rating'))] if scope.get('id') != 'overall' else [])
            for r in profile['distributions'].get('pawn_structure', [])[:top]
        ],
    )
    return text


def _common_reply(reply: JsonObject) -> str:
    text = escape(reply['san']) + ' (' + percentage(reply['probability_given_recorded_reply']) + ')'
    difference = rating_difference(reply.get('opponent_rating'))
    return text if difference.startswith(('n/a', 'unavailable')) else f'{text}<br>{difference} rating vs parent'


def vulnerabilities_section(
    scope: JsonObject | None, refs: Chapters, top: int, level: str = '###', anchor: str | None = None
) -> list[str]:
    if not scope:
        return []
    refs = refs.for_scope(scope.get('id'))
    text = [
        *section(f'{level} Vulnerabilities', anchor),
        'Drag is how far a move lowers the expected score. Opponent replies rank by weighted drag, which '
        'also counts how often they come up; your moves rank by drag against the database score of the position '
        f'they are played from. Rows overlap, so do not add them. {about("drag")}.',
        '',
    ]
    for prepared, name in ((False, 'Unprepared opponent replies'), (True, 'Prepared opponent replies')):
        rows = [r for r in non_sparse_rows(scope.get('rankings', {}).get('opponent', [])) if r['prepared'] == prepared][
            :top
        ]
        if not rows:
            continue
        text += [f'**{name}**', '', *reply_table(rows, scope, refs, prepared)]
    rows = non_sparse_rows(scope.get('rankings', {}).get('own', []))[:top]
    if rows:
        text += [
            '**Your moves**',
            '',
            'Drag = database score of the position − repertoire score after your move. '
            'Gain split shows how much comes from the move itself and how much from later preparation.',
            '',
        ]
        text += own_move_table(rows, scope, refs)
    if scope.get('unresolved_rows'):
        text += [
            f"{len(scope['unresolved_rows'])} reachable comparisons remain "
            "unresolved and are excluded from these rankings.",
            '',
        ]
    return text


def strengths_section(
    moves: JsonObject | None,
    positions: JsonObject | None,
    refs: Chapters,
    top: int,
    level: str = '###',
    sparse_threshold: int = 30,
    anchor: str | None = None,
) -> list[str]:
    if not moves and not positions:
        return []
    text = section(f'{level} Strengths', anchor)
    rows = non_sparse_rows((moves or {}).get('strengths', []))[:top]
    if rows:
        text += [
            '**Your strongest moves**',
            '',
            'Gain = repertoire score after your move − database score of the position.',
            '',
        ]
        text += own_move_table(rows, cast(JsonObject, moves), refs, strongest=True)
    rows = non_sparse_rows(position_contributions(positions, refs.color, sparse_threshold))[:top]
    if rows:
        text += [
            '**Positions contributing the most to the repertoire score**',
            '',
            'Contribution = reach × score, in percentage points of the overall score, for prepared positions and '
            f'unprepared replies. Rows overlap, so do not add them. {about("contribution")}.',
            '',
        ]
        text += position_contribution_table(rows, cast(JsonObject, positions), refs)
    elif positions is not None and 'positions' not in positions:
        text += [
            'Position contributions are unavailable in the saved results. '
            'Regenerate the character analysis to include this ranking.',
            '',
        ]
    return text


def edge_rows(scope: JsonObject | None, gains: bool) -> list[JsonObject]:
    """Your moves by their share of the edge, largest first; thinly sampled comparisons are left out."""
    rows = [
        r
        for r in non_sparse_rows((scope or {}).get('all_signed_rows', []))
        if r['kind'] == 'own' and r.get('edge_pp') is not None and (r['edge_pp'] > 0 if gains else r['edge_pp'] < 0)
    ]
    return sorted(rows, key=lambda r: (-abs(r['edge_pp']), r['line']))


def edge_table(rows: Sequence[JsonObject], scope: JsonObject, refs: Chapters) -> list[str]:
    def move_gain(r: JsonObject) -> str:
        gain = r.get('database_move_gain_pp')
        if gain is None:
            gain = 100 * (r['move_database_score'] - r['reference_score'])
        return score_points(gain, signed=True) + '<br>95%: ' + interval_cell(r.get('database_move_gain_interval_pp'))

    refs = refs.for_scope(scope.get('id'))
    return table(
        ['Line', 'Chapter source', 'Move reach', 'Move gain', 'Edge'],
        [
            [
                refs.move_cell(r),
                refs.sources(r),
                reach_cell(r['branch_reach']),
                move_gain(r),
                weighted(r['edge_pp'], signed=True),
            ]
            for r in rows
        ],
    )


def edge_totals(ledger: JsonObject) -> list[str]:
    rows = [[f"Your moves ({ledger['decision_count']:,})", weighted(ledger['decisions_pp'], signed=True)]]
    for key, label in (
        ('move_orders_pp', 'Move orders at transpositions'),
        ('theory_leaves_pp', 'Theory leaves'),
        ('finished_games_pp', 'Finished games'),
    ):
        if abs(ledger[key]) > 1e-12:
            rows.append([label, weighted(ledger[key], signed=True)])
    rows.append(['**Total: the delta**', '**' + weighted(ledger['delta_pp'], signed=True) + '**'])
    return table(['Part', 'Edge'], rows)


def edge_sentence(ledger: JsonObject, shares: bool = True) -> str:
    """What your moves cost, and with `shares` how concentrated the edge is; shares need a positive edge, and
    move numbers mean little on chapter pages, which start part-way into a game."""
    costs = (
        f"{ledger['costing_count']:,} of your moves score below their position, costing "
        f"{weighted(-ledger['costs_pp'])} of the score in all."
    )
    delta = ledger['delta_pp']
    if not shares or delta <= 0:
        return costs
    middle = sum(g['edge_pp'] for g in ledger['by_move_number'] if g['moves'] in ('2-3', '4-6'))
    return (
        f"Your top {ledger['top_decisions']} moves earn {percentage(ledger['top_decisions_pp'] / delta)} of the "
        f'edge, and your moves 2 to 6 earn {percentage(middle / delta)}. {costs}'
    )


def edge_section(
    scope: JsonObject | None,
    refs: Chapters,
    top: int,
    level: str = '###',
    anchor: str | None = None,
    detailed: bool = True,
) -> list[str]:
    """The delta split into parts that add up; `detailed` adds the move-number and transposition tables."""
    ledger = (scope or {}).get('edge') or {}
    if ledger.get('status') != Status.RESOLVED:
        return []
    scope = cast(JsonObject, scope)
    text = [
        *section(f'{level} Where your edge comes from', anchor),
        'The delta splits into parts that add up. Each of your moves earns how often you play it times its move '
        'gain: the database score after the move minus the database score of the position. Unlike the gains in '
        'the strengths tables, these do not overlap. Move orders at transpositions account for the database '
        'pooling every move order into a position while your repertoire arrives in its own proportions. '
        f'{about("edge")}.',
        '',
        *edge_totals(ledger),
        edge_sentence(ledger, shares=detailed),
        '',
    ]
    if detailed:
        text += table(
            ['Your move number', 'Edge'],
            [[g['moves'], weighted(g['edge_pp'], signed=True)] for g in ledger['by_move_number']],
        )
    for gains, name in ((True, 'Moves earning the most'), (False, 'Moves costing the most')):
        rows = edge_rows(scope, gains)[:top]
        if rows:
            text += [f'**{name}**', '', *edge_table(rows, scope, refs)]
    shown = ledger['transpositions'][:top] if detailed else []
    if shown:
        text += [
            '<details>',
            '<summary>Move orders at transpositions</summary>',
            '',
            'Positions your repertoire reaches through several move orders in other proportions than database '
            "games do. Each arrival shows its share of the position's reach and the database score of its move.",
            '',
            *table(
                ['Position', 'Arrivals', 'Effect'],
                [
                    [
                        refs.position_cell(t),
                        '<br>'.join(arrival_text(a, t, refs) for a in t['arrivals']),
                        weighted(t['effect_pp'], signed=True),
                    ]
                    for t in shown
                ],
            ),
            '</details>',
            '',
        ]
    return text


def arrival_text(arrival: JsonObject, transposition: JsonObject, refs: Chapters) -> str:
    total = sum(a['reach'] for a in transposition['arrivals'])
    share = percentage(arrival['reach'] / total) if total else 'n/a'
    if arrival['parent_position'] is None:
        label = 'chapter entry'
    else:
        parent = arrival['parent_position']
        label = line(
            refs.move_route(dict(position=parent, move_san=san(parent, arrival['move']), line=arrival['line']))
        )
    return f"{label}: {share} at {percentage(arrival['score'])}"


def effort_section(
    bundle: Bundle, refs: Chapters, top: int, level: str = '###', anchor: str | None = None
) -> list[str]:
    scope = bundle.get('vulnerabilities', {}).get('overall') or {}
    effort = scope.get('effort')
    if not effort:
        return []
    rows = {r['id']: r for r in scope.get('all_signed_rows', [])}
    color = refs.color
    text = [
        *section(f'{level} Effort and value', anchor),
        'What your preparation earns for the moves it takes to know. Edge is the same as in '
        f'[where your edge comes from](#{color}-edge). {about("effort")}.',
        '',
    ]
    chapters = [c for c in effort.get('chapters', []) if c.get('edge_pp') is not None and c['decisions']]
    if chapters:
        text += [
            '**Chapters by edge per move**',
            '',
            "A chapter's edge is its chance of being entered times its delta; its moves are the ones it records "
            'that games reach. A move recorded in several chapters counts in each.',
            '',
            *table(
                ['Chapter', 'Moves', 'Edge', 'Per move'],
                [
                    [
                        refs.label(c['id'], True),
                        f"{c['decisions']:,}",
                        weighted(c['edge_pp'], signed=True),
                        weighted(c['edge_per_decision_pp'], signed=True),
                    ]
                    for c in sorted(chapters, key=lambda c: (-c['edge_per_decision_pp'], c['id']))
                ],
            ),
        ]
    per_depth_rows: list[tuple[float, str, list[Cell]]] = []
    for c in bundle['report']['chapters']:
        s, base = c['score'], c.get('entry_baseline', {})
        after, before, after_bounds = s.get('raw_empirical_score'), base.get('raw_score'), score_bounds(s)
        pd = s.get('prepared_depth')
        value, per_bounds, _ = delta_per_depth_bounds(after, before, after_bounds, pd)
        if value is None and per_bounds is None:
            continue
        if value is not None:
            sort_value = value
        else:
            assert per_bounds is not None
            sort_value = (per_bounds[0] + per_bounds[1]) / 2
        per_depth_rows.append(
            (
                sort_value,
                c['id'],
                [
                    refs.label(c['id'], True),
                    percentage(s.get('entry_probability')),
                    bounded_delta_points(after, before, after_bounds),
                    bounded_depth(pd),
                    bounded_delta_per_depth(after, before, after_bounds, pd),
                ],
            )
        )
    if per_depth_rows:
        per_depth_rows.sort(key=lambda item: (-item[0], item[1]))
        text += [
            '**Chapters by delta per prepared depth**',
            '',
            "A chapter's delta divided by its expected prepared depth (opponent moves answered), among games that "
            'enter the chapter. Unlike edge per move, this ignores how often the chapter comes up and how wide its '
            'tree is; shallow chapters can rank high from a single move.',
            '',
            *table(
                ['Chapter', 'Chapter reach', 'Delta', 'Prepared depth', 'Per depth'],
                [row for _, _, row in per_depth_rows],
            ),
        ]
    pruning = [rows[i] for i in effort.get('pruning', []) if i in rows][:top]
    if pruning:
        text += [
            '**Lines to consider pruning**',
            '',
            'Each row is one of your moves with every move that can only be reached through it. Value is what '
            'dropping them would lose, reach × gain, and rows are ranked by value per move. Rows do not overlap. '
            f'Lines with at least {effort["prune_min_decisions"]} moves are shown; moves that lose score on their '
            f'own are in [vulnerabilities](#{color}-vulnerabilities).',
            '',
            *table(
                ['Line', 'Chapter source', 'Move reach', 'Moves', 'Value'],
                [
                    [
                        refs.move_cell(r),
                        refs.sources(r),
                        reach_cell(r['branch_reach']),
                        f"{r['decisions_dropped']:,}",
                        weighted(r['drop_value_pp'], signed=True),
                    ]
                    for r in pruning
                ],
            ),
        ]
    review = [rows[i] for i in effort.get('review', []) if i in rows][:top]
    if review:
        games = effort['recent_games']
        text += [
            '**Valuable moves you rarely play**',
            '',
            'Moves worth reviewing because they come up too seldom to stay fresh through play: ranked by reach × gain '
            f'times the chance that none of your last {games} games reached them.',
            '',
            *table(
                ['Line', 'Chapter source', 'Move reach', 'Gain', f'Not met in {games} games'],
                [
                    [
                        refs.move_cell(r),
                        refs.sources(r),
                        reach_cell(r['branch_reach']),
                        score_points(r['local_gain_pp'], signed=True)
                        + '<br>95%: '
                        + interval_cell(r.get('local_gain_interval_pp')),
                        percentage((1 - r['branch_reach']) ** games),
                    ]
                    for r in review
                ],
            ),
        ]
    return text


def coverage_goal_label(goal: int | None) -> str:
    return 'Every line' if goal is None else f'1 in {goal:,} games'


def coverage_change(row: JsonObject) -> str:
    """A level's score change from the full repertoire, with its paired 95% interval."""
    change = bounded(row['change_pp'], row['change_bounds_pp'], lambda v: score_points(v, signed=True))
    return change + '<br>95%: ' + interval_cell(row.get('change_interval_pp'))


def coverage_sentence(bundle: Bundle) -> str | None:
    """The summary's line on the coverage goal and the trimmed PGN."""
    data = bundle.get('coverage')
    if not data:
        return None
    color = bundle['report']['color']
    goal, path = data['goal'], data['at_goal']['pgn']['path']
    protected = data['at_goal'].get('protected') or {}
    added = protected.get('decisions_added', 0)
    row = protected['row'] if added and protected.get('row') else next(r for r in data['levels'] if r['goal'] == goal)
    full = data['levels'][-1]
    detail = f' ({added:,} critical)' if added else ''
    return (
        f'At your coverage goal of **1 in {goal:,} games**, you keep {row["decisions"]:,} of '
        f'{full["decisions"]:,} moves{detail} and score {bounded_score(row["score"])} instead of '
        f'{bounded_score(full["score"])}; {percentage(row["leaving_earlier"])} of games leave preparation earlier. '
        f'[Coverage goal](#{color}-coverage) · [Trimmed PGN](@{path}).'
    )


def _format_protection_reason(reason: JsonObject) -> str:
    kind = reason['kind']
    if kind == 'only_move':
        return (
            f"Only-move cliff (+{reason['gap_pp']:.1f} pp: "
            f"{escape(reason['best_move_san'])} vs {escape(reason['second_move_san'])})"
        )
    if kind == 'engine_vs_db':
        return (
            f"Engine {percentage(reason['engine_score'])} vs DB {percentage(reason['database_score'])} "
            f"(+{reason['engine_minus_db_pp']:.1f} pp)"
        )
    if kind == 'refutation':
        return (
            f"Refutation {escape(reason['refutation_san'])} after "
            f"{escape(reason['own_move_san'])} (-{reason['own_loss_pp']:.1f} pp)"
        )
    if kind == 'pinned':
        return 'Pinned in config'
    return escape(kind)


def coverage_section(
    bundle: Bundle, refs: Chapters, top: int, level: str = '###', anchor: str | None = None
) -> list[str]:
    """How the repertoire scores when trimmed to each coverage goal, and what your own goal cuts."""
    data = bundle.get('coverage')
    if not data:
        return []
    goal, details = data['goal'], data['at_goal']
    pgn = details['pgn']
    name = pgn['path'].rsplit('/', 1)[-1]
    levels = data['levels']
    total = levels[-1]['decisions']
    protected = details.get('protected') or {}
    added = protected.get('decisions_added', 0)
    prow = protected.get('row') if added else None

    goal_rows: list[list[Cell]] = []
    for r in levels:
        if r['goal'] == goal and not prow:
            label = f'**{coverage_goal_label(r["goal"])}** (your goal)'
        else:
            label = coverage_goal_label(r['goal'])
        goal_rows.append(
            [
                label,
                f'{r["decisions"]:,}' if r['goal'] is None else f'{r["decisions"]:,} of {total:,}',
                percentage(r['leaving_earlier']),
                bounded_score(r['score']),
                '' if r['goal'] is None else coverage_change(r),
            ]
        )
        if r['goal'] == goal and prow:
            goal_rows.append(
                [
                    f'**1 in {goal:,} + critical** (your trimmed PGN)',
                    f'{prow["decisions"]:,} of {total:,}',
                    percentage(prow['leaving_earlier']),
                    bounded_score(prow['score']),
                    coverage_change(prow),
                ]
            )

    protection_note = (
        ' Engine-critical lines (only-move cliffs, high engine-vs-database gaps, and prepared refutations of '
        'inaccurate moves) and pinned positions are kept alongside positions meeting the goal.'
        if protected.get('enabled') or protected.get('pinned')
        else ''
    )
    text = [
        *section(f'{level} Coverage goal', anchor),
        f'Your coverage goal is **1 in {goal:,} games**. The trimmed repertoire keeps your moves at the positions '
        'games reach at least that often, counting only routes that stay in the trimmed repertoire, and leaves rarer '
        'positions to the database: the reply into one becomes an unprepared reply.'
        + protection_note
        + f' The trimmed PGN, [{name}](@{pgn["path"]}), is ready to import into a trainer such as ChessTempo. '
        'Your studies and every other section keep the full repertoire. Set the goal with `coverage_goal` in your '
        f'configuration. {about("coverage")}.',
        '',
        *table(['Coverage goal', 'Your moves', 'Games leaving prep earlier', 'Score', 'Change'], goal_rows),
    ]
    protected_positions = protected.get('positions') or []
    if protected_positions:
        ancestors = protected.get('ancestors_added', 0)
        anc_note = (
            f' (plus {ancestors:,} earlier route move{"s" if ancestors != 1 else ""} to reach them)'
            if ancestors
            else ''
        )
        text += [
            f'**Critical moves kept below 1 in {goal:,} games**',
            '',
            f'{added:,} extra move{"s" if added != 1 else ""} kept beyond the reach cutoff: '
            f'{len(protected_positions):,} triggered below{anc_note}.',
            '',
            *table(
                ['Line', 'Chapter source', 'Reach', 'Your move', 'Why kept'],
                [
                    [
                        refs.position_cell(item),
                        refs.sources(item),
                        reach_cell(item['reach']),
                        escape(item['own_move_san']),
                        '; '.join(_format_protection_reason(reason) for reason in item['reasons']),
                    ]
                    for item in protected_positions
                ],
            ),
        ]
    cuts = details['cuts']
    if cuts:
        cost = sum(c['cost_bounds_pp'][0] for c in cuts), sum(c['cost_bounds_pp'][1] for c in cuts)
        exact = all(c['cost_pp'] is not None for c in cuts)
        dropped = sum(c['decisions_dropped'] for c in cuts)
        text += [
            f'**Where preparation now ends at 1 in {goal:,} games**',
            '',
            f'{len(cuts):,} positions are cut, dropping {dropped:,} of your moves for '
            + bounded(cost[0] if exact else None, cost, lambda v: weighted(v, signed=True))
            + ' of the overall score. Each row is a position games now leave preparation at, with how often they '
            'reach it in the trimmed repertoire. Its moves are those dropped below it, each counted under the first '
            'cut on its most common route, and its cost is the games arriving there times your score there minus the '
            "reply's database score, so the rows add up. The costliest cuts come first.",
            '',
            *table(
                ['Line', 'Chapter source', 'Reach', 'Moves dropped', 'Cost'],
                [
                    [
                        refs.position_cell(c),
                        refs.sources(c),
                        reach_cell(c['reach']),
                        f'{c["decisions_dropped"]:,}',
                        bounded(c['cost_pp'], c['cost_bounds_pp'], lambda v: weighted(v, signed=True)),
                    ]
                    for c in cuts[:top]
                ],
            ),
        ]
    notes = []
    if pgn['moved']:
        moved = len(pgn['moved'])
        notes.append(
            f'{moved:,} kept line{"s were" if moved != 1 else " was"} recorded only below a cut position; the trimmed '
            'PGN places them under a move order that still reaches them.'
        )
    if pgn['chapters_left_out']:
        notes.append(
            'Chapters left out of the trimmed PGN because they add nothing to the chapters before them: '
            + ', '.join(refs.label(cid) for cid in pgn['chapters_left_out'])
            + '.'
        )
    if details['never_reached']:
        notes.append(
            f'{details["never_reached"]:,} recorded moves are never reached with the moves you play, such as '
            'alternatives that lost and answers to replies with no games; they are left out at every goal.'
        )
    notations = pgn.get('notations') or {}
    if notations.get('enabled'):
        if notations.get('applied'):
            notes.append(
                'Engine move evaluation notations (!, !?, ?!, ?, ??) were applied to the trimmed PGN '
                f'({notations["added"]:,} added, {notations["updated"]:,} updated, {notations["removed"]:,} removed).'
            )
        else:
            notes.append(
                'Automatic move notations (`trimmed_pgn_notations`) are enabled, waiting for imported evaluations.'
            )
    if notes:
        text += [' '.join(notes), '']
    chapters = [c for c in details['chapters'] if c['decisions']]
    if chapters:
        text += [
            '<details>',
            f'<summary>Moves kept by chapter at 1 in {goal:,} games</summary>',
            '',
            'A move recorded in several chapters counts in each. New repertoire score is conditional on entering '
            'the chapter, with the change from the full repertoire.',
            '',
            *table(
                ['Chapter', 'Moves kept', 'Share kept', 'New repertoire score'],
                [
                    [
                        refs.label(c['id'], True),
                        f'{c["kept"]:,} of {c["decisions"]:,}',
                        percentage(c['kept'] / c['decisions']),
                        _chapter_trimmed_score_cell(c),
                    ]
                    for c in chapters
                ],
            ),
            '</details>',
            '',
        ]
    return text


def _chapter_trimmed_score_cell(row: JsonObject) -> str:
    """A chapter's trimmed repertoire score at the coverage goal, with its change from the full repertoire."""
    if not row.get('score'):
        return 'unavailable'
    score_text = bounded_score(row['score'])
    bounds = row.get('change_bounds_pp')
    if bounds is None:
        return score_text
    if row.get('change_pp') == 0.0 and bounds == [0.0, 0.0]:
        return f'{score_text}<br>unchanged'
    change = bounded(row.get('change_pp'), bounds, lambda v: score_points(v, signed=True))
    return f'{score_text}<br>{change}'


def chapter_coverage_section(
    bundle: Bundle,
    cid: str,
    refs: Chapters,
    top: int,
    level: str = '##',
    anchor: str | None = None,
) -> list[str]:
    """How one chapter scores when trimmed to each coverage goal, and what your goal keeps and cuts in it."""
    data = bundle.get('coverage')
    if not data:
        return []
    details = data['at_goal']
    chapter_cov = next((c for c in details['chapters'] if c['id'] == cid), None)
    if chapter_cov is None:
        return []
    color = bundle['report']['color']
    goal = data['goal']
    pgn = details['pgn']
    name = pgn['path'].rsplit('/', 1)[-1]
    left_out = cid in (pgn.get('chapters_left_out') or [])
    protected = details.get('protected') or {}
    chapter_protected = [
        item
        for item in (protected.get('positions') or [])
        if cid in (item.get('chapter_attribution') or {}).get('source_ids', [])
    ]
    chapter_cuts = [
        c for c in details['cuts'] if cid in (c.get('chapter_attribution') or {}).get('source_ids', [])
    ]
    ch_levels = chapter_cov.get('levels') or []
    prow = chapter_cov.get('protected_row')

    decisions = chapter_cov['decisions']
    kept = chapter_cov['kept']
    if decisions:
        share = percentage(kept / decisions)
        moves_phrase = f'keeps **{kept:,} of {decisions:,}** recorded moves ({share}) in this chapter'
    else:
        moves_phrase = 'has no reachable recorded moves in this chapter'

    score_phrase = ''
    if chapter_cov.get('score'):
        full_score = ch_levels[-1]['score'] if ch_levels and ch_levels[-1].get('score') else None
        if full_score is not None:
            score_phrase = (
                f', scoring {bounded_score(chapter_cov["score"])} instead of {bounded_score(full_score)}'
            )
        else:
            score_phrase = f', scoring {bounded_score(chapter_cov["score"])}'
        if chapter_cov.get('leaving_earlier') is not None:
            score_phrase += f'; {percentage(chapter_cov["leaving_earlier"])} of chapter games leave preparation earlier'

    pgn_phrase = (
        f' This chapter is left out of the trimmed PGN ([{name}](@{pgn["path"]})) because it adds no kept moves '
        'beyond earlier chapters.'
        if left_out
        else f' Its kept lines are included in [{name}](@{pgn["path"]}).'
    )

    text = [
        *section(f'{level} Coverage goal', anchor),
        f'At your overall coverage goal of **1 in {goal:,} games**, the trimmed repertoire {moves_phrase}'
        f'{score_phrase}. Coverage cutoffs use overall repertoire reach across all {color.title()} games, while '
        'this chapter\'s score and games leaving preparation earlier below are conditional on entering the chapter.'
        + pgn_phrase
        + f' [Overall coverage goal](#{color}-coverage) · {about("coverage")}.',
        '',
    ]

    if ch_levels:
        goal_rows: list[list[Cell]] = []
        for r in ch_levels:
            show_prow = (
                r['goal'] == goal
                and bool(prow)
                and (
                    prow['kept'] != r['kept']
                    or prow.get('leaving_earlier') != r.get('leaving_earlier')
                    or prow.get('change_pp') != r.get('change_pp')
                )
            )
            if r['goal'] == goal and not show_prow:
                label = f'**{coverage_goal_label(r["goal"])}** (your goal)'
            else:
                label = coverage_goal_label(r['goal'])
            goal_rows.append(
                [
                    label,
                    f'{r["decisions"]:,}' if r['goal'] is None else f'{r["kept"]:,} of {r["decisions"]:,}',
                    'unavailable' if r.get('leaving_earlier') is None else percentage(r['leaving_earlier']),
                    'unavailable' if not r.get('score') else bounded_score(r['score']),
                    ''
                    if r['goal'] is None
                    else ('unavailable' if r.get('change_bounds_pp') is None else coverage_change(r)),
                ]
            )
            if show_prow and prow is not None:
                goal_rows.append(
                    [
                        f'**1 in {goal:,} + critical** (your trimmed PGN)',
                        f'{prow["kept"]:,} of {prow["decisions"]:,}',
                        'unavailable' if prow.get('leaving_earlier') is None else percentage(prow['leaving_earlier']),
                        'unavailable' if not prow.get('score') else bounded_score(prow['score']),
                        'unavailable' if prow.get('change_bounds_pp') is None else coverage_change(prow),
                    ]
                )
        text += table(
            ['Coverage goal', 'Chapter moves', 'Games leaving prep earlier', 'Score', 'Change'],
            goal_rows,
        )

    if chapter_protected:
        text += [
            f'**Critical moves kept below 1 in {goal:,} games**',
            '',
            f'{len(chapter_protected):,} critical move{"s" if len(chapter_protected) != 1 else ""} triggered in '
            'this chapter below the reach cutoff.',
            '',
            *table(
                ['Line', 'Chapter source', 'Overall reach', 'Your move', 'Why kept'],
                [
                    [
                        refs.position_cell(item),
                        refs.sources(item),
                        reach_cell(item['reach']),
                        escape(item['own_move_san']),
                        '; '.join(_format_protection_reason(reason) for reason in item['reasons']),
                    ]
                    for item in chapter_protected
                ],
            ),
        ]

    if chapter_cuts:
        cost = sum(c['cost_bounds_pp'][0] for c in chapter_cuts), sum(c['cost_bounds_pp'][1] for c in chapter_cuts)
        exact = all(c['cost_pp'] is not None for c in chapter_cuts)
        dropped = sum(c['decisions_dropped'] for c in chapter_cuts)
        text += [
            f'**Where preparation now ends at 1 in {goal:,} games**',
            '',
            f'{len(chapter_cuts):,} cut position{"s" if len(chapter_cuts) != 1 else ""} in this chapter, dropping '
            f'{dropped:,} move{"s" if dropped != 1 else ""} for '
            + bounded(cost[0] if exact else None, cost, lambda v: weighted(v, signed=True))
            + ' of the overall score. Reach and overall cost are on the overall repertoire, matching the main report.',
            '',
            *table(
                ['Line', 'Chapter source', 'Overall reach', 'Moves dropped', 'Overall cost'],
                [
                    [
                        refs.position_cell(c),
                        refs.sources(c),
                        reach_cell(c['reach']),
                        f'{c["decisions_dropped"]:,}',
                        bounded(c['cost_pp'], c['cost_bounds_pp'], lambda v: weighted(v, signed=True)),
                    ]
                    for c in chapter_cuts[:top]
                ],
            ),
        ]

    return text


def transposing_cell(row: JsonObject, refs: Chapters) -> str:
    """Your move after the reply, linked to the prepared position it reaches, and the chapters holding it."""
    route = refs.move_route(row)
    number = plies(route) // 2 + 1
    token = (
        f"{number}.{row['transposing_san']}"
        if row['exit_position'].split()[1] == 'w'
        else (f"{number}...{row['transposing_san']}")
    )
    chapters = refs.chapter_sources({'chapter_attribution': {'source_ids': row['target_chapters']}})
    link = analysis_url(row['transposition_target'], f'{route} {token}', refs.color)
    loss = (row.get('engine') or {}).get('loss_pp')
    engine = '' if loss is None else f'<br>engine loss {score_points(loss)}'
    return f'[{line(token)}]({link})<br>to {chapters}{engine}'


def change_cell(row: JsonObject) -> str:
    return (
        score_points(row['change_pp'], signed=True)
        + f"<br>Move {score_points(row['move_change_pp'], signed=True)}, "
        + f"prep {score_points(row['preparation_change_pp'], signed=True)}"
        + '<br>95%: '
        + interval_cell(row['change_interval_pp'])
    )


def _free_transpositions_tables(rows: Sequence[JsonObject], refs: Chapters, top: int) -> list[str]:
    text: list[str] = []
    for raise_score, name in ((True, 'Transposing raises your score'), (False, 'Transposing lowers your score')):
        shown = [r for r in rows if (r['change_pp'] > 0) == raise_score][:top]
        if not shown:
            continue
        text += [
            f'**{name}**',
            '',
            *table(
                ['Line', 'Chapter source', 'Games leaving prep here', 'Transpose with', 'Change'],
                [
                    [
                        refs.move_cell(r),
                        refs.sources(r),
                        reach_cell(r['reach']),
                        transposing_cell(r, refs),
                        change_cell(r),
                    ]
                    for r in shown
                ],
            ),
        ]
    return text


def free_transpositions_section(
    scope: JsonObject | None,
    refs: Chapters,
    top: int,
    level: str = '###',
    anchor: str | None = None,
    chapter: str | None = None,
) -> list[str]:
    """Unprepared replies after which one of your moves reaches prepared positions; on a chapter page, the
    replies that leave that chapter."""
    rows = [r for r in (scope or {}).get('free_transpositions', []) if not r.get('sparse')]
    if chapter is not None:
        rows = [r for r in rows if chapter in (r.get('chapter_attribution') or {}).get('context_ids', [])]
    if not rows:
        return []
    return [
        *section(f'{level} Free transpositions', anchor),
        'Unprepared replies after which one of your moves reaches a position you have prepared. Change is your '
        'score there minus the database score after the reply, which is how the reports count these games now; it '
        'splits into the move and your preparation after it. The comparison is with average play after the reply, '
        'not your best move there, so a negative change is a reason not to transpose and a positive one only '
        f'says it beats average play. {about("free-transpositions")}.',
        '',
        *_free_transpositions_tables(rows, refs, top),
    ]


def _prepared_transposes_to_cell(row: JsonObject, refs: Chapters) -> str:
    chapters = refs.chapter_sources({'chapter_attribution': {'source_ids': row['target_chapters']}})
    link = linked_line(row['target_line'], row['target'], refs.color)
    loss = (row.get('engine') or {}).get('loss_pp')
    engine = '' if loss is None else f'<br>engine loss {score_points(loss)}'
    return f'{link}<br>to {chapters}{engine}'


def _prepared_change_cell(row: JsonObject) -> str:
    text = (
        score_points(row['change_pp'], signed=True)
        + f"<br>Move {score_points(row['move_change_pp'], signed=True)}, "
        + f"prep {score_points(row['preparation_change_pp'], signed=True)}"
    )
    if row.get('local_gain_interval_pp'):
        text += '<br>95%: ' + interval_cell(row['local_gain_interval_pp'])
    return text


def _comment_warning_issue(row: JsonObject, refs: Chapters) -> str:
    reason = row['reason']
    if reason == 'no_match':
        return 'No other line reaches this position'
    if reason == 'unanswered_target':
        others = refs.chapter_sources({'chapter_attribution': {'source_ids': row.get('other_chapters', [])}})
        return 'Other occurrence also ends without a reply' + ('' if others == 'None' else f' ({others})')
    if reason == 'continues_after_comment':
        moves = ', '.join(escape(m) for m in row.get('continuing_moves', []))
        base = (
            f'Lines continue after transposition comment ({moves})'
            if moves
            else 'Lines continue after transposition comment'
        )
        notes = {
            'covered': 'already covered elsewhere (safe to prune)',
            'partial': 'partly unique to this branch (check before pruning)',
            'unique': 'unique to this branch (likely a stray comment)',
        }
        note = notes.get(row.get('continuation_coverage') or '')
        return f'{base}; {note}' if note else base
    return escape(reason)


def _comment_warnings_table(rows: Sequence[JsonObject], refs: Chapters) -> list[str]:
    return table(
        ['Line', 'Chapter', 'Comment', 'Issue'],
        [
            [
                linked_line(r['line'], r['position'], refs.color),
                refs.label(r['chapter']),
                escape(r['comment']),
                _comment_warning_issue(r, refs),
            ]
            for r in rows
        ],
    )


def _redundant_lines_table(rows: Sequence[JsonObject], refs: Chapters) -> list[str]:
    table_rows: list[list[Cell]] = []
    for r in rows:
        kind_label = 'own-move conflict' if r.get('has_conflict') else f"{escape(r['relation'])} ({r['turn']} turn)"
        branches = [
            f"{refs.label(b['chapter'])}: {linked_line(b['line'], r['position'], refs.color)} → "
            f"{', '.join(escape(m) for m in b['next_moves'])} ({b['depth']} plies, {b['moves']} moves)"
            for b in r['branches']
        ]
        table_rows.append(
            [
                refs.position_cell(r),
                kind_label,
                f"{r['redundant_moves']:,}",
                '<br>'.join(branches),
            ]
        )
    return table(['Position', 'Kind', 'Redundant moves', 'Continuing branches'], table_rows)


def transpositions_section(
    bundle: Bundle,
    refs: Chapters,
    top: int,
    level: str = '###',
    anchor: str | None = None,
    chapter: str | None = None,
) -> list[str]:
    """Transposition hubs, cross-chapter flows, prepared and free transpositions, and study warnings."""
    report = bundle['report']
    color = report['color']
    anchor = anchor or f'{color}-transpositions'
    sub = level + '#'
    scoped_refs = refs.for_scope(chapter or 'overall')
    vuln_overall = (bundle.get('vulnerabilities') or {}).get('overall') or {}
    trans = vuln_overall.get('transpositions') or {}

    parts: list[str] = []

    # 1. Transposition hubs
    hubs = trans.get('hubs', [])
    if chapter is not None:
        hubs = [h for h in hubs if chapter in h.get('chapters', [])]
    hubs = hubs[:top]
    if hubs:
        parts += [
            *section(f'{sub} Transposition hubs', f'{anchor}-hubs'),
            'Prepared positions reached by more than one move order, ranked by reach arriving outside the most common '
            'route.',
            '',
            *table(
                [
                    'Position',
                    'Chapter source',
                    'Total reach',
                    'Incoming routes',
                    'Reused own moves',
                    'Repertoire score',
                ],
                [
                    [
                        scoped_refs.position_cell(h),
                        scoped_refs.sources(
                            {'position': h['position'], 'chapter_attribution': {'source_ids': h['chapters']}}
                        ),
                        percentage(h['reach']) + f"<br>Extra {percentage(h['transposition_reach'])}",
                        f"{h['incoming_routes']:,}",
                        f"{h['reused_own_moves']:,}",
                        bounded_score(h, 'repertoire_score')
                        + (
                            '<br>Delta '
                            + bounded_delta_points(
                                h['repertoire_score'],
                                h.get('database_score'),
                                score_bounds(h, 'repertoire_score'),
                            )
                            if h['delta_pp'] is not None
                            or (score_bounds(h, 'repertoire_score') and h.get('database_score') is not None)
                            else ''
                        ),
                    ]
                    for h in hubs
                ],
            ),
        ]

    # 2. Cross-chapter transpositions
    transitions = [t for t in report.get('chapter_transitions', []) if (t.get('joint_probability') or 0) > 0]
    if chapter is None:
        flows = sorted(transitions, key=lambda t: (-t['joint_probability'], t['source_id'], t['destination_id']))[:top]
        if flows:
            parts += [
                *section(f'{sub} Cross-chapter transpositions', f'{anchor}-chapters'),
                'How often games enter one chapter and later reach another chapter, including shared entries. '
                'Rows overlap.',
                '',
                *table(
                    ['Flow', 'Overall reach', 'Share of source'],
                    [
                        [
                            f"{refs.label(t['source_id'], True)} → {refs.label(t['destination_id'], True)}",
                            reach_cell(t['joint_probability']),
                            percentage(t['conditional_probability']),
                        ]
                        for t in flows
                    ],
                ),
            ]
    else:
        outgoing = sorted(
            (t for t in transitions if t['source_id'] == chapter and (t.get('conditional_probability') or 0) > 0),
            key=lambda t: (-t['conditional_probability'], t['destination_id']),
        )[:top]
        incoming = sorted(
            (t for t in transitions if t['destination_id'] == chapter and (t.get('joint_probability') or 0) > 0),
            key=lambda t: (-t['joint_probability'], t['source_id']),
        )[:top]
        if outgoing or incoming:
            parts += section(f'{sub} Cross-chapter transpositions', f'{anchor}-chapters')
            if outgoing:
                parts += [
                    '**Transposes into**',
                    '',
                    'The chance of reaching each chapter at or after entering this one, including a shared entry. '
                    'Rows overlap.',
                    '',
                    *table(
                        ['Destination', 'Conditional probability', 'Overall reach'],
                        [
                            [
                                refs.label(t['destination_id'], True),
                                percentage(t['conditional_probability']),
                                percentage(t['joint_probability']),
                            ]
                            for t in outgoing
                        ],
                    ),
                ]
            if incoming:
                parts += [
                    '**Reached by transposition from**',
                    '',
                    'Earlier chapters whose games reach this chapter at or after entry. Rows overlap.',
                    '',
                    *table(
                        ['Source chapter', 'Overall reach', 'Share of source'],
                        [
                            [
                                refs.label(t['source_id'], True),
                                reach_cell(t['joint_probability']),
                                percentage(t['conditional_probability']),
                            ]
                            for t in incoming
                        ],
                    ),
                ]

    # 3. Prepared transpositions
    prep_rows = [r for r in trans.get('prepared', []) if not r.get('sparse') and r.get('change_pp') is not None]
    if chapter is not None:
        prep_rows = [
            r for r in prep_rows if chapter in r.get('source_chapters', []) or chapter in r.get('target_chapters', [])
        ]
    best_prep = sorted(
        (r for r in prep_rows if r['change_pp'] > 0),
        key=lambda r: (-(r['weighted_change_pp'] or 0.0), r['id']),
    )[:top]
    worst_prep = sorted(
        (r for r in prep_rows if r['change_pp'] < 0),
        key=lambda r: ((r['weighted_change_pp'] or 0.0), r['id']),
    )[:top]
    if best_prep or worst_prep:
        parts += [
            *section(f'{sub} Prepared transpositions', f'{anchor}-prepared'),
            'Prepared own moves on non-primary routes that transpose into existing preparation, ranked by move reach '
            'times the change over the database score before the move. Change splits into the move itself and your '
            f'preparation after the target position. {about("transpositions")}.',
            '',
        ]
        for heading_text, subset in (
            ('Best prepared transpositions', best_prep),
            ('Costly prepared transpositions', worst_prep),
        ):
            if not subset:
                continue
            parts += [
                f'**{heading_text}**',
                '',
                *table(
                    ['Transposing move', 'Chapter source', 'Move reach', 'Transposes to', 'Change'],
                    [
                        [
                            scoped_refs.move_cell(r),
                            scoped_refs.sources(r),
                            reach_cell(r['reach']) + f"<br>Weighted {weighted(r['weighted_change_pp'], signed=True)}",
                            _prepared_transposes_to_cell(r, scoped_refs),
                            _prepared_change_cell(r),
                        ]
                        for r in subset
                    ],
                ),
            ]

    # 4. Free transpositions
    parts += free_transpositions_section(vuln_overall, refs, top, level=sub, anchor=f'{anchor}-free', chapter=chapter)

    # 5. Study consistency warnings
    cw = trans.get('comment_warnings', [])
    rl = trans.get('redundant_lines', [])
    if chapter is not None:
        cw = [r for r in cw if r['chapter'] == chapter]
        rl = [r for r in rl if chapter in r.get('chapters', [])]
    if cw or rl:
        parts += [
            *section(f'{sub} Study consistency warnings', f'{anchor}-issues'),
            'Transposition comments and duplicated subtrees in the study PGN that may hide stale or conflicting moves. '
            f'{about("transposition-issues")}.',
            '',
        ]
        if cw:
            parts += ['**Transposition comment warnings**', '', *_comment_warnings_table(cw, refs)]
        if rl:
            parts += ['**Redundant transpositional lines**', '', *_redundant_lines_table(rl, refs)]

    if not parts:
        return []

    edge_scope = (
        vuln_overall if chapter is None else scope_by_id(bundle.get('vulnerabilities'), 'chapters').get(chapter, {})
    )
    edge_ledger = edge_scope.get('edge') or {}
    edge_anchor = f'{refs.anchor(chapter)}-edge' if chapter is not None else f'{color}-edge'
    intro = (
        'Where lines across your repertoire meet at the same position: transposition hubs, cross-chapter flows, '
        'prepared transpositions, and unprepared replies that could transpose back.'
    )
    if edge_ledger.get('status') == Status.RESOLVED and edge_ledger.get('transpositions'):
        intro += (
            ' For how differing move-order frequencies shift your database score, see '
            f'[where your edge comes from](#{edge_anchor}).'
        )
    intro += f' {about("transpositions")}.'
    return [*section(f'{level} Transpositions', anchor), intro, '', *parts]


NO_EVALUATIONS = 'No engine evaluations yet: download the Lichess evaluation export and run `repertoire evals import`.'


def engine_resolved(bundle: Bundle) -> bool:
    return (bundle.get('engine') or {}).get('status') == Status.RESOLVED


def engine_missing(bundles: Sequence[Bundle]) -> bool:
    """Whether an engine analysis ran but found no evaluations; reports say so once per page."""
    return any(b.get('engine') is not None and not engine_resolved(b) for b in bundles)


def engine_value(evaluation: JsonObject | None) -> str:
    """One position's evaluation from your side: pawns, or moves to mate (#-3 means you are mated)."""
    if not evaluation:
        return 'no evaluation'
    if evaluation.get('mate') is not None:
        return f"#{evaluation['mate']}"
    return pawns(evaluation.get('cp'))


def engine_coverage(exits: JsonObject) -> str:
    total = exits.get('reach') or 0
    if not total:
        return ''
    floored = exits['floored_reach'] / total
    text = f"Evaluations cover {percentage(exits['evaluated_reach'] / total)} of those games"
    if floored >= 0.0005:
        text += f'; for another {percentage(floored)}, the position before the reply bounds the evaluation from below'
    return text + '.'


def engine_exits_sentence(exits: JsonObject, bold: bool = False) -> str | None:
    score = exits.get('engine_score')
    if score is None:
        return None
    value = pawns(centipawn_equivalent(score))
    if bold:
        value = f'**{value}**'
    return (
        f'Where preparation ends, the engine gives you {value} ({percentage(score)}) on average, against the '
        f"database's {percentage(exits['database_score'])} over the same games. {engine_coverage(exits)}"
    )


def engine_sentence(bundle: Bundle) -> str | None:
    """The summary's line on the engine's view where preparation ends, when there are evaluations."""
    if not engine_resolved(bundle):
        return None
    return engine_exits_sentence(scope_by_id(bundle.get('engine')).get('overall', {}).get('exits', {}), bold=True)


def judged(value: float | None, name: str | None, signed: bool = True) -> str:
    return 'unavailable' if value is None else score_points(value, signed=signed) + (f'<br>{name}' if name else '')


def engine_section(
    bundle: Bundle,
    refs: Chapters,
    top: int,
    level: str = '###',
    anchor: str | None = None,
    scope_id: str = 'overall',
) -> list[str]:
    """The engine's view of one scope: the whole color, or on a chapter page that chapter. Without evaluations a
    chapter page says so in place of the section; the full report says it once near the top."""
    engine = bundle.get('engine')
    if engine is None:
        return []
    heading = section(f'{level} Engine view', anchor)
    if not engine_resolved(bundle):
        return [*heading, NO_EVALUATIONS, ''] if scope_id != 'overall' else []
    refs = refs.for_scope(scope_id)
    vulnerabilities = bundle.get('vulnerabilities', {})
    scope = (
        vulnerabilities.get('overall')
        if scope_id == 'overall'
        else scope_by_id(vulnerabilities, 'chapters').get(scope_id)
    ) or {}
    text = [
        *heading,
        'Stockfish evaluations from the Lichess evaluation export, converted to your expected score with the Lichess '
        'win-chance curve, so they read on the same scale as database scores. They judge positions objectively and '
        f'never change a score. {about("engine")}.',
        '',
    ]
    sentence = engine_exits_sentence(scope_by_id(engine).get(scope_id, {}).get('exits', {}))
    if sentence:
        text += [sentence, '']
    moves = scope.get('all_signed_rows', [])
    own = sorted(
        (
            r
            for r in non_sparse_rows(moves)
            if r['kind'] == 'own'
            and (r.get('engine') or {}).get('judgement')
            and r.get('move_database_score') is not None
        ),
        key=lambda r: (-r['branch_reach'] * r['engine']['loss_pp'], r['id']),
    )[:top]
    if own:
        has_refut = any((r['engine'] or {}).get('refutation') for r in own)
        own_headers = [
            'Line',
            'Chapter source',
            move_reach_label(scope),
            'Move gain',
            'Engine loss',
            *(['Refutation'] if has_refut else []),
        ]
        own_rows = []
        for r in own:
            ref = (r['engine'] or {}).get('refutation')
            ref_cell = f"{escape(ref['move_san'])} ({'prepared' if ref['prepared'] else 'unprepared'})" if ref else '-'
            own_rows.append(
                [
                    refs.move_cell(r),
                    refs.sources(r),
                    reach_cell(r['branch_reach']),
                    score_points(100 * (r['move_database_score'] - r['reference_score']), signed=True),
                    judged(r['engine']['loss_pp'], r['engine']['judgement'], signed=False),
                    *([ref_cell] if has_refut else []),
                ]
            )
        text += [
            '**Your moves the engine questions**',
            '',
            'Your moves that lower your expected score by at least 5 points by the engine, which Lichess calls an '
            'inaccuracy, ranked by move reach × engine loss. The move gain is the database view: a positive one means '
            'the move scores well in practice anyway.',
            '',
            *table(own_headers, own_rows),
        ]
    mistakes = sorted(
        (
            r
            for r in non_sparse_rows(moves)
            if r['kind'] == 'opponent' and (r.get('engine') or {}).get('judgement') and r.get('move_score') is not None
        ),
        key=lambda r: (-r['branch_reach'] * r['engine']['swing_pp'], r['id']),
    )
    for prepared, name, blurb in (
        (
            False,
            'Unpunished opponent mistakes',
            'Opponent replies that raise your expected score by at least 5 points by the engine but have no prepared '
            'answer, ranked by move reach × that gain. Your score after is the database score.',
        ),
        (
            True,
            'Prepared opponent mistakes',
            'Opponent replies that raise your expected score by at least 5 points by the engine and that your '
            'preparation answers, ranked by move reach × that gain. Your score after is your repertoire score.',
        ),
    ):
        replies = [r for r in mistakes if r['prepared'] == prepared][:top]
        if not replies:
            continue
        text += [
            f'**{name}**',
            '',
            blurb,
            '',
            *table(
                ['Line', 'Chapter source', move_reach_label(scope), 'Engine gain', 'Your score after'],
                [
                    [
                        refs.move_cell(r),
                        refs.sources(r),
                        reach_cell(r['branch_reach']),
                        judged(r['engine']['swing_pp'], r['engine']['judgement']),
                        percentage(r['move_score']),
                    ]
                    for r in replies
                ],
            ),
        ]
    positions = engine.get('positions', {})
    stops = [
        s
        for s in scope_by_id(bundle.get('preparation')).get(scope_id, {}).get('stops', [])
        if s['position'] in positions and not s.get('sparse') and s.get('score') is not None and s.get('reach')
    ]
    stops.sort(
        key=lambda s: (-s['reach'] * abs(s['score'] - positions[s['position']]['expected_score']), s['position'])
    )
    if stops:
        text += [
            '**Where the database and the engine disagree**',
            '',
            'Places where preparation ends whose database score differs most from the engine, weighted by how often '
            'games end there. Database above engine: opponents there go wrong in practice. Engine above database: '
            'a position better than it plays, worth learning to convert.',
            '',
            *table(
                ['Line', 'Chapter source', 'Games leaving prep here', 'Database', 'Engine'],
                [
                    [
                        stop_cell(s, refs),
                        refs.sources(s),
                        reach_cell(s['reach']),
                        percentage(s['score']),
                        engine_value(positions[s['position']])
                        + '<br>'
                        + percentage(positions[s['position']]['expected_score']),
                    ]
                    for s in stops[:top]
                ],
            ),
        ]
    critical = scope_by_id(engine).get(scope_id, {}).get('critical') or {}
    tests = critical.get('unprepared_engine_tests', [])[:top]
    if tests:
        text += _unprepared_tests_table(tests, scope, refs)
    sharp_replies = critical.get('sharp_unprepared_replies', [])[:top]
    if sharp_replies:
        text += _sharp_unprepared_table(sharp_replies, scope, refs)
    cliffs = critical.get('endpoint_cliffs', [])[:top]
    if cliffs:
        text += [
            '**Preparation ending before a sharp move**',
            '',
            'Prepared endpoints where you are to move and have no recorded move, ranked by reach × only-move gap.',
            '',
            *table(
                ['Line', 'Chapter source', position_reach_label(scope), 'Database vs engine', 'Critical move'],
                [
                    [
                        refs.position_cell(c),
                        refs.sources(c),
                        reach_cell(c['reach']),
                        _db_vs_engine_cell(c.get('database_score'), c.get('engine_score')),
                        f"{escape(c['best_move_san'])} (+{c['gap_pp']:.1f} pp vs {escape(c['second_move_san'])})",
                    ]
                    for c in cliffs
                ],
            ),
        ]
    notations = scope_by_id(engine).get(scope_id, {}).get('notations') or {}
    if notations.get('items'):
        text += _move_notations_section(notations, scope, refs, top)
    return text


def _format_nag_cell(item: JsonObject) -> str:
    cur = ' / '.join('none' if part == 'none' else f'`{part}`' for part in item['current_label'].split(' / '))
    exp = 'none' if item['expected_label'] == 'none' else f'`{item["expected_label"]}`'
    return f'{cur} → {exp}'


def _notation_basis(item: JsonObject) -> str:
    expected = item.get('expected_nag')
    loss = item.get('loss_pp')
    loss_cp = item.get('loss_cp')
    cp_j = item.get('cp_judgement')
    gap = item.get('gap_pp')
    best = item.get('best_move_san')
    second = item.get('second_move_san')
    if expected == '!?':
        db_gain = item.get('db_gain_pp')
        if loss is not None and loss_cp is not None:
            cp_part = f'-{loss_cp} cp' if loss_cp >= 0 else f'+{abs(loss_cp)} cp'
            parts = [f'inaccuracy (-{loss:.1f} pp, {cp_part})']
        elif loss is not None:
            parts = [f'inaccuracy (-{loss:.1f} pp)']
        else:
            parts = ['inaccuracy']
        if db_gain is not None:
            parts.append(f'DB +{db_gain:.1f} pp')
        if best:
            parts.append(f'best {escape(best)}')
        return '; '.join(parts)
    if expected in ('?!', '?', '??'):
        j = item.get('judgement') or 'drop'
        if loss is not None and loss_cp is not None:
            cp_part = f'-{loss_cp} cp' if loss_cp >= 0 else f'+{abs(loss_cp)} cp'
            parts = [f'{j} (-{loss:.1f} pp, {cp_part})']
        elif loss is not None:
            parts = [f'{j} (-{loss:.1f} pp)']
        else:
            parts = [str(j)]
        if best:
            parts.append(f'best {escape(best)}')
        return '; '.join(parts)
    if expected == '!':
        src = '1-ply evals' if item.get('sharpness_source') == 'children' else 'multi-PV'
        if gap is not None and second:
            return f'only move (+{gap:.1f} pp vs {escape(second)}; {src})'
        if gap is not None:
            return f'only move (+{gap:.1f} pp; {src})'
        return 'only move'
    current_nags = item.get('current_nags') or ()
    has_bang = '!' in current_nags
    has_neg = any(g in ('?!', '?', '??') for g in current_nags)
    loss_note = (
        f'engine loss {loss:.1f} pp (< 5.0 pp)'
        if loss is not None and loss >= 0.0
        else f'engine loss {loss:+.1f} pp (< 5.0 pp)'
        if loss is not None
        else 'not flagged by engine'
    )
    if loss is not None and loss_cp is not None:
        cp_suffix = f'{loss_cp} cp ({cp_j})' if cp_j else f'{loss_cp} cp (< 50 cp)'
        loss_note = f'{loss_note}, {cp_suffix}'
    if has_neg and not has_bang:
        return loss_note
    if has_bang:
        if item.get('trivial_recapture'):
            return 'obvious single recapture'
        if best and best != item.get('move_san') and (loss is None or loss >= 0.0):
            return f'not best move (best {escape(best)})'
        if gap is not None and gap < 5.0:
            vs = f' vs {escape(second)}' if second else ''
            return f'gap +{gap:.1f} pp{vs} (< 5.0 pp)'
    if loss is not None and loss < 5.0:
        return loss_note
    return 'not flagged by engine'


def _move_notations_section(notations: JsonObject, scope: JsonObject, refs: Chapters, top: int) -> list[str]:
    items = notations.get('items') or []
    if not items:
        return []
    headers = ['Line', 'Chapter source', move_reach_label(scope), 'Current → Suggested', 'Engine basis']

    def row_cells(item: JsonObject) -> list[Cell]:
        return [
            refs.move_cell(item),
            refs.sources(item),
            reach_cell(item['reach']),
            _format_nag_cell(item),
            _notation_basis(item),
        ]

    text = [
        '**Move evaluation notations to update**',
        '',
        f'Evaluated {notations["evaluated"]:,} prepared and opponent moves with before/after Stockfish evaluations: '
        f'{notations["confirmed"]:,} match, {notations["missing_count"]:,} are missing a notation '
        '(`!`, `!?`, `?!`, `?`, `??`), and '
        f'{notations["inaccurate_count"]:,} have an inaccurate notation, ordered by reach. '
        'Suggested glyphs use Lichess score thresholds (`?!` at 5 pp, `?` at 10 pp, `??` at 15 pp), `!?` when a '
        '5-10 pp engine inaccuracy raises the mover\'s pure database expected score by at least 5 pp (non-sparse, '
        '95% lower bound > 0), and `!` when a non-recapture best move (excluding captures of undefended non-pawn '
        'pieces) beats the second choice by at least 10 pp; existing `!` notations remain valid down to 5 pp '
        '(excluding single-piece recaptures), existing `!?` notations are only flagged on mistakes or blunders, '
        'and existing negative notations are only flagged as inaccurate when they fall outside the union of those '
        'score thresholds and centipawn thresholds (`?!` 50-99 cp, `?` 100-299 cp, `??` 300+ cp) unless upgraded to '
        '`!?`.',
        '',
        *table(headers, [row_cells(item) for item in items[:top]]),
    ]
    if len(items) > top:
        text += [
            '<details>',
            f'<summary>All {len(items):,} missing and inaccurate move notations</summary>',
            '',
            *table(headers, [row_cells(item) for item in items]),
            '</details>',
            '',
        ]
    return text


def _db_vs_engine_cell(db_score: float | None, eng_score: float | None, diff_pp: float | None = None) -> str:
    db_part = 'DB ' + (percentage(db_score) if db_score is not None else 'n/a')
    eng_part = 'Engine ' + (engine_mean(eng_score).replace('<br>', ' ') if eng_score is not None else 'n/a')
    if diff_pp is not None:
        eng_part += f' ({score_points(diff_pp, signed=True)})'
    return f'{db_part}<br>{eng_part}'


def _unprepared_tests_table(tests: Sequence[JsonObject], scope: JsonObject, refs: Chapters) -> list[str]:
    rows: list[list[Cell]] = []
    for r in tests:
        reply_reach = (
            '0% (0 games)' if r.get('sample_count', 0) == 0 and r['move_reach'] == 0 else reach_cell(r['move_reach'])
        )
        reach_str = f"Parent {reach_cell(r['parent_reach'])}<br>Reply {reply_reach}"
        score_str = f"Rep {percentage(r.get('repertoire_score'))}<br>" + _db_vs_engine_cell(
            r.get('database_score'), r.get('engine_score')
        )
        rs = r.get('reply_sharpness')
        notes = []
        if rs:
            notes.append(f"{escape(rs['best_move_san'])} (+{rs['gap_pp']:.1f} pp vs {escape(rs['second_move_san'])})")
        if r.get('is_refutation'):
            notes.append('Refutes your move')
        if r.get('at_chapter_end'):
            notes.append('Ends prep')
        rows.append(
            [
                refs.move_cell(r),
                refs.sources(r),
                reach_str,
                score_str,
                rating_cell(r.get('opponent_rating')),
                '<br>'.join(notes) if notes else '-',
            ]
        )
    return [
        '**Unprepared opponent engine tests**',
        '',
        "Positions where the engine's top move for the opponent has no prepared reply, ranked by parent reach × "
        'objective/database drop and reply sharpness.',
        '',
        *table(
            ['Line', 'Chapter source', 'Parent / reply reach', 'Repertoire vs reply', 'Opponent rating', 'Best reply'],
            rows,
        ),
    ]


def _sharp_unprepared_table(replies: Sequence[JsonObject], scope: JsonObject, refs: Chapters) -> list[str]:
    rows: list[list[Cell]] = []
    for r in replies:
        sh = r.get('sharpness')
        reply_note = (
            f"{escape(sh['best_move_san'])} (+{sh['gap_pp']:.1f} pp vs {escape(sh['second_move_san'])})"
            if sh
            else 'High engine advantage vs DB'
        )
        rows.append(
            [
                refs.move_cell(r),
                refs.sources(r),
                reach_cell(r['move_reach']),
                _db_vs_engine_cell(r.get('database_score'), r.get('engine_score'), r.get('engine_minus_db_pp')),
                reply_note,
            ]
        )
    return [
        '**Sharp unprepared replies and traps**',
        '',
        'Well-sampled unprepared opponent replies that land on an only-move tactic or where the engine scores much '
        'higher than database results.',
        '',
        *table(
            ['Line', 'Chapter source', move_reach_label(scope), 'Database vs engine', 'Critical reply'],
            rows,
        ),
    ]


def stop_cell(stop: JsonObject, refs: Chapters) -> str:
    """A place where preparation ends, labeled like the reply rows: the parent board's route plus the reply."""
    parent, move = stop.get('parent_position'), stop.get('move')
    if not parent or not move:
        return refs.position_cell(stop)
    return refs.move_cell(dict(position=parent, move_san=san(parent, move), line=stop['line'], kind='opponent'))


# Each table of an unplayed move's lines shows the lines with the largest effects, and every line at least this
# common after either move; the rest are combined by kind.
ALTERNATIVE_LINE_ROWS = 8
ALTERNATIVE_LINE_SHARE = 0.05
STOP_LABELS = {
    'theory_leaf': 'preparation ends',
    'repetition': 'draw by repetition',
    'other_stop': 'game over',
    'no_recorded_continuation': 'other replies',
    'unresolved_distribution': 'no table',
}


def option_chapters(
    option: JsonObject,
    refs: Chapters,
    canonical_path: Sequence[str] | None = None,
    position: str | None = None,
    show_all_routes: bool = False,
) -> str:
    """The chapters recording a move, marked when only their side variations do, plus order-sensitive routes."""
    ordered = sorted(option['chapters'], key=lambda cid: refs.entries.get(cid, (float('inf'),))[0])
    text = ', '.join(refs.label(cid) for cid in ordered)
    if option.get('sideline'):
        text += ' (side variation)'
    sources = option.get('sources') or []
    if canonical_path is not None and sources:
        canonical = list(canonical_path)
        if show_all_routes or any(s['path'] != canonical for s in sources):
            multi = len(sources) > 1 or len(ordered) > 1
            routes = []
            for source in sources:
                route = line_text(source['path'])
                formatted = linked_line(route, position, refs.color) if position else line(route)
                prefix = f"{refs.label(source['chapter'])} via " if multi else 'via '
                routes.append(prefix + formatted)
            if routes:
                text += '<br>' + '<br>'.join(routes)
    return text


def numbered(path: Sequence[str], move_san: str) -> str:
    """A move with its number after `path`, such as 3... Nf6."""
    return line(line_text([*path, move_san]).split()[-1])


def alternative_line_cell(row: JsonObject, board: Sequence[str], refs: Chapters, after: str) -> str:
    """The moves from the contested board, linked to the full line, over what happens there and its chapters."""
    full = line_text(row['path'])
    moves = ' '.join(full.split()[len(board) :])
    target = children(row['position'])[row['move']] if row['kind'] == 'stop' and row['move'] else row['position']
    link = f'[{line(moves)}]({analysis_url(target, full, refs.color)})'
    if row['kind'] == 'stop' and row['stop'] == 'deviation':
        return f"{link}<br>{refs.chapter_sources({'chapter_attribution': {'context_ids': row['chapters']}})}"
    kind = (
        f"transposition, also {line(' '.join(line_text(row['played_path']).split()[len(board) :]))}"
        if row['kind'] == 'meet' and row.get('played_path')
        else 'transposition'
        if row['kind'] == 'meet'
        else f'only after {after}'
        if row['kind'] == 'only'
        else STOP_LABELS.get(row['stop'], 'stops')
    )
    chapters = refs.chapter_sources({'chapter_attribution': {'source_ids': row['chapters']}})
    return f'{link}<br>{kind}' + ('' if chapters == 'None' else f' · {chapters}')


def alternative_lines(
    alternative: JsonObject, option: JsonObject, refs: Chapters, level: str, anchor: str
) -> list[str]:
    """One unplayed move followed line by line until its games meet the played move's again."""
    color = refs.color.title()
    board = alternative['path']
    played = next(o for o in alternative['options'] if o['move'] == alternative['selected'])
    mine, theirs = numbered(board, option['san']), numbered(board, played['san'])
    rows = option['lines']

    def share(key: str, kind: str) -> str:
        return percentage(sum(r[key] for r in rows if r['kind'] == kind))

    difference = None if option['score'] is None or played['score'] is None else option['score'] - played['score']
    change = None if difference is None or alternative['reach'] is None else alternative['reach'] * difference
    chapters = {o['move']: option_chapters(o, refs) for o in (option, played)}
    sentence = (
        f"{mine} ({chapters[option['move']]}) scores {percentage(option['score'])} here against "
        f"{percentage(played['score'])} for {theirs} ({chapters[played['move']]}): "
        f"{score_points(None if difference is None else 100 * difference, signed=True)} at the position"
    )
    if change is not None:
        sentence += f', {weighted(100 * change, signed=True)} on your {color} score'
    text = [
        *section(f'{level} {mine} instead of {theirs} after {line(line_text(board))}', anchor),
        sentence + '.',
        '',
        (
            f"After {mine}, {share('share', 'meet')} of games transpose into positions {theirs} also reaches "
            f"({share('played_share', 'meet')} after {theirs}), {share('share', 'only')} stay in lines only "
            f"{mine} reaches ({share('played_share', 'only')} only after {theirs}), and "
            if any(r['kind'] == 'meet' for r in rows)
            else f"The lines after {mine} and {theirs} never meet, so they are compared reply by reply. After "
            f"{mine}, {share('share', 'only')} of games stay in its lines ({share('played_share', 'only')} after "
            f"{theirs}) and "
        )
        + f"{share('share', 'stop')} leave preparation first ({share('played_share', 'stop')}). Effect weighs each "
        f"line's score against {theirs}'s by how much more often {mine} reaches it; the effects add up to the "
        f"difference. {about('alternative-lines')}.",
        '',
    ]

    def cells(label: str, mine_share: float, their_share: float, score: str, effect: float) -> list[Cell]:
        return [
            label,
            percentage(mine_share) if mine_share else '',
            percentage(their_share) if their_share else '',
            score,
            score_points(100 * effect, 2, signed=True),
        ]

    shown = [
        r
        for i, r in enumerate(rows)
        if i < ALTERNATIVE_LINE_ROWS or max(r['share'], r['played_share']) >= ALTERNATIVE_LINE_SHARE
    ]
    body = [
        cells(
            alternative_line_cell(r, board, refs, mine if r['share'] else theirs),
            r['share'],
            r['played_share'],
            percentage(r['score']),
            r['effect'],
        )
        for r in shown
    ]
    for kinds, label in (
        (('meet',), 'Other transpositions'),
        (('only',), 'Other lines only one move reaches'),
        (('stop',), 'Other places preparation ends'),
    ):
        rest = [r for r in rows if r['kind'] in kinds and r not in shown]
        if rest:
            body.append(
                cells(
                    f'{label} ({len(rest):,})',
                    sum(r['share'] for r in rest),
                    sum(r['played_share'] for r in rest),
                    '',
                    sum(r['effect'] for r in rest),
                )
            )
    body.append([f'**{c}**' if c else c for c in cells('Total', 1.0, 1.0, '', sum(r['effect'] for r in rows))])
    return text + table(['Line', f'After {mine}', f'After {theirs}', 'Score from there', 'Effect here'], body)


def alternatives_section(
    report: JsonObject,
    refs: Chapters,
    level: str = '###',
    anchor: str | None = None,
    chapter: str | None = None,
    detailed: bool = True,
) -> list[str]:
    """Boards where chapters compete: every alternative's score there and which one the repertoire plays, then
    each unplayed move line by line. `chapter` keeps the boards where that chapter's move competes; without
    `detailed`, the moves link to the full report's line tables instead."""
    color = report['color']
    anchor = anchor or f'{color}-alternatives'
    details = anchor if detailed else f'{color}-alternatives'
    rows: list[list[Cell]] = []
    sections: list[str] = []
    for index, alternative in enumerate(report.get('alternatives', []), 1):
        if chapter is not None and not any(chapter in o['chapters'] for o in alternative['options']):
            continue
        played = next(o for o in alternative['options'] if o['move'] == alternative['selected'])
        board = alternative['path']
        route = line_text(board)
        all_chapters = [cid for o in alternative['options'] for cid in o['chapters']]
        has_transposed = any(s['path'] != board for o in alternative['options'] for s in (o.get('sources') or []))
        show_all_routes = has_transposed and len(all_chapters) > len(set(all_chapters))
        for i, option in enumerate(sorted(alternative['options'], key=lambda o: o['move'] != alternative['selected'])):
            difference = (
                None if option['score'] is None or played['score'] is None else option['score'] - played['score']
            )
            change = None if difference is None or alternative['reach'] is None else alternative['reach'] * difference
            target = f"{details}-{index}-{option['move']}"
            move = escape(option['san'])
            if option is played:
                move += ' **(played)**'
            elif option.get('lines'):
                move += f' · [lines](#{target})'
            rows.append(
                [
                    refs.position_cell({'position': alternative['position']}, route) if i == 0 else '',
                    percentage(alternative['reach']) if i == 0 else '',
                    move,
                    option_chapters(
                        option,
                        refs,
                        canonical_path=board,
                        position=alternative['position'],
                        show_all_routes=show_all_routes,
                    ),
                    bounded(
                        option['score'],
                        [option['resolved_contribution'], option['resolved_contribution'] + option['unresolved_mass']],
                    ),
                    ''
                    if option is played
                    else score_points(None if difference is None else 100 * difference, signed=True),
                    '' if option is played else weighted(None if change is None else 100 * change, signed=True),
                ]
            )
            if detailed and option is not played and option.get('lines'):
                sections += alternative_lines(alternative, option, refs, level + '#', target)
    if not rows:
        return []
    if chapter is None:
        title = f'{level} {color.title()} alternatives'
        intro = (
            'Where your repertoire records more than one move, in different chapters or as a side variation, each '
            'move is scored with the best choices after it and the highest-scoring one is played. The table shows '
            'what each move that was not played would change, at the position and to your overall '
            f'{color.title()} score'
        )
    else:
        title = f'{level} Alternatives'
        intro = (
            "Positions where this chapter records more than one move, or its move competes with another chapter's. "
            'Each move is scored with the best choices after it and the highest-scoring one is played; the table '
            'shows what each move that was not played would change, at the position and to your overall '
            f'{color.title()} score'
        )
    intro += (
        ". Below it, each of those moves is followed line by line until its games meet the played move's again."
        if detailed
        else "; its lines link to the full report, which follows them until they meet the played move's again."
    )
    return [
        *section(title, anchor),
        f'{intro} {about("competing")}.',
        '',
        *table(
            [
                'Position',
                'Position reach',
                'Your move',
                'Chapters',
                'Repertoire score',
                'Difference vs played',
                'Change in overall score',
            ],
            rows,
        ),
        *sections,
    ]


def load_comparisons(bundles: Sequence[Bundle]) -> list[JsonObject]:
    """Saved comparison results beside the scores, each marked current when made from the same score file."""
    if not bundles:
        return []
    digests = {b['report']['color']: b['digest'] for b in bundles}
    result: list[JsonObject] = []
    for path in sorted((bundles[0]['path'].parent / 'comparisons').glob('*.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            continue
        if data.get('kind') != 'comparison' or data.get('color') not in digests:
            continue
        data['current'] = data['manifest']['report_sha256'] == digests[data['color']]
        result.append(data)
    return result


def comparisons_section(bundles: Sequence[Bundle], level: str = '##', anchor: str = 'comparisons') -> list[str]:
    """One row per saved comparison: its verdict and what the improving choice would change."""
    from .comparison import headline, verdict

    rows: list[list[str]] = []
    for data in load_comparisons(bundles):
        scenarios = data['scenarios']
        status = (
            verdict(data)
            if data['current']
            else '**Out of date:** your repertoire changed; rerun `uv run repertoire compare` to refresh it.'
        )
        rows.append(
            [
                f"[{escape(data['title'])}](@comparisons/{data['name']})",
                data['color'].title(),
                status,
                headline(scenarios['improving']['score'], scenarios['current']['score']),
                headline(scenarios['all']['score'], scenarios['current']['score']),
            ]
        )
    if not rows:
        return []
    return [
        *section(f'{level} Comparisons', anchor),
        'Candidate studies compared with your repertoire, alternative by alternative. Changes are to the '
        'whole color: adopting only the improving alternatives, or every alternative.',
        '',
        *table(['Comparison', 'Color', 'Verdict', 'Improving only', 'All alternatives'], rows),
    ]


def correlations_section(result: JsonObject | None, reason: str | None) -> list[str]:
    text = section('### Future preparation gain', 'preparation-correlation')
    if not result:
        return text + [f'Correlation analysis unavailable: {reason}.', '']
    text += [
        'Does more preparation after our selected move tend to improve its '
        'score? Each observation is one selected own move under the overall '
        'repertoire policy. '
        '**Future depth** is the expected number of prepared own moves '
        'remaining after that move, excluding the move itself. '
        '**Future preparation gain** is the recursive repertoire score after '
        'the move minus that move\'s database score from the cached parent '
        'response table. '
        'Both scores use the repertoire owner\'s perspective.',
        '',
        'Observations are weighted by their probability of being played. '
        'Canonical decisions are counted once and incoming reach is merged '
        'across transpositions, '
        'so many rare branches do not outweigh common decisions simply because '
        'the tree branches. A game can encounter several decisions, so these '
        'weights need not sum to 100%. '
        'Sparse parent/move samples or continuation endpoints, unresolved '
        'scores and unreachable decisions are excluded. '
        'These are point estimates from the observed database counts.',
        '',
    ]
    primary = ('reach_weighted_pearson', 'reach_weighted_spearman', 'slope_pp_per_move')
    text += table(
        ['Repertoire', 'Own decisions', 'Linear correlation', 'Rank correlation', 'Gain slope (% per future own move)'],
        [[color.title(), f"{r['n']:,}", *[cell(r, k) for k in primary]] for color, r in result['results'].items()],
    )
    text += [
        'Positive correlation means decisions with deeper future preparation '
        'tend to have larger gains over their own move baseline. '
        'The slope is the associated gain per additional expected future own '
        'move. It compares different positions, so it is not a causal estimate '
        'of what adding a move would gain.',
        '',
        '<details>',
        '<summary>Unweighted and positive-depth sensitivity checks</summary>',
        '',
    ]
    text += table(
        [
            'Repertoire',
            'Unweighted linear correlation',
            'Unweighted rank correlation',
            'Positive-depth decisions',
            'Reach-weighted linear, excluding zero depth',
        ],
        [
            [
                color.title(),
                cell(r, 'pearson'),
                cell(r, 'spearman'),
                f"{r['sensitivity_without_zero_depth']['n']:,}",
                (
                    'undefined'
                    if r['sensitivity_without_zero_depth']['reach_weighted_pearson'] is None
                    else f"{r['sensitivity_without_zero_depth']['reach_weighted_pearson']:.3f}"
                ),
            ]
            for color, r in result['results'].items()
        ],
    )
    text += [
        'The positive-depth check excludes decisions with no remaining '
        'prepared own moves and is a point estimate only. '
        'Weighted ranks use the cumulative reach distribution with midpoint ranks for ties.',
        '',
        '</details>',
        '',
        'These describe association across this repertoire\'s decisions. Deeper preparation tends to go with larger '
        'gains, but the slope is not a forecast of the gain from adding preparation.',
        '',
    ]
    return text


def rating_correlations_section(result: JsonObject | None, reason: str | None) -> list[str]:
    from ..rating_correlations import cell as rating_cell

    text = section('### Opponent rating and score improvement', 'rating-correlations')
    if not result:
        return text + [
            f'Rating correlation analysis unavailable: {reason}. '
            'Generate it with `uv run repertoire rating-correlations` and the saved score files.',
            '',
        ]
    text += [
        'This compares opponent replies from the same parent position. Rating '
        'delta is the reply cohort\'s average opponent rating minus the '
        'reach-weighted mean rating of eligible replies at that parent. Score '
        'delta is its continuation score minus the '
        'corresponding reach-weighted mean continuation score. Prepared replies use the recursive repertoire score; '
        'unprepared replies use their cached parent move results. Weights are parent reach × reply frequency. '
        'Canonical parent/reply pairs are counted once across transpositions; sparse replies are excluded.',
        '',
        'Negative correlation means that higher-rated reply cohorts tend to '
        'leave the repertoire with lower continuation scores. '
        'The slope expresses the associated score difference for +100 rating, in percentage points.',
        '',
    ]
    headers = ['Repertoire', 'Replies / parent positions', 'Linear correlation', 'Score Δ per +100 rating']

    def row(color: str, estimate: JsonObject) -> list[str]:
        return [
            color.title(),
            f"{estimate['replies']:,} / {estimate['parents']:,}",
            rating_cell(estimate),
            rating_cell(estimate, 'slope_percent_per_100_rating', True),
        ]

    text += table(headers, [row(color, data['reply_associations']['all']) for color, data in result['results'].items()])
    text += ['<details>', '<summary>Prepared replies, unprepared replies, and larger samples</summary>', '']
    labels = {
        'prepared': 'Prepared replies',
        'unprepared': 'Unprepared replies',
        'at_least_1000_games': 'Replies with at least 1,000 games',
    }
    text += table(
        [headers[0], 'Reply set', *headers[1:]],
        [
            [color.title(), label, *row(color, data['reply_associations'][key])[1:]]
            for color, data in result['results'].items()
            for key, label in labels.items()
        ],
    )
    text += [
        '</details>',
        '',
        'These are point estimates. Shared downstream evidence and overlapping '
        'historical games can link different parents. '
        'This describes associations between move-maker cohorts, rather than '
        'the effect of changing an individual opponent\'s rating. '
        'The baseline is the local reply mean, and these scores are from the repertoire owner\'s perspective.',
        '',
    ]
    return text


def common_positions_for_scope(
    scope: JsonObject | None, refs: Chapters, limit: int = 20, level: str = '###', anchor: str | None = None
) -> list[str]:
    scope = scope or {}
    refs = refs.for_scope(scope.get('id'))
    color = refs.color
    text = section(f'{level} Most common positions', anchor)
    text += [
        'Reach counts every move order, and a position\'s reach includes the positions after it, so do not add '
        'rows. Prepared positions show the repertoire score; unprepared replies show the database score. '
        f'A position where you always play the same move appears after that move. {about("position-reach")}.',
        '',
    ]
    if 'positions' not in scope:
        return text + [
            'Position reach is not available in the saved results. Regenerate the '
            'character analysis to include this ranking.',
            '',
        ]
    if scope.get('unresolved_opponent_distribution_mass', 0) > 0:
        text += [
            'Only known reach is ranked. Missing opponent distributions leave '
            'downstream routes unresolved, so the ranking can change when evidence '
            'becomes available.',
            '',
        ]
    positions = visible_positions(scope)
    prepared = [r for r in positions if not unanswered_position(r, color)]
    unprepared = [r for r in positions if unanswered_position(r, color)]
    reach = position_reach_label(scope)
    for title, rows in (('Prepared positions', prepared), ('Unprepared opponent replies', unprepared)):
        if not rows:
            continue
        text += [f'{level}# {title}', '']
        if rows is prepared:
            text += table(
                [
                    'Position',
                    'Chapter source',
                    reach,
                    'Repertoire score',
                    'Score spread',
                    'Games',
                    'Opponent rating',
                ],
                [
                    [
                        position_label(r, color, refs),
                        refs.sources(r),
                        reach_cell(r['reach']),
                        bounded_score(r, 'repertoire_score'),
                        spread_display(r.get('branch_score_spread')),
                        position_games(r),
                        opponent_rating(r.get('opponent_rating')),
                    ]
                    for r in rows[:limit]
                ],
            )
        else:
            # Preparation stops at these boards, so branch spread is zero by definition and is not shown.
            text += table(
                [
                    'Position',
                    'Chapter source',
                    reach,
                    'Database score',
                    'Games',
                    'Opponent rating',
                    'Rating Δ vs parent',
                ],
                [
                    [
                        position_label(r, color, refs),
                        refs.sources(r),
                        reach_cell(r['reach']),
                        percentage(r.get('database_score')),
                        position_games(r),
                        opponent_rating(r.get('opponent_rating')),
                        rating_difference(r.get('opponent_rating')),
                    ]
                    for r in rows[:limit]
                ],
            )
        text += [f'Showing {min(limit, len(rows))} of {len(rows):,} {title.lower()}.', '']
    return text


def common_positions_section(bundles: Sequence[Bundle], limit: int = 20) -> list[str]:
    text: list[str] = []
    for bundle in bundles:
        report = bundle['report']
        scope = scope_by_id(bundle.get('character')).get('overall', {})
        text += common_positions_for_scope(
            scope, bundle_refs(bundle), limit, anchor=f'{report["color"]}-common-positions'
        )
    return text


def exits_section(
    scope: JsonObject | None, refs: Chapters, top: int, level: str = '###', anchor: str | None = None
) -> list[str]:
    scope = scope or {}
    refs = refs.for_scope(scope.get('id'))
    color = refs.color
    overall = scope.get('id', 'overall') == 'overall'
    text = section(f'{level} Where preparation ends', anchor)
    if 'stopping_outcomes' not in scope:
        return text + ['Unavailable; regenerate the cache-only character analysis.', '']
    rows = exit_points(scope)
    if not rows:
        return text + ['No modeled game leaves preparation in this scope.', '']
    shown = rows[:top]
    text += [
        'The prepared positions where games leave your preparation, each combining every unprepared reply from it. '
        f'Every game leaves preparation once, so unlike other tables these rows do not overlap. {about("exits")}.',
        '',
    ]
    values: list[list[str]] = []
    for row in shown:
        route = refs.route(row['position'], row['line'])
        if row['is_starting_position']:
            label = f'[Starting position]({analysis_url(row["position"], color=color)})'
        else:
            label = linked_line(route, row['position'], color)
        replies = row['replies']
        listed = '<br>'.join(exit_reply(r, route, color) + ' ' + percentage(r['reach']) for r in replies[:3])
        if len(replies) > 3:
            listed += f'<br>and {len(replies) - 3:,} more'
        if row['unrecorded']:
            listed += ('<br>' if listed else '') + f"Unrecorded replies {percentage(row['unrecorded'])}"
        if row['leaf']:
            listed = f'No prepared {color.title()} move'
        values.append(
            [
                label,
                refs.sources(row),
                reach_cell(row['reach']),
                percentage(row['share']),
                listed or 'n/a',
                percentage(row['score']),
            ]
        )
    reach = 'Games leaving prep here' + ('' if overall else ' after chapter entry')
    text += table(
        [
            'Preparation ends after',
            'Chapter source',
            reach,
            'Of games at this position',
            'Most common unprepared replies',
            'Database score after leaving',
        ],
        values,
    )
    games = f'{color.title()} games' if overall else 'games entering this chapter'
    text += [
        f'These {len(shown)} positions are where '
        f'**{percentage(sum(r["reach"] for r in shown))}** of {games} leave '
        'preparation. '
        f'Preparation ends at {len(rows):,} positions in all.',
        '',
    ]
    return text


def depth_section(scope: JsonObject | None, level: str = '###', anchor: str | None = None) -> list[str]:
    text = section(f'{level} Prepared-depth distribution', anchor)
    distribution = (scope or {}).get('depth_distribution', {})
    if not distribution.get('survival'):
        return text + ['Depth distribution is unavailable; refresh the cache-only preparation analysis.', '']
    overall = cast(JsonObject, scope).get('id', 'overall') == 'overall'
    text += [
        (
            'How many opponent moves games stay in preparation for: each counts once you answer it with a prepared '
            'move. '
            if overall
            else 'How many opponent moves games stay in preparation for, among games entering this chapter: each '
            'counts once you answer it with a prepared move. '
        )
        + '*At least this many* is cumulative; the other columns show where games end at exactly that depth. '
        f'Columns that are zero at every depth are left out. {about("depth-distribution")}.',
        '',
    ]
    bounds = distribution['expected_bounds']
    mean = (
        number(distribution['expected_moves'], 1)
        if distribution['expected_moves'] is not None
        else span(bounds, lambda bound: number(bound, 1))
    )
    median = distribution.get('median_moves')
    text += [
        f'Average **{mean} opponent moves answered**; median **{median if median is not None else "unresolved"}**.',
        '',
    ]
    endings = {r['own_moves']: r for r in distribution['endings']}
    rows: list[list[Cell]] = []
    for r in distribution['survival']:
        stop = endings.get(r['own_moves'], {})
        probability = percentage(r['probability']) if r['probability'] is not None else span(r['bounds'])
        rows.append(
            [
                r['own_moves'],
                probability,
                percentage(stop.get('prepared_endpoint', 0)),
                percentage(stop.get('unprepared_reply', 0)),
                percentage(stop.get('game_over', 0) + stop.get('other_stop', 0)),
                percentage(stop.get('unresolved_distribution', 0)),
            ]
        )
    headers, rows = drop_uniform(
        [
            'Opponent moves answered',
            'At least this many',
            'Ends at a prepared endpoint',
            'Ends at an unprepared reply',
            'Ends otherwise',
            'Unresolved from here',
        ],
        rows,
        {'Ends at a prepared endpoint', 'Ends otherwise', 'Unresolved from here'},
    )
    return text + table(headers, rows)


ENTRY_MIN_SHARE = 0.01


def _entry_routes_cell(row: JsonObject, refs: Chapters, min_share: float = ENTRY_MIN_SHARE) -> str:
    """Format an entry position's move orders: single route directly, or each route >= min_share plus a tail."""
    position = row['position']
    weight = row['conditional_first_entry_weight']
    all_routes = row.get('routes') or [row['example']]
    route_count = row.get('route_count')
    if route_count is None:
        has_extra = weight - all_routes[0]['conditional_probability'] > 1e-6
        route_count = 2 if has_extra else 1
    if route_count <= 1:
        return linked_line(all_routes[0]['line'], position, refs.color)
    shown = [r for r in all_routes if r['conditional_probability'] >= min_share] or all_routes[:1]
    parts = [
        f"{linked_line(r['line'], position, refs.color)} ({percentage(r['conditional_probability'])})" for r in shown
    ]
    hidden_count = route_count - len(shown)
    if hidden_count > 0:
        hidden_share = max(0.0, weight - sum(r['conditional_probability'] for r in shown))
        if row.get('route_count') is not None:
            noun = 'move order' if hidden_count == 1 else 'move orders'
            parts.append(f'and {hidden_count:,} rarer {noun} ({percentage(hidden_share)})')
        else:
            parts.append(f'and rarer move orders ({percentage(hidden_share)})')
    return '<br>'.join(parts)


def entry_routes_section(
    chapter: JsonObject,
    scope: JsonObject | None,
    refs: Chapters,
    level: str = '##',
    anchor: str | None = None,
    min_share: float = ENTRY_MIN_SHARE,
) -> list[str]:
    refs = refs.for_scope(chapter['id'])
    anchor = anchor or f'{refs.anchor(chapter["id"])}-starts'
    text = section(f'{level} Where this chapter starts', anchor)
    routes = (scope or {}).get('entry_routes', {})
    entries = {e['position']: e for e in chapter['entries']}
    if routes.get('status') == Status.RESOLVED and routes.get('positions'):
        text += [
            'Every position where games first enter this chapter, grouped with the move orders reaching it '
            '(from 1% share of entries); each game counts once. '
            f'{about("first-entry")}.',
            '',
        ]
        headers = ['Entry position (move orders)', 'Chapter source', 'Share of entries', 'Opponent rating']

        def make_row(row: JsonObject) -> list[Cell]:
            original = dict(entries[row['position']], _opening_entry=True)
            source = refs.sources(original)
            mixture = chapter.get('entry_opening_sources', {}).get(row['position'], [])
            if mixture:
                labels = [refs.opening_label(item) for item in mixture]
                source = SourceCell(str(source), labels[0], 'Also: ' + '; '.join(labels[1:]) if len(labels) > 1 else '')
            return [
                _entry_routes_cell(row, refs, min_share=min_share),
                source,
                percentage(row['conditional_first_entry_weight']),
                opponent_rating(original.get('opponent_rating')),
            ]

        positions = routes['positions']
        main = [r for r in positions if r['conditional_first_entry_weight'] >= min_share] or positions[:1]
        rest = positions[len(main) :]
        text += table(headers, [make_row(r) for r in main])
        if rest:
            rest_share = sum(r['conditional_first_entry_weight'] for r in rest)
            noun = 'entry position' if len(rest) == 1 else 'entry positions'
            text += [
                '<details>',
                f'<summary>Remaining {len(rest)} {noun} ({percentage(rest_share)} of entries)</summary>',
                '',
                *table(headers, [make_row(r) for r in rest]),
                '</details>',
                '',
            ]
        zero = len(entries) - len(positions)
        if zero:
            noun = 'position has' if zero == 1 else 'positions have'
            text += [f'{zero} additional configured entry {noun} zero modeled arrival.', '']
        return text
    if not chapter.get('entries'):
        return text + ['Entry routes are unavailable.', '']
    text += [
        'Actual first-arrival examples are unavailable. The lines below label '
        'exact boards and do not imply that games followed those move orders.',
        '',
    ]
    return text + table(
        ['Entry position', 'Chapter source', 'Share of entries', 'Opponent rating'],
        [
            [
                linked_line(' '.join(e['path']), e['position'], refs.color),
                refs.sources(dict(e, _opening_entry=True)),
                percentage(e.get('conditional_first_entry_weight')),
                opponent_rating(e.get('opponent_rating')),
            ]
            for e in chapter['entries']
        ],
    )


def chapter_main_opening_line(bundle: Bundle, cid: str, refs: Chapters) -> str | None:
    """One-line summary of the chapter's main opening (at its deepest >50% majority-flow position), or None."""
    data = bundle.get('openings')
    scope = next((s for s in (data or {}).get('chapters', []) if s['id'] == cid), None)
    main = (scope or {}).get('main_opening')
    if not main or not main.get('name'):
        return None
    identity = main.get('id') or main['name']
    label = escape(main['name'])
    if identity in refs.opening_anchors:
        label = f'[{label}](#{refs.opening_anchors[identity]})'
    meta: list[str] = []
    if main.get('eco'):
        meta.append(escape(main['eco']))
    share = main.get('share')
    if share is not None and share < 1 - 1e-9:
        meta.append(f'{percentage(share)} of arrivals')
    detail = f" ({', '.join(meta)})" if meta else ''
    pos_text = ''
    if main.get('position') and main.get('line') and main['line'] != '(PGN root)':
        pos_link = refs.position_cell({'position': main['position'], 'line': main['line']})
        reach = main.get('reach')
        reach_part = f' ({percentage(reach)} of chapter games)' if reach is not None else ''
        pos_text = f', at {pos_link}{reach_part}'
    return f'{label}{detail}{pos_text}'


def chapter_openings_section(bundle: Bundle, cid: str, refs: Chapters, top: int, anchor: str) -> list[str]:
    """Openings reached after entering one chapter; reach is a share of the games that enter it."""
    text = section('## Openings reached', anchor)
    data = bundle.get('openings')
    scope = next((s for s in (data or {}).get('chapters', []) if s['id'] == cid), None)
    if scope is None:
        return text + ['Opening analysis pending. Run `repertoire openings` with the saved score results.', '']
    if scope.get('status') != Status.RESOLVED:
        return text + ['Opening reach is unavailable because the chapter entry weights are unresolved.', '']
    rows = scope['openings']
    text += [
        'Reach counts the first arrival at a named opening or one of its named variations after entering this '
        'chapter, by any move order, as a share of the games that enter it; an entry position inside an opening '
        'counts. Openings and their variations overlap, so do not add their reach. Each name opens its evidence '
        f'across the whole repertoire. {about("opening-names")}.',
        '',
    ]
    main_opening = chapter_main_opening_line(bundle, cid, refs)
    if main_opening:
        text += [f"**Main opening:** {main_opening}. {about('main-opening')}.", '']
    if not rows:
        return text + ['No named opening is reached from this chapter.', '']
    text += opening_table(rows[:top], refs, refs.opening_anchors, chapters=False)
    if len(rows) > top:
        text += [
            '<details>',
            f'<summary>Remaining {len(rows) - top} openings</summary>',
            '',
            *opening_table(rows[top:], refs, refs.opening_anchors, chapters=False),
            '</details>',
            '',
        ]
    return text


def openings_section(bundle: Bundle, refs: Chapters) -> list[str]:
    """Opening table for the full report; per-opening evidence lives on its own page."""
    data = bundle.get('openings')
    color = bundle['report']['color']
    text = section('### Openings reached', f'{color}-openings')
    if data is None:
        return text + ['Opening analysis pending. Run `repertoire openings` with the saved score results.', '']
    rows = data['openings']
    anchors = {row['id']: f'{color}-opening-{i}' for i, row in enumerate(rows, 1)}
    text += [
        'Reach counts the first arrival at a named opening or one of its named variations, by any move order. '
        f'Openings and their variations overlap, so do not add their reach. {about("opening-names")}.',
        '',
    ]
    if not rows:
        return text + ['No cached opening names are reachable in this repertoire.', '']
    text += opening_table(rows[:20], refs, anchors)
    coverage = data['coverage']
    text += [
        f"{len(rows)} openings and variations are reached; "
        f"{coverage['named_repertoire_positions']:,} repertoire positions have an exact opening name. "
        f"{percentage(coverage['ever_classified_probability'])} of games reach a named opening.",
        '',
    ]
    if len(rows) > 20:
        text += [
            '<details>',
            f'<summary>Remaining {len(rows) - 20} openings</summary>',
            '',
            *opening_table(rows[20:], refs, anchors),
            '</details>',
            '',
        ]
    chapter_scopes = {s['id']: s for s in data.get('chapters', [])}
    if any((chapter_scopes.get(c['id']) or {}).get('main_opening') for c in bundle['report']['chapters']):
        by_chapter: list[list[Cell]] = []
        for c in bundle['report']['chapters']:
            cid = c['id']
            index = refs.entries[cid][0]
            chapter_link = f"[{color[0].upper()}{index}. {escape(c['name'])}](#{refs.anchor(cid)})"
            main = (chapter_scopes.get(cid) or {}).get('main_opening')
            if main and main.get('name'):
                identity = main.get('id') or main['name']
                opening_cell = (
                    f"[{escape(main['name'])}](#{anchors[identity]})" if identity in anchors else escape(main['name'])
                )
                meta: list[str] = []
                if main.get('eco'):
                    meta.append(escape(main['eco']))
                if main.get('share') is not None and main['share'] < 1 - 1e-9:
                    meta.append(f"{percentage(main['share'])} of arrivals")
                if meta:
                    opening_cell += '<br>' + ' · '.join(meta)
                pos_cell = (
                    refs.position_cell({'position': main['position'], 'line': main['line']})
                    if main.get('position') and main.get('line') and main['line'] != '(PGN root)'
                    else 'n/a'
                )
                reach_str = percentage(main.get('reach'))
            else:
                opening_cell, pos_cell, reach_str = 'unavailable', 'n/a', 'n/a'
            by_chapter.append([chapter_link, opening_cell, pos_cell, reach_str])
        text += [
            '<details>',
            '<summary>Main opening by chapter</summary>',
            '',
            "Each chapter's main opening at the deepest prepared position visited by more than half of the games "
            f'entering it. {about("main-opening")}.',
            '',
            *table(['Chapter', 'Main opening', 'Majority-flow position', 'Share of chapter games'], by_chapter),
            '</details>',
            '',
        ]
    return text + [
        f'Entry positions and evidence for every opening: [{color.title()} opening details](@openings/{color}).',
        '',
    ]
