"""Cache-only opponent rating contexts for chapters and individual lines.

Explorer averageRating describes the move maker. Never use our own move rows
as opponent ratings, or average repeatedly over the visited decision points.
"""

import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .board_cache import STARTING_POSITION, children, position_of, turn
from .context import DEFAULT_CACHE, AnalysisContext, file_sha256, selected_policy, stage_main
from .evaluate import Weights, by_position
from .explorer import counts
from .model import Evidence
from .preparation import Evaluator, Evaluators, chess_facts
from .schema import JsonObject, Position
from .status import Status

if TYPE_CHECKING:
    from .report.bundle import Bundle, Family

Rating = JsonObject  # mean, known_coverage, missing_coverage, weighted_rating_sum, basis and details
Arrival = tuple[float, Rating, Position | None, str | None]  # (probability, rating, parent, move)


def rating(known: float = 0.0, moment: float = 0.0, *, basis: str, **details: Any) -> Rating:
    if not -1e-9 <= known <= 1 + 1e-9:
        raise AssertionError('Rating coverage outside [0, 1]')
    known = min(1.0, max(0.0, float(known)))
    return dict(
        mean=moment / known if known else None,
        known_coverage=known,
        missing_coverage=1 - known,
        weighted_rating_sum=float(moment),
        basis=basis,
        **details,
    )


def usable(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def reply_rating(data: JsonObject | None, move: str) -> Rating:
    """The specific preceding opponent move, with no child lookup."""
    row = next((r for r in (data or {}).get('moves', []) if r['uci'] == move), None)
    n = sum(counts(row)) if row else 0
    value = row.get('averageRating') if row else None
    known = float(n > 0 and usable(value))
    return rating(
        known,
        cast(float, value) if known else 0.0,
        basis='preceding opponent move row',
        rated_observations=n if known else 0,
        observations=n,
    )


def response_rating(data: JsonObject | None) -> Rating:
    """Opponent to move: games weight the move-maker ratings in this table."""
    total = sum(counts(data)) if data else 0
    known, moment = 0, 0.0
    for row in (data or {}).get('moves', []):
        n = sum(counts(row))
        if usable(row.get('averageRating')):
            known += n
            moment += n * row['averageRating']
    return rating(
        known / total if total else 0.0,
        moment / total if total else 0.0,
        basis='current opponent response rows',
        rated_observations=known,
        observations=total,
    )


def mixture(parts: Iterable[tuple[float, Rating]], basis: str, *, origins: list[JsonObject] | None = None) -> Rating:
    """Mix normalized rating contexts by model probability, never sample count."""
    parts = list(parts)
    mass = sum(p for p, _ in parts)
    if mass < 0 or any(p < 0 for p, _ in parts):
        raise ValueError('Negative rating mixture probability')
    result = rating(
        sum(p * r['known_coverage'] for p, r in parts) / mass if mass else 0.0,
        sum(p * r['weighted_rating_sum'] for p, r in parts) / mass if mass else 0.0,
        basis=basis,
    )
    if origins is not None:
        result['origins'] = origins
    return result


def unavailable(basis: str = 'unavailable opponent rating') -> Rating:
    return rating(basis=basis)


def stop_key(row: Mapping[str, Any]) -> str:
    return '|'.join(str(row.get(k) or '') for k in ('parent_position', 'move', 'type'))


class ReplyRatings:
    """Ratings of individual opponent move rows, computed once per stage. Each call returns a fresh copy."""

    def __init__(self, evidence: Evidence) -> None:
        self.cache: dict[tuple[Position, str], Rating]
        self.evidence, self.cache = evidence, {}

    def __call__(self, k: Position, move: str) -> Rating:
        if (k, move) not in self.cache:
            self.cache[k, move] = reply_rating(self.evidence.get(k), move)
        return dict(self.cache[k, move])


class Context:
    """Flow-aware local ratings and once-per-game stopping-evidence moments.

    Flows run over the scorer's nodes; the inventory merges a position's occurrences inside a repetition loop.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        starts: Weights,
        initial: Mapping[Position, Rating] | None = None,
        replies: ReplyRatings | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.reply = replies or ReplyRatings(evaluator.evidence)
        self.starts = evaluator.entry_nodes(starts)
        self.initial = initial or {}
        self.reach = evaluator.reaches(starts)
        arrivals: defaultdict[Position, list[Arrival]] = defaultdict(list)
        for k, p in self.starts.items():
            if p > 0:
                first = self.initial.get(position_of(k), unavailable('no preceding opponent move'))
                arrivals[k].append((p, first, None, None))
        for k, mass in self.reach.items():
            if mass <= 0:
                continue
            for move, p, target in evaluator.edges[k]:
                if evaluator.facts[position_of(k)]['turn'] != evaluator.color:
                    arrivals[target].append((mass * p, self.reply(position_of(k), move), position_of(k), move))
        self.local: dict[Position, Rating] = {}
        for k, mass in self.reach.items():
            if mass <= 0:
                continue
            if evaluator.facts[position_of(k)]['turn'] != evaluator.color:
                self.local[k] = response_rating(evaluator.evidence.get(position_of(k)))
            else:
                parts = arrivals[k]
                if not math.isclose(sum(p for p, *_ in parts), mass, abs_tol=1e-9):
                    raise AssertionError('Own-turn rating arrival flow not conserved')
                self.local[k] = mixture(
                    [(p, r) for p, r, _, _ in parts],
                    'incoming opponent moves under scope policy',
                    origins=[
                        dict(
                            parent_position=parent,
                            move=move,
                            weight=p / mass,
                            mean=r['mean'],
                            known_coverage=r['known_coverage'],
                            **({'first_entry_origins': r['origins']} if parent is None and r.get('origins') else {}),
                        )
                        for p, r, parent, move in parts
                        if p > 0
                    ],
                )
                if k == STARTING_POSITION:
                    self.local[k]['reason'] = 'no_preceding_opponent_move'
        self.moments: dict[Position, Rating] = {}

    def stop(self, k: Position, move: str | None, kind: str) -> Rating:
        if kind in ('no_recorded_continuation', 'unresolved_distribution'):
            return unavailable('unidentified continuation or missing distribution')
        if move:
            return self.reply(position_of(k), move)
        return self.local.get(k, unavailable())

    def continuation(self, k: Position, incoming: Rating | None = None) -> Rating:
        """Own-turn stopping ratings depend on the exact incoming opponent edge."""
        own = self.evaluator.facts[position_of(k)]['turn'] == self.evaluator.color
        if own and not self.evaluator.edges[k] and not any(s.move for s in self.evaluator.stops[k]):
            return incoming or self.local.get(k, unavailable())
        if k in self.moments:
            return self.moments[k]
        parts = [(p, self.stop(k, move, kind)) for move, p, kind, _, _ in self.evaluator.stops[k]]
        for move, p, target in self.evaluator.edges[k]:
            incoming = self.reply(position_of(k), move) if not own else None
            parts.append((p, self.continuation(target, incoming)))
        if not math.isclose(sum(p for p, _ in parts), 1.0, abs_tol=1e-9):
            raise AssertionError('Stopping rating probability not conserved')
        self.moments[k] = mixture(parts, 'continuation stopping evidence')
        return self.moments[k]

    def score_evidence(self) -> Rating:
        return mixture(
            [
                (p, self.continuation(k, self.initial.get(position_of(k), unavailable('no preceding opponent move'))))
                for k, p in self.starts.items()
            ],
            'scope stopping evidence',
        )

    def merged(self, ratings: Mapping[Position, Rating], basis: str) -> dict[Position, Rating]:
        """Ratings per node, mixed by reach over a position's occurrences inside a repetition loop."""
        groups: dict[Position, list[Position]] = {}
        for k in ratings:
            groups.setdefault(position_of(k), []).append(k)
        return {
            position: ratings[nodes[0]]
            if len(nodes) == 1
            else mixture([(self.reach[k], ratings[k]) for k in nodes], basis)
            for position, nodes in groups.items()
        }

    def inventory(self) -> JsonObject:
        # A starting-board row is still an individual position. Keep its local
        # response average, without creating a whole-repertoire rating mean.
        local = self.merged(self.local, 'occurrences in a repetition loop')
        continuations = self.merged(
            {k: self.continuation(k) for k in self.local if k != STARTING_POSITION}, 'occurrences in a repetition loop'
        )
        positions = {
            k: dict(local=r, **({'continuation': continuations[k]} if k != STARTING_POSITION else {}))
            for k, r in local.items()
        }
        stops: dict[str, Rating] = {}
        deviations: defaultdict[Position, list[Arrival]] = defaultdict(list)
        for k, mass in self.reach.items():
            if mass <= 0:
                continue
            parent = position_of(k)
            for move, p, kind, _, _ in self.evaluator.stops[k]:
                r = self.stop(k, move, kind)
                stops[stop_key(dict(parent_position=parent, move=move, type=kind))] = r
                if move and kind == 'deviation':
                    target = self.evaluator.facts[parent]['after'][move][0]
                    deviations[target].append((mass * p, r, parent, move))
        for target, parts in deviations.items():
            mass = sum(p for p, *_ in parts)
            r = mixture(
                [(p, r) for p, r, _, _ in parts],
                'incoming unprepared opponent moves',
                origins=[
                    dict(parent_position=k, move=m, weight=p / mass, mean=r['mean'], known_coverage=r['known_coverage'])
                    for p, r, k, m in parts
                ],
            )
            positions[target] = dict(local=r, continuation=r)
        return dict(positions=positions, stops=stops)


def first_entries(
    evaluator: Evaluator, roots: Weights, entries: Collection[Position]
) -> tuple[dict[Position, float], dict[Position, Rating]]:
    """Stop flow at its first entry and retain the last opponent move mixture."""
    nodes = evaluator.reaches(roots, stop_at=entries)
    incoming: defaultdict[Position, list[Arrival]] = defaultdict(list)
    for k, p in roots.items():
        if k in entries:
            incoming[k].append((p, unavailable('entry is a PGN root'), None, None))
    for node in reversed(evaluator.values):
        k = position_of(node)
        if k in entries or nodes[node] <= 0:
            continue
        for move, p, target in evaluator.edges[node]:
            target = position_of(target)
            if target in entries:
                r = (
                    reply_rating(evaluator.evidence.get(k), move)
                    if evaluator.facts[k]['turn'] != evaluator.color
                    else response_rating(evaluator.evidence.get(target))
                )
                incoming[target].append((nodes[node] * p, r, k, move))
    flow = by_position(nodes)
    entry_mass = sum(flow.get(k, 0) for k in entries)
    weights = {k: flow.get(k, 0) / entry_mass for k in entries if flow.get(k, 0) > 0} if entry_mass else {}
    initial: dict[Position, Rating] = {}
    for k in entries:
        if evaluator.facts[k]['turn'] != evaluator.color:
            initial[k] = response_rating(evaluator.evidence.get(k))
        else:
            parts = incoming[k]
            mass = sum(p for p, *_ in parts)
            initial[k] = mixture(
                [(p, r) for p, r, _, _ in parts],
                'first-entry incoming opponent moves',
                origins=[
                    dict(
                        parent_position=parent,
                        move=move,
                        weight=p / mass,
                        mean=r['mean'],
                        known_coverage=r['known_coverage'],
                    )
                    for p, r, parent, move in parts
                    if p > 0
                ],
            )
    return weights, initial


def move_context(evidence: Evidence, color: bool, position: Position, move: str) -> Rating:
    if turn(position) != color:
        return reply_rating(evidence.get(position), move)
    return response_rating(evidence.get(children(position)[move]))


def comparison_fields(reply: Rating, parent: Rating) -> JsonObject:
    """Compare the opponent move maker with the same player's parent cohort."""
    available = reply.get('mean') is not None and parent.get('mean') is not None
    return dict(
        parent_mean=parent.get('mean'),
        parent_known_coverage=parent['known_coverage'],
        difference_vs_parent=reply['mean'] - parent['mean'] if available else None,
        comparison_coverage=reply['known_coverage'] if available else 0.0,
    )


def comparison_mixture(parts: Iterable[tuple[float, JsonObject]]) -> JsonObject:
    """Paired differences use arrival flow; both cohorts must be available."""
    parts = list(parts)
    total = sum(p for p, _ in parts)
    paired = sum(p * r['comparison_coverage'] for p, r in parts)

    def average(field: str) -> float | None:
        return (
            (sum(p * r['comparison_coverage'] * r[field] for p, r in parts if r['comparison_coverage'] > 0) / paired)
            if paired
            else None
        )

    return dict(
        parent_mean=average('parent_mean'),
        parent_known_coverage=average('parent_known_coverage') if paired else 0.0,
        difference_vs_parent=average('difference_vs_parent'),
        comparison_coverage=paired / total if total else 0.0,
    )


def add_reply_differences(result: JsonObject, evidence: Evidence) -> JsonObject:
    """Enrich individual replies using cached parents without changing ratings."""
    parents: dict[Position, Rating] = {}
    color = result['color'] == 'white'

    def direct(parent: Position | None, move: str) -> JsonObject:
        if parent is None:
            return comparison_fields(unavailable(), unavailable())
        if parent not in parents:
            parents[parent] = response_rating(evidence.get(parent))
        return comparison_fields(reply_rating(evidence.get(parent), move), parents[parent])

    def arrivals(origins: Iterable[JsonObject]) -> JsonObject:
        return comparison_mixture(
            [
                (
                    origin['weight'],
                    arrivals(origin['first_entry_origins'])
                    if origin.get('first_entry_origins')
                    else direct(origin['parent_position'], origin['move']),
                )
                for origin in origins
            ]
        )

    for scope in result['scopes']:
        for position, fields in scope.get('positions', {}).items():
            if turn(position) == color:
                # Copy so shared stopping/chapter means are not modified.
                fields['local'] = dict(fields['local'], **arrivals(fields['local'].get('origins', [])))
        for identity, r in list(scope.get('moves', {}).items()):
            position, move = identity.rsplit('|', 1)
            if turn(position) != color:
                scope['moves'][identity] = dict(r, **direct(position, move))
        for identity, r in list(scope.get('stops', {}).items()):
            parent, move, kind = identity.rsplit('|', 2)
            if move:
                scope['stops'][identity] = dict(r, **direct(parent, move))
            elif kind == 'theory_leaf' and turn(parent) == color:
                local = scope.get('positions', {}).get(parent, {}).get('local', {})
                scope['stops'][identity] = dict(r, **arrivals(local.get('origins', [])))
    result['manifest']['reply_difference_basis'] = (
        'Reply move-maker mean minus parent game-weighted opponent response mean; '
        'transposed arrivals mix paired differences by policy reach. No score adjustment.'
    )
    result['validation']['reply_differences_use_cached_parents'] = True
    return result


def analyze(path: str | Path, cache: str | Path = DEFAULT_CACHE) -> JsonObject:
    analysis = AnalysisContext(path, ('preparation', 'character', 'vulnerabilities'))
    graph, color, saved, manifest = analysis.graph, analysis.color, analysis.saved, analysis.manifest
    supporting = analysis.companions
    evidence = analysis.read_evidence(cache)
    facts = chess_facts(graph, color, evidence)
    policy = selected_policy(manifest)
    roots = manifest['root_weights']
    prep_scopes = {s['id']: s for s in supporting['preparation']['scopes']}
    chapters = {chapter['id']: chapter for chapter in saved['chapters']}
    output = []

    evaluators = Evaluators(graph, color, evidence, facts, policy, manifest['sparse_threshold'], roots)
    replies = ReplyRatings(evidence)

    for sid, prep in prep_scopes.items():
        cid = None if sid == 'overall' else sid
        evaluator = evaluators(cid)
        initial: dict[Position, Rating]
        entry_weights: dict[Position, float]
        initial, entry_weights = {}, {}
        if cid:
            chapter = chapters[cid]
            entry_weights, initial = first_entries(evaluator, roots, {r['position'] for r in chapter['entries']})
            if chapter['score'].get('entry_probability') is not None:
                # The model's saved normalized entry weights are authoritative.
                expected = {k: p for k, p in prep['starts'].items() if p > 0}
                if entry_weights.keys() != expected.keys() or any(
                    not math.isclose(p, entry_weights[k], abs_tol=1e-9) for k, p in expected.items()
                ):
                    raise AssertionError('Rating first-entry flow differs from saved chapter weights')
        scope = dict(id=sid, policy_basis=prep['policy_basis'], positions={}, stops={}, moves={})
        if not prep['starts']:
            scope['status'] = Status.UNRESOLVED_ENTRY_WEIGHTS
            output.append(scope)
            continue
        context = Context(evaluator, prep['starts'], initial, replies)
        value: Any = evaluator.evaluate(prep['starts'])
        expected = saved['overall'] if not cid else chapters[cid]['score']
        if not math.isclose(value[0], expected['resolved_contribution'], abs_tol=1e-10) or not math.isclose(
            value[1], expected['unresolved_mass'], abs_tol=1e-10
        ):
            raise AssertionError('Rating context did not reproduce saved score')
        scope.update(context.inventory())
        scope['status'] = Status.AVAILABLE
        if cid:
            scope['score_evidence'] = context.score_evidence()
            scope['entry_baseline'] = mixture(
                [(p, initial[k]) for k, p in prep['starts'].items()], 'weighted local first-entry ratings'
            )
            scope['entries'] = initial
        for node, mass in context.reach.items():
            if mass <= 0:
                continue
            k = position_of(node)
            for row in evidence.get(k, {}).get('moves', []):
                scope['moves'][k + '|' + row['uci']] = move_context(evidence, color, k, row['uci'])
            for move, _, _ in evaluator.edges[node]:
                scope['moves'].setdefault(k + '|' + move, move_context(evidence, color, k, move))
        # Independent forward enumeration verifies that deeper paths get no extra weight.
        enumerated = mixture(
            [
                (context.reach[k] * p, context.stop(k, move, kind))
                for k in context.reach
                for move, p, kind, _, _ in evaluator.stops[k]
            ],
            'enumerated stopping evidence',
        )
        moment = context.score_evidence()
        for field in ('known_coverage', 'weighted_rating_sum'):
            if not math.isclose(enumerated[field], moment[field], abs_tol=1e-8):
                raise AssertionError(
                    f'Forward and backward stopping rating moments differ: {sid} {field}: '
                    f'{enumerated[field]} vs {moment[field]}'
                )
        # Chapter pawn groups may summarize stopping cohorts; overall groups may not.
        if cid:
            from .character import board_fingerprint

            groups = defaultdict(list)
            for row in prep['stops']:
                value = board_fingerprint(row['position'], color)[0]['pawn_structure']
                groups[value].append((row['reach'], scope['stops'][stop_key(row)]))
            scope['pawn_groups'] = {
                k: mixture(parts, 'chapter pawn-structure stopping evidence') for k, parts in groups.items()
            }
        output.append(scope)

    analysis.require_source('rating analysis')
    if file_sha256(analysis.path) != analysis.report_sha256:
        raise ValueError('Saved score changed during rating analysis')
    return add_reply_differences(
        dict(
            color=saved['color'],
            scopes=output,
            manifest=analysis.companion_manifest(
                supporting_sha256=analysis.companion_hashes,
                cache_sha256={
                    k: file_sha256(Path(cache) / (p['cache_key'] + '.json')) for k, p in analysis.provenance.items()
                },
            ),
            validation=dict(
                scores_reproduced=True,
                first_entry_weights_reproduced=True,
                stopping_rating_moments_reproduced=True,
                source_pgn_unchanged=True,
                no_repertoire_rating_averages=True,
                starting_position_local_context_retained=True,
            ),
        ),
        evidence,
    )


def _compact_position_entry(fields: JsonObject) -> JsonObject:
    if 'continuation' in fields and fields['continuation'] == fields.get('local'):
        return dict(local=fields['local'], same_continuation=True)
    return fields


def compact(report: JsonObject) -> JsonObject:
    """Deduplicate chapter rating tables against `overall`, deviation stops against `moves`, and identical
    continuations."""
    scopes = report.get('scopes')
    if not isinstance(scopes, list) or not scopes:
        return report
    overall = next((s for s in scopes if s.get('id') == 'overall'), None)
    if overall is None:
        return report
    overall_positions: Mapping[str, JsonObject] = overall.get('positions', {})
    overall_moves: Mapping[str, JsonObject] = overall.get('moves', {})
    overall_stops: Mapping[str, JsonObject] = overall.get('stops', {})

    def compact_stops(
        stops: Mapping[str, JsonObject], moves: Mapping[str, JsonObject], base_stops: Mapping[str, JsonObject] | None
    ) -> dict[str, JsonObject]:
        out: dict[str, JsonObject] = {}
        for skey, val in stops.items():
            if base_stops is not None and base_stops.get(skey) == val:
                continue
            if skey.endswith('|deviation'):
                parent_move = skey[: -len('|deviation')]
                effective_move = moves.get(parent_move)
                if effective_move is None and base_stops is not None:
                    effective_move = overall_moves.get(parent_move)
                if effective_move == val:
                    continue
            out[skey] = val
        return out

    compact_scopes: list[JsonObject] = []
    for scope in scopes:
        if scope.get('id') == 'overall':
            compact_scopes.append(
                dict(
                    scope,
                    positions={k: _compact_position_entry(v) for k, v in overall_positions.items()},
                    stops=compact_stops(overall_stops, overall_moves, None),
                )
            )
            continue
        if scope.get('status') != Status.AVAILABLE:
            compact_scopes.append(scope)
            continue
        ch_moves = {k: v for k, v in scope.get('moves', {}).items() if overall_moves.get(k) != v}
        ch_positions = {
            k: _compact_position_entry(v)
            for k, v in scope.get('positions', {}).items()
            if overall_positions.get(k) != v
        }
        ch_stops = compact_stops(scope.get('stops', {}), ch_moves, overall_stops)
        compact_scopes.append(
            dict(
                scope,
                inherits_from='overall',
                positions=ch_positions,
                moves=ch_moves,
                stops=ch_stops,
            )
        )
    return dict(report, scopes=compact_scopes)


def attach(bundle: 'Bundle') -> None:
    """Attach display-only contexts to loaded rows without rewriting analyses."""
    scopes = {s['id']: s for s in bundle['ratings']['scopes']}
    overall = scopes.get('overall', {})
    overall_positions: Mapping[str, JsonObject] = overall.get('positions', {})
    overall_moves: Mapping[str, JsonObject] = overall.get('moves', {})
    overall_stops: Mapping[str, JsonObject] = overall.get('stops', {})

    def position(row: JsonObject, scope: JsonObject, field: str = 'position') -> None:
        key = row.get(field)
        if not isinstance(key, str):
            row['opponent_rating'] = None
            return
        entry = scope.get('positions', {}).get(key)
        if entry is None and scope.get('inherits_from') == 'overall':
            entry = overall_positions.get(key)
        row['opponent_rating'] = entry.get('local') if entry else None

    def move_rating(scope: JsonObject, move_id: str) -> JsonObject | None:
        entry = scope.get('moves', {}).get(move_id)
        if entry is None and scope.get('inherits_from') == 'overall':
            entry = overall_moves.get(move_id)
        return entry

    def stops(row: JsonObject, scope: JsonObject) -> None:
        identity = dict(row)
        if identity.get('type') in ('leaf', 'terminal'):
            identity['type'] = 'theory_leaf'
        skey = stop_key(identity)
        entry = scope.get('stops', {}).get(skey)
        if entry is None and scope.get('inherits_from') == 'overall':
            entry = overall_stops.get(skey)
        if (
            entry is None
            and identity.get('type') == 'deviation'
            and identity.get('parent_position')
            and identity.get('move')
        ):
            entry = move_rating(scope, f"{identity['parent_position']}|{identity['move']}")
        row['opponent_rating'] = entry

    family: Family
    for family in ('character', 'preparation', 'vulnerabilities'):
        data = bundle.get(family, {})
        items = (
            data.get('scopes', [])
            if family != 'vulnerabilities'
            else [data.get('overall', {}), *data.get('chapters', [])]
        )
        for item in items:
            sid = item.get('id', 'overall')
            scope = scopes.get(sid, {})
            if family == 'character':
                for row in item.get('positions', []):
                    position(row, scope)
                for row in item.get('reuse', {}).get('decisions', []):
                    position(row, scope)
                for row in item.get('predictability', {}).get('positions', []):
                    position(row, scope)
                    for reply in row.get('replies', []):
                        reply['opponent_rating'] = move_rating(scope, row['position'] + '|' + reply['move'])
                for profile in item.get('position_profiles', {}).values():
                    for rows in profile.get('distributions', {}).values():
                        for row in rows:
                            position(row, scope, 'example_position')
                    if sid != 'overall':
                        for row in profile.get('distributions', {}).get('pawn_structure', []):
                            row['group_opponent_rating'] = scope.get('pawn_groups', {}).get(row['value'])
            elif family == 'preparation':
                for row in item.get('stops', []):
                    stops(row, scope)
            else:
                rows = list(item.get('all_signed_rows', [])) + list(item.get('strengths', []))
                for more in item.get('rankings', {}).values():
                    rows.extend(more)
                seen: set[int] = set()
                for row in rows:
                    row_id = id(row)
                    if row_id in seen:
                        continue
                    seen.add(row_id)
                    row['opponent_rating'] = move_rating(scope, row['position'] + '|' + row['move'])
    for row in bundle['report']['events']:
        stops(row, scopes.get('overall', {}))
    for chapter in bundle['report']['chapters']:
        scope = scopes.get(chapter['id'], {})
        chapter['opponent_ratings'] = {k: scope.get(k) for k in ('score_evidence', 'entry_baseline')}
        for row in chapter['entries']:
            row['opponent_rating'] = scope.get('entries', {}).get(row['position'])


def main() -> None:
    stage_main('ratings', analyze, __doc__)


if __name__ == '__main__':
    main()
