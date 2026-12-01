"""Dataset opening names, transposition inheritance, and first-entry cohorts."""

import math
from collections import defaultdict, deque
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import cast

import numpy as np

from .board_cache import STARTING_POSITION, fen_number, position_of, route_line
from .context import DEFAULT_CACHE, AnalysisContext, selected_policy, stage_main
from .evaluate import Route, Weights, better_route, by_position
from .gaps import distribution as gap_distribution
from .graph import Graph
from .model import score
from .opening_names import SOURCE as OPENING_NAME_SOURCE
from .opening_names import names as opening_names
from .preparation import Evaluator, Evaluators, Nodes, chess_facts
from .ratings import (
    comparison_fields,
    comparison_mixture,
    reply_rating,
    response_rating,
)
from .ratings import (
    first_entries as rating_entries,
)
from .ratings import (
    mixture as rating_mixture,
)
from .schema import JsonObject, Position
from .sharpness import recursive_wdl, stopping_wdl, summarize
from .status import Status


def opening_identity(value: object) -> str | None:
    if not value:
        return None
    if (
        not isinstance(value, dict)
        or not isinstance(value.get('name'), str)
        or not value['name'].strip()
        or not isinstance(value.get('eco'), str)
    ):
        raise ValueError('Invalid opening name')
    return value['name']


def classify(
    graph: Graph, names: Mapping[Position, dict[str, str]], facts: Mapping[Position, JsonObject], color: bool
) -> tuple[dict[str, JsonObject], dict[Position, str], dict[Position, set[str]], dict[Position, set[str]]]:
    """Potential labels for annotation, independent of modeled probability.

    `names` maps canonical positions to their exact {name, eco}; unlisted positions are unnamed.

    A structural union must never be used as a probability region: another
    route into an unnamed board has not thereby played every inherited opening.
    The monotone worklist also handles cycles in unused recorded variations.
    """
    exact: dict[Position, str]
    catalog: dict[str, JsonObject]
    exact, catalog = {}, {}
    edges = {k: set(n.edges.values()) for k, n in graph.nodes.items()}
    for k in graph.nodes:
        value = names.get(k)
        identity = opening_identity(value)
        if identity:
            exact[k] = identity
            opening = catalog.setdefault(
                identity, dict(id=identity, name=cast(dict[str, str], value)['name'], eco_codes=set())
            )
            opening['eco_codes'].add(cast(dict[str, str], value)['eco'])
        if facts[k]['turn'] != color and facts[k]['outcome'] is None:
            edges[k].update(facts[k]['possible_targets'])
            # Only the parent's cached move rows are needed for unprepared boards.
            edges[k].update(target for target, _ in facts[k]['after'].values())
    labels: dict[Position, set[str]] = {
        k: set() for k in sorted(set(edges) | {t for targets in edges.values() for t in targets})
    }
    pending: deque[Position] = deque()
    for k, identity in exact.items():
        labels[k].add(identity)
        pending.append(k)
    while pending:
        k = pending.popleft()
        for target in edges.get(k, ()):
            if target in exact:
                continue
            added = labels[k] - labels[target]
            if added:
                labels[target].update(added)
                pending.append(target)
    # Only listed names with a literal family/variation prefix are parents.
    # An unrelated earlier name is a transition, not a hierarchy relationship.
    for opening in catalog.values():
        opening['eco_codes'] = sorted(opening['eco_codes'])
        opening['eco'] = ', '.join(opening['eco_codes'])
        opening['parent_ids'] = sorted(
            other
            for other, parent in catalog.items()
            if opening['name'].startswith(parent['name'] + ': ') or opening['name'].startswith(parent['name'] + ', ')
        )
    memberships = {
        k: ids | {p for identity in ids for p in catalog[identity]['parent_ids']} for k, ids in labels.items()
    }
    return catalog, exact, labels, memberships


def named_regions(exact: Mapping[Position, str], catalog: Mapping[str, JsonObject]) -> defaultdict[str, set[Position]]:
    """First activation occurs at an exact name or a named specific descendant.

    Inheriting a name along an unnamed route cannot introduce a new category:
    that route already passed its named entry. Absorbing at named entries is
    therefore equivalent to route-aware first activation, without expanding
    the score graph into histories of previously visited opening categories.
    """
    regions: defaultdict[str, set[Position]] = defaultdict(set)
    for k, identity in exact.items():
        for category in [identity, *catalog[identity]['parent_ids']]:
            regions[category].add(k)
    return regions


def name_flow(
    evaluator: Evaluator,
    roots: Weights,
    exact: Mapping[Position, str],
    *,
    initial: Mapping[Position, Mapping[str | None, float]] | None = None,
    stop_at: Iterable[Position] = (),
    only_reaching: bool = False,
) -> dict[Position, dict[str | None, float]]:
    """Preserve the last exact name separately on each incoming probability flow, per position.

    Flows run over the scorer's nodes; the occurrences of a position inside a repetition loop are added up.
    With `only_reaching` and non-empty `stop_at`, nodes that cannot reach `stop_at` and unprepared deviations
    outside `stop_at` are skipped.
    """
    evaluator.evaluate(roots)
    flows: dict[Position, dict[str | None, float]] = {}
    stop_at = set(stop_at)
    for k, weight in evaluator.entry_nodes(roots).items():
        if weight:
            position = position_of(k)
            incoming = {exact[position]: 1.0} if position in exact else (initial or {}).get(position, {None: 1.0})
            if not math.isclose(sum(incoming.values()), 1.0, abs_tol=1e-10):
                raise AssertionError('Initial opening name weights are not normalized')
            dst = flows.setdefault(k, {})
            for identity, share in incoming.items():
                dst[identity] = dst.get(identity, 0.0) + weight * share
    reaches_stop: set[Position] | None = None
    include_deviations = True
    if only_reaching and stop_at:
        graph_nodes = evaluator.graph.nodes
        include_deviations = not stop_at.issubset(graph_nodes)
        reaches_stop = set()
        for k in evaluator.values:
            if position_of(k) in stop_at or any(e.target in reaches_stop for e in evaluator.edges[k]):
                reaches_stop.add(k)
            elif include_deviations:
                pos = position_of(k)
                after = evaluator.facts[pos]['after']
                if any(kind == 'deviation' and after[move][0] in stop_at for move, _, kind, _, _ in evaluator.stops[k]):
                    reaches_stop.add(k)
    for k in reversed(evaluator.values):
        src = flows.get(k)
        if not src:
            continue
        pos = position_of(k)
        if stop_at and pos in stop_at:
            continue
        if reaches_stop is not None and k not in reaches_stop:
            continue
        total_mass = sum(src.values())
        items = list(src.items())
        for _, p, target in evaluator.edges[k]:
            if reaches_stop is not None and target not in reaches_stop:
                continue
            dst = flows.setdefault(target, {})
            target_exact = exact.get(position_of(target))
            if target_exact is not None:
                dst[target_exact] = dst.get(target_exact, 0.0) + total_mass * p
            else:
                for identity, mass in items:
                    dst[identity] = dst.get(identity, 0.0) + mass * p
        if include_deviations:
            stops = evaluator.stops[k]
            if stops:
                after = evaluator.facts[pos]['after']
                for move, p, kind, _, _ in stops:
                    if kind == 'deviation':
                        target = after[move][0]
                        if reaches_stop is not None and target not in stop_at:
                            continue
                        dst = flows.setdefault(target, {})
                        target_exact = exact.get(target)
                        if target_exact is not None:
                            dst[target_exact] = dst.get(target_exact, 0.0) + total_mass * p
                        else:
                            for identity, mass in items:
                                dst[identity] = dst.get(identity, 0.0) + mass * p
    if not stop_at:
        reach = evaluator.reaches(roots)
        for k, mass in reach.items():
            values = flows.get(k)
            flow_total = sum(values.values()) if values else 0.0
            if not math.isclose(flow_total, mass, abs_tol=1e-10):
                raise AssertionError('Opening name flow did not reproduce canonical position reach')
    result: dict[Position, dict[str | None, float]] = {}
    for k, values in flows.items():
        if sum(values.values()) > 0:
            merged = result.setdefault(position_of(k), {})
            for identity, mass in values.items():
                merged[identity] = merged[identity] + mass if identity in merged else mass
    return result


def most_common_source(weights: Mapping[str | None, float]) -> JsonObject | None:
    """A source is a last-name partition, not overlapping historical families."""
    total = sum(weights.values())
    if not total:
        return None
    identity, mass = min(weights.items(), key=lambda item: (-item[1], item[0] is None, item[0] or ''))
    return dict(id=identity, share=mass / total)


def chapter_starts(chapter: JsonObject) -> dict[Position, float]:
    """First-entry weights of a chapter; a single entry needs none."""
    starts = {k: w for k, w in chapter['score'].get('first_entry_weights', {}).items() if w}
    if not starts and len(chapter['entries']) == 1:
        starts = {chapter['entries'][0]['position']: 1.0}
    return starts


def opening_row(
    evaluator: Evaluator,
    roots: Weights,
    opening: JsonObject,
    region: Collection[Position],
    wdl: Mapping[Position, np.ndarray],
    held: Weights | None = None,
) -> tuple[JsonObject, list[JsonObject]] | None:
    """An opening's reach and first-entry cohort from `roots`, or None when no game reaches it.

    `held` is start mass whose games are already in the opening when they arrive; it counts at its start.
    """
    entries: list[JsonObject]
    entries, total, missed = first_entries(evaluator, roots, region) if roots else ([], 0.0, 0.0)
    if held:
        more, extra, _ = first_entries(evaluator, held, {*region, *map(position_of, held)})
        entries, total = entries + more, total + extra
    if not total:
        return None
    row = dict(**opening, reach=total, not_reached_probability=missed, **cohort(evaluator, entries, total, wdl))
    return row, entries


def chapter_openings(
    evaluators: Evaluators,
    saved: JsonObject,
    catalog: Mapping[str, JsonObject],
    regions: Mapping[str, set[Position]],
    initials: Mapping[str, Mapping[Position, Mapping[str | None, float]]],
) -> list[JsonObject]:
    """Openings reached in the games that enter each chapter, as a share of those games.

    Games already in an opening when they enter, by their name flow at the entry, count at the entry; the
    rest follow the overall first-arrival rule from the chapter's first-entry weights under its comparison
    policy. Per-entry rows are reduced to their origins, which the insights stage needs for the score spread.
    """
    wdls: dict[int, dict[Position, np.ndarray]] = {}
    scopes: list[JsonObject] = []
    for chapter in saved['chapters']:
        starts = chapter_starts(chapter)
        if not starts:
            scopes.append(dict(id=chapter['id'], status=Status.UNRESOLVED_ENTRY_WEIGHTS, openings=[]))
            continue
        evaluator = evaluators(chapter['id'])
        evaluator.evaluate(starts)
        wdl = wdls.get(id(evaluator))
        if wdl is None or len(wdl) < len(evaluator.values):
            wdl = wdls[id(evaluator)] = recursive_wdl(evaluator, wdl)
        total = sum(starts.values())
        starts = {k: w / total for k, w in starts.items()}
        # Skip openings no game from this chapter can arrive at; first_entries walks the whole graph.
        seen: set[Position] = set()
        for k, mass in evaluator.reaches(starts).items():
            if mass > 0:
                seen.add(position_of(k))
                for move, p, kind, _, _ in evaluator.stops[k]:
                    if kind == 'deviation' and p > 0:
                        seen.add(evaluator.facts[position_of(k)]['after'][move][0])
        # The share of each entry's games already inside each opening, broader parents included.
        inside: defaultdict[str, dict[Position, float]] = defaultdict(dict)
        for k, names in initials[chapter['id']].items():
            for name, share in names.items():
                for category in [] if name is None else [name, *catalog[name]['parent_ids']]:
                    inside[category][k] = inside[category].get(k, 0.0) + share
        rows: list[JsonObject] = []
        for identity, opening in catalog.items():
            if seen.isdisjoint(regions[identity]) and identity not in inside:
                continue
            shares = inside.get(identity, {})
            held = {k: w * min(1.0, shares[k]) for k, w in starts.items() if shares.get(k)}
            rest = {k: w - held.get(k, 0.0) for k, w in starts.items() if w - held.get(k, 0.0) > 1e-15}
            result = opening_row(evaluator, rest, opening, regions[identity], wdl, held)
            if result is None:
                continue
            row = result[0]
            row['origins'] = [
                dict(origin, node=origin.get('node', entry['position']))
                for entry in row.pop('entries')
                for origin in entry['origins']
            ]
            del row['validation']
            rows.append(row)
        scopes.append(
            dict(
                id=chapter['id'],
                status=Status.RESOLVED,
                openings=sorted(rows, key=lambda r: (-r['reach'], r['name'], r['eco'])),
            )
        )
    return scopes


def chapter_main_opening(
    evaluator: Evaluator,
    chapter: JsonObject,
    roots: Weights,
    catalog: Mapping[str, JsonObject],
    exact: Mapping[Position, str],
    entry_flow: Mapping[Position, Mapping[str | None, float]],
    post_sources: Mapping[Position, JsonObject | None],
    *,
    root_routes: Mapping[Position, Route] | None = None,
) -> JsonObject | None:
    """The opening at the deepest prepared position visited by strictly >50% of games entering a chapter.

    Extends the strict >50% majority-flow rule across pre-entry ancestors and post-entry continuations under the
    chapter's comparison policy. Because any two nodes with >50% visit probability must overlap on at least one
    path in the acyclic graph, they form a totally ordered chain with a unique deepest node. Walking the chain
    from shallowest to deepest skips ECO parent-name regressions (an exact or inherited name that is a listed
    parent of the current opening).
    """
    starts = chapter_starts(chapter)
    if not starts:
        return None
    total_starts = sum(starts.values())
    norm_starts = {k: w / total_starts for k, w in starts.items()}
    entry_set = set(norm_starts)

    pre_chain: list[Position] = []
    pre_share: dict[Position, float] = {}
    if roots:
        pre_mass = evaluator.reaches(roots, stop_at=entry_set)
        pre_order = list(evaluator.values)
        entry_total = sum(m for k, m in pre_mass.items() if position_of(k) in entry_set)
        if entry_total > 0:
            hit: dict[Position, float] = {}
            for k in pre_order:
                if position_of(k) in entry_set:
                    hit[k] = 1.0
                else:
                    hit[k] = sum(e.probability * hit[e.target] for e in evaluator.edges[k])
            pre_threshold = 0.5 * entry_total + 1e-12
            for k in reversed(pre_order):
                flow_k = pre_mass.get(k, 0.0) * hit.get(k, 0.0)
                if flow_k > pre_threshold and position_of(k) not in entry_set:
                    pre_chain.append(k)
                    pre_share[k] = flow_k / entry_total

    post_mass = evaluator.reaches(norm_starts)
    post_order = list(evaluator.values)
    post_threshold = 0.5 + 1e-12
    post_chain = [k for k in reversed(post_order) if post_mass.get(k, 0.0) > post_threshold]

    if post_chain:
        deepest = post_chain[-1]
        deepest_reach = float(post_mass[deepest])
    elif pre_chain:
        deepest = pre_chain[-1]
        deepest_reach = float(pre_share[deepest])
    else:
        return None

    current_id: str | None = None
    current_share = 1.0
    for k, is_post in [(n, False) for n in pre_chain] + [(n, True) for n in post_chain]:
        pos = position_of(k)
        if pos in exact:
            src: JsonObject | None = dict(id=exact[pos], share=1.0)
        elif is_post:
            src = post_sources.get(pos)
        else:
            src = most_common_source(entry_flow.get(pos, {}))
        if src is None or src['id'] is None:
            continue
        identity = cast(str, src['id'])
        if current_id is not None and identity in catalog[current_id]['parent_ids']:
            continue
        current_id = identity
        current_share = float(src['share'])

    if current_id is None:
        return None

    if post_chain:
        routes = root_routes if root_routes is not None else (evaluator.routes(roots) if roots else {})
        witness = (
            routes[deepest] if deepest in routes and routes[deepest][0] > 0 else evaluator.routes(norm_starts)[deepest]
        )
    else:
        witness = evaluator.routes(roots, stop_at=entry_set)[deepest]
    route = example(evaluator, witness)
    return dict(
        id=current_id,
        name=catalog[current_id]['name'],
        eco=catalog[current_id]['eco'],
        share=current_share,
        position=position_of(deepest),
        line=route['line'],
        reach=deepest_reach,
    )


def chapter_sources(
    evaluators: Evaluators,
    saved: JsonObject,
    exact: Mapping[Position, str],
    overall_flows: Mapping[Position, Mapping[str | None, float]],
    initials: dict[str, dict[Position, dict[str | None, float]]] | None = None,
    entry_flows: dict[str, dict[Position, dict[str | None, float]]] | None = None,
) -> list[JsonObject]:
    """Most common opening source per board in each scope; `initials` collects each chapter's entry name flow."""
    scopes: list[JsonObject] = [
        dict(id='overall', positions={k: most_common_source(v) for k, v in overall_flows.items()}, entry_sources={})
    ]
    manifest = saved['manifest']
    for chapter in saved['chapters']:
        starts = chapter_starts(chapter)
        scope: JsonObject = dict(id=chapter['id'], positions={}, entry_sources={})
        if not starts:
            scope['status'] = Status.UNRESOLVED_ENTRY_WEIGHTS
            scopes.append(scope)
            continue
        evaluator = evaluators(chapter['id'])
        entry_flow = name_flow(evaluator, manifest['root_weights'], exact, stop_at=starts, only_reaching=True)
        if entry_flows is not None:
            entry_flows[chapter['id']] = entry_flow
        initial: dict[Position, dict[str | None, float]] = {}
        for k in starts:
            incoming = entry_flow.get(k, {})
            total = sum(incoming.values())
            if not total:
                raise AssertionError('Positive chapter entry lacks name flow under its comparison policy')
            initial[k] = {identity: mass / total for identity, mass in incoming.items()}
            scope['entry_sources'][k] = most_common_source(incoming)
        if initials is not None:
            initials[chapter['id']] = initial
        value = evaluator.evaluate(starts)
        if not math.isclose(value[0], chapter['score']['resolved_contribution'], abs_tol=1e-10) or not math.isclose(
            value[1], chapter['score']['unresolved_mass'], abs_tol=1e-10
        ):
            raise AssertionError('Opening sources did not reproduce the chapter comparison score')
        flow = name_flow(evaluator, starts, exact, initial=initial)
        scope['positions'] = {k: most_common_source(v) for k, v in flow.items()}
        scope['status'] = Status.RESOLVED
        scopes.append(scope)
    return scopes


def entered_reach(evaluator: Evaluator, entries: Iterable[JsonObject]) -> dict[Position, float]:
    """Joint probability of reaching each board after first entering this opening.

    Keep this historical origin even after a later named board changes the
    current classification. Incoming first-entry cohorts are disjoint.
    """
    reached: defaultdict[Position, float] = defaultdict(float)
    starts = Nodes()
    for entry in entries:
        if entry['parent'] is None:
            starts[entry['node']] = starts.get(entry['node'], 0.0) + entry['mass']
        else:
            reached[entry['position']] += entry['mass']
    if starts:
        regular = evaluator.reaches(starts)
        for k, mass in regular.items():
            reached[position_of(k)] += mass
            for move, p, kind, _, _ in evaluator.stops[k]:
                if kind == 'deviation':
                    target = evaluator.facts[position_of(k)]['after'][move][0]
                    reached[target] += mass * p
    return {k: mass for k, mass in reached.items() if mass > 0}


def first_entries(
    evaluator: Evaluator, roots: Weights, region: Collection[Position]
) -> tuple[list[JsonObject], float, float]:
    """Absorb on first membership, including cached unprepared reply boards."""
    region_set = set(region)
    incoming = evaluator.reaches(roots, stop_at=region_set)
    best = evaluator.routes(roots, stop_at=region_set)
    entries: list[JsonObject]
    entries, missed = [], 0.0
    for node in reversed(evaluator.values):
        mass = incoming[node]
        if not mass:
            continue
        k = position_of(node)
        if k in region_set:
            entries.append(
                dict(
                    position=k,
                    node=node,
                    mass=mass,
                    parent=None,
                    move=None,
                    sample=None,
                    fixed=None,
                )
            )
            continue
        stops = evaluator.stops[node]
        if not stops:
            continue
        after = evaluator.facts[k]['after']
        prob, root, moves = best[node]
        for move, p, kind, sample, fixed in stops:
            target = after[move][0] if kind == 'deviation' else None
            if target in region_set:
                target_pos = cast(Position, target)
                candidate: Route = (prob * p, root, (*moves, cast(str, move)))
                if target_pos not in best or better_route(candidate, best[target_pos]):
                    best[target_pos] = candidate
                entries.append(
                    dict(
                        position=target_pos,
                        node=target_pos,
                        mass=mass * p,
                        parent=k,
                        move=move,
                        sample=sample,
                        fixed=fixed,
                    )
                )
            else:
                missed += mass * p
    for entry in entries:
        entry['witness'] = best[entry['node']]
    total = sum(r['mass'] for r in entries)
    if not math.isclose(total + missed, sum(roots.values()), abs_tol=1e-10):
        raise AssertionError('Opening first-entry probability is not conserved')
    regular_positions = {r['position'] for r in entries if r['parent'] is None}
    _, initial = rating_entries(evaluator, roots, regular_positions) if regular_positions else ({}, {})
    for entry in entries:
        k, parent = entry['position'], entry['parent']
        if parent is not None:
            context = reply_rating(evaluator.evidence.get(parent), entry['move'])
            context.update(comparison_fields(context, response_rating(evaluator.evidence.get(parent))))
        else:
            context = initial[k]
            if evaluator.facts[k]['turn'] == evaluator.color:
                paired: list[tuple[float, JsonObject]] = []
                for origin in context.get('origins', []):
                    data = evaluator.evidence.get(origin['parent_position'])
                    reply = reply_rating(data, origin['move'])
                    paired.append((origin['weight'], comparison_fields(reply, response_rating(data))))
                context.update(comparison_mixture(paired))
                if k == STARTING_POSITION:
                    context['reason'] = 'no_preceding_opponent_move'
        entry['opponent_rating'] = context
    return entries, total, missed


def example(evaluator: Evaluator, witness: Route) -> JsonObject:
    probability, root, moves = witness
    root = position_of(root)
    text, position, _ = route_line(root, fen_number(evaluator.graph.nodes[root].fen), moves)
    return dict(
        root_fen=evaluator.graph.nodes[root].fen,
        path_uci=list(moves),
        line=text or '(PGN root)',
        root_probability=probability,
        position=position,
    )


def cohort(
    evaluator: Evaluator, entries: Iterable[JsonObject], total: float, wdl: Mapping[Position, np.ndarray]
) -> JsonObject:
    """Mix continuations and entry baselines with the same first-arrival weights."""
    outcomes = np.zeros(4)
    baseline_known = baseline_unknown = depth = regular_mass = 0.0
    direct_gaps: defaultdict[Position, float] = defaultdict(float)
    regular_starts = Nodes()
    direct_terminal = 0.0
    rows: dict[Position, JsonObject] = {}
    for entry in entries:
        k, weight = entry['position'], entry['mass'] / total
        is_reply = entry['parent'] is not None
        if is_reply:
            sample, fixed = entry['sample'], entry['fixed']
            continuation = stopping_wdl(sample, evaluator.color, fixed)
            base = fixed if fixed is not None else score(sample, evaluator.color)
            if fixed is None:
                direct_gaps[k] += weight
            else:
                direct_terminal += weight
        else:
            known, source = evaluator.database_counts(k)
            sample = known or [0, 0, 0]
            fixed = evaluator.facts[k]['outcome']
            base = fixed if fixed is not None else score(sample, evaluator.color)
            continuation = wdl[entry['node']]
            # Prepared depth in opponent moves answered (see depth.py).
            depth += weight * (evaluator.values[entry['node']][2] - evaluator.root_move(entry['node']))
            regular_starts[entry['node']] = regular_starts.get(entry['node'], 0.0) + weight
            regular_mass += weight
        outcomes += weight * continuation
        if base is None:
            baseline_unknown += weight
        else:
            baseline_known += weight * base
        route = example(evaluator, entry['witness'])
        if route['position'] != k:
            raise AssertionError('Opening entry witness reaches the wrong board')
        row = rows.setdefault(
            k,
            dict(
                position=k,
                conditional_weight=0.0,
                entry_probability=0.0,
                example=route,
                games=0,
                games_source='parent move rows' if is_reply or source == 'parent_move_rows' else 'position',
                baseline_contribution=0.0,
                baseline_unresolved_weight=0.0,
                repertoire_contribution=0.0,
                unresolved_weight=0.0,
                outcomes_vector=np.zeros(4),
                origins=[],
                chapter_ids=set(),
                rating_parts=[],
            ),
        )
        row['chapter_ids'].update(evaluator.graph.nodes[entry['parent'] if is_reply else k].chapters)
        row['conditional_weight'] += weight
        row['entry_probability'] += entry['mass']
        row['games'] += sum(sample) if fixed is None else 0
        row['baseline_contribution'] += weight * (base or 0.0)
        row['baseline_unresolved_weight'] += weight * (base is None)
        row['repertoire_contribution'] += weight * (continuation[0] + continuation[1] / 2)
        row['unresolved_weight'] += weight * continuation[3]
        row['outcomes_vector'] += weight * continuation
        row['origins'].append(
            dict(
                parent=entry['parent'],
                move=entry['move'],
                conditional_weight=weight,
                counts_white_draw_black=sample,
                fixed_outcome=fixed,
                # The occurrence inside a repetition loop that games first enter at.
                **({'node': entry['node']} if entry['node'] != k else {}),
            )
        )
        row['rating_parts'].append((weight, entry['opponent_rating']))
    summary = summarize(outcomes)
    repertoire = summary['resolved_score'] if summary['unresolved_probability'] == 0 else None
    baseline = baseline_known if baseline_unknown == 0 else None
    # Mix canonical gap distributions before taking their Euclidean norm.
    gaps = dict(direct_gaps)
    terminal, unknown = direct_terminal, 0.0
    if regular_mass:
        normalized = Nodes({k: w / regular_mass for k, w in regular_starts.items()})
        result = gap_distribution(evaluator, normalized)
        for gap in result['gaps']:
            k = gap['position']
            gaps[k] = gaps.get(k, 0.0) + regular_mass * gap['reach']
        terminal += regular_mass * result['terminal_mass']
        unknown += regular_mass * result['unresolved_mass']
    gap_mass = sum(gaps.values())
    if not math.isclose(gap_mass + terminal + unknown, 1.0, abs_tol=1e-9):
        raise AssertionError('Opening gap probability is not conserved')
    collision = sum(p * p for p in gaps.values())
    largest = max(gaps.values(), default=0.0)
    bounds = [math.sqrt(collision), math.sqrt(min(1.0, collision + 2 * largest * unknown + unknown**2))]
    for row in rows.values():
        weight = row['conditional_weight']
        row['chapter_ids'] = [c['id'] for c in evaluator.graph.chapters if c['id'] in row['chapter_ids']]
        row['baseline_score'] = (
            row['baseline_contribution'] / weight if row['baseline_unresolved_weight'] == 0 else None
        )
        row['repertoire_score'] = row['repertoire_contribution'] / weight if row['unresolved_weight'] == 0 else None
        row['repertoire_score_bounds'] = [
            row['repertoire_contribution'] / weight,
            (row['repertoire_contribution'] + row['unresolved_weight']) / weight,
        ]
        row['outcomes'] = summarize(row.pop('outcomes_vector') / weight)
        row['example']['conditional_probability'] = row['example']['root_probability'] / total
        parts = row.pop('rating_parts')
        context = rating_mixture(parts, 'first-entry incoming opponent moves')
        if all(r['basis'] == 'current opponent response rows' for _, r in parts):
            context['basis'] = 'current opponent response rows'
        else:
            context.update(
                comparison_mixture(
                    [
                        (
                            p,
                            {
                                field: r.get(field, 0.0 if 'coverage' in field else None)
                                for field in (
                                    'parent_mean',
                                    'parent_known_coverage',
                                    'difference_vs_parent',
                                    'comparison_coverage',
                                )
                            },
                        )
                        for p, r in parts
                    ]
                )
            )
        if any(r.get('reason') == 'no_preceding_opponent_move' for _, r in parts):
            context['reason'] = 'no_preceding_opponent_move'
        row['opponent_rating'] = context
    return dict(
        repertoire_score=repertoire,
        repertoire_score_bounds=[
            summary['resolved_score'],
            summary['resolved_score'] + summary['unresolved_probability'],
        ],
        outcomes=summary,
        entry_baseline=dict(
            raw_score=baseline,
            unresolved_mass=baseline_unknown,
            conditional_bounds=[baseline_known, baseline_known + baseline_unknown],
        ),
        difference_pp=100 * (repertoire - baseline) if repertoire is not None and baseline is not None else None,
        expected_prepared_moves=float(depth),
        gap_coverage=dict(
            equivalent_gap_reach=bounds[0] if unknown == 0 else None,
            equivalent_gap_reach_bounds=bounds,
            unresolved_mass=unknown,
            distinct_gaps=len(gaps),
            gap_mass=gap_mass,
            terminal_mass=terminal,
        ),
        entries=sorted(rows.values(), key=lambda r: (-r['conditional_weight'], r['position'])),
        validation=dict(
            first_entry_weights_sum=float(sum(r['conditional_weight'] for r in rows.values())),
            gap_probability_conserved=True,
            canonical_gaps_merged_before_squaring=True,
        ),
    )


def analyze(path: str | Path, cache: str | Path = DEFAULT_CACHE) -> JsonObject:
    analysis = AnalysisContext(path)
    graph, color, saved, manifest = analysis.graph, analysis.color, analysis.saved, analysis.manifest
    evidence = analysis.read_evidence(cache)
    facts = chess_facts(graph, color, evidence)
    evaluators = Evaluators(
        graph, color, evidence, facts, selected_policy(manifest), manifest['sparse_threshold'], manifest['root_weights']
    )
    evaluator = evaluators()
    roots = manifest['root_weights']
    value = evaluator.evaluate(roots)
    for actual, expected in [
        (value[0], saved['overall']['resolved_contribution']),
        (value[1], saved['overall']['unresolved_mass']),
    ]:
        if not math.isclose(actual, expected, abs_tol=1e-10):
            raise AssertionError('Opening analysis did not reproduce the saved score')
    wdl, reach = recursive_wdl(evaluator), by_position(evaluator.reaches(roots))
    names = opening_names()
    catalog, exact, potential, _ = classify(graph, names, facts, color)
    regions = named_regions(exact, catalog)
    flows = name_flow(evaluator, roots, exact)
    positions: dict[Position, JsonObject] = {}
    for k in sorted(set(potential) | set(flows)):
        incoming = flows.get(k, {})
        mass = sum(incoming.values())
        active = {identity: weight for identity, weight in incoming.items() if identity is not None}
        membership: defaultdict[str, float] = defaultdict(float)
        for identity, weight in active.items():
            for category in [identity, *catalog[identity]['parent_ids']]:
                membership[category] += weight
        positions[k] = dict(
            exact_name=exact.get(k),
            listed_opening=names.get(k) if k in graph.nodes else None,
            potential_ids=sorted(potential.get(k, ())),
            current_ids=[exact[k]] if k in exact else sorted(active),
            membership_ids=sorted(membership),
            reach=mass,
            current_name_reach=active,
            current_name_weights={identity: weight / mass for identity, weight in active.items()} if mass else {},
            unclassified_reach=incoming.get(None, 0.0),
            membership_reach=dict(membership),
            opening_reach_contributions={},
            opening_reach_fractions={},
        )
    rows: list[JsonObject]
    unreachable: list[str]
    rows, unreachable = [], []
    for identity, opening in catalog.items():
        result = opening_row(evaluator, roots, opening, regions[identity], wdl)
        if result is None:
            unreachable.append(identity)
            continue
        row, entries = result
        total = row['reach']
        for k, mass in entered_reach(evaluator, entries).items():
            board = positions[k]
            # Inside a repetition loop a board's reach counts each occurrence, so it can exceed the opening's.
            if mass > board['reach'] + 1e-10 or (mass > total + 1e-10 and k not in evaluator.loops):
                raise AssertionError('Opening origin exceeds actual board or opening reach')
            board['opening_reach_contributions'][identity] = mass
            board['opening_reach_fractions'][identity] = min(1.0, mass / board['reach'])
        chapter_ids: set[str] = set()
        for k in regions[identity]:
            if reach.get(k, 0.0) > 0:
                chapter_ids.update(graph.nodes[k].chapters)
        for entry in entries:
            if entry['parent']:
                chapter_ids.update(graph.nodes[entry['parent']].chapters)
        row['chapter_ids'] = [c['id'] for c in graph.chapters if c['id'] in chapter_ids]
        rows.append(row)
    _, classified_reach, _ = first_entries(evaluator, roots, set(exact))
    initials: dict[str, dict[Position, dict[str | None, float]]] = {}
    entry_flows: dict[str, dict[Position, dict[str | None, float]]] = {}
    sources = chapter_sources(evaluators, saved, exact, flows, initials, entry_flows)
    chapters = chapter_openings(evaluators, saved, catalog, regions, initials)
    source_by_id = {s['id']: s for s in sources}
    saved_by_id = {c['id']: c for c in saved['chapters']}
    cached_routes: dict[int, dict[Position, Route]] = {}
    for scope in chapters:
        cid = scope['id']
        if scope.get('status') != Status.RESOLVED:
            scope['main_opening'] = None
            continue
        ch_eval = evaluators(cid)
        if id(ch_eval) not in cached_routes:
            cached_routes[id(ch_eval)] = ch_eval.routes(roots)
        scope['main_opening'] = chapter_main_opening(
            ch_eval,
            saved_by_id[cid],
            roots,
            catalog,
            exact,
            entry_flows.get(cid, {}),
            source_by_id.get(cid, {}).get('positions', {}),
            root_routes=cached_routes[id(ch_eval)],
        )
    analysis.require_source('opening analysis')
    return dict(
        color=saved['color'],
        openings=sorted(rows, key=lambda r: (-r['reach'], r['name'], r['eco'])),
        catalog=sorted(catalog.values(), key=lambda r: (r['name'], r['eco'])),
        positions=positions,
        source_scopes=sources,
        chapters=chapters,
        coverage=dict(
            ever_classified_probability=classified_reach,
            unreachable_opening_ids=sorted(unreachable),
            named_repertoire_positions=len(exact),
            inherited_positions=sum(bool(p['current_ids']) and not p['exact_name'] for p in positions.values()),
            multi_name_positions=sum(len(p['current_ids']) > 1 for p in positions.values()),
        ),
        manifest=analysis.companion_manifest(
            source_pgn_unchanged=True,
            policy_basis='overall selected repertoire policy',
            opening_names=OPENING_NAME_SOURCE,
            naming_rule='Exact listed names replace the current name on every arriving route. '
            'Unnamed boards preserve each incoming name and its probability share '
            'under the selected policy. Structural potential labels never add '
            'probability. Unprepared replies inherit parent name flows without '
            'child queries.',
            parent_rule='Only listed names in the repertoire that match at colon or comma boundaries '
            'are broader parents. Earlier unrelated labels are not parents.',
            reach_rule='First arrival at a listed exact name or a known more specific named '
            'descendant. Inheritance preserves existing route probability and '
            'never introduces another opening. Each modeled game counts once per '
            'opening; rows overlap. Per-board origin contributions retain the mass '
            'that previously entered each opening, even after a later name reset.',
            score_rule='Recursive repertoire WDL at regular entries; parent move-row WDL at '
            'unprepared entries. Baselines, depth and gap distributions use the '
            'same normalized first-entry weights.',
            chapter_rule='Chapter reach is a share of the games that enter the chapter. Games already in an '
            'opening at entry, by their name flow there, count at the entry; the rest apply the reach rule '
            'from the chapter first-entry weights under the chapter comparison policy.',
            main_opening_rule='Opening at the deepest prepared position visited by strictly more than half '
            'of the games entering the chapter (pre-entry or post-entry) under its comparison policy, '
            'skipping ECO parent-name regressions along that majority-flow chain.',
        ),
        validation=dict(
            saved_score_reproduced=True,
            no_unprepared_child_queries=True,
            first_entry_probability_conserved=True,
            name_flow_conserved=True,
            origin_contributions_bounded_by_board_reach=True,
            chapter_source_scores_reproduced=True,
            source_pgn_unchanged=True,
        ),
    )


def main() -> None:
    stage_main('openings', analyze, __doc__)


if __name__ == '__main__':
    main()
