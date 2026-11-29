"""Transposition analyses: prepared transpositions, transposition hubs and study consistency checks."""

import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from .board_cache import canonical, fen_number, move_text, position_of, route_line, san, turn
from .evaluate import KNOWN, UNKNOWN, by_position
from .explorer import counts
from .graph import Graph, chapter_ids, read_games
from .model import Evidence, Model, Sampled, position_counts, score
from .schema import JsonObject, Position

TRANSPOS_RE = re.compile(r'\btrans?pos\w*', re.IGNORECASE)
NEGATED_TRANSPOS_RE = re.compile(
    r"\b(?:avoid\w*|prevent\w*|stop\w*|without|not|no|never|don'?t|doesn'?t|does\s+not|do\s+not)\s+"
    r"(?:\w+\s+){0,2}trans?pos\w*",
    re.IGNORECASE,
)
BARE_TRANSPOS_RE = re.compile(r'^\s*trans?pos(?:e|es|ed|ing|ition)?[\s.!?]*$', re.IGNORECASE)
ANNOTATION_TAG_RE = re.compile(r'\[%[^\]]*\]')
REASON_ORDER = {'no_match': 0, 'unanswered_target': 1, 'continues_after_comment': 2}


def _chapter_sorter(graph: Graph) -> dict[str, int]:
    return {c['id']: i for i, c in enumerate(graph.chapters)}


def _ordered_chapters(cids: Iterable[str], order: Mapping[str, int]) -> list[str]:
    return sorted(set(cids), key=lambda c: (order.get(c, len(order)), c))


def _move_route(
    parent_pos: Position,
    move: str,
    best_parent_node: Position,
    lines: Mapping[Position, tuple[str, int]],
    graph: Graph,
) -> str:
    default_num = fen_number(graph.nodes[parent_pos].fen) if parent_pos in graph.nodes else 1
    prefix, number = lines.get(best_parent_node, ('', default_num))
    return (prefix + ' ' + move_text(parent_pos, number, move)).strip()


def _has_active_transposition_comment(comment: str) -> bool:
    matches = list(TRANSPOS_RE.finditer(comment))
    if not matches:
        return False
    negated = [(m.start(), m.end()) for m in NEGATED_TRANSPOS_RE.finditer(comment)]
    return any(not any(ns <= m.start() and m.end() <= ne for ns, ne in negated) for m in matches)


def _strip_tags(comment: str | None) -> str:
    return ' '.join(ANNOTATION_TAG_RE.sub('', comment or '').split())


@dataclass
class _IncomingEdge:
    total_reach: float
    best_reach: float
    best_parent_node: Position
    best_target_node: Position = ''


def prepared_transpositions(
    graph: Graph,
    model: Model,
    sampled: Sampled,
    values: Mapping[Position, np.ndarray],
    reach: Mapping[Position, float],
    evidence: Evidence,
    arrivals: dict[Position, list[int]],
    color: bool,
    lines: Mapping[Position, tuple[str, int]],
    sparse_threshold: int,
) -> list[JsonObject]:
    """Non-primary prepared own moves into multi-arrival positions, scored against the position before the move."""
    order = _chapter_sorter(graph)
    pos_reach = by_position(reach)
    incoming: defaultdict[Position, dict[tuple[Position, str], _IncomingEdge]] = defaultdict(dict)
    rep_targets: dict[Position, tuple[float, Position]] = {}

    for k, r in reach.items():
        node = model[k]
        if r <= 0 or node.mode != 'own':
            continue
        parent_pos = position_of(k)
        for b, (p, _) in zip(node.branches, sampled[k]):
            if p <= 0 or b.target is None or not b.move:
                continue
            edge_r = r * p
            target_pos = position_of(b.target)
            key_pair = (parent_pos, b.move)
            rec = incoming[target_pos].get(key_pair)
            if rec is None:
                incoming[target_pos][key_pair] = _IncomingEdge(edge_r, edge_r, k, b.target)
            else:
                rec.total_reach += edge_r
                if edge_r > rec.best_reach:
                    rec.best_reach, rec.best_parent_node, rec.best_target_node = edge_r, k, b.target
            target_r = reach.get(b.target, 0.0)
            prev = rep_targets.get(target_pos)
            if prev is None or (target_r, b.target) > prev:
                rep_targets[target_pos] = (target_r, b.target)

    rows: list[JsonObject] = []
    for target_pos, edges in incoming.items():
        if len(edges) < 2:
            continue
        ranked = sorted(
            edges.items(),
            key=lambda item: (
                -item[1].total_reach,
                len(lines.get(item[1].best_parent_node, ('', 0))[0]),
                item[0][0],
                item[0][1],
            ),
        )
        (primary_parent, primary_move), _ = ranked[0]
        primary_chapters = _ordered_chapters(graph.nodes[primary_parent].provenance.get(primary_move, ()), order)
        rep_target = rep_targets[target_pos][1]
        target_line = lines.get(rep_target, ('', 0))[0]
        target_chapters = _ordered_chapters(graph.nodes[target_pos].chapters, order)
        target_sample = counts(evidence[target_pos]) if target_pos in evidence else None
        target_n = sum(target_sample) if target_sample else 0
        target_db = score(target_sample, color) if target_sample else None
        total_target_reach = pos_reach.get(target_pos, sum(rec.total_reach for rec in edges.values()))

        for (parent_pos, move_uci), rec in ranked[1:]:
            edge_reach = rec.total_reach
            best_k = rec.best_parent_node
            best_target = rec.best_target_node
            parent_sample = position_counts(arrivals, evidence, parent_pos)
            parent_n = sum(parent_sample) if parent_sample else 0
            parent_db = score(parent_sample, color) if parent_sample else None
            rep_score = float(values[best_target][KNOWN]) if values[best_target][UNKNOWN] == 0 else None
            endpoint_sparse = (
                model[best_target].mode == 'stop'
                and model[best_target].branches[0].fixed_score is None
                and model[best_target].sample < sparse_threshold
            )
            sparse = target_n < sparse_threshold or parent_n < sparse_threshold or endpoint_sparse
            change_pp = None if rep_score is None or parent_db is None else 100 * (rep_score - parent_db)
            move_change_pp = None if target_db is None or parent_db is None else 100 * (target_db - parent_db)
            prep_change_pp = None if rep_score is None or target_db is None else 100 * (rep_score - target_db)
            weighted_change_pp = None if change_pp is None else edge_reach * change_pp
            source_chapters = _ordered_chapters(graph.nodes[parent_pos].provenance.get(move_uci, ()), order)
            rows.append(
                dict(
                    id=f'{best_k}|{move_uci}',
                    kind='own',
                    position=parent_pos,
                    move=move_uci,
                    move_san=san(parent_pos, move_uci),
                    line=_move_route(parent_pos, move_uci, best_k, lines, graph),
                    target=target_pos,
                    target_line=target_line,
                    source_chapters=source_chapters,
                    target_chapters=target_chapters,
                    primary_chapters=primary_chapters,
                    cross_chapter=not bool(set(source_chapters) & set(primary_chapters)),
                    reach=edge_reach,
                    target_reach=total_target_reach,
                    sample_count=target_n,
                    parent_sample_count=parent_n,
                    sparse=sparse,
                    parent_database_score=parent_db,
                    target_database_score=target_db,
                    repertoire_score=rep_score,
                    change_pp=change_pp,
                    move_change_pp=move_change_pp,
                    preparation_change_pp=prep_change_pp,
                    weighted_change_pp=weighted_change_pp,
                )
            )
    return sorted(rows, key=lambda r: (r['weighted_change_pp'] is None, -abs(r['weighted_change_pp'] or 0.0), r['id']))


def transposition_hubs(
    graph: Graph,
    model: Model,
    order: list[Position],
    sampled: Sampled,
    values: Mapping[Position, np.ndarray],
    reach: Mapping[Position, float],
    evidence: Evidence,
    arrivals: dict[Position, list[int]],
    color: bool,
    lines: Mapping[Position, tuple[str, int]],
) -> list[JsonObject]:
    """Prepared positions reached by multiple distinct move orders, ranked by transposition reach added."""
    chapter_order = _chapter_sorter(graph)
    own_descendants: dict[Position, frozenset[Position]] = {}
    for k in order:
        node = model[k]
        desc: set[Position] = set()
        if node.mode == 'own' and node.branches:
            desc.add(position_of(k))
        for b, (p, _) in zip(node.branches, sampled[k]):
            if p > 0 and b.target is not None:
                desc.update(own_descendants[b.target])
        own_descendants[k] = frozenset(desc)

    incoming: defaultdict[Position, dict[tuple[Position, str], _IncomingEdge]] = defaultdict(dict)
    nodes_by_pos: defaultdict[Position, list[Position]] = defaultdict(list)
    for k, r in reach.items():
        if r <= 0:
            continue
        nodes_by_pos[position_of(k)].append(k)
        node = model[k]
        parent_pos = position_of(k)
        for b, (p, _) in zip(node.branches, sampled[k]):
            if p <= 0 or b.target is None or not b.move:
                continue
            edge_r = r * p
            target_pos = position_of(b.target)
            key_pair = (parent_pos, b.move)
            rec = incoming[target_pos].get(key_pair)
            if rec is None:
                incoming[target_pos][key_pair] = _IncomingEdge(edge_r, edge_r, k)
            else:
                rec.total_reach += edge_r
                if edge_r > rec.best_reach:
                    rec.best_reach, rec.best_parent_node = edge_r, k

    pos_reach = by_position(reach)
    rows: list[JsonObject] = []
    for tp, edges in incoming.items():
        if len(edges) < 2:
            continue
        target_nodes = nodes_by_pos.get(tp, [])
        if not any(model[n].mode in ('own', 'opponent') for n in target_nodes):
            continue
        rep_k = max(target_nodes, key=lambda n: (reach[n], n))
        ranked = sorted(
            edges.items(),
            key=lambda item: (-item[1].total_reach, item[0][0], item[0][1]),
        )
        edge_sum = sum(rec.total_reach for rec in edges.values())
        total_reach = pos_reach.get(tp, edge_sum)
        primary_reach = ranked[0][1].total_reach
        extra_reach = max(0.0, total_reach - primary_reach)
        reused = set().union(*(own_descendants[n] for n in target_nodes))
        known, unknown = float(values[rep_k][KNOWN]), float(values[rep_k][UNKNOWN])
        rep_score = known if unknown == 0 else None
        rep_score_bounds = [known, known + unknown] if unknown > 0 else None
        if model[rep_k].mode == 'opponent' and tp in evidence:
            db_counts: list[int] | None = counts(evidence[tp])
        else:
            db_counts = position_counts(arrivals, evidence, tp)
        db_score = score(db_counts, color) if db_counts else None
        delta_pp = None if rep_score is None or db_score is None else 100 * (rep_score - db_score)
        arrival_rows = [
            dict(
                parent_position=parent_pos,
                move=move_uci,
                move_san=san(parent_pos, move_uci),
                line=_move_route(parent_pos, move_uci, rec.best_parent_node, lines, graph),
                reach=rec.total_reach,
                chapters=_ordered_chapters(graph.nodes[parent_pos].provenance.get(move_uci, ()), chapter_order),
            )
            for (parent_pos, move_uci), rec in ranked
        ]
        rows.append(
            dict(
                position=tp,
                line=lines.get(rep_k, ('', 0))[0],
                turn=model[rep_k].mode,
                chapters=_ordered_chapters(graph.nodes[tp].chapters, chapter_order),
                reach=total_reach,
                primary_reach=primary_reach,
                transposition_reach=extra_reach,
                transposition_share=extra_reach / total_reach if total_reach else 0.0,
                incoming_routes=len(edges),
                reused_own_moves=len(reused),
                repertoire_score=rep_score,
                repertoire_score_bounds=rep_score_bounds,
                database_score=db_score,
                delta_pp=delta_pp,
                arrivals=arrival_rows,
            )
        )
    return sorted(rows, key=lambda r: (-r['transposition_reach'], -r['reused_own_moves'], r['position']))


@dataclass
class _TreeOccurrence:
    cid: str
    position: Position
    parent_position: Position | None
    path_san: tuple[str, ...]
    line: str
    comment: str
    child_ucis: tuple[str, ...]
    child_sans: tuple[str, ...]
    child_has_children: tuple[bool, ...]
    pgn_node: chess.pgn.GameNode
    board: chess.Board


def _subtree_metrics(
    node: chess.pgn.GameNode, board: chess.Board, cid: str, exclusions: set[str]
) -> tuple[set[tuple[Position, str]], int, int]:
    """Return (edge_set, max_depth_plies, total_move_nodes) for the non-excluded subtree below `node`."""
    edges: set[tuple[Position, str]] = set()
    max_depth = 0
    total_moves = 0
    k = canonical(board)
    for child in node.variations:
        if child.move not in board.legal_moves:
            continue
        uci = child.move.uci()
        if f'{cid}:{k}:{uci}' in exclusions:
            continue
        edges.add((k, uci))
        after = board.copy()
        after.push(child.move)
        sub_edges, sub_depth, sub_moves = _subtree_metrics(child, after, cid, exclusions)
        edges |= sub_edges
        max_depth = max(max_depth, 1 + sub_depth)
        total_moves += 1 + sub_moves
    return edges, max_depth, total_moves


def _has_valid_grandchild(node: chess.pgn.GameNode, brd: chess.Board, cid: str, exclusions: set[str]) -> bool:
    ck = canonical(brd)
    return any(gc.move in brd.legal_moves and f'{cid}:{ck}:{gc.move.uci()}' not in exclusions for gc in node.variations)


def study_transposition_checks(
    source_path: str | Path,
    exclusions: Collection[str],
    color: bool,
    graph: Graph,
    reach: Mapping[Position, float],
    lines: Mapping[Position, tuple[str, int]],
) -> tuple[list[JsonObject], list[JsonObject]]:
    """Find transposition comment issues and redundant transpositional subtrees in the source PGN."""
    exclusion_set = set(exclusions)
    chapter_order = _chapter_sorter(graph)
    pos_reach = by_position(reach)
    rep_lines: dict[Position, str] = {}
    for k, (line_str, _) in lines.items():
        pos = position_of(k)
        if pos not in rep_lines and line_str:
            rep_lines[pos] = line_str

    games = read_games(source_path)
    cids = chapter_ids(games, exclusion_set)
    occurrences: defaultdict[Position, list[_TreeOccurrence]] = defaultdict(list)

    for game, cid in zip(games, cids):
        if cid is None:
            continue
        root_board = game.board()
        root_pos = canonical(root_board)
        root_num = fen_number(root_board.fen(en_passant='legal'))
        stack: list[tuple[chess.pgn.GameNode, chess.Board, Position | None, list[str], list[str]]] = [
            (game, root_board, None, [], [])
        ]
        while stack:
            pgn, board, parent_k, ucipath, sanpath = stack.pop()
            k = canonical(board)
            comment = _strip_tags(pgn.comment)
            valid_children: list[tuple[chess.pgn.GameNode, str, str, chess.Board]] = []
            for child in pgn.variations:
                if child.move not in board.legal_moves:
                    continue
                uci = child.move.uci()
                if f'{cid}:{k}:{uci}' in exclusion_set:
                    continue
                after = board.copy()
                move_san = board.san(child.move)
                after.push(child.move)
                valid_children.append((child, uci, move_san, after))

            line_str = route_line(root_pos, root_num, ucipath)[0] if ucipath else '(PGN root)'
            occurrences[k].append(
                _TreeOccurrence(
                    cid=cid,
                    position=k,
                    parent_position=parent_k,
                    path_san=tuple(sanpath),
                    line=line_str,
                    comment=comment,
                    child_ucis=tuple(uci for _, uci, _, _ in valid_children),
                    child_sans=tuple(msan for _, _, msan, _ in valid_children),
                    child_has_children=tuple(
                        _has_valid_grandchild(ch, ab, cid, exclusion_set) for ch, _, _, ab in valid_children
                    ),
                    pgn_node=pgn,
                    board=board,
                )
            )
            for sub_node, uci, move_san, after in reversed(valid_children):
                stack.append((sub_node, after, k, ucipath + [uci], sanpath + [move_san]))

    comment_warnings: list[JsonObject] = []
    redundant_lines: list[JsonObject] = []

    for k, items in occurrences.items():
        # 1. Transposition comment warnings
        for idx, occ in enumerate(items):
            if not occ.comment or not _has_active_transposition_comment(occ.comment):
                continue
            others = [other for j, other in enumerate(items) if j != idx]
            other_chapters = _ordered_chapters((o.cid for o in others if o.cid != occ.cid), chapter_order)
            reason: str | None = None
            coverage: str | None = None
            if not occ.child_ucis:
                if not others:
                    reason = 'no_match'
                elif turn(k) == color and not any(o.child_ucis for o in others):
                    reason = 'unanswered_target'
            elif BARE_TRANSPOS_RE.match(occ.comment):
                reason = 'continues_after_comment'
                own_edges, _, _ = _subtree_metrics(occ.pgn_node, occ.board, occ.cid, exclusion_set)
                other_edges: set[tuple[Position, str]] = set()
                for other in others:
                    other_edges |= _subtree_metrics(other.pgn_node, other.board, other.cid, exclusion_set)[0]
                if own_edges and own_edges <= other_edges:
                    coverage = 'covered'
                elif own_edges & other_edges:
                    coverage = 'partial'
                else:
                    coverage = 'unique'
            if reason is not None:
                entry: JsonObject = dict(
                    reason=reason,
                    position=k,
                    chapter=occ.cid,
                    path=list(occ.path_san),
                    line=occ.line,
                    comment=occ.comment,
                    continuing_moves=list(occ.child_sans),
                    other_chapters=other_chapters,
                )
                if coverage is not None:
                    entry['continuation_coverage'] = coverage
                comment_warnings.append(entry)

        # 2. Redundant transpositional lines
        continuing = [occ for occ in items if occ.child_ucis]
        if len({occ.parent_position for occ in continuing}) < 2:
            continue
        moves_by_parent: defaultdict[Position | None, set[str]] = defaultdict(set)
        for occ in continuing:
            moves_by_parent[occ.parent_position].update(occ.child_ucis)
        subs: list[_TreeOccurrence] = []
        for occ in continuing:
            if (
                len(occ.child_ucis) == 1
                and not occ.child_has_children[0]
                and any(p != occ.parent_position and occ.child_ucis[0] in ms for p, ms in moves_by_parent.items())
            ):
                continue
            subs.append(occ)
        if len({occ.parent_position for occ in subs}) < 2:
            continue
        is_own = turn(k) == color
        if not is_own:
            move_parents: defaultdict[str, set[Position | None]] = defaultdict(set)
            for occ in subs:
                for uci in occ.child_ucis:
                    move_parents[uci].add(occ.parent_position)
            shared_moves = {uci for uci, parents in move_parents.items() if len(parents) > 1}
            if not shared_moves:
                continue
            subs = [occ for occ in subs if any(uci in shared_moves for uci in occ.child_ucis)]
            if len({occ.parent_position for occ in subs}) < 2:
                continue

        branch_records: list[tuple[set[tuple[Position, str]], JsonObject]] = []
        for occ in subs:
            edges, depth, move_count = _subtree_metrics(occ.pgn_node, occ.board, occ.cid, exclusion_set)
            branch_records.append(
                (
                    edges,
                    dict(
                        chapter=occ.cid,
                        path=list(occ.path_san),
                        line=occ.line,
                        moves=move_count,
                        depth=depth,
                        next_moves=list(occ.child_sans),
                        comment=occ.comment,
                    ),
                )
            )
        edge_sets = [edges for edges, _ in branch_records]
        if all(es == edge_sets[0] for es in edge_sets):
            relation = 'identical'
        elif any(all(other <= big for other in edge_sets) for big in edge_sets):
            relation = 'subset'
        else:
            relation = 'divergent'
        has_conflict = is_own and len({uci for occ in subs for uci in occ.child_ucis}) > 1
        move_counts = [int(rec['moves']) for _, rec in branch_records]
        redundant_moves = sum(move_counts) - max(move_counts)
        branches = sorted(
            (rec for _, rec in branch_records),
            key=lambda b: (-int(b['moves']), chapter_order.get(str(b['chapter']), len(chapter_order)), b['path']),
        )
        redundant_lines.append(
            dict(
                position=k,
                line=rep_lines.get(k, str(branches[0]['line'])),
                turn='own' if is_own else 'opponent',
                relation=relation,
                has_conflict=has_conflict,
                reach=pos_reach.get(k, 0.0),
                redundant_moves=redundant_moves,
                branches=branches,
                chapters=_ordered_chapters((str(b['chapter']) for b in branches), chapter_order),
            )
        )

    comment_warnings.sort(
        key=lambda r: (
            REASON_ORDER[str(r['reason'])],
            chapter_order.get(str(r['chapter']), len(chapter_order)),
            r['path'],
        )
    )
    redundant_lines.sort(
        key=lambda r: (
            not r['has_conflict'],
            r['relation'] != 'divergent',
            -int(r['redundant_moves']),
            -float(r['reach']),
            r['position'],
        )
    )
    return comment_warnings, redundant_lines


def analyze_transpositions(
    source_path: str | Path,
    exclusions: Collection[str],
    graph: Graph,
    model: Model,
    order: list[Position],
    sampled: Sampled,
    values: Mapping[Position, np.ndarray],
    reach: Mapping[Position, float],
    evidence: Evidence,
    arrivals: dict[Position, list[int]],
    color: bool,
    lines: Mapping[Position, tuple[str, int]],
    sparse_threshold: int,
) -> JsonObject:
    """Compute prepared transpositions, transposition hubs and study transposition issues."""
    prepared = prepared_transpositions(
        graph, model, sampled, values, reach, evidence, arrivals, color, lines, sparse_threshold
    )
    hubs = transposition_hubs(graph, model, order, sampled, values, reach, evidence, arrivals, color, lines)
    comment_warnings, redundant_lines = study_transposition_checks(source_path, exclusions, color, graph, reach, lines)
    return dict(
        prepared=prepared,
        hubs=hubs,
        comment_warnings=comment_warnings,
        redundant_lines=redundant_lines,
    )
