"""Transposition study consistency checks."""

import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

from .board_cache import canonical, fen_number, position_of, route_line, turn
from .evaluate import by_position
from .graph import Graph, chapter_ids, read_games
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


def _has_active_transposition_comment(comment: str) -> bool:
    matches = list(TRANSPOS_RE.finditer(comment))
    if not matches:
        return False
    negated = [(m.start(), m.end()) for m in NEGATED_TRANSPOS_RE.finditer(comment)]
    return any(not any(ns <= m.start() and m.end() <= ne for ns, ne in negated) for m in matches)


def _strip_tags(comment: str | None) -> str:
    return ' '.join(ANNOTATION_TAG_RE.sub('', comment or '').split())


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
    color: bool,
    graph: Graph,
    reach: Mapping[Position, float],
    lines: Mapping[Position, tuple[str, int]],
) -> JsonObject:
    """Compute study transposition consistency warnings."""
    comment_warnings, redundant_lines = study_transposition_checks(source_path, exclusions, color, graph, reach, lines)
    return dict(
        comment_warnings=comment_warnings,
        redundant_lines=redundant_lines,
    )
