"""Board labels, Lichess analysis links and chapter attribution cells."""

import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Self, cast
from urllib.parse import quote

from ..board_cache import STARTING_POSITION, board_snapshot, canonical, child_position, san, turn
from ..schema import JsonObject, Position
from .bundle import Bundle, scope_by_id
from .format import escape, line, percentage, plies
from .markdown import SourceCell

LICHESS_ANALYSIS = 'https://lichess.org/analysis/standard/'
LICHESS_PGN = 'https://lichess.org/analysis/pgn/'
_MOVE_NUM_RE = re.compile(r'^\d+\.(\.\.)?')


@lru_cache(maxsize=65536)
def _san_child(position: Position, move_san: str) -> Position | None:
    board = board_snapshot(position)
    try:
        board.push_san(move_san)
    except ValueError:
        return None
    return canonical(board)


@lru_cache(maxsize=32768)
def route_moves(route: str, position: Position) -> tuple[str, ...] | None:
    """SAN moves of a route from the standard start, only when they legally reach the exact board."""
    if not route or route.strip() == '(PGN root)':
        return None
    tokens = tuple(_MOVE_NUM_RE.sub('', t) for t in route.split())
    if not tokens:
        return None
    current: Position | None = STARTING_POSITION
    for move_san in tokens:
        current = _san_child(cast(Position, current), move_san)
        if current is None:
            return None
    target = ' '.join(position.split()[:4]) if position.count(' ') > 3 else position
    return tokens if current == target else None


def analysis_url(position: Position, route: str = '', color: str | None = None) -> str:
    """Open the line on the Lichess analysis board with its moves, or the exact board when the line cannot reach it.

    Boards face the repertoire owner when the color is known, else the side to move.
    """
    orientation = color or ('white' if position.split()[1] == 'w' else 'black')
    moves = route_moves(route, position)
    if moves:
        return LICHESS_PGN + quote(' '.join(moves), safe='+=') + f'?color={orientation}'
    fields = position.split()[:4]
    return LICHESS_ANALYSIS + '_'.join(fields + ['0', str(plies(route) // 2 + 1)]) + f'?color={orientation}'


def linked_line(route: str, position: Position | None, color: str | None = None) -> str:
    text = line(route)
    return f'[{text}]({analysis_url(position, route, color)})' if position else text


class Chapters:
    """Compact clickable references preserve every source without giant cells."""

    def __init__(
        self, report: JsonObject, openings: JsonObject | None = None, boards: Mapping[Position, str] | None = None
    ) -> None:
        self.color: str = report['color']
        self.catalog: list[JsonObject] = report['chapters']
        self.entries: dict[str, tuple[int, JsonObject]] = {c['id']: (i, c) for i, c in enumerate(self.catalog, 1)}
        self.openings: JsonObject = openings or {}
        # One representative overall-policy route per exact board keeps labels identical across tables.
        self.boards: Mapping[Position, str] = boards or {}
        self.scope: str = 'overall'
        self.source_scopes: dict[str, JsonObject] = {s['id']: s for s in self.openings.get('source_scopes', [])}
        self.chapter_main_openings: dict[str, str | None] = {
            c['id']: (c.get('main_opening') or {}).get('id') for c in self.openings.get('chapters', [])
        }
        self.opening_anchors: dict[str, str] = {
            r['id']: f'{self.color}-opening-{i}' for i, r in enumerate(self.openings.get('openings', []), 1)
        }

    def route(self, position: Position | None, fallback: str = '') -> str:
        return self.boards.get(cast(Position, position), fallback)

    def position_cell(self, row: JsonObject, route: str | None = None) -> str:
        """Board label linked to the Lichess analysis board at that exact position."""
        route = self.route(row.get('position'), row.get('line', '')) if route is None else route
        return linked_line(route, row.get('position'), self.color)

    def move_route(self, row: JsonObject) -> str:
        """The parent board's shared label plus this move, so a board reads the same in every table."""
        parent, san = row.get('position'), row.get('move_san')
        if parent not in self.boards or not san:
            return row['line']
        prefix = self.boards[cast(Position, parent)]
        number = plies(prefix) // 2 + 1
        token = f'{number}.{san}' if cast(Position, parent).split()[1] == 'w' else f'{number}...{san}'
        return token if plies(prefix) == 0 else f'{prefix} {token}'

    def move_cell(self, row: JsonObject) -> str:
        """Links open the full line shown, ending after the move."""
        route = self.move_route(row)
        target = row.get('target')
        if not target and row.get('position') and row.get('move_san'):
            pos = cast(Position, row['position'])
            uci = row.get('move')
            if isinstance(uci, str):
                try:
                    target = child_position(pos, uci)
                except ValueError:
                    target = None
            if not target:
                try:
                    board = board_snapshot(pos)
                    board.push_san(row['move_san'])
                    target = canonical(board)
                except ValueError:
                    target = None
        if target:
            return linked_line(route, target, self.color)
        text = line(route)
        return f'[{text}]({analysis_url(row["position"], route, self.color)})' if row.get('position') else text

    def page(self, cid: str) -> str:
        return f'{self.color[0].upper()}{self.entries[cid][0]}.md'

    def study_link(self, cid: str, text: str = 'Lichess study') -> str:
        url = self.entries.get(cid, (None, {}))[1].get('url')
        return f'[{text}]({url})' if url else ''

    def for_scope(self, scope: str | None) -> Self:
        import copy

        result = copy.copy(self)
        result.scope = scope or 'overall'
        return result

    def _opening_source_entry(self, row: JsonObject) -> JsonObject | None:
        if not self.openings:
            return None

        def canonical(position: object) -> str | None:
            return ' '.join(position.split()[:4]) if isinstance(position, str) else None

        position = canonical(row.get('position') or row.get('example_position'))
        move = row.get('move')
        parent = canonical(row.get('parent_position') or (row.get('position') if move else None))
        if parent and move:
            try:
                position = child_position(parent, move)
            except ValueError:
                return None
            if position is None:
                return None
        named = self.openings.get('positions', {}).get(position, {}).get('exact_name')
        if named:
            return dict(id=named, share=1.0)
        scope = self.source_scopes.get(self.scope, {})
        source = scope.get('entry_sources' if row.get('_opening_entry') else 'positions', {}).get(
            parent if parent and move else position
        )
        return cast(JsonObject | None, source)

    def opening_source(self, row: JsonObject) -> str:
        source = self._opening_source_entry(row)
        return 'unavailable' if source is None else self.opening_label(source)

    def opening_label(self, source: JsonObject) -> str:
        """Opening link, with its arrival share only when other sources also contribute."""
        identity = source['id']
        label = escape(identity) if identity else 'Unclassified'
        if identity in self.opening_anchors:
            label = f'[{label}](#{self.opening_anchors[identity]})'
        return label if source['share'] >= 1 - 1e-9 else f"{label} ({percentage(source['share'])})"

    def anchor(self, cid: str) -> str:
        return f'{self.color}-chapter-{self.entries[cid][0]}'

    def label(self, cid: str, full: bool = False, *, code: bool = False) -> str:
        if cid not in self.entries:
            return escape(cid)
        index, chapter = self.entries[cid]
        prefix = f'{self.color[0].upper()}{index}'
        if full:
            text = f'{prefix}. {escape(chapter["name"])}' if code else escape(chapter['name'])
        else:
            text = prefix
        return f'[{text}](#{self.anchor(cid)})'

    def sources(self, row: JsonObject) -> SourceCell:
        if self.scope != 'overall' and not row.get('_opening_entry'):
            attribution = row.get('chapter_attribution') or {}
            source_ids = attribution.get('source_ids', [])
            trans_ids = attribution.get('transposition_ids', [])
            context_ids = attribution.get('context_ids', [])
            sole_self = source_ids == [self.scope] or (not source_ids and not trans_ids and context_ids == [self.scope])
            chapter_text = '' if sole_self else self.chapter_sources(row)
            source = self._opening_source_entry(row)
            main_id = self.chapter_main_openings.get(self.scope)
            if source is None:
                opening_text = 'unavailable'
            elif main_id and source.get('id') == main_id:
                opening_text = ''
            else:
                opening_text = self.opening_label(source)
            return SourceCell(chapter_text, opening_text)
        return SourceCell(self.chapter_sources(row), self.opening_source(row))

    def chapter_sources(self, row: JsonObject) -> str:
        """Chapters holding the position, as ranges such as W1-W3; replies off preparation name their chapters."""
        attribution = row.get('chapter_attribution') or {}
        ids, prefix = attribution.get('source_ids', []), ''
        if not ids:
            ids = attribution.get('transposition_ids', [])
            prefix = 'transposes to '
        if not ids:
            ids = attribution.get('context_ids', [])
            prefix = 'unprepared in '
        if not ids:
            return 'None'
        if set(ids) == set(self.entries) and len(ids) > 2:
            return prefix + f'[all {len(ids)} {self.color.title()} chapters](#{self.color}-chapters)'
        ordered = sorted(ids, key=lambda cid: self.entries.get(cid, (float('inf'),))[0])
        groups: list[list[str]] = []
        for cid in ordered:
            if (
                groups
                and cid in self.entries
                and groups[-1][-1] in self.entries
                and self.entries[cid][0] == self.entries[groups[-1][-1]][0] + 1
            ):
                groups[-1].append(cid)
            else:
                groups.append([cid])
        return prefix + ', '.join(
            self.label(g[0])
            + ('-' + self.label(g[-1]) if len(g) >= 3 else (', ' + self.label(g[-1]) if len(g) == 2 else ''))
            for g in groups
        )


def board_routes(bundle: Bundle) -> dict[Position, str]:
    """Overall-policy route per exact board, shared by every table that labels that board."""
    scope = scope_by_id(bundle.get('character')).get('overall', {})
    return {r['position']: r['line'] for r in scope.get('positions', [])}


def bundle_refs(bundle: Bundle) -> Chapters:
    return Chapters(bundle['report'], bundle.get('openings'), board_routes(bundle))


def exit_reply(stop: JsonObject, parent_route: str, color: str | None = None) -> str:
    """Linked reply label numbered from the parent board's shared route."""
    try:
        parent = stop['parent_position']
        move = stop['move']
        if not isinstance(parent, str) or not isinstance(move, str):
            raise TypeError('Invalid stop move')
        move_san = san(parent, move)
        white = turn(parent)
    except (TypeError, ValueError, KeyError, IndexError):
        return line(stop['line'].split()[-1]) if stop.get('line') else 'other'
    number = plies(parent_route) // 2 + 1
    token = f'{number}.{move_san}' if white else f'{number}...{move_san}'
    route = token if plies(parent_route) == 0 else f'{parent_route} {token}'
    return f'[{line(token)}]({analysis_url(stop["position"], route, color)})'
