"""Bounded, immutable board calculations shared by analysis stages.

Only position-dependent facts live here. Graph membership, move policies and
Explorer evidence are applied by callers, so a transposition in a different
repertoire cannot inherit another graph's continuations.
"""

from collections.abc import Iterable
from functools import cache, lru_cache
from typing import NamedTuple

import chess

from .schema import Position

_EMPTY_DIGITS = ('', '1', '2', '3', '4', '5', '6', '7', '8')
_RANK_SHIFTS = (56, 48, 40, 32, 24, 16, 8, 0)
_FILE_BITS = (1, 2, 4, 8, 16, 32, 64, 128)


def _board_fen(board: chess.Board) -> str:
    occ = board.occupied
    white = board.occupied_co[chess.WHITE]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    ranks: list[str] = []
    for shift in _RANK_SHIFTS:
        rocc = (occ >> shift) & 255
        if not rocc:
            ranks.append('8')
            continue
        rw = (white >> shift) & 255
        rp = (pawns >> shift) & 255
        rn = (knights >> shift) & 255
        rbi = (bishops >> shift) & 255
        rr = (rooks >> shift) & 255
        rq = (queens >> shift) & 255
        out: list[str] = []
        empty = 0
        for bit in _FILE_BITS:
            if rocc & bit:
                if empty:
                    out.append(_EMPTY_DIGITS[empty])
                    empty = 0
                if rp & bit:
                    out.append('P' if rw & bit else 'p')
                elif rn & bit:
                    out.append('N' if rw & bit else 'n')
                elif rbi & bit:
                    out.append('B' if rw & bit else 'b')
                elif rr & bit:
                    out.append('R' if rw & bit else 'r')
                elif rq & bit:
                    out.append('Q' if rw & bit else 'q')
                else:
                    out.append('K' if rw & bit else 'k')
            else:
                empty += 1
        if empty:
            out.append(_EMPTY_DIGITS[empty])
        ranks.append(''.join(out))
    return '/'.join(ranks)


def canonical(board: chess.Board) -> Position:
    ep = chess.SQUARE_NAMES[board.ep_square] if board.ep_square is not None and board.has_legal_en_passant() else '-'
    return f"{_board_fen(board)} {'w' if board.turn else 'b'} {board.castling_xfen()} {ep}"


def position_of(node: str) -> Position:
    """The position of a scoring node. Inside a repetition loop, a node also records how often each loop
    position has occurred (see graph.unroll); everywhere else the node is the position itself."""
    return node.partition('#')[0] if '#' in node else node


@lru_cache(maxsize=32768)
def _board(position: Position) -> chess.Board:
    return chess.Board(position + ' 0 1')


def board_snapshot(position: Position) -> chess.Board:
    """A fresh mutable copy of `position`'s board, far cheaper than reparsing its FEN."""
    return _board(position).copy(stack=False)


def _terminal_white_board(board: chess.Board) -> float | None:
    if not any(board.generate_legal_moves()):
        return float(board.turn != chess.WHITE) if board.is_check() else 0.5
    if board.is_insufficient_material():
        return 0.5
    return None


_terminal_cache: dict[Position, float | None] = {}
_TERMINAL_CACHE_LIMIT = 131072


def terminal_white(position: Position) -> float | None:
    if position in _terminal_cache:
        return _terminal_cache[position]
    outcome = _terminal_white_board(_board(position))
    if len(_terminal_cache) >= _TERMINAL_CACHE_LIMIT:
        _terminal_cache.clear()
    _terminal_cache[position] = outcome
    return outcome


class Geometry(NamedTuple):
    turn: bool
    outcome: float | None
    moves: tuple[tuple[str, str], ...]


_children_map: dict[Position, dict[str, Position]] = {}
_CHILDREN_MAP_LIMIT = 32768


@lru_cache(maxsize=16384)
def geometry(position: Position) -> Geometry:
    board = board_snapshot(position)
    moves = []
    if len(_terminal_cache) >= _TERMINAL_CACHE_LIMIT:
        _terminal_cache.clear()
    for move in board.legal_moves:
        board.push(move)
        child = canonical(board)
        if child not in _terminal_cache:
            _terminal_cache[child] = _terminal_white_board(board)
        moves.append((move.uci(), child))
        board.pop()
    outcome = (
        (float(board.turn != chess.WHITE) if board.is_check() else 0.5)
        if not moves
        else (0.5 if board.is_insufficient_material() else None)
    )
    _terminal_cache[position] = outcome
    if len(_children_map) >= _CHILDREN_MAP_LIMIT:
        _children_map.clear()
    _children_map[position] = dict(moves)
    return Geometry(board.turn, outcome, tuple(moves))


def owner_outcome(position: Position, color: bool) -> float | None:
    value = terminal_white(position)
    return value if value is None or color == chess.WHITE else 1 - value


# Cheap position facts. Building a chess.Board costs far more than these string and
# cache lookups, and the analyses ask for the same few thousand positions repeatedly.

STARTING_POSITION = canonical(chess.Board())


def turn(position: Position) -> bool:
    """Side to move in a canonical position (or a full FEN): True for White."""
    return position.split(' ', 2)[1] == 'w'


def fen_position(fen: str) -> Position:
    """The canonical four-field position of a full FEN with legal en passant."""
    return ' '.join(fen.split()[:4])


def fen_number(fen: str) -> int:
    return int(fen.split()[5])


def cached_children(position: Position) -> dict[str, Position] | None:
    """Legal UCI moves already computed for `position`, or None without triggering `geometry`."""
    return _children_map.get(position)


@cache
def children(position: Position) -> dict[str, Position]:
    """Legal UCI moves mapped to the canonical position each one reaches."""
    cached = _children_map.get(position)
    if cached is not None:
        return cached
    return dict(geometry(position).moves)


@cache
def sorted_children(position: Position) -> tuple[tuple[str, Position], ...]:
    """Legal `(uci, target)` pairs for `position` sorted by UCI move."""
    return tuple(sorted(children(position).items()))


@lru_cache(maxsize=65536)
def is_legal_uci(position: Position, uci: str) -> bool:
    """Whether `uci` is a legal standard-UCI move from `position`, without generating all children."""
    cached = _children_map.get(position)
    if cached is not None:
        return uci in cached
    try:
        move = _board(position).parse_uci(uci)
    except ValueError:
        return False
    return move.uci() == uci


@lru_cache(maxsize=65536)
def child_position(position: Position, uci: str) -> Position | None:
    """Canonical position after legal standard-UCI `uci`, or None if illegal, without generating all children."""
    cached = _children_map.get(position)
    if cached is not None:
        return cached.get(uci)
    board = _board(position)
    try:
        move = board.parse_uci(uci)
    except ValueError:
        return None
    if move.uci() != uci:
        return None
    after = board.copy(stack=False)
    after.push(move)
    return canonical(after)


@lru_cache(maxsize=32768)
def has_multiple_legal_moves(position: Position) -> bool:
    """Whether `position` has at least two legal moves, stopping as soon as the second is found."""
    moves = _board(position).generate_legal_moves()
    return next(moves, None) is not None and next(moves, None) is not None


@cache
def san(position: Position, uci: str) -> str:
    return board_snapshot(position).san(chess.Move.from_uci(uci))


def move_text(position: Position, number: int, uci: str) -> str:
    """A move with its number, as python-chess prints it from a board at that full-move number."""
    return f'{number}{"." if turn(position) else "..."}{san(position, uci)}'


def next_number(position: Position, number: int) -> int:
    """The full-move number after a move from `position`; it increases after Black moves."""
    return number if turn(position) else number + 1


@lru_cache(maxsize=131072)
def _route_line_cached(position: Position, number: int, moves: tuple[str, ...]) -> tuple[str, Position, int]:
    if not moves:
        return '', position, number
    prefix, pos, num = _route_line_cached(position, number, moves[:-1])
    move = moves[-1]
    token = move_text(pos, num, move)
    nxt = child_position(pos, move)
    if nxt is None:
        raise KeyError(move)
    return (f'{prefix} {token}' if prefix else token), nxt, next_number(pos, num)


def route_line(position: Position, number: int, moves: Iterable[str]) -> tuple[str, Position, int]:
    """Numbered move text along `moves` from `position` at full-move `number`, with the position and number reached."""
    seq = moves if type(moves) is tuple else tuple(moves)
    return _route_line_cached(position, number, seq)


def after_fen(fen: str, uci: str) -> str:
    """The full FEN after a move, matching python-chess's fen(en_passant='legal') without building a board."""
    fields = fen.split()
    position = ' '.join(fields[:4])
    notation = san(position, uci)
    # A pawn move or capture resets the halfmove clock; pawn moves are the SAN moves that start with a file.
    halfmove = 0 if notation[0] in 'abcdefgh' or 'x' in notation else int(fields[4]) + 1
    return f'{children(position)[uci]} {halfmove} {next_number(position, int(fields[5]))}'
