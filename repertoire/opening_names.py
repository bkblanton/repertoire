"""Opening names from the lichess-org/chess-openings dataset, which the Explorer also uses."""

import csv
from functools import cache
from pathlib import Path

import chess

from .board_cache import canonical
from .schema import Position

DIRECTORY = Path(__file__).parent / 'data' / 'chess-openings'
SOURCE = dict(
    repository='https://github.com/lichess-org/chess-openings',
    commit='a6189a30dc273ccb21fc2536a9a2fefd5592a67a',
    license='CC0-1.0',
)


@cache
def names() -> dict[Position, dict[str, str]]:
    """The ECO code and name of every listed position, keyed by canonical position."""
    rows: list[tuple[list[str], str, str, str]] = []
    for path in sorted(DIRECTORY.glob('*.tsv')):
        with path.open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file, delimiter='\t'):
                moves = [token for token in row['pgn'].split() if not token.endswith('.')]
                rows.append((moves, row['pgn'], row['eco'], row['name']))
    if not rows:
        raise FileNotFoundError(f'No opening names in {DIRECTORY}')
    # Sort by move sequence so shared opening prefixes are pushed onto one board once.
    rows.sort(key=lambda item: item[0])
    result: dict[Position, dict[str, str]] = {}
    board = chess.Board()
    played: list[str] = []
    for moves, pgn, eco, name in rows:
        common = 0
        limit = min(len(played), len(moves))
        while common < limit and played[common] == moves[common]:
            common += 1
        while len(played) > common:
            board.pop()
            played.pop()
        for token in moves[common:]:
            board.push_san(token)
            played.append(token)
        k = canonical(board)
        if k in result:
            raise ValueError(f'Duplicate opening name position: {pgn}')
        result[k] = dict(eco=eco, name=name)
    return result
