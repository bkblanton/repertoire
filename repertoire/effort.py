"""What each of your decisions is worth against what it takes to know.

- **Rarely practised moves** come up too seldom to stay fresh through play. A move reached with probability r is
  missing from the last 100 games with probability (1 - r) ** 100; the review list ranks reach x gain by that
  chance, so it favors valuable moves met about once per hundred games.

Values are in percentage points per game with that color; reports show them as percentages.
"""

from collections.abc import Iterable, Sequence
from typing import cast

from .schema import JsonObject, Position

# Games looked back over for the review list, matching the reuse curve's 100-game point.
RECENT_GAMES = 100
# Moves met less often than this per game count as rare in the summary.
RARE_REACH = 0.001


def row_node(row: JsonObject) -> Position:
    """A vulnerability row's scoring node: its position, or inside a repetition loop the occurrence it names."""
    return cast(Position, row.get('node', row['position']))


def target_node(row: JsonObject) -> Position | None:
    """The scoring node after a vulnerability row's move, or None where the move ends the game."""
    return cast(Position | None, row.get('target_node', row['target']))


def supported(row: JsonObject) -> bool:
    """Comparisons resting on enough games at the move, its position and the position after it."""
    return not any(row.get(f, False) for f in ('sparse', 'parent_sparse', 'continuation_endpoint_sparse'))


def effort(rows: Sequence[JsonObject], ledger: JsonObject) -> JsonObject:
    """Attach each own move's review priority to its row and rank review candidates by row id."""
    own_rows = [r for r in rows if r['kind'] == 'own']
    for row in own_rows:
        gain = row.get('local_gain_pp')
        row['review_priority_pp'] = (
            None if gain is None else row['branch_reach'] * gain * (1 - row['branch_reach']) ** RECENT_GAMES
        )
    review = [
        r['id']
        for r in sorted(
            (
                r
                for r in own_rows
                if supported(r) and r['review_priority_pp'] is not None and r['review_priority_pp'] > 0
            ),
            key=lambda r: (-r['review_priority_pp'], r['id']),
        )
    ]
    rare = [r for r in own_rows if r.get('edge_pp') is not None and r['branch_reach'] < RARE_REACH]
    return dict(
        recent_games=RECENT_GAMES,
        rare_reach=RARE_REACH,
        rare_decisions=len(rare),
        decisions=sum(r.get('edge_pp') is not None for r in own_rows),
        rare_edge_pp=sum(r['edge_pp'] for r in rare),
        delta_pp=ledger.get('delta_pp'),
        review=review,
    )


def chapter_efforts(chapters: Sequence[JsonObject], rows: Sequence[JsonObject]) -> list[JsonObject]:
    """Every chapter's effort row; needs the rows' chapter attribution."""
    own_rows = [r for r in rows if r['kind'] == 'own']
    return [chapter_effort(c, own_rows) for c in chapters]


def chapter_effort(chapter: JsonObject, own_rows: Iterable[JsonObject]) -> JsonObject:
    """A chapter's edge over all games with the color, and per move it records that games reach. A move recorded
    in several chapters counts in each, as you study it in each."""
    ledger = chapter.get('edge') or {}
    decisions = sum(chapter['id'] in (r.get('chapter_attribution') or {}).get('source_ids', []) for r in own_rows)
    probability, delta = chapter.get('entry_probability'), ledger.get('delta_pp')
    delta_bounds = ledger.get('delta_bounds_pp')
    edge = None if probability is None or delta is None else probability * delta
    edge_bounds = None if probability is None or not delta_bounds else [probability * float(b) for b in delta_bounds]
    return dict(
        id=chapter['id'],
        decisions=decisions,
        edge_pp=edge,
        edge_bounds_pp=edge_bounds,
        edge_per_decision_pp=None if edge is None or not decisions else edge / decisions,
        edge_per_decision_bounds_pp=(
            None if edge_bounds is None or not decisions else [b / decisions for b in edge_bounds]
        ),
    )
