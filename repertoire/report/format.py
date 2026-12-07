"""Number, score, centipawn, rating and label formatting shared by every page."""

import html
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from ..explorer import DEFAULT_FILTERS
from ..layout import report_directory
from ..schema import JsonObject

LICHESS_WIN_CHANCE_COEFFICIENT = 0.00368208


# Every page shows one decimal and compact game counts; scores are rarely known more precisely than that.
_display: ContextVar[Mapping[str, int | bool]] = ContextVar(
    'display', default=MappingProxyType({'digits': 1, 'compact_counts': True})
)


@contextmanager
def display(**options: int | bool) -> Iterator[None]:
    token = _display.set(dict(_display.get(), **options))
    try:
        yield
    finally:
        _display.reset(token)


def percentage(value: float | None, digits: int | None = None) -> str:
    if value is None:
        return 'unresolved'
    if digits is None:
        digits = _display.get()['digits']
        # Rare positions and moves keep a second significant digit, so 0.43% and 0.38% stay distinct.
        if 0 < abs(100 * value) < 1:
            digits += 1
    smallest = 10**-digits
    return f'<{smallest:.{digits}f}%' if 0 < 100 * value < smallest / 2 else f'{100 * value:.{digits}f}%'


def number(value: float | None, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return 'unresolved'
    if signed and 0 < abs(value) < 0.5 * 10**-digits:
        return ('+<' if value > 0 else '-<') + f'{10**-digits:.{digits}f}'
    return format(value, f'{"+" if signed else ""}.{digits}f')


def score_points(value: float | None, digits: int | None = None, signed: bool = False) -> str:
    """Display an already percentage-scaled score difference or contribution."""
    digits = _display.get()['digits'] if digits is None else digits
    return 'unresolved' if value is None else number(value, digits, signed) + '%'


WEIGHTED_MAX_DIGITS = 4


def weighted(value_pp: float | None, signed: bool = False) -> str:
    """Reach-weighted percentage points: the change in the score of every game with that color or scope.

    From 1% up these take the page's usual decimals; below 1% they keep two significant digits (0.43%, 0.032%,
    0.0047%), so small values neither round to zero nor run together, down to 0.0001%, below which they read
    '<0.0001%'."""
    if value_pp is None:
        return 'unresolved'
    size, digits = abs(value_pp), _display.get()['digits']
    if 0 < size < 1:
        digits = max(digits, min(WEIGHTED_MAX_DIGITS, 1 - math.floor(math.log10(size))))
        # 0.0996 would round to 0.100: one decimal fewer keeps two significant digits.
        if digits > _display.get()['digits'] and round(size, digits) >= 10 ** (2 - digits):
            digits -= 1
    if 0 < size < 0.5 * 10**-digits:
        sign = '-' if value_pp < 0 else '+' if signed else ''
        return f'{sign}<{10**-digits:.{digits}f}%'
    return number(value_pp, digits, signed) + '%'


def count(value: int | None) -> str:
    if value is None:
        return 'unavailable'
    if not _display.get()['compact_counts'] or value < 10_000:
        return f'{value:,}'
    for size, suffix in ((1e9, 'B'), (1e6, 'M')):
        if value >= size:
            return f'{value / size:.1f}{suffix}'
    return f'{value / 1e3:.0f}k'


def plies(route: str | None) -> int:
    route = (route or '').strip()
    return 0 if route in ('', '(PGN root)') else len(route.split())


def games_per_encounter(probability: float | None) -> str:
    """Mean waiting interval in independent games with the displayed reach basis."""
    if probability is None:
        return 'unavailable'
    if probability <= 0:
        return 'never'
    value = 1 / probability
    return f'{value:,.0f}' if value >= 10 else f'{value:.1f}'


def encounters(probability: float | None, color: str = '') -> str:
    """How often a reach comes up, in words: 1 in 43 games, or 1 in 43 White games."""
    noun = f'{color} game'.strip()
    if probability is not None and probability > 0.995:
        return f'every {noun}'
    games = games_per_encounter(probability)
    return games if games in ('unavailable', 'never') else f'1 in {games} {noun}s'


def reach_cell(probability: float | None) -> str:
    return percentage(probability) + '<br>' + encounters(probability)


def escape(value: object) -> str:
    return html.escape(str(value), quote=False).replace('|', '&#124;').replace('\n', ' ')


def line(value: str) -> str:
    """Display repeated PGN move numbers as conventional paired moves."""
    value = ' '.join(value.split())
    value = re.sub(r'(?<!\S)(\d+)\.(?!\.)(\S+)\s+\1\.\.\.(\S+)', r'\1. \2 \3', value)
    value = re.sub(r'(?<!\S)(\d+)\.\.\.(?=\S)', r'\1... ', value)
    value = re.sub(r'(?<!\S)(\d+)\.(?!\.)', r'\1. ', value)
    return escape(' '.join(value.split()) or '(starting position)')


def elo_equivalent(score: float | None, baseline: float | None) -> float | None:
    """Difference of logistic Elo score equivalents; boundaries are undefined."""
    if score is None or baseline is None or not (0 < score < 1 and 0 < baseline < 1):
        return None
    return 400 * (math.log10(score / (1 - score)) - math.log10(baseline / (1 - baseline)))


def centipawn_equivalent(score: float | None) -> float | None:
    """Direct inverse Lichess score equivalent, from the repertoire owner's view."""
    if score is None or not 0 < score < 1:
        return None
    return math.log(score / (1 - score)) / LICHESS_WIN_CHANCE_COEFFICIENT


def pawns(centipawns: float | None) -> str:
    return 'n/a' if centipawns is None else f'{centipawns / 100:+.2f}'


def engine_mean(score: float | None) -> str:
    """An average engine expected score, with its pawn equivalent on the same curve."""
    if score is None:
        return 'unavailable'
    return pawns(centipawn_equivalent(score)) + '<br>' + percentage(score)


def centipawn_delta(after: float | None, before: float | None) -> float | None:
    """Convert both scores first, then subtract before from after."""
    converted = [centipawn_equivalent(p) for p in (after, before)]
    return None if any(p is None for p in converted) else cast(float, converted[0]) - cast(float, converted[1])


def cp(score: float | None) -> str:
    value = centipawn_equivalent(score)
    return 'unavailable' if value is None else number(value, signed=True)


def cp_change(after: float | None, before: float | None) -> str:
    value = centipawn_delta(after, before)
    return 'unavailable' if value is None else number(value, signed=True)


def cp_interval(bounds: Sequence[float | None] | None) -> str:
    return ' to '.join(map(cp, bounds)) if bounds else 'unavailable'


def spread_display(spread: JsonObject | None, immediate: bool = True) -> str:
    if not spread:
        return 'unavailable'
    result = bounded(spread.get('standard_deviation'), spread.get('standard_deviation_bounds'))
    if immediate and spread.get('immediate_standard_deviation') is not None:
        result += '<br>Reply ' + percentage(spread['immediate_standard_deviation'])
    elif immediate and spread.get('basis') == 'stopping score; no modeled future replies':
        result += '<br>Prep ends'
    return result


def score_cell(value: float | None) -> str:
    return percentage(value) + ' (' + cp(value) + ' cp)'


def delta_cell(after: float | None, before: float | None, *, drag: bool = False) -> str:
    delta = None if after is None or before is None else 100 * (before - after if drag else after - before)
    return score_points(delta, signed=True) + ' (' + cp_change(after, before) + ' cp)'


def delta_points(after: float | None, before: float | None, *, drag: bool = False) -> str:
    delta = None if after is None or before is None else 100 * (before - after if drag else after - before)
    return score_points(delta, signed=True)


def headline_delta(after: float | None, before: float | None, bounds: Sequence[float] | None = None) -> str:
    """Headline deltas alone keep a centipawn-scale translation; other tables show percentages only.

    A partly unresolved score (`after` None, with its conditional `bounds`) shows the delta's bounds instead,
    keeping the cp translation when the percentage delta itself is tight."""
    if after is None and bounds and before is not None:
        text = bounded_delta_points(after, before, bounds)
        if '(bounds)' not in text:
            cps = [centipawn_delta(b, before) for b in bounds]
            if all(c is not None for c in cps):
                return f'{text} ({span(cps, lambda v: number(v, 0, signed=True))} cp)'
        return text
    value = centipawn_delta(after, before)
    return delta_points(after, before) + ('' if value is None else f' ({number(value, 0, signed=True)} cp)')


def bounded(
    value: float | None, bounds: Sequence[float] | None, render: Callable[[float | None], str] = percentage
) -> str:
    """A resolved value, or the bounds of a partly unresolved one: from its resolved part alone to that part plus
    all unresolved probability."""
    if value is not None or not bounds:
        return render(value)
    shown = span(bounds, render)
    return shown if len({render(v) for v in bounds}) == 1 else shown + ' (bounds)'


def span(bounds: Sequence[float | None], render: Callable[[float | None], str] = percentage) -> str:
    """Bounds as 'low to high', or a single value once both round to the same display."""
    shown = [render(v) for v in bounds]
    return shown[0] if len(set(shown)) == 1 else ' to '.join(shown)


def score_bounds(row: Mapping | None, field: str = 'raw_empirical_score') -> list[float] | None:
    """A saved score's conditional bounds, wherever its analysis keeps them; None once the score is resolved."""
    row = row or {}
    if row.get(field) is not None:
        return None
    for name in ('repertoire_score_bounds', 'conditional_bounds', 'conditional_score_bounds'):
        if row.get(name):
            return list(row[name])
    return None


def bounded_score(row: Mapping | None, field: str = 'raw_empirical_score') -> str:
    row = row or {}
    return bounded(row.get(field), score_bounds(row, field))


def bounded_delta_points(after: float | None, before: float | None, bounds: Sequence[float] | None) -> str:
    if after is None and bounds and before is not None:
        return bounded(None, [100 * (b - before) for b in bounds], lambda v: score_points(v, signed=True))
    return delta_points(after, before)


def depth_bounds(depth: Mapping[str, Any] | None) -> list[float] | None:
    """A prepared depth's answer bounds when expected depth is partly unresolved; None once resolved."""
    depth = depth or {}
    if depth.get('expected_answers') is not None:
        return None
    bounds = depth.get('answer_bounds')
    return list(bounds) if bounds else None


def bounded_depth(depth: Mapping[str, Any] | None, digits: int = 1) -> str:
    depth = depth or {}
    return bounded(depth.get('expected_answers'), depth_bounds(depth), lambda v: number(v, digits))


def delta_per_depth_bounds(
    after: float | None,
    before: float | None,
    after_bounds: Sequence[float] | None,
    depth: Mapping[str, Any] | None,
) -> tuple[float | None, list[float] | None, bool]:
    """Delta in percentage points divided by expected prepared answers, or its corner bounds.

    Returns `(value, bounds, zero_depth)` where `zero_depth` means the line answers zero opponent moves
    and the ratio is `n/a` rather than `unresolved`."""
    if before is None or (after is None and not after_bounds):
        return None, None, False
    depth = depth or {}
    answers = depth.get('expected_answers')
    ans_bounds = depth_bounds(depth)
    if answers is not None:
        if answers <= 0:
            return None, None, True
        z_range = (float(answers), float(answers))
    elif ans_bounds is not None:
        if ans_bounds[1] <= 0:
            return None, None, True
        if ans_bounds[0] <= 0:
            return None, None, False
        z_range = (float(ans_bounds[0]), float(ans_bounds[1]))
    else:
        return None, None, False
    if after is not None:
        delta = 100 * (after - before)
        if answers is not None:
            return delta / z_range[0], None, False
        d_range = (delta, delta)
    else:
        assert after_bounds is not None
        d_range = (100 * (after_bounds[0] - before), 100 * (after_bounds[1] - before))
    corners = [d / z for d in d_range for z in z_range]
    return None, [min(corners), max(corners)], False


def bounded_delta_per_depth(
    after: float | None,
    before: float | None,
    after_bounds: Sequence[float] | None,
    depth: Mapping[str, Any] | None,
    *,
    digits: int | None = None,
) -> str:
    value, bounds, zero_depth = delta_per_depth_bounds(after, before, after_bounds, depth)
    if zero_depth:
        return 'n/a'
    return bounded(value, bounds, lambda v: score_points(v, digits, signed=True))


def interval_cell(bounds: Sequence[float | None] | None) -> str:
    return ' to '.join(score_points(v, signed=True) for v in bounds) if bounds else 'unavailable'


def gain_split(row: JsonObject) -> str:
    if row.get('database_move_gain_pp') is None:
        return 'unavailable'
    return (
        'Move ' + score_points(row['database_move_gain_pp'], signed=True) + '<br>'
        'Prep ' + score_points(row['continuation_gain_pp'], signed=True)
    )


def population_text(report: JsonObject) -> str:
    filters = report['manifest']['filters']
    speeds = filters.get('speeds', 'configured speeds').replace(',', ', ')
    ratings = filters.get('ratings', '')
    bands = 'all ratings' if ratings == DEFAULT_FILTERS['ratings'] else f"rating groups {ratings or 'as configured'}"
    since, until = filters.get('since'), filters.get('until')
    dates = (
        'all available dates'
        if (since, until) == (DEFAULT_FILTERS['since'], DEFAULT_FILTERS['until'])
        else f"{since or 'start'} to {until or 'end'}"
    )
    return f"Lichess rated {speeds}; {bands}; {dates}."


def evidence_date(report: JsonObject) -> str:
    dates = sorted(
        {
            p['retrieved_at'][:10]
            for p in report['manifest'].get('evidence', {}).values()
            if p.get('retrieved_at', '')[:4].isdigit()
        }
    )
    return (
        (dates[0] if dates[0] == dates[-1] else f'{dates[0]} to {dates[-1]}')
        if dates
        else report['manifest'].get('created_at', '')[:10]
    )


def display_source(source: str | Path, result_path: str | Path) -> str:
    """Show the PGN relative to the report folder, so published reports carry no local absolute path."""
    try:
        return Path(os.path.relpath(source, report_directory(result_path))).as_posix()
    except ValueError:
        # Different Windows drives have no relative path.
        return Path(source).name


def opponent_rating(context: JsonObject | None) -> str:
    if not context or context.get('mean') is None:
        if context and context.get('reason') == 'no_preceding_opponent_move':
            return 'n/a (no preceding opponent move)'
        return 'unavailable'
    result = f"{context['mean']:,.0f}"
    if context['known_coverage'] < 0.9995:
        result += f" ({100 * context['known_coverage']:.1f}% rated)"
    return result


def rating_difference(context: JsonObject | None) -> str:
    if context and context.get('reason') == 'no_preceding_opponent_move':
        return 'n/a (no preceding opponent move)'
    if context and context.get('basis') == 'current opponent response rows' and 'difference_vs_parent' not in context:
        return 'n/a'
    if not context or context.get('difference_vs_parent') is None:
        return 'unavailable'
    result = f"{context['difference_vs_parent']:+,.0f}"
    notes = []
    if context.get('comparison_coverage', 1.0) < 0.9995:
        notes.append(f"{100 * context['comparison_coverage']:.1f}% compared")
    if context.get('parent_known_coverage', 1.0) < 0.9995:
        notes.append(f"parent {100 * context['parent_known_coverage']:.1f}% rated")
    return result + (' (' + '; '.join(notes) + ')' if notes else '')


def rating_cell(context: JsonObject | None) -> str:
    """Average opponent rating, with its difference from the parent position when there is one."""
    rating = opponent_rating(context)
    difference = rating_difference(context)
    if difference.startswith(('n/a', 'unavailable')):
        return rating
    value, _, notes = difference.partition(' (')
    return f'{rating}<br>{value} vs parent' + (f' ({notes}' if notes else '')


def gap_percentage(metrics: JsonObject | None, weighted: bool = False) -> str:
    metrics = metrics or {}
    prefix = 'weighted_' if weighted else ''
    value = metrics.get(prefix + 'equivalent_gap_reach')
    bounds = metrics.get(prefix + 'equivalent_gap_reach_bounds')
    return bounded(value, bounds) if value is not None or bounds is not None else 'unavailable'


def position_reach_label(scope: JsonObject) -> str:
    """Board reach combines every transposed arrival."""
    return 'Position reach' if scope.get('id', 'overall') == 'overall' else 'Position reach after chapter entry'


def move_reach_label(scope: JsonObject) -> str:
    """Move reach counts only arrivals at the parent that continue with this move."""
    return 'Move reach' if scope.get('id', 'overall') == 'overall' else 'Move reach after chapter entry'
