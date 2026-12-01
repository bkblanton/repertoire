"""Recursive repertoire WDL and normalized outcome variance, using saved evidence."""

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from .evaluate import Weights, fold
from .model import Branch
from .schema import JsonObject, Position

if TYPE_CHECKING:
    from .preparation import Evaluator

FIELDS = ('win_probability', 'draw_probability', 'loss_probability', 'unresolved_probability')


def sharpness(win: float, draw: float, loss: float) -> float:
    """Variance of a 1 / 0.5 / 0 game score, scaled to its maximum of 100."""
    if (
        not (math.isfinite(win) and 0.0 <= win <= 1.0)
        or not (math.isfinite(draw) and 0.0 <= draw <= 1.0)
        or not (math.isfinite(loss) and 0.0 <= loss <= 1.0)
        or abs(win + draw + loss - 1.0) > 1e-9
    ):
        raise ValueError('Sharpness requires a complete normalized WDL distribution')
    # Equivalent to 400 * (win + draw / 4 - (win + draw / 2) ** 2),
    # but avoids cancellation near certain outcomes.
    return min(100.0, 100.0 * (4.0 * win * loss + draw * (win + loss)))


def sharpness_bounds(win: float, draw: float, loss: float, unresolved: float) -> list[float]:
    """Bounds on normalized outcome variance (0-100) when unresolved games may end as wins, draws or losses."""
    total = win + draw + loss + unresolved
    if any(not math.isfinite(p) or p < -1e-12 for p in (win, draw, loss, unresolved)) or not math.isclose(
        total, 1.0, abs_tol=1e-9
    ):
        raise ValueError('Sharpness bounds require a normalized WDL + unresolved distribution')
    win, draw, loss, unresolved = (max(0.0, p) / total for p in (win, draw, loss, unresolved))
    if unresolved <= 0:
        value = sharpness(win, draw, loss)
        return [value, value]
    # Outcome variance is concave in the unresolved (win, draw, loss) split, so its minimum lies at one of
    # the three pure-outcome vertices and its maximum puts unresolved games on wins and losses.
    low = min(
        sharpness(min(1.0, win + unresolved), draw, loss),
        sharpness(win, min(1.0, draw + unresolved), loss),
        sharpness(win, draw, min(1.0, loss + unresolved)),
    )
    wins = min(max(0.5 - (win + draw / 2), 0.0), unresolved)
    high = sharpness(min(1.0, win + wins), draw, max(0.0, loss + unresolved - wins))
    return [low, high]


def stopping_wdl(counts: Sequence[int], color: bool, fixed: float | None = None) -> np.ndarray:
    """Owner-relative WDL; absent observations retain unresolved probability."""
    if fixed is not None:
        if fixed not in (0.0, 0.5, 1.0):
            raise ValueError('A terminal result must be a loss, draw or win')
        return np.array([float(fixed == 1), float(fixed == 0.5), float(fixed == 0), 0.0])
    total = sum(counts)
    if not total:
        return np.array([0.0, 0.0, 0.0, 1.0])
    owner_counts = counts if color else counts[::-1]
    return np.array([*(n / total for n in owner_counts), 0.0])


def summarize(distribution: Iterable[float]) -> JsonObject:
    raw = tuple(distribution)
    if len(raw) != 4:
        raise AssertionError('Recursive WDL probability conservation failed')
    w = float(raw[0])
    d = float(raw[1])
    lo = float(raw[2])
    u = float(raw[3])
    total = w + d + lo + u
    if (
        not (math.isfinite(w) and 0.0 <= w <= 1.0 + 1e-9)
        or not (math.isfinite(d) and 0.0 <= d <= 1.0 + 1e-9)
        or not (math.isfinite(lo) and 0.0 <= lo <= 1.0 + 1e-9)
        or not (math.isfinite(u) and 0.0 <= u <= 1.0 + 1e-9)
        or abs(total - 1.0) > 1e-9
    ):
        raise AssertionError('Recursive WDL probability conservation failed')
    # Correct only floating-point accumulation error, including unresolved mass.
    inv = 1.0 / total
    win, draw, loss, unresolved = w * inv, d * inv, lo * inv, u * inv
    result: JsonObject = {
        'win_probability': win,
        'draw_probability': draw,
        'loss_probability': loss,
        'unresolved_probability': unresolved,
        'resolved_score': win + draw * 0.5,
        'sharpness': min(100.0, 100.0 * (4.0 * win * loss + draw * (win + loss))) if unresolved == 0.0 else None,
    }
    if unresolved > 0.0:
        result['sharpness_bounds'] = sharpness_bounds(win, draw, loss, unresolved)
    return result


def recursive_wdl(
    evaluator: 'Evaluator', values: dict[Position, np.ndarray] | None = None
) -> dict[Position, np.ndarray]:
    """Win, draw, loss and unresolved probabilities for every compiled position, over the scorer's model.

    Pass the previous result as `values` to extend it after the evaluator compiles more positions.
    """

    def combine(position: Position, parts: list[tuple[Branch, float, np.ndarray]]) -> np.ndarray:
        value = np.zeros(4)
        for _, probability, child in parts:
            value += probability * child
        expected = evaluator.values[position]
        if (
            not np.isclose(value.sum(), 1.0, atol=1e-9)
            or not math.isclose(value[0] + value[1] / 2, expected[0], abs_tol=1e-10)
            or not math.isclose(value[3], expected[1], abs_tol=1e-10)
        ):
            raise AssertionError('Recursive WDL did not reproduce repertoire score and unresolved mass')
        return value

    return fold(
        evaluator.model,
        list(evaluator.values),
        evaluator.sampled,
        lambda b, _: stopping_wdl(b.counts, evaluator.color, b.fixed_score),
        combine,
        values,
    )


def scope_outcomes(
    evaluator: 'Evaluator', starts: Weights, values: dict[Position, np.ndarray] | None = None
) -> JsonObject:
    evaluator.evaluate(starts)
    if values is None:
        values = recursive_wdl(evaluator)
    starts = evaluator.entry_nodes(starts)
    return summarize(sum((weight * values[node] for node, weight in starts.items() if weight), np.zeros(4)))
