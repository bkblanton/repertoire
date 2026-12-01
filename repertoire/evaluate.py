"""DAG evaluation, first-entry weighting and probability conservation checks.

Traversals run over scoring nodes: positions, plus the repetition history nodes inside loops (graph.unroll).
Positions given as entries or stopping points match every node of that position.
"""

from collections.abc import Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .board_cache import children, position_of
from .graph import Graph, Policy, chapter_alternatives, policy_transitions, topology, unroll
from .model import REPETITION, Branch, Evidence, Model, ModelNode, Sampled, node_empirical, prepare_node
from .schema import ChapterScore, Position, ScoreSummary
from .schema import Posterior as PosteriorSummary
from .status import Status

if TYPE_CHECKING:
    from .uncertainty import Posterior

# Vector components: resolved contribution, unresolved mass, sparse contribution,
# sparse mass, leaf mass, deviation mass, other mass, prior-completed score.
KNOWN, UNKNOWN, SPARSE_KNOWN, SPARSE, LEAF, DEVIATION, OTHER, COMPLETED = range(8)

Weights = Mapping[Position, float]
Route = tuple[float, Position, tuple[str, ...]]  # (probability, root, moves)


def stopping_vector(
    branch: Branch, sampled_score: float | None, sparse_threshold: int, width: int | None = None
) -> np.ndarray:
    result = np.zeros(8 if width is None else (8, width))
    unresolved = branch.fixed_score is None and not sum(branch.counts)
    sparse = branch.fixed_score is None and sum(branch.counts) < sparse_threshold
    s = 0.5 if sampled_score is None else sampled_score
    result[COMPLETED] = s
    result[UNKNOWN] = float(unresolved)
    result[KNOWN] = 0 if unresolved else s
    result[SPARSE] = float(sparse)
    result[SPARSE_KNOWN] = 0 if unresolved or not sparse else s
    # Unresolved replaces the event's resolved category, keeping all masses disjoint.
    if not unresolved:
        category = LEAF if branch.kind == "theory_leaf" else DEVIATION if branch.kind == "deviation" else OTHER
        result[category] = 1
    return result


def fold(
    model: Model,
    order: list[Position],
    sampled: Sampled,
    stop_value: Callable,
    combine: Callable,
    values: dict | None = None,
) -> dict:
    """Values from the leaves up, in `order` (children first).

    Each position's value is `combine(position, parts)`, where `parts` holds (branch, probability, value) for every
    branch with nonzero probability: the target's value, or `stop_value(branch, sampled_score)` where play stops.
    Positions already in `values` are kept, so a lazily compiled order can be extended without recomputing.
    """
    values = {} if values is None else values
    for k in order:
        if k in values:
            continue
        parts = []
        for b, (p, s) in zip(model[k].branches, sampled[k]):
            if (type(p) is float or type(p) is int) and not p:
                continue
            if not (type(p) is float or type(p) is int) and np.ndim(p) == 0 and p == 0:
                continue
            parts.append((b, p, values[b.target] if b.target is not None else stop_value(b, s)))
        values[k] = combine(k, parts)
    return values


def backward(
    model: Model, order: list[Position], sampled: Sampled, sparse_threshold: int, width: int | None = None
) -> dict[Position, np.ndarray]:
    """Each position's component vector. With `width`, every probability and score is an array of that many
    simulated draws and each vector has one column per draw; the tests use this to check the calculated uncertainty."""
    if width is None:
        values: dict[Position, np.ndarray] = {}
        for k in order:
            v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0
            for b, (p, s) in zip(model[k].branches, sampled[k]):
                if not p:
                    continue
                pf = float(p)
                if b.target is not None:
                    tv = values[b.target]
                    v0 += pf * float(tv[0])
                    v1 += pf * float(tv[1])
                    v2 += pf * float(tv[2])
                    v3 += pf * float(tv[3])
                    v4 += pf * float(tv[4])
                    v5 += pf * float(tv[5])
                    v6 += pf * float(tv[6])
                    v7 += pf * float(tv[7])
                else:
                    sf = 0.5 if s is None else float(s)
                    v7 += pf * sf
                    if b.fixed_score is None:
                        c = b.counts
                        n = c[0] + c[1] + c[2]
                        if not n:
                            v1 += pf
                            if sparse_threshold > 0:
                                v3 += pf
                        else:
                            v0 += pf * sf
                            if n < sparse_threshold:
                                v3 += pf
                                v2 += pf * sf
                            if b.kind == "theory_leaf":
                                v4 += pf
                            elif b.kind == "deviation":
                                v5 += pf
                            else:
                                v6 += pf
                    else:
                        v0 += pf * sf
                        if b.kind == "theory_leaf":
                            v4 += pf
                        elif b.kind == "deviation":
                            v5 += pf
                        else:
                            v6 += pf
            if abs(v1 + v4 + v5 + v6 - 1.0) > 1e-9:
                raise AssertionError(f"Probability conservation failed at {k}")
            values[k] = np.array([v0, v1, v2, v3, v4, v5, v6, v7], dtype=float)
        return values

    def combine(k: Position, parts: list[tuple[Branch, float | np.ndarray, np.ndarray]]) -> np.ndarray:
        v = np.zeros((8, width))
        for _, p, value in parts:
            v += p * value
        if not np.allclose(v[UNKNOWN] + v[LEAF] + v[DEVIATION] + v[OTHER], 1, atol=1e-9):
            raise AssertionError(f"Probability conservation failed at {k}")
        return v

    return fold(model, order, sampled, lambda b, s: stopping_vector(b, s, sparse_threshold, width), combine)


def select_alternatives(
    graph: Graph,
    color: bool,
    policy: Policy,
    evidence: Evidence,
    roots: Collection[Position],
    sparse_threshold: int,
    fixed: Mapping[Position, str] | None = None,
) -> dict[Position, dict]:
    """Where chapters compete, play the alternative with the highest repertoire score.

    Boards are decided children first (backward induction), so each alternative is scored with the best choices
    below it, and together the choices maximize the score from every root at once. Unresolved evidence counts as
    the prior-completed score when comparing. Exact ties keep the earlier chapter's move. `fixed` settles boards
    in advance, as a comparison does at its decision points.

    Returns {position: {'selected': move, 'scores': {move: component vector}}} for every reachable contested board.
    Your moves stay one per position: inside a repetition loop, a board is decided at its first occurrence
    when games reach that, and otherwise at the occurrence nearest the roots.
    """
    fixed = fixed or {}
    options = {k: moves for k, moves in chapter_alternatives(graph, color, policy).items() if k not in fixed}
    if not options:
        return {}
    transitions = policy_transitions(graph, color, dict(policy, **fixed))
    for k, moves in options.items():
        transitions[k] = {m: (graph.nodes[k].edges[m], None) for m in moves}
    transitions = unroll(transitions)
    repetition = stopping_vector(Branch(kind='repetition', fixed_score=REPETITION), REPETITION, sparse_threshold)
    values: dict[Position, np.ndarray] = {}
    result: dict[Position, dict[str, Any]] = {}
    for k in topology(transitions, list(roots)):
        selected = transitions[k]
        position = position_of(k)
        if position in options:
            scores = {m: values[target] if target is not None else repetition for m, (target, _) in selected.items()}
            # max() keeps the first of equal scores, which is the earlier chapter's move.
            best = max(options[position], key=lambda m: scores[m][COMPLETED])
            if k == position or result.get(position, {}).get('node') != position:
                result[position] = dict(selected=best, scores=scores, node=k)
            selected = {best: (selected[best][0], 1.0)}
        node = prepare_node(k, selected, color, evidence)
        value = np.zeros(8)
        for b, (p, s) in zip(node.branches, node_empirical(node, color)):
            if p:
                value += p * (values[b.target] if b.target is not None else stopping_vector(b, s, sparse_threshold))
        values[k] = value
    for choice in result.values():
        del choice['node']
    return result


Split = dict[tuple[str, Position, str | None], tuple[float, float]]  # (kind, node, reply) -> (probability, score)


def reached(model: Model, order: list[Position], sampled: Sampled, start: Position) -> set[Position]:
    """Nodes games reach from `start` with positive probability; `order` must include everything it reaches."""
    result = {start}
    for k in reversed(order):
        if k in result:
            result.update(b.target for b, (p, _) in zip(model[k].branches, sampled[k]) if p and b.target is not None)
    return result


def move_order_split(
    model: Model,
    order: list[Position],
    sampled: Sampled,
    values: Mapping[Position, np.ndarray],
    start: Position,
    shared: Collection[Position],
) -> Split:
    """Where games from `start` go until their line meets one of the `shared` nodes.

    Keys are ('meet', node, None) for the first shared node on a route, ('only', node, None) for a node from
    which no route meets a shared one (scored as a whole), and ('stop', node, reply) where play stops before
    either; reply is None for stops without a move. `start` itself is always expanded, so a move whose lines
    never meet is still split by the replies to it. Probabilities sum to one, and probability times score sums
    to the prior-completed value at `start`.
    """
    meets: dict[Position, bool] = {}
    for k in order:
        meets[k] = k in shared or any(
            meets[b.target] for b, (p, _) in zip(model[k].branches, sampled[k]) if p and b.target is not None
        )
    mass = {start: 1.0}
    result: Split = {}
    for k in reversed(order):
        m = mass.get(k, 0.0)
        if not m:
            continue
        if k != start and (k in shared or not meets[k]):
            result[('meet' if k in shared else 'only', k, None)] = (m, float(values[k][COMPLETED]))
            continue
        for b, (p, s) in zip(model[k].branches, sampled[k]):
            if not p:
                continue
            if b.target is not None:
                mass[b.target] = mass.get(b.target, 0.0) + m * p
            else:
                previous = result.get(('stop', k, b.move), (0.0, 0.0))[0]
                result[('stop', k, b.move)] = (previous + m * p, 0.5 if s is None else float(s))
    return result


def can_enter(model: Model, order: list[Position], entries: Collection[Position]) -> dict[Position, bool]:
    """Whether each position can still reach one of `entries`, including through unresolved replies."""
    result: dict[Position, bool] = {}
    for k in order:
        targets = [b.target for b in model[k].branches if b.target is not None] + model[k].potential_targets
        result[k] = position_of(k) in entries or any(result[t] for t in targets)
    return result


def forward(
    model: Model,
    order: list[Position],
    sampled: Sampled,
    roots: Weights,
    stop_at: Collection[Position] = (),
    entering: dict[Position, bool] | None = None,
) -> tuple[dict[tuple[Position, int], float], dict[Position, float]]:
    """Propagate probability from the roots, stopping at `stop_at`.

    With `entering` (from can_enter), positions that cannot reach an entry are not expanded: their
    mass is absorbed whole and their individual stops are omitted. Entry masses are unchanged.
    Probabilities may be arrays of simulated draws; masses then become arrays of the same length.
    """
    mass = dict.fromkeys(order, 0.0)
    for k, weight in roots.items():
        mass[k] += weight
    stops, entries = {}, {}
    absorbed = 0.0
    for k in reversed(order):
        if position_of(k) in stop_at:
            entries[k] = mass[k]
            continue
        if entering is not None and not entering[k]:
            absorbed += mass[k]
            continue
        for j, (b, (p, _)) in enumerate(zip(model[k].branches, sampled[k])):
            flow = mass[k] * p
            if b.target is not None:
                mass[b.target] += flow
            else:
                stops[(k, j)] = flow
    total = sum(stops.values(), 0.0) + sum(entries.values(), 0.0) + absorbed
    if not np.allclose(total, 1, atol=1e-9):
        raise AssertionError("Forward stopping mass does not sum to one")
    return stops, entries


def reaches(
    model: Model, order: list[Position], sampled: Sampled, roots: Weights, stop_at: Collection[Position] = ()
) -> dict[Position, float]:
    """Incoming probability at each position over every route from the roots; transpositions add up.

    Flow is not expanded past `stop_at`, so each of those positions holds its first-entry probability.
    """
    stop_at = set(stop_at)
    mass = dict.fromkeys(order, 0.0)
    for k, weight in roots.items():
        if weight:
            mass[k] += weight
    left = 0.0
    if stop_at:
        for k in reversed(order):
            m = mass[k]
            if type(m) is float and not m:
                continue
            if position_of(k) in stop_at:
                left += m
                continue
            for b, (p, _) in zip(model[k].branches, sampled[k]):
                if b.target is None:
                    left += m * p
                else:
                    mass[b.target] += m * p
    else:
        for k in reversed(order):
            m = mass[k]
            if type(m) is float and not m:
                continue
            for b, (p, _) in zip(model[k].branches, sampled[k]):
                if b.target is None:
                    left += m * p
                else:
                    mass[b.target] += m * p
    if not np.allclose(left, sum(roots.values()), atol=1e-9):
        raise AssertionError("Forward reach does not conserve probability")
    return mass


def own_turn(node: ModelNode) -> bool:
    """Whether you are to move at a node: with a prepared move, or at a theory leaf; finished games are neither."""
    first = node.branches[0] if node.branches else None
    return node.mode == "own" or (
        node.mode == "stop" and first is not None and first.kind == "theory_leaf" and first.fixed_score is None
    )


def coverage(
    model: Model,
    order: list[Position],
    sampled: Sampled,
    roots: Weights,
    threshold: float,
    keep: Collection[Position] = (),
) -> tuple[dict[Position, float], set[Position], set[Position]]:
    """Reach under a coverage goal: games continue only through positions that come up often enough.

    Every node where you are to move, prepared or a theory leaf, is kept when the probability arriving at it through
    kept nodes is at least `threshold` (or its position is in `keep`), and cut otherwise; flow stops at cut nodes.
    Deciding parents first means every kept node is reached that often in the trimmed repertoire itself, so nothing
    kept relies on a cut route. Roots and finished games are never cut. Nodes reachable only through a missing reply
    table have unknown reach and are kept. Inside a repetition loop a position is kept or cut as a whole: kept if
    any occurrence is.

    Returns the probability arriving at each node, the cut nodes and the nodes of unknown reach.
    """
    forced: set[Position] = {position_of(k) for k in keep}
    while True:
        mass = dict.fromkeys(order, 0.0)
        for k, weight in roots.items():
            mass[k] += weight
        cut: set[Position] = set()
        unknown: set[Position] = set()
        for k in reversed(order):
            node = model[k]
            if (
                own_turn(node)
                and k not in roots
                and k not in unknown
                and position_of(k) not in forced
                and mass[k] < threshold
            ):
                cut.add(k)
                continue
            for b, (p, _) in zip(node.branches, sampled[k]):
                if b.target is not None:
                    mass[b.target] += mass[k] * p
            if k in unknown:
                unknown.update(b.target for b in node.branches if b.target is not None)
            if k in unknown or (node.branches[0].kind == "unresolved_distribution" and mass[k] > 0):
                unknown.update(node.potential_targets)
        # Only occurrences games arrive at keep a position.
        kept = {position_of(k) for k in order if k not in cut and mass[k] > 0}
        mixed = {position_of(k) for k in cut} & kept - forced
        if not mixed:
            return mass, cut, unknown
        forced |= mixed


def by_position(values: Mapping[Position, float]) -> dict[Position, float]:
    """Per-node amounts added up per position, such as the reach of every occurrence inside a repetition loop."""
    result: dict[Position, float] = {}
    for k, value in values.items():
        position = position_of(k)
        result[position] = result[position] + value if position in result else value
    return result


def entry_states(model: Model, order: list[Position], sampled: Sampled, roots: Weights, starts: Weights) -> Weights:
    """`starts`, positions games first enter with these weights, spread over the nodes they arrive at from `roots`.

    Inside a repetition loop a position's value depends on which loop positions the game has already
    passed, so it is evaluated in the history nodes games actually reach it in, in proportion to their
    first-arrival probability. Elsewhere, or where no root reaches it, a start is the position itself.
    `order` must include everything the roots reach.
    """
    loop_positions = {position_of(k) for k in order if '#' in k}
    if not loop_positions or loop_positions.isdisjoint(starts):
        return starts
    mass = reaches(model, order, sampled, roots, stop_at=starts)
    arrivals: dict[Position, list[Position]] = {}
    for k in order:
        if mass[k] > 0 and position_of(k) in starts:
            arrivals.setdefault(position_of(k), []).append(k)
    result: dict[Position, float] = {}
    for k, weight in starts.items():
        nodes = arrivals.get(k, [])
        if nodes in ([], [k]):
            result[k] = weight
            continue
        total = sum(mass[n] for n in nodes)
        for n in nodes:
            result[n] = weight * mass[n] / total
    return result


def dominators(
    model: Model, order: list[Position], sampled: Sampled, roots: Weights
) -> dict[Position, Position | None]:
    """The immediate dominator of each position games reach: the last position every route from the roots passes
    through before it, or None where routes from different roots, or a root itself, lead there.

    Dropping the move at a position with one move removes exactly the positions it dominates from preparation.
    """
    parents: dict[Position, list[Position | None]] = {k: [None] for k, w in roots.items() if w}
    for k in reversed(order):
        if k not in parents:
            continue
        for b, (p, _) in zip(model[k].branches, sampled[k]):
            if b.target is not None and p > 0:
                parents.setdefault(b.target, []).append(k)
    idom: dict[Position, Position | None] = {}
    depth: dict[Position | None, int] = {None: 0}

    def meet(a: Position | None, b: Position | None) -> Position | None:
        while a != b:
            if depth[a] < depth[b]:
                a, b = b, a
            a = idom[cast(Position, a)]
        return a

    for k in reversed(order):
        if k not in parents:
            continue
        common = parents[k][0]
        for parent in parents[k][1:]:
            common = meet(common, parent)
        idom[k] = common
        depth[k] = depth[common] + 1
    return idom


def better_route(a: Route, b: Route) -> bool:
    """Whether route `a` beats `b`: more likely, with exact ties going to the earlier root and then earlier moves."""
    return a[0] > b[0] or (a[0] == b[0] and a[1:] < b[1:])


def best_routes(
    model: Model,
    order: list[Position],
    sampled: Sampled,
    roots: Weights,
    stop_at: Collection[Position] = (),
    replies: bool = False,
) -> dict[Position, Route]:
    """The most likely single route to each position, as (probability, root, moves).

    Probabilities always use all routes (see `reaches`); this route only labels a position. Routes are not
    extended past `stop_at`. With `replies`, the boards after unprepared opponent replies get routes too.
    """
    stop_at = set(stop_at)
    best: dict[Position, Route] = {k: (w, k, ()) for k, w in roots.items() if w > 0}
    for k in reversed(order):
        if k not in best or (stop_at and position_of(k) in stop_at):
            continue
        probability, root, moves = best[k]
        reply_children: dict[str, Position] | None = None
        for b, (p, _) in zip(model[k].branches, sampled[k]):
            if p <= 0:
                continue
            if b.target is not None:
                target = b.target
            elif replies and b.kind == "deviation":
                if reply_children is None:
                    reply_children = children(position_of(k))
                target = reply_children[cast(str, b.move)]
            else:
                continue
            candidate = probability * p, root, (*moves, cast(str, b.move))
            if target not in best or better_route(candidate, best[target]):
                best[target] = candidate
    return best


def summarize(r: np.ndarray, posterior: PosteriorSummary) -> ScoreSummary:
    """Empirical score fields from the raw component vector `r`, plus the posterior block from uncertainty.py."""
    u = float(r[UNKNOWN])
    return {
        "raw_empirical_score": float(r[KNOWN]) if u == 0 else None,
        "resolved_contribution": float(r[KNOWN]),
        "unresolved_mass": u,
        "conditional_bounds": [float(r[KNOWN]), float(r[KNOWN] + u)],
        "sparse_mass": float(r[SPARSE]),
        "sparse_sensitivity": [float(r[KNOWN] - r[SPARSE_KNOWN]), float(r[KNOWN] - r[SPARSE_KNOWN] + r[SPARSE])],
        "masses": {
            "theory_leaf": float(r[LEAF]),
            "deviation": float(r[DEVIATION]),
            "other_stop": float(r[OTHER]),
            "unresolved": u,
        },
        "posterior": posterior,
    }


def chapter_score(
    model: Model,
    order: list[Position],
    raw_sample: Sampled,
    values: dict[Position, np.ndarray],
    root_weights: Weights,
    entries: Collection[Position],
    posterior: "Posterior",
) -> ChapterScore:
    """Score conditional on first entry, with `posterior` an uncertainty.Posterior for the same model."""
    # Only positions that can still reach the chapter matter for its entry weights.
    entering = can_enter(model, order, entries)
    raw_stops, raw_entries = forward(model, order, raw_sample, root_weights, stop_at=entries, entering=entering)
    raw_reach = sum(raw_entries.values(), 0.0)
    r = sum((raw_entries[k] * values[k] for k in raw_entries), np.zeros(8))
    weights = {k: float(v / raw_reach) if raw_reach else None for k, v in by_position(raw_entries).items()}
    unresolved_entry_mass = sum(
        float(flow)
        for (k, j), flow in raw_stops.items()
        if model[k].branches[j].kind == "unresolved_distribution" and entering[k]
    )
    if unresolved_entry_mass > 0 and len(entries) > 1:
        return {
            "status": Status.UNRESOLVED_ENTRY_WEIGHTS,
            "entry_probability": None,
            "entry_probability_bounds": [float(raw_reach), float(raw_reach) + unresolved_entry_mass],
            "conditional_score_bounds": [
                min(values[k][KNOWN] for k in entries),
                max(values[k][KNOWN] + values[k][UNKNOWN] for k in entries),
            ],
        }
    chapter = posterior.chapter(root_weights, entries)
    summary: ChapterScore
    if raw_reach <= 0:
        if len(entries) == 1:
            k = next(iter(entries))
            summary = cast(ChapterScore, summarize(values[k], posterior.mixture({k: 1.0})))
            summary["conditional_basis"] = "single entry position, even though root reach is zero"
        else:
            summary = {"status": Status.UNREACHABLE_MULTIPLE_ENTRIES}
    else:
        if chapter['summary'] is None:
            raise ValueError("Posterior first-entry weights are zero; use a stronger prior or explicit entries")
        summary = cast(ChapterScore, summarize(r / raw_reach, chapter['summary']))
    summary["entry_probability"] = float(raw_reach)
    summary["posterior_entry_probability_mean"] = chapter['entry_probability']
    summary["first_entry_weights"] = weights
    if unresolved_entry_mass > 0:
        summary["entry_probability"] = None
        summary["posterior_entry_probability_mean"] = None
        summary["entry_probability_bounds"] = [float(raw_reach), float(raw_reach) + unresolved_entry_mass]
    return summary
