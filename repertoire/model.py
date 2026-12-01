"""Evidence preparation, independent of network access."""

from dataclasses import dataclass, field
from typing import cast

from .board_cache import owner_outcome, position_of, sorted_children, turn
from .explorer import counts, validate
from .graph import Graph
from .schema import Position
from .session import current_session


@dataclass(slots=True)
class Branch:
    move: str | None = None
    target: str | None = None
    counts: list[int] = field(default_factory=lambda: [0, 0, 0])
    kind: str | None = None
    fixed_score: float | None = None
    weight: float | None = None


@dataclass(slots=True)
class ModelNode:
    mode: str
    branches: list[Branch]
    sample: int = 0
    potential_targets: list[str] = field(default_factory=list)


# Colors are booleans as in python-chess: True is White. A sampled branch is (probability, score); in the
# simulation tests both may be arrays of draws.
Sample = tuple[float, float | None]
Model = dict[Position, ModelNode]
Sampled = dict[Position, list[Sample]]
Evidence = dict[Position, dict]
# move -> (target, policy weight; None at opponent turns); a target of None is a draw by repetition (graph.unroll).
Selected = dict[str, tuple[Position | None, float | None]]
REPETITION = 0.5  # the score of a draw by threefold repetition, for either side


class MissingEvidence(ValueError):
    """A position the model needs has no cached table; distinct from a table with zero games."""


def prepare_node(k: Position, selected: Selected, color: bool, evidence: Evidence) -> ModelNode:
    """The model node for one position (or repetition history node), from its selected transitions and table."""
    position = position_of(k)
    result = owner_outcome(position, color)
    if result is not None:
        return ModelNode("stop", [Branch(kind="theory_leaf" if not selected else "other_stop", fixed_score=result)])
    if selected and turn(position) == color:
        return ModelNode(
            "own",
            [
                Branch(move=m, target=t, weight=w)
                if t is not None
                else Branch(move=m, weight=w, kind="repetition", fixed_score=REPETITION)
                for m, (t, w) in selected.items()
            ],
        )
    if position not in evidence:
        raise MissingEvidence(position)
    data = evidence[position]
    session = current_session()
    if turn(position) == color:
        if session is not None:
            residual = session.residuals.get((id(data), position))
            if residual is None:
                validate(data, position)
        else:
            validate(data, position)
        data_counts = counts(data)
        return ModelNode("stop", [Branch(counts=data_counts, kind="theory_leaf")], sum(data_counts))
    table_key = (id(data), position)
    parsed = session.parsed_tables.get(table_key) if session is not None else None
    if parsed is not None:
        total, rows, residual = parsed
    else:
        residual = session.residuals.get(table_key) if session is not None else None
        if residual is None:
            residual = validate(data, position)
        total = sum(counts(data))
        rows = {r["uci"]: counts(r) for r in data["moves"]}
        if session is not None and table_key in session.residuals:
            session.parsed_tables[table_key] = (total, rows, residual)
    if not total:
        return ModelNode(
            "stop",
            [Branch(kind="unresolved_distribution")],
            0,
            [target for target, _ in selected.values() if target is not None],
        )
    branches = []
    zero_counts = [0, 0, 0]
    for uci, child_pos in sorted_children(position):
        entry = selected.get(uci)
        if entry is not None:
            target = entry[0]
            if target is None:
                branches.append(
                    Branch(
                        move=uci,
                        target=None,
                        counts=rows.get(uci, zero_counts),
                        kind="repetition",
                        fixed_score=REPETITION,
                    )
                )
            else:
                branches.append(
                    Branch(
                        move=uci,
                        target=target,
                        counts=rows.get(uci, zero_counts),
                        kind=None,
                        fixed_score=None,
                    )
                )
        else:
            branches.append(
                Branch(
                    move=uci,
                    target=None,
                    counts=rows.get(uci, zero_counts),
                    kind="deviation",
                    fixed_score=owner_outcome(child_pos, color),
                )
            )
    if residual[0] or residual[1] or residual[2]:
        branches.append(Branch(counts=residual, kind="no_recorded_continuation"))
    return ModelNode("opponent", branches, total)


def prepare(
    graph: Graph, transitions: dict[Position, Selected], order: list[Position], color: bool, evidence: Evidence
) -> Model:
    return {k: prepare_node(k, transitions[k], color, evidence) for k in order}


def arrival_moves(graph: Graph, color: bool, evidence: Evidence) -> dict[Position, list[tuple[Position, str]]]:
    """The recorded opponent moves leading to each own-turn position, as (parent, move), from cached parents."""
    result: dict[Position, list[tuple[Position, str]]] = {}
    for k, node in graph.nodes.items():
        if turn(k) != color and k in evidence:
            for move, target in node.edges.items():
                result.setdefault(target, []).append((k, move))
    return result


def move_counts(data: dict, move: str) -> list[int]:
    return next((counts(r) for r in data["moves"] if r["uci"] == move), [0, 0, 0])


def arrival_counts(graph: Graph, color: bool, evidence: Evidence) -> dict[Position, list[int]]:
    """Games reaching each own-turn position through a recorded opponent move: the sum of those moves' rows in
    the cached parent tables. Tables where you are to move and have a prepared move are never fetched."""
    result: dict[Position, list[int]] = {}
    for k, origins in arrival_moves(graph, color, evidence).items():
        rows = [move_counts(evidence[parent], move) for parent, move in origins]
        result[k] = [sum(column) for column in zip(*rows)]
    return result


def position_counts(arrivals: dict[Position, list[int]], evidence: Evidence, k: Position) -> list[int] | None:
    """Database games at an own-turn position with a prepared move: the opponent move rows that lead to it, or
    its own table where nothing leads to it (the starting position)."""
    if k in arrivals:
        return arrivals[k]
    return counts(evidence[k]) if k in evidence else None


def score(count: list[int], color: bool) -> float | None:
    total = sum(count)
    return ((count[0] if color else count[2]) + 0.5 * count[1]) / total if total else None


def node_empirical(n: ModelNode, color: bool) -> list[Sample]:
    """Each branch's observed probability and score, in the (probability, score) format of evaluate."""
    return [
        (
            cast(float, b.weight) if n.mode == "own" else sum(b.counts) / n.sample if n.mode == "opponent" else 1.0,
            b.fixed_score if b.fixed_score is not None else score(b.counts, color),
        )
        for b in n.branches
    ]


def empirical(model: Model, color: bool) -> Sampled:
    return {k: node_empirical(n, color) for k, n in model.items()}
