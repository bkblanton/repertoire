"""Move budgets: keep the highest-value memorized moves for a target budget, leaving low-value lines to the database.

Starting from the full repertoire, greedy dominator-subtree pruning repeatedly cuts the removable own-turn position
(together with every own-turn position it dominates) that minimizes expected posterior score loss per memorized move.
The opponent's move into a cut position becomes an unprepared reply, scored with its row in the parent table like any
other, so the trimmed repertoire needs no new tables and reproduces the exact score change as the sum of cut costs.

The stage also writes the trimmed repertoire at your move budget as a PGN made from your own export, keeping its
chapters, comments and annotations. Your studies, the export and every other analysis keep the full repertoire.
"""

import argparse
import io
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import chess
import chess.pgn
import numpy as np

from . import evals as evals_store
from .board_cache import canonical, children, fen_number, position_of, route_line, san, turn
from .chapter_order import (
    DEFAULT_ORDER,
    apply_order,
    configured_order,
    order_chapters,
    order_from_config,
)
from .chapter_order import (
    MODES as ORDER_MODES,
)
from .context import DEFAULT_CACHE, AnalysisContext, write_companion
from .engine import (
    MOVE_EVAL_NAGS,
    database_move_gain,
    move_evaluation_nag,
    needs_child_evals,
)
from .evals import Evaluation, Store
from .evaluate import (
    COMPLETED,
    KNOWN,
    UNKNOWN,
    Weights,
    backward,
    best_routes,
    by_position,
    reaches,
    stopping_vector,
    summarize,
    trimmed_reach,
)
from .graph import Graph, Transitions, chapter_ids, parse_games, read_games, resolve, topology
from .layout import report_directory
from .model import Model, Sampled, arrival_counts, empirical, prepare
from .schema import JsonObject, Position
from .score import (
    CONFIG,
    KEEP_KEY,
    MOVE_BUDGET_KEY,
    TRIMMED_PGN_NOTATIONS_KEY,
    entry_positions,
    load_config,
)
from .uncertainty import Gradient, Posterior, difference_interval, paired_variance

CONFIG_KEY = MOVE_BUDGET_KEY
KEEP_CONFIG_KEY = KEEP_KEY
NOTATIONS_KEY = TRIMMED_PGN_NOTATIONS_KEY
DEFAULT_BUDGET = 250
# The levels every report compares, as maximum memorized moves; levels >= total moves are omitted except your own.
BUDGETS = (100, 150, 200, 250, 300, 400, 500, 600)
TRIMMED_DIRECTORY = 'trimmed'


def budget_from_config(config: Mapping[str, object]) -> int:
    """The move budget of a configuration, defaulting to 250 moves."""
    for legacy in ('coverage_goal', 'critical_coverage'):
        if legacy in config:
            raise ValueError(f'{legacy} is no longer supported; use {CONFIG_KEY} (maximum memorized moves) instead')
    value = config.get(CONFIG_KEY, DEFAULT_BUDGET)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{CONFIG_KEY} must be a whole number of moves, at least 1: {value!r}')
    return value


def keep_from_config(config: Mapping[str, object], graph: Graph) -> list[Position]:
    """Pinned positions from `keep` in configuration, each a canonical FEN or a `{'path': ...}` object."""
    raw = config.get(KEEP_CONFIG_KEY, [])
    if not isinstance(raw, list):
        raise ValueError(f'{KEEP_CONFIG_KEY} must be a list of FEN strings or path objects: {raw!r}')
    for item in raw:
        valid = isinstance(item, str) or (
            isinstance(item, Mapping)
            and isinstance(item.get('path'), list)
            and all(isinstance(m, str) for m in item['path'])
        )
        if not valid:
            raise ValueError(f'Invalid {KEEP_CONFIG_KEY} entry: {item!r}')
    return entry_positions(raw, graph, label='Kept position')


def notations_from_config(config: Mapping[str, object]) -> bool:
    """Whether trimmed PGN output automatically applies engine move-evaluation NAGs (!, !?, ?!, ?, ??)."""
    value = config.get(NOTATIONS_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f'{NOTATIONS_KEY} must be a boolean: {value!r}')
    return value


def pgn_name(color: str, budget: int) -> str:
    return f'{color}-{budget}-moves.pgn'


def pgn_path(score_path: str | Path, color: str, budget: int) -> Path:
    """Where the trimmed PGN goes: beside the reports, in their trimmed folder."""
    return report_directory(score_path) / TRIMMED_DIRECTORY / pgn_name(color, budget)


def trim(transitions: Transitions, cut: Collection[Position]) -> Transitions:
    """The repertoire without the cut nodes: an opponent move into one becomes an unprepared reply."""
    return {
        k: {m: (t, w) for m, (t, w) in moves.items() if t not in cut}
        for k, moves in transitions.items()
        if k not in cut
    }


@dataclass
class Repertoire:
    """One policy's scored model, from the repertoire roots."""

    transitions: Transitions
    order: list[Position]
    model: Model
    raw: Sampled
    values: dict[Position, np.ndarray]
    posterior: Posterior

    @property
    def own(self) -> list[Position]:
        return [k for k in self.order if self.model[k].mode == 'own']


@dataclass
class Level:
    budget: int | None
    reach: dict[Position, float]
    cut: set[Position]
    unknown: set[Position]
    repertoire: Repertoire
    root: np.ndarray
    marginal_cost_pp: float | None
    # Per cut node: the change in its score vector, and the unresolved probability the cut removes (lost) or adds
    # through replies with no games (added).
    costs: dict[Position, np.ndarray]
    lost: dict[Position, float]
    added: dict[Position, float]

    def change(self) -> tuple[float | None, list[float]]:
        """The score change in points: exact when no unresolved evidence moves, otherwise its bounds."""
        known = -100 * float(sum((c[KNOWN] for c in self.costs.values()), 0.0))
        lost, added = 100 * sum(self.lost.values(), 0.0), 100 * sum(self.added.values(), 0.0)
        return (known if not lost and not added else None), [known - lost, known + added]


class Budget:
    """The full repertoire of a saved score and its value-pruned versions at each move budget."""

    def __init__(self, analysis: AnalysisContext, cache: str | Path) -> None:
        self.analysis = analysis
        self.graph, self.color, self.roots = analysis.graph, analysis.color, cast(Weights, analysis.roots)
        self.sparse, self.prior = analysis.sparse_threshold, analysis.manifest['prior']
        self.evidence = analysis.read_evidence(cache, list(analysis.manifest['evidence']), required=True)
        self.full = self.repertoire(resolve(self.graph, self.color, analysis.policy))
        root = self.root_vector(self.full)
        saved = analysis.saved['overall']
        if not np.allclose(
            root[[KNOWN, UNKNOWN]], [saved['resolved_contribution'], saved['unresolved_mass']], atol=1e-12, rtol=0
        ):
            raise AssertionError('Reconstructed model differs from saved scores')
        self.reach, self.unknown = trimmed_reach(self.full.model, self.full.order, self.full.raw, self.roots)
        # Your moves games reach: one per position, however many occurrences a repetition loop gives it.
        self.decisions = {position_of(k) for k in self.full.own if self.reach[k] > 0 or k in self.unknown}
        self.gradient = self.full.posterior.gradient(self.roots)
        self.chapter_starts: dict[str, Weights] = {
            s['id']: cast(Weights, s['starts']) for s in analysis.scopes() if s['chapter'] is not None
        }
        self.chapter_entry_probabilities: dict[str, float | None] = {
            c['id']: (c.get('score') or {}).get('entry_probability') for c in analysis.saved.get('chapters', [])
        }
        self._chapter_entries: list[Position] = list(
            dict.fromkeys(e for starts in self.chapter_starts.values() for e in starts)
        )
        self._full_eval: Repertoire | None = None
        self._full_chapter_gradients: dict[str, Gradient] = {}
        self._chapter_decisions: dict[str, set[Position]] = {
            c['id']: {p for p in self.decisions if c['id'] in self.graph.nodes[p].chapters} for c in self.graph.chapters
        }
        # Precomputed posterior branch table for fast greedy dominator-subtree pruning.
        self._post_branches: dict[Position, list[tuple[Position | None, float, float]]] = {}
        for k in self.full.order:
            blist: list[tuple[Position | None, float, float]] = []
            for b, (p, s) in zip(self.full.model[k].branches, self.full.posterior.sample[k]):
                if not p:
                    continue
                sk = float(b.fixed_score) if b.fixed_score is not None else (0.0 if s is None else float(s))
                blist.append((b.target, float(p), sk))
            self._post_branches[k] = blist

    def repertoire(self, transitions: Transitions) -> Repertoire:
        order = topology(transitions, list(self.roots))
        model = prepare(self.graph, transitions, order, self.color, self.evidence)
        raw = empirical(model, self.color)
        values = backward(model, order, raw, self.sparse)
        posterior = Posterior(model, order, self.color, self.prior, self.sparse)
        return Repertoire(transitions, order, model, raw, values, posterior)

    def root_vector(self, repertoire: Repertoire) -> np.ndarray:
        return cast(np.ndarray, sum(w * repertoire.values[k] for k, w in self.roots.items()))

    def _post_eval(self, cut_set: set[Position]) -> tuple[dict[Position, float], dict[Position, float]]:
        """Posterior expected value and posterior reach for every active node under `cut_set`."""
        vals: dict[Position, float] = {}
        for k in self.full.order:
            if k in cut_set:
                continue
            vals[k] = sum(
                pf * (vals[t] if (t is not None and t not in cut_set) else sk) for t, pf, sk in self._post_branches[k]
            )
        mass: dict[Position, float] = {}
        for r, w in self.roots.items():
            if w:
                mass[r] = mass.get(r, 0.0) + w
        for k in reversed(self.full.order):
            m = mass.get(k, 0.0)
            if not m or k in cut_set:
                continue
            for t, pf, _ in self._post_branches[k]:
                if t is not None and t not in cut_set:
                    mass[t] = mass.get(t, 0.0) + m * pf
        return vals, mass

    def _raw_reachable_parents(
        self, cut_set: set[Position]
    ) -> tuple[dict[Position, float], set[Position], dict[Position, list[Position | None]]]:
        """Active raw reach, unknown-reach nodes, and active parent lists (for dominators) under `cut_set`."""
        raw_reach, unknown = trimmed_reach(self.full.model, self.full.order, self.full.raw, self.roots, cut_set)
        parents: dict[Position, list[Position | None]] = {
            r: [None] for r, w in self.roots.items() if w and r not in cut_set
        }
        for k in reversed(self.full.order):
            if k in cut_set or (raw_reach[k] <= 0 and k not in unknown):
                continue
            node = self.full.model[k]
            for b, (p, _) in zip(node.branches, self.full.raw[k]):
                if b.target is not None and b.target not in cut_set and (p > 0 or k in unknown):
                    parents.setdefault(b.target, []).append(k)
            if k in unknown or (node.branches[0].kind == 'unresolved_distribution' and raw_reach[k] > 0):
                for t in node.potential_targets:
                    if t not in cut_set:
                        parents.setdefault(t, []).append(k)
        return raw_reach, unknown, parents

    def _active_dominators(self, parents: Mapping[Position, list[Position | None]]) -> dict[Position, Position | None]:
        """Immediate dominators on the active graph given parent lists in reverse topological order."""
        idom: dict[Position, Position | None] = {}
        depth: dict[Position | None, int] = {None: 0}
        for k in reversed(self.full.order):
            plist = parents.get(k)
            if not plist:
                continue
            common = plist[0]
            for p in plist[1:]:
                a, b = common, p
                while a != b:
                    if depth[a] < depth[b]:
                        a, b = b, a
                    a = idom[cast(Position, a)]
                common = a
            idom[k] = common
            depth[k] = depth[common] + 1
        return idom

    def prune_trace(
        self, target_budgets: Sequence[int | None], pinned: Collection[Position] = ()
    ) -> dict[int | None, tuple[set[Position], float | None]]:
        """Run one greedy dominator-subtree pruning pass and snapshot every requested budget."""
        pinned_pos = {position_of(p) for p in pinned}
        root_pos = {position_of(r) for r in self.roots}
        own_set = set(self.full.own)
        nodes_by_pos: dict[Position, list[Position]] = {}
        for k in self.full.order:
            nodes_by_pos.setdefault(position_of(k), []).append(k)

        numeric_targets = sorted({b for b in target_budgets if b is not None}, reverse=True)
        snapshots: dict[int | None, tuple[set[Position], float | None]] = {}
        if None in target_budgets:
            snapshots[None] = (set(), None)
        if not numeric_targets:
            return snapshots

        cut_set: set[Position] = set()
        ti = 0
        while True:
            raw_reach, unknown, parents = self._raw_reachable_parents(cut_set)
            active_own_nodes = [
                k for k in self.full.order if k in own_set and k not in cut_set and (raw_reach[k] > 0 or k in unknown)
            ]
            curr_decisions = {position_of(k) for k in active_own_nodes} & self.decisions
            unknown_pos = {position_of(k) for k in unknown}
            protected_pos = pinned_pos | unknown_pos | root_pos

            # Find removable candidates and the minimum posterior loss per memorized move.
            idom = self._active_dominators(parents)
            # Positions whose removal would disconnect any protected position cannot be cut.
            forbidden_nodes: set[Position] = set()
            for k in parents:
                if position_of(k) in protected_pos:
                    cur: Position | None = k
                    while cur is not None:
                        forbidden_nodes.add(cur)
                        cur = idom.get(cur)
            forbidden_pos = {position_of(k) for k in forbidden_nodes} | protected_pos

            active_own_pos = sorted(curr_decisions - forbidden_pos)
            best_pos: Position | None = None
            best_ratio = float('inf')
            best_drop_nodes: set[Position] = set()

            if active_own_pos:
                vals, post_mass = self._post_eval(cut_set)
                root_post = sum(w * vals[r] for r, w in self.roots.items() if w and r not in cut_set)

                # Fast path for single-occurrence positions via dominators.
                single_nodes = [
                    nodes_by_pos[p][0]
                    for p in active_own_pos
                    if len(nodes_by_pos[p]) == 1 and nodes_by_pos[p][0] in parents
                ]
                dom_decisions: dict[Position, set[Position]] = {k: set() for k in single_nodes}
                dom_all_nodes: dict[Position, set[Position]] = {k: set() for k in single_nodes}
                for k in parents:
                    pos = position_of(k)
                    is_dec = k in own_set and pos in curr_decisions
                    cur_n: Position | None = k
                    while cur_n is not None:
                        if cur_n in dom_all_nodes:
                            dom_all_nodes[cur_n].add(k)
                            if is_dec:
                                dom_decisions[cur_n].add(pos)
                        cur_n = idom.get(cur_n)

                loss_by_node: dict[Position, float] = dict.fromkeys(single_nodes, 0.0)
                for k in self.full.order:
                    rk = post_mass.get(k, 0.0)
                    if not rk or k in cut_set or self.full.model[k].mode != 'opponent':
                        continue
                    for t, pf, sk in self._post_branches[k]:
                        if t is not None and t in loss_by_node:
                            loss_by_node[t] += rk * pf * (vals[t] - sk)

                single_set = set(single_nodes)
                for p in active_own_pos:
                    occ = [n for n in nodes_by_pos[p] if n not in cut_set]
                    if len(nodes_by_pos[p]) == 1 and occ[0] in single_set:
                        node_k = occ[0]
                        m_drop = len(dom_decisions[node_k])
                        if not m_drop:
                            continue
                        ratio = loss_by_node[node_k] / m_drop
                        if ratio < best_ratio or (ratio == best_ratio and (best_pos is None or p < best_pos)):
                            best_ratio = ratio
                            best_pos = p
                            best_drop_nodes = {n for n in dom_all_nodes[node_k] if n in own_set}
                    else:
                        # Exact handling for multi-occurrence positions inside repetition loops.
                        trial_cut = cut_set | set(occ)
                        t_raw, t_unk, _ = self._raw_reachable_parents(trial_cut)
                        t_protected_lost = any(
                            position_of(k) in protected_pos
                            for k in parents
                            if k not in trial_cut and t_raw[k] <= 0 and k not in t_unk
                        )
                        if t_protected_lost:
                            continue
                        t_own = {
                            position_of(k)
                            for k in self.full.order
                            if k in own_set and k not in trial_cut and (t_raw[k] > 0 or k in t_unk)
                        } & self.decisions
                        m_drop = len(curr_decisions - t_own)
                        if not m_drop:
                            continue
                        t_vals, _ = self._post_eval(trial_cut)
                        t_root = sum(w * t_vals[r] for r, w in self.roots.items() if w and r not in trial_cut)
                        ratio = (root_post - t_root) / m_drop
                        if ratio < best_ratio or (ratio == best_ratio and (best_pos is None or p < best_pos)):
                            best_ratio = ratio
                            best_pos = p
                            dropped_positions = curr_decisions - t_own
                            best_drop_nodes = {
                                n for n in self.full.order if n in own_set and position_of(n) in dropped_positions
                            }

            next_marginal_pp = None if best_pos is None else 100.0 * best_ratio
            while ti < len(numeric_targets) and len(curr_decisions) <= numeric_targets[ti]:
                snapshots[numeric_targets[ti]] = (set(cut_set), next_marginal_pp)
                ti += 1
            if ti >= len(numeric_targets) or best_pos is None:
                # If pins prevent reaching smaller budgets, snapshot the tightest reachable set for remaining targets.
                while ti < len(numeric_targets):
                    snapshots[numeric_targets[ti]] = (set(cut_set), next_marginal_pp)
                    ti += 1
                break
            cut_set |= best_drop_nodes

        return snapshots

    def build_level(self, budget: int | None, cut: set[Position], marginal_cost_pp: float | None) -> Level:
        """Score a pruned repertoire defined by `cut` and verify the exact cut-cost identity."""
        reach, unknown = trimmed_reach(self.full.model, self.full.order, self.full.raw, self.roots, cut)
        trimmed = self.repertoire(trim(self.full.transitions, cut)) if cut else self.full
        costs: dict[Position, np.ndarray] = {}
        lost: dict[Position, float] = {}
        added: dict[Position, float] = {}
        # Each opponent move into a cut node is now an unprepared reply; it costs the games arriving that way times
        # your score at the node minus the reply's own result.
        for k in trimmed.order:
            for b, (p, s) in zip(trimmed.model[k].branches, trimmed.raw[k]):
                if b.target is not None or b.move is None or not p:
                    continue
                target = self.full.transitions[k].get(b.move, (None, None))[0]
                if target in cut:
                    stop = stopping_vector(b, s, self.sparse)
                    change = reach[k] * p * (self.full.values[target] - stop)
                    costs[target] = costs[target] + change if target in costs else change
                    lost[target] = lost.get(target, 0.0) + reach[k] * p * float(self.full.values[target][UNKNOWN])
                    added[target] = added.get(target, 0.0) + reach[k] * p * float(stop[UNKNOWN])
        root = self.root_vector(trimmed)
        total = sum(costs.values(), np.zeros(8))
        if not np.allclose(self.root_vector(self.full) - root, total, atol=1e-9):
            raise AssertionError('Budget cut costs do not reproduce the score change')
        return Level(budget, reach, cut, unknown, trimmed, root, marginal_cost_pp, costs, lost, added)

    def level(self, budget: int | None, keep: Collection[Position] = ()) -> Level:
        """Build a single move-budget level."""
        snaps = self.prune_trace([budget], pinned=keep)
        cut, marginal = snaps[budget]
        return self.build_level(budget, cut, marginal)

    def kept(self, level: Level) -> set[Position]:
        """Your moves the level keeps, among those games reach."""
        return {position_of(k) for k in level.repertoire.own} & self.decisions

    def row(self, level: Level) -> JsonObject:
        """One budget's line in the comparison: moves kept, games leaving earlier, score, and marginal value."""
        kept = self.kept(level)
        posterior = level.repertoire.posterior
        gradient = posterior.gradient(self.roots)
        mean = gradient['mean'][COMPLETED] - self.gradient['mean'][COMPLETED]
        change, bounds = level.change()
        return dict(
            budget=level.budget,
            decisions=len(kept),
            dropped=len(self.decisions - kept),
            leaving_earlier=float(sum((level.reach[k] for k in level.cut), 0.0)),
            unknown_reach_decisions=len({position_of(k) for k in level.unknown} & kept),
            score=summarize(level.root, posterior.mixture(self.roots)),
            change_pp=change,
            change_bounds_pp=bounds,
            change_interval_pp=[
                float(v)
                for v in difference_interval(
                    mean, paired_variance(self.full.posterior, self.gradient, posterior, gradient)
                )
            ],
            marginal_cost_pp=level.marginal_cost_pp,
        )

    def lines(self) -> dict[Position, tuple[str, list[str]]]:
        """One representative route to each node of the full repertoire: its move text and its moves."""
        result = {}
        for k, (_, root, moves) in best_routes(self.full.model, self.full.order, self.full.raw, self.roots).items():
            start = position_of(root)
            text, _, _ = route_line(start, fen_number(self.graph.nodes[start].fen), moves)
            result[k] = text, [root, *moves]
        return result

    def chapters_of(self, position: Position, order: Sequence[str] | None = None) -> list[str]:
        """The chapters recording a position, in chapter order."""
        recorded = self.graph.nodes[position].chapters
        ids = order if order is not None else [c['id'] for c in self.graph.chapters]
        return [cid for cid in ids if cid in recorded]

    def _eval_repertoire(self, rep: Repertoire) -> Repertoire:
        """A Repertoire that also evaluates any chapter entry omitted from `rep` (cut or disconnected)."""
        missing = [e for e in self._chapter_entries if e not in rep.values]
        if not missing:
            return rep
        transitions: Transitions = dict(rep.transitions)
        for e in missing:
            transitions.setdefault(e, {})
        order = topology(transitions, [*self.roots, *missing])
        model = prepare(self.graph, transitions, order, self.color, self.evidence)
        raw = empirical(model, self.color)
        values = backward(model, order, raw, self.sparse)
        posterior = Posterior(model, order, self.color, self.prior, self.sparse)
        return Repertoire(transitions, order, model, raw, values, posterior)

    def _full_eval_repertoire(self) -> Repertoire:
        if self._full_eval is None:
            self._full_eval = self._eval_repertoire(self.full)
        return self._full_eval

    def chapter_row(
        self,
        level: Level,
        cid: str,
        *,
        eval_rep: Repertoire | None = None,
        kept: set[Position] | None = None,
    ) -> JsonObject:
        """One chapter's moves kept, games leaving prep earlier, conditional score, and overall impact at `level`."""
        recorded = self._chapter_decisions.get(cid, set())
        kept_set = self.kept(level) if kept is None else kept
        kept_count = len(recorded & kept_set)
        decisions_count = len(recorded)
        starts = self.chapter_starts.get(cid, {})
        entry_prob = self.chapter_entry_probabilities.get(cid)
        row: JsonObject = dict(
            budget=level.budget,
            decisions=decisions_count,
            kept=kept_count,
            dropped=decisions_count - kept_count,
            entry_probability=entry_prob,
        )
        if not starts:
            row.update(
                leaving_earlier=None,
                score=None,
                change_pp=None,
                change_bounds_pp=None,
                change_interval_pp=None,
                overall_impact_pp=None,
                overall_impact_bounds_pp=None,
            )
            return row
        full_eval = self._full_eval_repertoire()
        rep = self._eval_repertoire(level.repertoire) if eval_rep is None else eval_rep
        full_vec = cast(np.ndarray, sum(w * full_eval.values[e] for e, w in starts.items()))
        trimmed_vec = cast(np.ndarray, sum(w * rep.values[e] for e, w in starts.items()))
        ch_reach = reaches(rep.model, rep.order, rep.raw, starts)
        leaving_earlier = 0.0
        cost_vec = np.zeros(8)
        lost = 0.0
        added = 0.0
        for k in rep.order:
            flow = ch_reach[k]
            if not flow:
                continue
            if k in level.cut:
                leaving_earlier += flow
                cost_vec = cost_vec + flow * (full_eval.values[k] - rep.values[k])
                lost += flow * float(full_eval.values[k][UNKNOWN])
                added += flow * float(rep.values[k][UNKNOWN])
                continue
            for b, (p, s) in zip(rep.model[k].branches, rep.raw[k]):
                if b.target is not None or b.move is None or not p:
                    continue
                target = full_eval.transitions.get(k, {}).get(b.move, (None, None))[0]
                if target in level.cut:
                    leaving_earlier += flow * p
                    stop = stopping_vector(b, s, self.sparse)
                    cost_vec = cost_vec + flow * p * (full_eval.values[target] - stop)
                    lost += flow * p * float(full_eval.values[target][UNKNOWN])
                    added += flow * p * float(stop[UNKNOWN])
        if not np.allclose(full_vec - trimmed_vec, cost_vec, atol=1e-9):
            raise AssertionError(f'Chapter budget cut costs do not reproduce score change for {cid}')
        known = -100 * float(cost_vec[KNOWN])
        lost_pp, added_pp = 100 * lost, 100 * added
        change_pp = known if not lost_pp and not added_pp else None
        change_bounds_pp = [known - lost_pp, known + added_pp]
        full_grad = self._full_chapter_gradients.get(cid)
        if full_grad is None:
            full_grad = full_eval.posterior.gradient(starts)
            self._full_chapter_gradients[cid] = full_grad
        trimmed_grad = rep.posterior.gradient(starts)
        mean = trimmed_grad['mean'][COMPLETED] - full_grad['mean'][COMPLETED]
        overall_impact_pp = None if entry_prob is None or change_pp is None else entry_prob * change_pp
        overall_impact_bounds_pp = (
            None if entry_prob is None else [entry_prob * change_bounds_pp[0], entry_prob * change_bounds_pp[1]]
        )
        row.update(
            leaving_earlier=float(leaving_earlier),
            score=summarize(trimmed_vec, rep.posterior.mixture(starts)),
            change_pp=change_pp,
            change_bounds_pp=change_bounds_pp,
            change_interval_pp=[
                float(v)
                for v in difference_interval(
                    mean, paired_variance(full_eval.posterior, full_grad, rep.posterior, trimmed_grad)
                )
            ],
            overall_impact_pp=overall_impact_pp,
            overall_impact_bounds_pp=overall_impact_bounds_pp,
        )
        return row

    def details(
        self,
        level: Level,
        order: Sequence[str] | None = None,
        levels: Sequence[Level] | None = None,
        pinned: Sequence[Position] = (),
    ) -> JsonObject:
        """At your budget: every cut and every move it drops, each move counted under the first cut on its most
        common route, so both add up to the totals."""
        routes = self.lines()
        full_reach = by_position(self.reach)
        frontier: dict[Position, Position] = {}
        dropped_rows = []
        nodes: dict[Position, Position] = {}
        for k in self.full.own:
            p = position_of(k)
            if p in self.decisions and (p not in nodes or self.reach[k] > self.reach[nodes[p]]):
                nodes[p] = k
        for p in sorted(self.decisions - self.kept(level)):
            text, (root, *moves) = routes[nodes[p]]
            node, first = root, None
            for move in moves:
                node = next(cast(Position, b.target) for b in self.full.model[node].branches if b.move == move)
                if node in level.cut:
                    first = position_of(node)
                    break
            if first is None:
                raise AssertionError('A dropped move has no cut on its route')
            frontier[p] = first
            dropped_rows.append(dict(position=p, line=text, reach=full_reach[p], cut=first))
        cut_reach: dict[Position, float] = {}
        cut_costs: dict[Position, float] = {}
        cut_nodes: dict[Position, Position] = {}
        lost: dict[Position, float] = {}
        added: dict[Position, float] = {}
        for k in level.cut:
            p = position_of(k)
            if level.reach[k] > 0:
                cut_reach[p] = cut_reach.get(p, 0.0) + level.reach[k]
                cut_nodes.setdefault(p, k)
            if k in level.costs:
                cut_costs[p] = cut_costs.get(p, 0.0) + 100 * float(level.costs[k][KNOWN])
                lost[p] = lost.get(p, 0.0) + 100 * level.lost[k]
                added[p] = added.get(p, 0.0) + 100 * level.added[k]
        counted: dict[Position, int] = {}
        for first in frontier.values():
            counted[first] = counted.get(first, 0) + 1
        cuts = []
        for p in sorted(cut_reach, key=lambda p: (-cut_costs.get(p, 0.0), p)):
            cost = cut_costs.get(p, 0.0)
            exact = not lost.get(p) and not added.get(p)
            n_dropped = counted.get(p, 0)
            bounds = [cost - added.get(p, 0.0), cost + lost.get(p, 0.0)]
            cuts.append(
                dict(
                    position=p,
                    line=routes[cut_nodes[p]][0],
                    reach=cut_reach[p],
                    full_reach=full_reach[p],
                    decisions_dropped=n_dropped,
                    cost_pp=cost if exact else None,
                    cost_bounds_pp=bounds,
                    cost_per_move_pp=(cost / n_dropped) if (exact and n_dropped) else None,
                    cost_per_move_bounds_pp=([bounds[0] / n_dropped, bounds[1] / n_dropped] if n_dropped else None),
                    chapter_attribution=dict(source_ids=self.chapters_of(p, order)),
                )
            )
        kept = self.kept(level)
        chosen_eval = self._eval_repertoire(level.repertoire)
        level_evals: list[tuple[Level, Repertoire, set[Position]]] = []
        if levels is not None:
            for lv in levels:
                lv_eval = chosen_eval if lv is level else self._eval_repertoire(lv.repertoire)
                level_evals.append((lv, lv_eval, self.kept(lv)))
        chapters = []
        ordered_chapters = apply_order(self.graph.chapters, order, lambda c: c['id'])
        for c in ordered_chapters:
            cid = c['id']
            chosen_row = self.chapter_row(level, cid, eval_rep=chosen_eval, kept=kept)
            entry: JsonObject = dict(
                id=cid,
                decisions=chosen_row['decisions'],
                kept=chosen_row['kept'],
                entry_probability=chosen_row['entry_probability'],
                leaving_earlier=chosen_row['leaving_earlier'],
                score=chosen_row['score'],
                change_pp=chosen_row['change_pp'],
                change_bounds_pp=chosen_row['change_bounds_pp'],
                change_interval_pp=chosen_row['change_interval_pp'],
                overall_impact_pp=chosen_row['overall_impact_pp'],
                overall_impact_bounds_pp=chosen_row['overall_impact_bounds_pp'],
            )
            if level_evals:
                entry['levels'] = [
                    self.chapter_row(lv, cid, eval_rep=lv_eval, kept=lv_kept) for lv, lv_eval, lv_kept in level_evals
                ]
            chapters.append(entry)
        pinned_rows = []
        node_for_pos: dict[Position, Position] = {}
        for k in self.full.order:
            p = position_of(k)
            if p not in node_for_pos or self.reach[k] > self.reach[node_for_pos[p]]:
                node_for_pos[p] = k
        level_reach = by_position(level.reach)
        for p in sorted(set(pinned)):
            if p in node_for_pos:
                k = node_for_pos[p]
                own_sans = [san(p, m) for m in sorted(self.full.transitions.get(k, {}))] if k in self.full.own else []
                pinned_rows.append(
                    dict(
                        position=p,
                        line=routes[k][0],
                        reach=level_reach.get(p, 0.0),
                        own_move_san=' / '.join(own_sans),
                        chapter_attribution=dict(source_ids=self.chapters_of(p, order)),
                    )
                )
        # Recorded moves you never play: alternatives that lost, and moves at positions games never reach.
        played = {
            (position_of(k), m)
            for k in self.full.own
            if position_of(k) in self.decisions
            for m in self.full.transitions[k]
        }
        own_moves = {(k, m) for k, n in self.graph.nodes.items() if turn(k) == self.color for m in n.edges}
        return dict(
            cuts=cuts,
            dropped=dropped_rows,
            chapters=chapters,
            pinned=pinned_rows,
            never_reached=len(own_moves - played),
        )


class Writer:
    """The trimmed repertoire as PGN, made from the original chapters.

    Each chapter keeps the moves you play at kept positions and the opponent moves into kept positions, with their
    comments and annotations. A kept position whose recorded line runs only through a cut one is attached where
    games still reach it, so no kept move is lost. Chapters that add nothing to the chapters before them are left out.
    """

    def __init__(self, budget_model: Budget, level: Level) -> None:
        self.color = budget_model.color
        self.graph = budget_model.graph
        self.evidence = budget_model.evidence
        self.sparse = budget_model.sparse
        repertoire = level.repertoire
        self.kept = {position_of(k) for k in repertoire.order}
        self.moves: dict[Position, set[str]] = {}
        for k in repertoire.own:
            self.moves.setdefault(position_of(k), set()).update(repertoire.transitions[k])
        # Moves into each kept position, with the probability of games arriving that way.
        self.arrivals: dict[Position, list[tuple[float, Position, str]]] = {}
        for k in repertoire.order:
            for move, (target, _) in repertoire.transitions[k].items():
                if target is not None:
                    self.arrivals.setdefault(position_of(target), []).append((level.reach[k], position_of(k), move))
        self.order = list(dict.fromkeys(position_of(k) for k in reversed(repertoire.order)))
        self.transitions, self.roots = repertoire.transitions, budget_model.roots
        self.policy = {
            position_of(k): {m: cast(float, w) for m, (_, w) in repertoire.transitions[k].items()}
            for k in repertoire.own
            if len(repertoire.transitions[k]) > 1
        }
        self.present: set[Position] = set()
        self.placed: set[tuple[Position, str]] = set()
        self.occurrence: dict[Position, tuple[chess.pgn.GameNode, chess.Board]] = {}
        self.moved: list[JsonObject] = []

    def keeps(self, k: Position, uci: str, target: Position) -> bool:
        if k not in self.kept:
            return False
        return uci in self.moves.get(k, ()) if turn(k) == self.color else target in self.kept

    def visit(self, node: chess.pgn.GameNode, board: chess.Board) -> Position:
        k = canonical(board)
        self.present.add(k)
        self.occurrence.setdefault(k, (node, board))
        return k

    def prune(self, game: chess.pgn.Game, cid: str, exclusions: Collection[str]) -> None:
        stack = [(cast(chess.pgn.GameNode, game), game.board())]
        while stack:
            node, board = stack.pop()
            k = self.visit(node, board)
            pending = []
            for child in list(node.variations):
                uci = child.move.uci()
                after = board.copy(stack=False)
                after.push(child.move)
                if f'{cid}:{k}:{uci}' in exclusions or not self.keeps(k, uci, canonical(after)):
                    node.remove_variation(child)
                    continue
                self.placed.add((k, uci))
                pending.append((cast(chess.pgn.GameNode, child), after))
            stack.extend(reversed(pending))

    def attach(self, position: Position, uci: str, sources: Mapping[tuple[Position, str], chess.pgn.ChildNode]) -> None:
        """Add a move at the first occurrence of `position`, with the kept part of a recorded line after it."""
        node, board = self.occurrence[position]
        stack: list[tuple[chess.pgn.GameNode, chess.Board, str, chess.pgn.ChildNode | None]] = [
            (node, board, uci, sources.get((position, uci)))
        ]
        while stack:
            parent, before, move, source = stack.pop()
            child = parent.add_variation(
                chess.Move.from_uci(move),
                comment=source.comment if source else '',
                starting_comment=source.starting_comment if source else '',
                nags=source.nags if source else (),
            )
            after = before.copy(stack=False)
            after.push(chess.Move.from_uci(move))
            self.placed.add((canonical(before), move))
            k = self.visit(child, after)
            if source is None:
                continue
            for variation in reversed(source.variations):
                v = variation.move.uci()
                following = after.copy(stack=False)
                following.push(variation.move)
                if self.keeps(k, v, canonical(following)):
                    stack.append((child, after, v, variation))

    def build_games(
        self, source: str | Path, exclusions: Collection[str], order: Sequence[str] | None = None
    ) -> tuple[list[chess.pgn.Game], JsonObject]:
        games, originals = read_games(source), read_games(source)
        ids = chapter_ids(games, exclusions)
        included = [(game, original, cid) for game, original, cid in zip(games, originals, ids) if cid is not None]
        if order is not None:
            included = apply_order(included, order, lambda item: item[2])
        # The first recorded occurrence of every move, to copy its comments and the line after it.
        sources: dict[tuple[Position, str], chess.pgn.ChildNode] = {}
        for _, original, cid in included:
            stack = [(cast(chess.pgn.GameNode, original), original.board())]
            while stack:
                node, board = stack.pop()
                k = canonical(board)
                for child in reversed(node.variations):
                    uci = child.move.uci()
                    if f'{cid}:{k}:{uci}' in exclusions:
                        continue
                    sources.setdefault((k, uci), child)
                    after = board.copy(stack=False)
                    after.push(child.move)
                    stack.append((child, after))
        chapters: list[tuple[chess.pgn.Game, str]] = []
        for game, _, cid in included:
            if canonical(game.board()) in self.kept:
                self.prune(game, cid, exclusions)
                chapters.append((game, cid))
        # Parents first, so a position is in place before anything is attached below it.
        for p in self.order:
            if p not in self.present:
                arrivals = sorted(
                    (-f, parent, m) for f, parent, m in self.arrivals.get(p, []) if parent in self.present
                )
                if not arrivals:
                    raise AssertionError(f'Kept position {p} cannot be placed in the trimmed PGN')
                _, parent, move = arrivals[0]
                self.attach(parent, move, sources)
                self.moved.append(dict(position=p, parent=parent, move=move))
            for move in sorted(self.moves.get(p, ())):
                if (p, move) not in self.placed:
                    self.attach(p, move, sources)
                    self.moved.append(dict(position=p, parent=p, move=move))
        written, left_out = [], []
        seen: set[tuple[Position, str]] = set()
        for game, cid in chapters:
            moves = recorded_moves(game)
            if moves <= seen:
                left_out.append(cid)
                continue
            seen |= moves
            written.append(game)
        kept_ids = {c for _, c in chapters}
        left_out += [cid for _, _, cid in included if cid not in kept_ids]
        return written, dict(chapters_written=len(written), chapters_left_out=left_out, moved=self.moved)

    def write(
        self,
        source: str | Path,
        exclusions: Collection[str],
        order: Sequence[str] | None = None,
        *,
        notations: bool = False,
        store: str | Path | None = None,
    ) -> tuple[str, JsonObject]:
        written, pgn_meta = self.build_games(source, exclusions, order)
        if notations:
            store_path = Path(evals_store.STORE if store is None else store)
            evals = _load_pgn_notation_evals(written, store_path)
            arrivals = arrival_counts(self.graph, self.color, self.evidence)
            db_gains: dict[tuple[Position, str], tuple[float, float]] = {}
            for game in written:
                for pos, uci in recorded_moves(game):
                    if (pos, uci) not in db_gains:
                        gain = database_move_gain(pos, uci, self.evidence, arrivals, self.color, self.sparse)
                        if gain is not None:
                            db_gains[(pos, uci)] = gain
            pgn_meta['notations'] = apply_move_notations(written, evals, db_gains=db_gains)
        else:
            pgn_meta['notations'] = dict(
                enabled=False,
                applied=False,
                added=0,
                updated=0,
                removed=0,
                unchanged=0,
                preserved_unverified=0,
                nodes_changed=0,
            )
        exported = [
            game.accept(chess.pgn.StringExporter(headers=True, variations=True, comments=True)) for game in written
        ]
        text = '\n\n'.join(exported) + '\n'
        return text, pgn_meta

    def reproduces(self, text: str, budget_model: Budget, level: Level) -> bool:
        """Whether the PGN, read back as a repertoire, plays exactly the trimmed repertoire and scores the same."""
        stream = io.StringIO(text)
        games = []
        while (game := chess.pgn.read_game(stream)) is not None:
            games.append(game)
        graph = parse_games(games)
        transitions = resolve(graph, self.color, self.policy)
        if shape(transitions, self.roots) != shape(self.transitions, self.roots):
            return False
        order = topology(transitions, list(self.roots))
        model = prepare(graph, transitions, order, self.color, budget_model.evidence)
        values = backward(model, order, empirical(model, self.color), budget_model.sparse)
        root = sum((w * values[k] for k, w in self.roots.items()), np.zeros(8))
        return bool(np.allclose(root, level.root, atol=1e-12, rtol=0))


def shape(transitions: Transitions, roots: Weights) -> dict[Position, set[tuple[str, Position | None]]]:
    """The moves played from each position reachable from the roots, and the positions they lead to; None where a
    move draws by repetition."""
    result: dict[Position, set[tuple[str, Position | None]]] = {}
    for k in topology(transitions, list(roots)):
        moves = {(m, None if t is None else position_of(t)) for m, (t, _) in transitions[k].items()}
        result.setdefault(position_of(k), set()).update(moves)
    return result


def recorded_moves(game: chess.pgn.Game) -> set[tuple[Position, str]]:
    result = set()
    stack = [(cast(chess.pgn.GameNode, game), game.board())]
    while stack:
        node, board = stack.pop()
        k = canonical(board)
        for child in node.variations:
            result.add((k, child.move.uci()))
            after = board.copy(stack=False)
            after.push(child.move)
            stack.append((child, after))
    return result


def _load_pgn_notation_evals(games: Sequence[chess.pgn.Game], store_path: Path) -> dict[Position, Evaluation]:
    """Read direct edge evaluations and 1-ply children for single-PV positions in `games`."""
    if not store_path.is_file():
        return {}
    parent_positions: set[Position] = set()
    wanted: set[Position] = set()
    for game in games:
        stack: list[tuple[chess.pgn.GameNode, chess.Board]] = [(game, game.board())]
        while stack:
            node, board = stack.pop()
            pos = canonical(board)
            if node.variations:
                parent_positions.add(pos)
                wanted.add(pos)
            for child in node.variations:
                after = board.copy(stack=False)
                after.push(child.move)
                wanted.add(canonical(after))
                stack.append((child, after))
    if not wanted:
        return {}
    with Store(store_path, read_only=True) as evals:
        loaded = evals.read(sorted(wanted))
        extra: set[Position] = set()
        for pos in parent_positions:
            if pos in loaded and needs_child_evals(pos, loaded):
                extra.update(children(pos).values())
        if extra - set(loaded):
            loaded.update(evals.read(sorted(extra - set(loaded))))
    return loaded


def apply_move_notations(
    games: Sequence[chess.pgn.Game],
    evaluations: Mapping[Position, Evaluation],
    *,
    db_gains: Mapping[tuple[Position, str], tuple[float, float]] | None = None,
) -> JsonObject:
    """Apply move-evaluation NAGs (!, !?, ?!, ?, ??) across `games`, preserving all other NAGs."""
    if not evaluations:
        return dict(
            enabled=True,
            applied=False,
            added=0,
            updated=0,
            removed=0,
            unchanged=0,
            preserved_unverified=0,
            nodes_changed=0,
        )
    incoming_map: dict[tuple[Position, str], list[tuple[Position, str]]] = {}
    for game in games:
        stack: list[tuple[chess.pgn.GameNode, chess.Board, tuple[Position, str] | None]] = [(game, game.board(), None)]
        while stack:
            node, board, incoming = stack.pop()
            pos = canonical(board)
            pending = []
            for child in node.variations:
                uci = child.move.uci()
                if incoming is not None:
                    incoming_map.setdefault((pos, uci), []).append(incoming)
                after = board.copy(stack=False)
                after.push(child.move)
                pending.append((child, after, (pos, uci)))
            stack.extend(reversed(pending))

    edge_status: dict[tuple[Position, str], str] = {}
    nodes_changed = 0
    managed = set(MOVE_EVAL_NAGS)
    for game in games:
        stack_nodes: list[tuple[chess.pgn.GameNode, chess.Board]] = [(game, game.board())]
        while stack_nodes:
            node, board = stack_nodes.pop()
            pos = canonical(board)
            pending_nodes = []
            for child in node.variations:
                uci = child.move.uci()
                key = (pos, uci)
                verdict = move_evaluation_nag(
                    pos,
                    uci,
                    evaluations,
                    incoming_moves=incoming_map.get(key, ()),
                    db_gain=db_gains.get(key) if db_gains else None,
                )
                if verdict['evaluated']:
                    old_eval = set(child.nags) & managed
                    other = set(child.nags) - managed
                    expected_nag: int | None = verdict['expected_nag']
                    if old_eval == {chess.pgn.NAG_SPECULATIVE_MOVE} and expected_nag not in (
                        chess.pgn.NAG_MISTAKE,
                        chess.pgn.NAG_BLUNDER,
                    ):
                        new_eval = {chess.pgn.NAG_SPECULATIVE_MOVE}
                    elif expected_nag is not None:
                        new_eval = {expected_nag}
                    elif verdict['good_move_valid'] or not verdict['sharpness_verified']:
                        new_eval = old_eval & {chess.pgn.NAG_GOOD_MOVE}
                    else:
                        new_eval = set()
                    if new_eval != old_eval:
                        child.nags = other | new_eval
                        nodes_changed += 1
                    if new_eval == old_eval:
                        status = (
                            'preserved_unverified'
                            if not verdict['sharpness_verified'] and old_eval == {chess.pgn.NAG_GOOD_MOVE}
                            else 'unchanged'
                        )
                    elif not old_eval and new_eval:
                        status = 'added'
                    elif old_eval and not new_eval:
                        status = 'removed'
                    else:
                        status = 'updated'
                    prev = edge_status.get(key)
                    if prev is None or (prev == 'unchanged' and status != 'unchanged'):
                        edge_status[key] = status
                after = board.copy(stack=False)
                after.push(child.move)
                pending_nodes.append((child, after))
            stack_nodes.extend(reversed(pending_nodes))
    counts = {k: 0 for k in ('added', 'updated', 'removed', 'unchanged', 'preserved_unverified')}
    for st in edge_status.values():
        counts[st] += 1
    return dict(enabled=True, applied=True, nodes_changed=nodes_changed, **counts)


def budgets(budget: int, total: int) -> list[int | None]:
    """Every budget compared: standard levels below `total`, your own budget, then every line."""
    return [*sorted({*(b for b in BUDGETS if b < total), budget}), None]


def analyze(
    path: str | Path,
    cache: str | Path = DEFAULT_CACHE,
    budget: int = DEFAULT_BUDGET,
    order: str = DEFAULT_ORDER,
    keep: Sequence[str | JsonObject] = (),
    store: str | Path | None = None,
    notations: bool = False,
) -> tuple[JsonObject, str]:
    """The move-budget comparison and the trimmed PGN text at `budget`."""
    budget = budget_from_config({CONFIG_KEY: budget})
    order = order_from_config({'chapter_order': order})
    analysis = AnalysisContext(path)
    result = Budget(analysis, cache)
    pinned = keep_from_config({KEEP_CONFIG_KEY: list(keep)}, result.graph) if keep else []
    ordering = order_chapters(
        analysis,
        result.evidence,
        order,
        (result.full.transitions, result.full.order, result.full.model, result.full.raw),
    )
    target_levels = budgets(budget, len(result.decisions))
    snapshots = result.prune_trace(target_levels, pinned=pinned)
    rows, level_objects, chosen = [], [], None
    for level_budget in target_levels:
        cut, marginal = snapshots[level_budget]
        level = result.build_level(level_budget, cut, marginal)
        level_objects.append(level)
        rows.append(result.row(level))
        if level_budget == budget:
            chosen = level
    assert chosen is not None
    full = rows[-1]
    if full['dropped'] or full['leaving_earlier']:
        raise AssertionError('Every line must keep the whole repertoire')
    writer = Writer(result, chosen)
    exclusions = analysis.manifest['configuration'].get('exclude', [])
    text, pgn = writer.write(analysis.source, exclusions, ordering['ids'], notations=notations, store=store)
    if not writer.reproduces(text, result, chosen):
        raise AssertionError('The trimmed PGN does not reproduce the trimmed repertoire')
    analysis.require_source('budget analysis')
    color = analysis.saved['color']
    details = result.details(chosen, ordering['ids'], levels=level_objects, pinned=pinned)
    details['pgn'] = dict(pgn, path=f'{TRIMMED_DIRECTORY}/{pgn_name(color, budget)}')
    value: JsonObject = dict(
        color=color,
        budget=budget,
        chapter_order=ordering,
        levels=rows,
        at_budget=details,
        validation=dict(
            costs_reproduce_change=True,
            every_line_reproduces_score=True,
            trimmed_pgn_reproduces_repertoire=True,
        ),
        manifest=analysis.companion_manifest(
            budget=dict(
                budget=budget,
                chapter_order=order,
                keep=pinned,
                trimmed_pgn_notations=notations,
                rule='iteratively prune the removable own-turn position (with everything it dominates) minimizing '
                'expected posterior score loss per memorized move until kept moves fit within the budget; cut '
                'positions are scored as unprepared replies with their parent table rows',
            )
        ),
    )
    return value, text


def run(
    path: str | Path,
    cache: str | Path = DEFAULT_CACHE,
    budget: int = DEFAULT_BUDGET,
    order: str = DEFAULT_ORDER,
    keep: Sequence[str | JsonObject] = (),
    store: str | Path | None = None,
    notations: bool = False,
) -> JsonObject:
    """Save the move-budget analysis and the trimmed PGN, removing any trimmed PGN left from an earlier budget."""
    value, text = analyze(path, cache, budget, order, keep=keep, store=store, notations=notations)
    target = pgn_path(path, value['color'], budget)
    target.parent.mkdir(parents=True, exist_ok=True)
    for old in target.parent.glob(f'{value["color"]}-*.pgn'):
        if old != target:
            old.unlink()
    temporary = target.with_suffix('.pgn.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(target)
    write_companion(path, 'budget', value)
    return value


def configured_budget(color: str, config: str | Path | None = None) -> int:
    """The move budget in a configuration file, by default configs/<color>.json, or 250 without one."""
    path = Path(config) if config else Path(CONFIG.format(color))
    return budget_from_config(load_config(path) if path.is_file() else {})


def configured_keep(color: str, config: str | Path | None = None) -> list[Any]:
    """Raw pinned `keep` entries from configs/<color>.json, or empty without one."""
    path = Path(config) if config else Path(CONFIG.format(color))
    raw = load_config(path).get(KEEP_CONFIG_KEY, []) if path.is_file() else []
    if not isinstance(raw, list):
        raise ValueError(f'{KEEP_CONFIG_KEY} must be a list of FEN strings or path objects: {raw!r}')
    return raw


def configured_notations(color: str, config: str | Path | None = None) -> bool:
    """Whether trimmed PGN notations are enabled in configs/<color>.json, defaulting to False."""
    path = Path(config) if config else Path(CONFIG.format(color))
    return notations_from_config(load_config(path) if path.is_file() else {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('reports', nargs='+', type=Path, help='Saved score JSON files, with unchanged source PGNs')
    parser.add_argument('--cache', default=DEFAULT_CACHE)
    parser.add_argument(
        '--budget',
        type=int,
        help='Move budget: maximum memorized moves (default: move_budget in configs/<color>.json, or 250)',
    )
    parser.add_argument(
        '--chapter-order',
        choices=ORDER_MODES,
        help='Chapter order: study or opening (default: chapter_order in configs/<color>.json, or study)',
    )
    parser.add_argument(
        '--notations',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Apply engine move evaluation notations (!, ?!, ?, ??) to the trimmed PGN',
    )
    parser.add_argument('--store', type=Path, default=None, help=f'Evaluation store (default: {evals_store.STORE})')
    args = parser.parse_args()
    try:
        for path in args.reports:
            color = json.loads(path.read_text(encoding='utf-8'))['color']
            budget = (
                budget_from_config({CONFIG_KEY: args.budget}) if args.budget is not None else configured_budget(color)
            )
            order = args.chapter_order if args.chapter_order is not None else configured_order(color)
            keep_cfg = configured_keep(color)
            notations = args.notations if args.notations is not None else configured_notations(color)
            value = run(
                path,
                args.cache,
                budget,
                order,
                keep=keep_cfg,
                store=args.store,
                notations=notations,
            )
            row = next(r for r in value['levels'] if r['budget'] == budget)
            print(
                f'{color}: {budget:,}-move budget keeps {row["decisions"]:,} of '
                f'{row["decisions"] + row["dropped"]:,} moves; trimmed PGN saved to {pgn_path(path, color, budget)}',
                flush=True,
            )
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f'Budget analysis failed: {exc}\n')
    from .render import update_report_outputs

    update_report_outputs(args.reports[-1])


if __name__ == '__main__':
    main()
