"""Stockfish 16 classical hand-crafted evaluation (HCE) profiles at quiet PV-horizon leaves.

Stockfish 16 (before HCE was removed in 16.1) can decompose any non-check board without search into 13
interpretable positional terms (Material/PSQT, Imbalance, Pawns, Knights, Bishops, Rooks, Queens, Mobility,
King safety, Threats, Passed, Space, Winnable) in both middlegame and endgame units.

Because static HCE runs without search or quiescence, each non-terminal stopping position is walked along its
stored Lichess cloud principal variation (`pv0`) to the first quiet non-terminal board at least 6 plies ahead
(up to 12 plies), falling back to an earlier quiet PV board or to the quiet leaf itself when no PV is stored.
A board is quiet when the side to move is not in check, has no immediate pending recapture on the incoming
capture square, and has no strictly positive static-exchange capture or promotion (SEE > 0). Evaluations are
cached in a local SQLite store (`.cache/evals/hce.sqlite`) and never change any score, ranking or move choice.
"""

import argparse
import json
import math
import os
import re
import sqlite3
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypedDict

import chess

from .board_cache import board_snapshot, canonical, owner_outcome
from .context import DEFAULT_CACHE, AnalysisContext, stage_main
from .schema import JsonObject, Position
from .status import Status

CASTLING_UCI: dict[str, str] = {'e1h1': 'e1g1', 'e1a1': 'e1c1', 'e8h8': 'e8g8', 'e8a8': 'e8c8'}
CASTLING_FLAG: dict[str, str] = {'e1h1': 'K', 'e1a1': 'Q', 'e8h8': 'k', 'e8a8': 'q'}

DIRECTORY = Path('.cache/evals')
STORE = DIRECTORY / 'hce.sqlite'
STOCKFISH_DIR = Path('.cache/stockfish')
ENV_BINARY = 'STOCKFISH16_PATH'
PV_MIN_PLIES = 6
PV_MAX_PLIES = 12
BATCH_SIZE = 2000
PARALLEL_THRESHOLD = 4000
MAX_ENGINE_WORKERS = 4
EXTREME_LIMIT = 5
OVERALL_EXTREME_MIN_REACH = 0.0005
CHAPTER_EXTREME_MIN_REACH = 0.002

# Stockfish 16 non-pawn material limits and piece values for middlegame/endgame phase interpolation
# (matches `src/types.h` and `src/material.cpp` in Stockfish 16).
MIDGAME_LIMIT = 15258
ENDGAME_LIMIT = 3915
PHASE_VALUES: dict[int, int] = {
    chess.KNIGHT: 781,
    chess.BISHOP: 825,
    chess.ROOK: 1276,
    chess.QUEEN: 2538,
}
SEE_VALUES: dict[int, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

RAW_TERMS: tuple[str, ...] = (
    'Material',
    'Imbalance',
    'Pawns',
    'Knights',
    'Bishops',
    'Rooks',
    'Queens',
    'Mobility',
    'King safety',
    'Threats',
    'Passed',
    'Space',
    'Winnable',
)

# Grouped positional factors rendered in reports. `side_split` indicates whether Stockfish 16 reports
# separate White and Black columns (Material and Imbalance are reported as Total only).
FACTORS: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    ('king_safety', 'King safety', ('King safety',), True),
    ('piece_activity', 'Piece activity', ('Mobility', 'Knights', 'Bishops', 'Rooks', 'Queens'), True),
    ('threats', 'Threats', ('Threats',), True),
    ('space', 'Space', ('Space',), True),
    ('pawns', 'Pawns', ('Pawns', 'Passed'), True),
    ('material_psqt', 'Material & PSQT', ('Material', 'Imbalance'), False),
)
FACTOR_KEYS: tuple[str, ...] = tuple(key for key, _, _, _ in FACTORS)

_BLOCK_SPLIT_RE = re.compile(r'(?=Contributing terms for the classical eval:|Final evaluation: none \(in check\))')
_ROW_RE = re.compile(
    r'^\|\s*([A-Za-z ]+?)\s*\|\s*([-\d.]+|----)\s+([-\d.]+|----)\s*\|\s*'
    r'([-\d.]+|----)\s+([-\d.]+|----)\s*\|\s*([-\d.]+)\s+([-\d.]+)\s*\|'
)
_CLASSICAL_RE = re.compile(r'Classical evaluation\s+([+-]?\d+\.\d+)\s+\(white side\)')
_ID_NAME_RE = re.compile(r'^id name\s+(.+)$', re.MULTILINE)


class HceTermValues(TypedDict):
    white_mg: float | None
    white_eg: float | None
    black_mg: float | None
    black_eg: float | None
    total_mg: float
    total_eg: float


class HceEntry(TypedDict):
    status: str  # 'ok' or 'in_check'
    phase: float  # 0.0 (endgame) to 1.0 (middlegame)
    classical_cp: float | None  # pawns from White's perspective
    terms: dict[str, HceTermValues]
    engine_id: str


SCHEMA = '''
create table if not exists hce (
    position text primary key,
    status text not null,
    phase real not null,
    classical_cp real,
    terms text not null,
    engine_id text not null
);
'''


class HceStore:
    """Cached Stockfish 16 classical HCE decompositions by canonical position."""

    def __init__(self, path: str | Path = STORE, read_only: bool = False) -> None:
        if read_only:
            self.db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def __enter__(self) -> 'HceStore':
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self.db.in_transaction:
            self.db.commit()
        self.db.close()

    def read(self, positions: Iterable[Position]) -> dict[Position, HceEntry]:
        keys = list(dict.fromkeys(positions))
        if not keys:
            return {}
        found: dict[Position, HceEntry] = {}
        chunk = 900
        for i in range(0, len(keys), chunk):
            batch = keys[i : i + chunk]
            placeholders = ','.join('?' * len(batch))
            for pos, status, phase_val, classical_cp, terms_json, engine_id in self.db.execute(
                f'select position, status, phase, classical_cp, terms, engine_id '
                f'from hce where position in ({placeholders})',
                batch,
            ):
                found[pos] = HceEntry(
                    status=status,
                    phase=float(phase_val),
                    classical_cp=None if classical_cp is None else float(classical_cp),
                    terms=json.loads(terms_json),
                    engine_id=engine_id,
                )
        return {k: found[k] for k in keys if k in found}

    def put_many(self, entries: Mapping[Position, HceEntry]) -> None:
        if not entries:
            return
        rows = [
            (
                pos,
                entry['status'],
                entry['phase'],
                entry['classical_cp'],
                json.dumps(entry['terms'], separators=(',', ':')),
                entry['engine_id'],
            )
            for pos, entry in entries.items()
        ]
        self.db.executemany('insert or replace into hce values (?, ?, ?, ?, ?, ?)', rows)
        self.db.commit()

    def count(self) -> int:
        row = self.db.execute('select count(*) from hce').fetchone()
        return int(row[0]) if row else 0


def game_phase(board: chess.Board) -> float:
    """Stockfish 16 middlegame phase in [0.0, 1.0] from non-pawn material."""
    npm = 0
    for pt, value in PHASE_VALUES.items():
        npm += value * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
    npm = max(ENDGAME_LIMIT, min(MIDGAME_LIMIT, npm))
    return (npm - ENDGAME_LIMIT) / (MIDGAME_LIMIT - ENDGAME_LIMIT)


def see_score(board: chess.Board, move: chess.Move) -> int:
    """Static Exchange Evaluation (centipawns) for a capture or promotion on `board`."""
    if not board.is_capture(move) and not move.promotion:
        return 0
    to_sq = move.to_square
    working = board.copy(stack=False)
    gain: list[int] = []
    if working.is_en_passant(move):
        gain.append(SEE_VALUES[chess.PAWN])
    else:
        victim = working.piece_at(to_sq)
        gain.append(SEE_VALUES[victim.piece_type] if victim is not None else 0)
    if move.promotion:
        gain[0] += SEE_VALUES[move.promotion] - SEE_VALUES[chess.PAWN]
    working.push(move)
    while True:
        attackers = working.attackers(working.turn, to_sq)
        best_move: chess.Move | None = None
        best_val = 999999
        for sq in attackers:
            piece = working.piece_at(sq)
            if piece is None:
                continue
            val = SEE_VALUES[piece.piece_type]
            if val < best_val:
                promo = chess.QUEEN if piece.piece_type == chess.PAWN and chess.square_rank(to_sq) in (0, 7) else None
                candidate = chess.Move(sq, to_sq, promotion=promo)
                if working.is_legal(candidate):
                    best_move = candidate
                    best_val = val
        if best_move is None:
            break
        victim = working.piece_at(to_sq)
        step = SEE_VALUES[victim.piece_type] if victim is not None else 0
        if best_move.promotion:
            step += SEE_VALUES[chess.QUEEN] - SEE_VALUES[chess.PAWN]
        gain.append(step - gain[-1])
        working.push(best_move)
    for i in range(len(gain) - 2, -1, -1):
        gain[i] = -max(-gain[i], gain[i + 1])
    return gain[0]


def has_positive_see_capture(board: chess.Board) -> bool:
    """Whether the side to move has a capture or promotion with strictly positive SEE."""
    for move in board.legal_moves:
        if (board.is_capture(move) or move.promotion) and see_score(board, move) > 0:
            return True
    return False


def is_pending_recapture(parent_position: Position | None, move_uci: str | None, board: chess.Board) -> bool:
    """Whether `move_uci` from `parent_position` was a capture and `board` has a legal recapture on that square."""
    if not parent_position or not move_uci:
        return False
    parent_board = board_snapshot(parent_position)
    try:
        incoming = chess.Move.from_uci(move_uci)
    except ValueError:
        return False
    if not parent_board.is_capture(incoming):
        return False
    target = incoming.to_square
    return any(move.to_square == target and board.is_capture(move) for move in board.legal_moves)


def classify_leaf(
    position: Position,
    parent_position: Position | None = None,
    move_uci: str | None = None,
    *,
    board_flags: dict[Position, tuple[bool, bool]] | None = None,
) -> str:
    """Classify a non-terminal leaf as `'quiet'`, `'in_check'`, `'pending_recapture'`, or `'tactical_capture'`."""
    board = board_snapshot(position)
    if board_flags is not None and position in board_flags:
        in_check, pos_see = board_flags[position]
    else:
        in_check = board.is_check()
        pos_see = False if in_check else has_positive_see_capture(board)
        if board_flags is not None:
            board_flags[position] = (in_check, pos_see)
    if in_check:
        return 'in_check'
    if is_pending_recapture(parent_position, move_uci, board):
        return 'pending_recapture'
    if pos_see:
        return 'tactical_capture'
    return 'quiet'


def _binary_rank(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    if 'bmi2' in name:
        priority = 0
    elif 'avx2' in name:
        priority = 1
    elif 'modern' in name:
        priority = 2
    else:
        priority = 3
    return priority, str(path)


def _is_candidate_binary(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name.lower()
    if not name.startswith('stockfish'):
        return False
    if os.name == 'nt':
        return path.suffix.lower() == '.exe'
    if path.suffix.lower() in ('.zip', '.tar', '.gz', '.txt', '.md', '.cpp', '.h', '.c', '.o', '.exe'):
        return False
    return os.access(path, os.X_OK)


def probe_binary(binary: str | Path) -> str:
    """Verify `binary` is a Stockfish build with classical HCE `eval` support and return its UCI `id name`."""
    exe = Path(binary)
    if not exe.is_file():
        raise FileNotFoundError(f'Stockfish binary not found: {exe}')
    proc = subprocess.run(
        [str(exe)],
        input='uci\nsetoption name Use NNUE value false\nisready\nposition startpos\neval\nquit\n',
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f'Stockfish binary exited with code {proc.returncode}: {exe}')
    if 'Contributing terms for the classical eval:' not in proc.stdout:
        raise ValueError(
            f'{exe} does not output Stockfish classical HCE terms (Stockfish 16 is required; HCE was removed in 16.1)'
        )
    match = _ID_NAME_RE.search(proc.stdout)
    return match.group(1).strip() if match else exe.name


def resolve_binary(explicit: str | Path | None = None) -> tuple[Path, str] | None:
    """Locate and verify a Stockfish 16 binary with classical HCE support, or return None if unavailable."""
    if explicit is not None:
        exe = Path(explicit)
        return exe, probe_binary(exe)
    env_path = os.environ.get(ENV_BINARY)
    if env_path:
        exe = Path(env_path)
        return exe, probe_binary(exe)
    if not STOCKFISH_DIR.is_dir():
        return None
    candidates = sorted((p for p in STOCKFISH_DIR.rglob('*') if _is_candidate_binary(p)), key=_binary_rank)
    for candidate in candidates:
        try:
            return candidate, probe_binary(candidate)
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
    return None


def parse_eval_output(
    stdout: str, positions: Sequence[Position], engine_id: str = 'Stockfish 16'
) -> dict[Position, HceEntry]:
    """Parse batched Stockfish 16 `eval` output matching `positions` in order."""
    blocks = _BLOCK_SPLIT_RE.split(stdout)[1:]
    if len(blocks) != len(positions):
        raise ValueError(f'Expected {len(positions)} Stockfish eval blocks, got {len(blocks)}')
    parsed: dict[Position, HceEntry] = {}
    for pos, block in zip(positions, blocks):
        ph = game_phase(board_snapshot(pos))
        if 'Final evaluation: none (in check)' in block:
            parsed[pos] = HceEntry(
                status='in_check',
                phase=ph,
                classical_cp=None,
                terms={},
                engine_id=engine_id,
            )
            continue
        terms: dict[str, HceTermValues] = {}
        for line in block.splitlines():
            match = _ROW_RE.match(line)
            if not match:
                continue
            name = match.group(1).strip()
            if name not in RAW_TERMS:
                continue
            vals = [None if g == '----' else float(g) for g in match.groups()[1:]]
            terms[name] = HceTermValues(
                white_mg=vals[0],
                white_eg=vals[1],
                black_mg=vals[2],
                black_eg=vals[3],
                total_mg=float(vals[4]) if vals[4] is not None else 0.0,
                total_eg=float(vals[5]) if vals[5] is not None else 0.0,
            )
        classical_match = _CLASSICAL_RE.search(block)
        classical_cp = float(classical_match.group(1)) if classical_match else None
        parsed[pos] = HceEntry(
            status='ok',
            phase=ph,
            classical_cp=classical_cp,
            terms=terms,
            engine_id=engine_id,
        )
    return parsed


def _evaluate_batch(binary: Path, engine_id: str, batch: Sequence[Position]) -> dict[Position, HceEntry]:
    lines = ['setoption name Use NNUE value false', 'isready']
    for pos in batch:
        lines.append(f'position fen {pos} 0 1')
        lines.append('eval')
    lines.append('quit')
    proc = subprocess.run(
        [str(binary)],
        input='\n'.join(lines) + '\n',
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'Stockfish exited with code {proc.returncode}: {proc.stderr.strip()}')
    return parse_eval_output(proc.stdout, batch, engine_id=engine_id)


def evaluate_positions(
    binary: Path,
    positions: Sequence[Position],
    *,
    engine_id: str | None = None,
    batch_size: int = BATCH_SIZE,
    workers: int | None = None,
) -> dict[Position, HceEntry]:
    """Run Stockfish 16 static classical `eval` across `positions` in batches."""
    unique = list(dict.fromkeys(positions))
    if not unique:
        return {}
    resolved_id = engine_id or probe_binary(binary)
    batches = [unique[i : i + batch_size] for i in range(0, len(unique), batch_size)]
    effective_workers = (
        workers
        if workers is not None
        else (min(MAX_ENGINE_WORKERS, os.cpu_count() or 1, len(batches)) if len(unique) >= PARALLEL_THRESHOLD else 1)
    )
    result: dict[Position, HceEntry] = {}
    if effective_workers <= 1 or len(batches) <= 1:
        for batch in batches:
            result.update(_evaluate_batch(binary, resolved_id, batch))
        return result
    with ThreadPoolExecutor(max_workers=effective_workers) as pool:
        for partial in pool.map(lambda b: _evaluate_batch(binary, resolved_id, b), batches):
            result.update(partial)
    return result


def _normalize_pv_uci(position: Position, uci: str) -> str:
    if uci in CASTLING_UCI and CASTLING_FLAG[uci] in position.split(' ')[2]:
        return CASTLING_UCI[uci]
    return uci


def resolve_quiet_target(
    position: Position,
    parent_position: Position | None,
    move_uci: str | None,
    color: bool,
    cloud_eval: Mapping[str, Any] | None = None,
    *,
    min_plies: int = PV_MIN_PLIES,
    max_plies: int = PV_MAX_PLIES,
    board_flags: dict[Position, tuple[bool, bool]] | None = None,
) -> tuple[Position | None, str, int, str]:
    """Walk `cloud_eval`'s principal variation to the first quiet non-terminal board at `ply >= min_plies`.

    Returns `(target_position, source, plies_walked, pv_san)`. `source` is `'pv'` when resolved along the PV,
    `'leaf'` when evaluated at ply 0 (no PV or no later quiet PV board), `'pv_terminal'` when the PV reaches a
    terminal game result before settling, or the ply-0 non-quiet classification (`'in_check'`,
    `'pending_recapture'`, `'tactical_capture'`).
    """
    if cloud_eval and cloud_eval.get('pvs'):
        line = cloud_eval['pvs'][0].get('line', '')
        if line:
            board = chess.Board(position + ' 0 1')
            moves = line.split()[:max_plies]
            states: list[tuple[Position, Position | None, str | None, list[str]]] = [
                (position, parent_position, move_uci, [])
            ]
            san_prefix: list[str] = []
            for raw_uci in moves:
                cur = canonical(board)
                uci = _normalize_pv_uci(cur, raw_uci)
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    break
                if move not in board.legal_moves:
                    break
                san_prefix.append(board.san(move))
                board.push(move)
                nxt = canonical(board)
                if owner_outcome(nxt, color) is not None:
                    return None, 'pv_terminal', len(san_prefix), ' '.join(san_prefix)
                states.append((nxt, cur, uci, list(san_prefix)))
            for idx in range(min_plies, len(states)):
                pos_i, par_i, mv_i, sans_i = states[idx]
                if classify_leaf(pos_i, par_i, mv_i, board_flags=board_flags) == 'quiet':
                    return pos_i, 'pv', idx, ' '.join(sans_i)
            for idx in range(min(min_plies, len(states)) - 1, 0, -1):
                pos_i, par_i, mv_i, sans_i = states[idx]
                if classify_leaf(pos_i, par_i, mv_i, board_flags=board_flags) == 'quiet':
                    return pos_i, 'pv', idx, ' '.join(sans_i)
    status0 = classify_leaf(position, parent_position, move_uci, board_flags=board_flags)
    if status0 == 'quiet':
        return position, 'leaf', 0, ''
    return None, status0, 0, ''


def _default_evals_store() -> Path:
    from . import evals as evals_module

    return Path(evals_module.STORE)


def _load_cloud_evals(
    positions: Iterable[Position], evals_store: str | Path | None = None
) -> dict[Position, Mapping[str, Any]]:
    from .evals import Store as EvalStore

    path = _default_evals_store() if evals_store is None else Path(evals_store)
    if not path.exists():
        return {}
    keys = sorted(set(positions))
    if not keys:
        return {}
    with EvalStore(path, read_only=True) as store:
        return dict(store.read(keys))


def wanted_quiet_positions(
    preparations: Iterable[JsonObject],
    colors: Iterable[bool],
    *,
    evals_store: str | Path | None = None,
) -> list[Position]:
    """Every unique quiet PV-horizon (or fallback leaf) position across the given preparation analyses."""
    prep_list = list(preparations)
    color_list = list(colors)
    stop_positions: set[Position] = set()
    for prep, color in zip(prep_list, color_list):
        for scope in prep.get('scopes', []):
            for stop in scope.get('stops', []):
                if stop.get('type') not in ('deviation', 'theory_leaf'):
                    continue
                pos = stop.get('position')
                if pos and stop.get('reach') and stop.get('score') is not None and owner_outcome(pos, color) is None:
                    stop_positions.add(pos)
    cloud = _load_cloud_evals(stop_positions, evals_store=evals_store)
    board_flags: dict[Position, tuple[bool, bool]] = {}
    target_cache: dict[tuple[Position, Position | None, str | None, bool], Position | None] = {}
    wanted: set[Position] = set()
    for prep, color in zip(prep_list, color_list):
        for scope in prep.get('scopes', []):
            for stop in scope.get('stops', []):
                if stop.get('type') not in ('deviation', 'theory_leaf'):
                    continue
                pos = stop.get('position')
                if not pos or not stop.get('reach') or stop.get('score') is None:
                    continue
                if owner_outcome(pos, color) is not None:
                    continue
                key = (pos, stop.get('parent_position'), stop.get('move'), color)
                if key not in target_cache:
                    tgt, _, _, _ = resolve_quiet_target(
                        pos,
                        stop.get('parent_position'),
                        stop.get('move'),
                        color,
                        cloud.get(pos),
                        board_flags=board_flags,
                    )
                    target_cache[key] = tgt
                tgt = target_cache[key]
                if tgt is not None:
                    wanted.add(tgt)
    return sorted(wanted)


def sync_positions(
    positions: Iterable[Position],
    *,
    store_path: str | Path | None = None,
    stockfish: str | Path | None = None,
) -> JsonObject:
    """Populate the local HCE SQLite store with any missing positions from `positions`."""
    path = Path(STORE if store_path is None else store_path)
    unique = sorted(set(positions))
    if not unique:
        return dict(status='reused', total=0, cached=0, evaluated=0, store=str(path.resolve()))
    cached: dict[Position, HceEntry] = {}
    if path.exists():
        with HceStore(path, read_only=True) as store:
            cached = store.read(unique)
    missing = [pos for pos in unique if pos not in cached]
    if not missing:
        return dict(
            status='reused',
            total=len(unique),
            cached=len(cached),
            evaluated=0,
            store=str(path.resolve()),
        )
    resolved = resolve_binary(stockfish)
    if resolved is None:
        return dict(
            status='unavailable',
            total=len(unique),
            cached=len(cached),
            evaluated=0,
            missing=len(missing),
            store=str(path.resolve()),
        )
    binary, engine_id = resolved
    evaluated = evaluate_positions(binary, missing, engine_id=engine_id)
    with HceStore(path) as store:
        store.put_many(evaluated)
    return dict(
        status='built',
        total=len(unique),
        cached=len(cached),
        evaluated=len(evaluated),
        engine_id=engine_id,
        binary=str(binary.resolve()),
        store=str(path.resolve()),
    )


def sync_reports(
    report_paths: Sequence[str | Path],
    *,
    store_path: str | Path | None = None,
    stockfish: str | Path | None = None,
    evals_store: str | Path | None = None,
) -> JsonObject:
    """Sync quiet PV-horizon (or fallback leaf) positions from saved preparation analyses."""
    preps: list[JsonObject] = []
    colors: list[bool] = []
    for report_path in report_paths:
        p = Path(report_path)
        prep_path = p.with_suffix('.preparation.json')
        if not prep_path.is_file():
            continue
        prep = json.loads(prep_path.read_text(encoding='utf-8'))
        preps.append(prep)
        colors.append(prep.get('color') == 'white')
    positions = wanted_quiet_positions(preps, colors, evals_store=evals_store)
    return sync_positions(positions, store_path=store_path, stockfish=stockfish)


def _blend(mg: float | None, eg: float | None, ph: float) -> float | None:
    if mg is None or eg is None:
        return None
    return mg * ph + eg * (1.0 - ph)


def _owner_factor_values(
    entry: HceEntry, color: bool
) -> tuple[dict[str, tuple[float | None, float | None, float]], dict[str, float]]:
    """Compute phase-blended owner-relative `(own, opp, net)` for each grouped factor and all 13 raw terms."""
    ph = entry['phase']
    terms = entry['terms']
    sign = 1.0 if color else -1.0

    raw_net: dict[str, float] = {}
    for name in RAW_TERMS:
        tv = terms.get(name)
        if tv is None:
            raw_net[name] = 0.0
        else:
            blended = _blend(tv['total_mg'], tv['total_eg'], ph)
            raw_net[name] = sign * (blended if blended is not None else 0.0)

    grouped: dict[str, tuple[float | None, float | None, float]] = {}
    for key, _, members, side_split in FACTORS:
        net = sum(raw_net[m] for m in members)
        if not side_split:
            grouped[key] = (None, None, net)
            continue
        own_total = 0.0
        opp_total = 0.0
        for m in members:
            tv = terms.get(m)
            if tv is None:
                continue
            w = _blend(tv['white_mg'], tv['white_eg'], ph) or 0.0
            b = _blend(tv['black_mg'], tv['black_eg'], ph) or 0.0
            if color:
                own_total += w
                opp_total += b
            else:
                own_total += b
                opp_total += w
        grouped[key] = (own_total, opp_total, net)
    return grouped, raw_net


def _weighted_quantile(items: Sequence[tuple[float, float]], q: float) -> float:
    ordered = sorted(items, key=lambda pair: pair[0])
    total = sum(w for _, w in ordered)
    if total <= 0:
        return 0.0
    target = q * total
    acc = 0.0
    for value, weight in ordered:
        acc += weight
        if acc >= target:
            return value
    return ordered[-1][0]


def _distribution(items: Sequence[tuple[float, float]]) -> JsonObject:
    total = sum(w for _, w in items)
    if total <= 0:
        return dict(mean=None, sd=None, p10=None, p50=None, p90=None)
    mean = sum(v * w for v, w in items) / total
    variance = sum(w * (v - mean) ** 2 for v, w in items) / total
    return dict(
        mean=mean,
        sd=math.sqrt(max(0.0, variance)),
        p10=_weighted_quantile(items, 0.10),
        p50=_weighted_quantile(items, 0.50),
        p90=_weighted_quantile(items, 0.90),
    )


def _summarize_scope(
    scope: JsonObject,
    color: bool,
    entries: Mapping[Position, HceEntry],
    *,
    board_flags: dict[Position, tuple[bool, bool]],
    cloud: Mapping[Position, Mapping[str, Any]] | None = None,
    target_cache: dict[tuple[Position, Position | None, str | None], tuple[Position | None, str, int, str]]
    | None = None,
    overall_means: Mapping[str, float] | None = None,
) -> JsonObject:
    total_reach = 0.0
    quiet_reach = 0.0
    pv_reach = 0.0
    leaf_fallback_reach = 0.0
    pv_plies_acc = 0.0
    excluded_in_check = 0.0
    excluded_recapture = 0.0
    excluded_tactical = 0.0
    excluded_pv_terminal = 0.0
    missing_reach = 0.0

    # Aggregate leaves by canonical stopping position so extreme-leaf tables never duplicate transpositions.
    leaf_rows: dict[Position, JsonObject] = {}
    factor_net: dict[str, list[tuple[float, float]]] = {key: [] for key in FACTOR_KEYS}
    factor_own: dict[str, list[tuple[float, float]]] = {key: [] for key, _, _, split in FACTORS if split}
    factor_opp: dict[str, list[tuple[float, float]]] = {key: [] for key, _, _, split in FACTORS if split}
    raw_acc: dict[str, float] = {name: 0.0 for name in RAW_TERMS}
    classical_items: list[tuple[float, float]] = []
    phase_acc = 0.0
    cloud_map = cloud or {}

    for stop in scope.get('stops', []):
        if stop.get('type') not in ('deviation', 'theory_leaf'):
            continue
        pos = stop.get('position')
        reach = stop.get('reach', 0.0)
        if not pos or not reach or stop.get('score') is None:
            continue
        if owner_outcome(pos, color) is not None:
            continue
        total_reach += reach
        parent_pos = stop.get('parent_position')
        move_uci = stop.get('move')
        cache_key = (pos, parent_pos, move_uci)
        if target_cache is not None and cache_key in target_cache:
            target, source, pv_plies, pv_san = target_cache[cache_key]
        else:
            target, source, pv_plies, pv_san = resolve_quiet_target(
                pos,
                parent_pos,
                move_uci,
                color,
                cloud_map.get(pos),
                board_flags=board_flags,
            )
            if target_cache is not None:
                target_cache[cache_key] = (target, source, pv_plies, pv_san)
        if source == 'in_check':
            excluded_in_check += reach
            continue
        if source == 'pending_recapture':
            excluded_recapture += reach
            continue
        if source == 'tactical_capture':
            excluded_tactical += reach
            continue
        if source == 'pv_terminal' or target is None:
            excluded_pv_terminal += reach
            continue
        entry = entries.get(target)
        if entry is None or entry['status'] != 'ok' or not entry['terms']:
            missing_reach += reach
            continue

        grouped, raw_net = _owner_factor_values(entry, color)
        quiet_reach += reach
        if source == 'pv':
            pv_reach += reach
            pv_plies_acc += reach * pv_plies
        else:
            leaf_fallback_reach += reach
        phase_acc += reach * entry['phase']
        for name, val in raw_net.items():
            raw_acc[name] += reach * val
        if entry['classical_cp'] is not None:
            sign = 1.0 if color else -1.0
            classical_items.append((sign * entry['classical_cp'], reach))
        for key, _, _, side_split in FACTORS:
            own_v, opp_v, net_v = grouped[key]
            factor_net[key].append((net_v, reach))
            if side_split and own_v is not None and opp_v is not None:
                factor_own[key].append((own_v, reach))
                factor_opp[key].append((opp_v, reach))

        existing = leaf_rows.get(pos)
        if existing is None:
            leaf_rows[pos] = dict(
                position=pos,
                evaluated_position=target,
                source=source,
                pv_plies=pv_plies,
                pv_san=pv_san,
                line=stop['line'],
                reach=reach,
                primary_reach=reach,
                chapter_attribution=stop.get('chapter_attribution'),
                king_safety_net=grouped['king_safety'][2],
                king_safety_own=grouped['king_safety'][0],
                king_safety_opp=grouped['king_safety'][1],
                piece_activity_net=grouped['piece_activity'][2],
                piece_activity_own=grouped['piece_activity'][0],
                piece_activity_opp=grouped['piece_activity'][1],
                threats_net=grouped['threats'][2],
                space_net=grouped['space'][2],
                pawns_net=grouped['pawns'][2],
                material_psqt_net=grouped['material_psqt'][2],
            )
        else:
            existing['reach'] += reach
            if reach > existing['primary_reach']:
                existing['primary_reach'] = reach
                existing['line'] = stop['line']
                existing['chapter_attribution'] = stop.get('chapter_attribution')

    if quiet_reach <= 0:
        return dict(
            id=scope['id'],
            status=Status.UNRESOLVED_EVIDENCE,
            total_reach=total_reach,
            quiet_reach=0.0,
            pv_reach=0.0,
            leaf_fallback_reach=0.0,
            mean_pv_plies=None,
            quiet_coverage=0.0 if total_reach > 0 else None,
            excluded_in_check_reach=excluded_in_check,
            excluded_recapture_reach=excluded_recapture,
            excluded_tactical_reach=excluded_tactical,
            excluded_pv_terminal_reach=excluded_pv_terminal,
            missing_reach=missing_reach,
            quiet_positions=0,
            mean_phase=None,
            classical=_distribution([]),
            factors={},
            raw_terms={},
            extremes={},
        )

    factors_out: dict[str, JsonObject] = {}
    for key, label, _, side_split in FACTORS:
        net_dist = _distribution(factor_net[key])
        item: JsonObject = dict(
            label=label,
            side_split=side_split,
            net=net_dist,
        )
        if side_split:
            item['own'] = _distribution(factor_own[key])
            item['opponent'] = _distribution(factor_opp[key])
        if overall_means is not None and key in overall_means and net_dist['mean'] is not None:
            item['delta_vs_overall'] = net_dist['mean'] - overall_means[key]
        factors_out[key] = item

    # Select representative extreme quiet leaves (filtering ultra-rare noise when common quiet leaves exist).
    min_reach = OVERALL_EXTREME_MIN_REACH if scope['id'] == 'overall' else CHAPTER_EXTREME_MIN_REACH
    candidates = [row for row in leaf_rows.values() if row['reach'] >= min_reach]
    if not candidates:
        candidates = list(leaf_rows.values())
    for row in candidates:
        row.pop('primary_reach', None)

    ks_own_median = float(factors_out['king_safety']['own']['p50'])
    ks_own_p10 = float(factors_out['king_safety']['own']['p10'])
    ks_own_p90 = float(factors_out['king_safety']['own']['p90'])
    act_net_median = float(factors_out['piece_activity']['net']['p50'])

    # Exposed own king: quiet leaves below median own king safety, weighted by reach * shortfall.
    exposed = [r for r in candidates if r['king_safety_own'] < ks_own_median - 0.05]
    if not exposed:
        exposed = sorted(candidates, key=lambda r: (r['king_safety_own'], -r['reach'], r['position']))[:EXTREME_LIMIT]
    else:
        exposed = sorted(
            exposed,
            key=lambda r: (-(r['reach'] * (ks_own_median - r['king_safety_own'])), r['king_safety_own'], r['position']),
        )[:EXTREME_LIMIT]

    # Safest own king (shown on chapter pages to contrast quiet vs sharp branches when range is wide).
    safest = sorted(
        (r for r in candidates if r['king_safety_own'] >= ks_own_median),
        key=lambda r: (
            -(r['reach'] * (r['king_safety_own'] - ks_own_p10 + 0.05)),
            -r['king_safety_own'],
            r['position'],
        ),
    )[:EXTREME_LIMIT]

    # Lowest piece activity: quiet leaves below median net activity, weighted by reach * shortfall.
    passive = [r for r in candidates if r['piece_activity_net'] < act_net_median - 0.05]
    if not passive:
        passive = sorted(candidates, key=lambda r: (r['piece_activity_net'], -r['reach'], r['position']))[
            :EXTREME_LIMIT
        ]
    else:
        passive = sorted(
            passive,
            key=lambda r: (
                -(r['reach'] * (act_net_median - r['piece_activity_net'])),
                r['piece_activity_net'],
                r['position'],
            ),
        )[:EXTREME_LIMIT]

    # Clean output copies without mutating shared dicts.
    def _clean_leaf(r: JsonObject) -> JsonObject:
        return dict(
            position=r['position'],
            evaluated_position=r['evaluated_position'],
            source=r['source'],
            pv_plies=r['pv_plies'],
            pv_san=r['pv_san'],
            line=r['line'],
            reach=r['reach'],
            chapter_attribution=r.get('chapter_attribution'),
            king_safety_net=r['king_safety_net'],
            king_safety_own=r['king_safety_own'],
            king_safety_opp=r['king_safety_opp'],
            piece_activity_net=r['piece_activity_net'],
            piece_activity_own=r['piece_activity_own'],
            piece_activity_opp=r['piece_activity_opp'],
            threats_net=r['threats_net'],
            space_net=r['space_net'],
            pawns_net=r['pawns_net'],
            material_psqt_net=r['material_psqt_net'],
        )

    extremes: JsonObject = dict(
        exposed_king=[_clean_leaf(r) for r in exposed],
        safest_king=[_clean_leaf(r) for r in safest] if (ks_own_p90 - ks_own_p10) >= 0.25 else [],
        lowest_activity=[_clean_leaf(r) for r in passive],
    )

    return dict(
        id=scope['id'],
        status=Status.RESOLVED,
        total_reach=total_reach,
        quiet_reach=quiet_reach,
        pv_reach=pv_reach,
        leaf_fallback_reach=leaf_fallback_reach,
        mean_pv_plies=pv_plies_acc / pv_reach if pv_reach > 0 else None,
        quiet_coverage=quiet_reach / total_reach if total_reach > 0 else None,
        excluded_in_check_reach=excluded_in_check,
        excluded_recapture_reach=excluded_recapture,
        excluded_tactical_reach=excluded_tactical,
        excluded_pv_terminal_reach=excluded_pv_terminal,
        missing_reach=missing_reach,
        quiet_positions=len(leaf_rows),
        mean_phase=phase_acc / quiet_reach,
        classical=_distribution(classical_items),
        factors=factors_out,
        raw_terms={name: val / quiet_reach for name, val in raw_acc.items()},
        extremes=extremes,
    )


def analyze(
    path: str | Path,
    cache: str | Path = DEFAULT_CACHE,
    store: str | Path | None = None,
    evals_store: str | Path | None = None,
) -> JsonObject:
    """Compute Stockfish 16 HCE positional profiles for overall and every chapter from the HCE store."""
    del cache  # preparation companion already carries all stopping positions, lines and attribution
    analysis = AnalysisContext(path, companions=('preparation',))
    color = analysis.color
    preparation = analysis.companions['preparation']
    store_path = Path(STORE if store is None else store)
    evals_path = _default_evals_store() if evals_store is None else Path(evals_store)
    board_flags: dict[Position, tuple[bool, bool]] = {}

    stop_positions: set[Position] = set()
    for scope in preparation.get('scopes', []):
        for stop in scope.get('stops', []):
            if stop.get('type') not in ('deviation', 'theory_leaf'):
                continue
            pos = stop.get('position')
            if pos and stop.get('reach') and stop.get('score') is not None and owner_outcome(pos, color) is None:
                stop_positions.add(pos)

    cloud = _load_cloud_evals(stop_positions, evals_store=evals_path)
    target_cache: dict[tuple[Position, Position | None, str | None], tuple[Position | None, str, int, str]] = {}
    wanted: set[Position] = set()
    for scope in preparation.get('scopes', []):
        for stop in scope.get('stops', []):
            if stop.get('type') not in ('deviation', 'theory_leaf'):
                continue
            pos = stop.get('position')
            if not pos or not stop.get('reach') or stop.get('score') is None:
                continue
            if owner_outcome(pos, color) is not None:
                continue
            key = (pos, stop.get('parent_position'), stop.get('move'))
            if key not in target_cache:
                target_cache[key] = resolve_quiet_target(
                    pos,
                    stop.get('parent_position'),
                    stop.get('move'),
                    color,
                    cloud.get(pos),
                    board_flags=board_flags,
                )
            tgt = target_cache[key][0]
            if tgt is not None:
                wanted.add(tgt)

    entries: dict[Position, HceEntry] = {}
    if store_path.exists() and wanted:
        with HceStore(store_path, read_only=True) as hce_store:
            entries = hce_store.read(sorted(wanted))

    engine_ids = sorted({e['engine_id'] for e in entries.values() if e.get('engine_id')})
    scopes_out: list[JsonObject] = []
    overall_means: dict[str, float] | None = None
    for scope in preparation.get('scopes', []):
        summary = _summarize_scope(
            scope,
            color,
            entries,
            board_flags=board_flags,
            cloud=cloud,
            target_cache=target_cache,
            overall_means=None if scope['id'] == 'overall' else overall_means,
        )
        if scope['id'] == 'overall' and summary['status'] == Status.RESOLVED:
            overall_means = {
                k: float(v['net']['mean']) for k, v in summary['factors'].items() if v['net'].get('mean') is not None
            }
        scopes_out.append(summary)

    resolved = bool(scopes_out and scopes_out[0]['status'] == Status.RESOLVED)
    analysis.require_source('hce analysis')
    return dict(
        color=analysis.saved['color'],
        status=Status.RESOLVED if resolved else Status.UNRESOLVED_EVIDENCE,
        scopes=scopes_out,
        manifest=analysis.companion_manifest(
            supporting_sha256=analysis.companion_hashes,
            hce=dict(
                store=str(store_path.resolve()),
                evals_store=str(evals_path.resolve()) if evals_path.exists() else None,
                positions=len(entries),
                engine_ids=engine_ids,
                pv_horizon=dict(min_plies=PV_MIN_PLIES, max_plies=PV_MAX_PLIES),
                quiet_filter=(
                    'first quiet non-terminal board at least 6 plies (up to 12) down the stored Lichess cloud PV, '
                    'falling back to an earlier quiet PV board or quiet leaf when no PV is stored; quiet excludes '
                    'checks, pending recaptures on the incoming capture square, and captures/promotions with SEE > 0'
                ),
                phase_blending='Stockfish 16 non-pawn material phase interpolation between MG and EG',
                factors={key: list(members) for key, _, members, _ in FACTORS},
            ),
        ),
    )


def main() -> None:
    def configure(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            '--stockfish',
            type=Path,
            default=None,
            help=f'Path to Stockfish 16 binary (default: ${ENV_BINARY} or auto-detected under {STOCKFISH_DIR})',
        )
        parser.add_argument(
            '--no-sync',
            action='store_true',
            help='Use only cached HCE entries without invoking Stockfish 16',
        )

    def run_stage(
        path: str | Path, cache: str | Path, *, stockfish: Path | None = None, no_sync: bool = False
    ) -> JsonObject:
        if not no_sync:
            sync_reports([path], stockfish=stockfish)
        return analyze(path, cache)

    def options(_parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
        return dict(stockfish=args.stockfish, no_sync=args.no_sync)

    stage_main('hce', run_stage, __doc__, configure, options)


if __name__ == '__main__':
    main()
