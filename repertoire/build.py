"""Build both repertoires in one process: fetch every Explorer table first, then run each stage offline,
reusing verified unchanged analyses."""

import argparse
import hashlib
import json
import os
import stat as stat_mod
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import zstandard

from . import (
    budget,
    changes,
    chapter_order,
    character,
    compare,
    engine,
    evals,
    fetch,
    hce,
    openings,
    position_correlations,
    preparation,
    rating_correlations,
    ratings,
    report_insights,
    studies,
    vulnerabilities,
)
from . import score as scoring
from .attribution import write_bytes
from .context import DEFAULT_CACHE, write_companion
from .explorer import add_token_option, apply_token_file, observe_cache
from .layout import data_json_bytes, report_directory
from .render import defer_report_outputs
from .report.generate import generate, page_names
from .schema import JsonObject
from .session import (
    activate_worker_session,
    build_session,
    current_session,
    read_json_and_sha256,
    record_written_json_bytes,
)

# Comparisons never affect the repertoire's own analyses; only their own step depends on this code.
COMPARISON_CODE = ('compare.py', 'alternatives.py')
FAMILIES = ('vulnerabilities', 'preparation', 'character', 'ratings', 'openings', 'insights', 'engine', 'hce')
DEPENDENCIES = {
    'ratings': ('preparation',),
    'insights': ('preparation', 'character', 'vulnerabilities', 'openings'),
    'engine': ('preparation', 'vulnerabilities'),
    'hce': ('preparation',),
}
MODULES = dict(
    vulnerabilities=vulnerabilities,
    preparation=preparation,
    character=character,
    ratings=ratings,
    openings=openings,
    insights=report_insights,
    engine=engine,
    hce=hce,
)
# Only auto-parallelize when total source PGN size justifies spawning worker processes.
_AUTO_PARALLEL_MIN_BYTES = 4096
# Bound per-worker in-memory JSON caching so parallel workers keep score JSONs warm without hoarding giant companions.
_WORKER_JSON_CACHE_LIMIT = 16 * 1024 * 1024


def default_workers() -> int:
    """Default worker count for parallel offline stages."""
    return max(1, min(os.cpu_count() or 1, 6))


def _resolve_workers(workers: int | None, pgns: Sequence[str | Path]) -> int:
    if workers is not None:
        if workers < 1:
            raise ValueError(f'workers must be at least 1: {workers}')
        return workers
    total_bytes = sum(Path(p).stat().st_size for p in pgns if Path(p).is_file())
    if total_bytes < _AUTO_PARALLEL_MIN_BYTES:
        return 1
    return default_workers()


def _init_worker(evals_store: str, evals_export: str, evals_index: str, hce_store: str, hce_stockfish_dir: str) -> None:
    evals.STORE = Path(evals_store)
    evals.EXPORT = Path(evals_export)
    evals.INDEX = Path(evals_index)
    hce.STORE = Path(hce_store)
    hce.STOCKFISH_DIR = Path(hce_stockfish_dir)
    activate_worker_session(max_cached_json_bytes=_WORKER_JSON_CACHE_LIMIT)


def _execute_task(task: tuple[Any, ...]) -> Any:
    kind = task[0]
    if kind == 'score':
        return scoring.analyze(argparse.Namespace(**task[1]))
    if kind == 'evals_import':
        _, paths_str, cache, source_file_str = task
        return evals.sync_reports(
            [Path(p) for p in paths_str], cache, export_path=Path(source_file_str), rebuild_stale_index=False
        )
    if kind == 'hce_sync':
        _, paths_str, stockfish_str = task
        return hce.sync_reports([Path(p) for p in paths_str], stockfish=Path(stockfish_str) if stockfish_str else None)
    if kind == 'family':
        _, family, path_str, cache = task
        path = Path(path_str)
        value = MODULES[family].analyze(path, cache)
        write_companion(path, family, value)
        return None
    if kind == 'budget':
        _, path_str, cache, move_budget, order, keep_cfg, notations = task
        budget.run(Path(path_str), cache, move_budget, order, keep=keep_cfg, notations=notations)
        return None
    if kind == 'correlations':
        _, paths_str, output_str, cache = task
        position_correlations.analyze([Path(p) for p in paths_str], Path(output_str), cache=cache)
        return None
    if kind == 'rating_correlations':
        _, paths_str, output_str = task
        write_json(Path(output_str), rating_correlations.analyze([Path(p) for p in paths_str]))
        return None
    if kind == 'comparison':
        _, entry, score_str, cache, offline = task
        compare.run(
            entry['sources'],
            color=entry['color'],
            score=Path(score_str),
            entry=entry.get('entry'),
            name=entry['name'],
            cache=cache,
            offline=offline,
            export=False,
        )
        return None
    raise ValueError(f'Unknown build task kind: {kind!r}')


def _run_worker_task(task: tuple[Any, ...]) -> tuple[list[str], float, Any]:
    started = time.perf_counter()
    with defer_report_outputs(), observe_cache() as watched:
        extra = _execute_task(task)
    return sorted(str(p) for p in watched), time.perf_counter() - started, extra


@dataclass
class _StepSpec:
    name: str
    deps: tuple[str, ...]
    priority: int
    inputs: Callable[[], Mapping[str, Any]]
    outputs: Sequence[Path]
    task: tuple[Any, ...]
    optional: bool = False
    is_evals_import: bool = False
    is_hce_sync: bool = False


# File hashes for the current build run, keyed by path, size and modification time. One build
# checks the same inputs and roughly a thousand cache files for every stage. Builder clears this at
# the start of a run and forgets each stage's outputs before rewriting them, so a file replaced
# within the clock's resolution is never mistaken for its previous version.
_digests: dict[tuple[str, int, int], str] = {}
_resolved: dict[str, str] = {}


def _resolve(path: str | Path) -> str:
    session = current_session()
    if session is not None:
        return session.resolve(path)
    key = os.fspath(path)
    resolved = _resolved.get(key)
    if resolved is None:
        resolved = str(Path(key).resolve())
        _resolved[key] = resolved
        _resolved[resolved] = resolved
    return resolved


def forget(paths: Iterable[str | Path]) -> None:
    session = current_session()
    if session is not None:
        session.forget(paths)
    names = {_resolve(p) for p in paths}
    for identity in [i for i in _digests if i[0] in names]:
        del _digests[identity]


def _digest_resolved(resolved: str) -> str | None:
    session = current_session()
    if session is not None:
        return session.digest(resolved)
    try:
        st = os.stat(resolved)
    except FileNotFoundError:
        return None
    if not stat_mod.S_ISREG(st.st_mode):
        return None
    identity = (resolved, st.st_size, st.st_mtime_ns)
    if identity not in _digests:
        _digests[identity] = hashlib.sha256(Path(resolved).read_bytes()).hexdigest()
    return _digests[identity]


def digest(path: str | Path) -> str | None:
    return _digest_resolved(_resolve(path))


def file_inputs(paths: Iterable[str | Path]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for path in paths:
        resolved = _resolve(path)
        result[resolved] = _digest_resolved(resolved)
    return result


def write_json(path: str | Path, value: Any, *, cache: bool = True) -> None:
    raw = data_json_bytes(value)
    write_bytes(path, raw)
    if cache:
        record_written_json_bytes(path, raw, value)


def code_inputs(presentation: bool = False) -> dict[str, str | None]:
    """Source files whose changes invalidate saved analyses, or with `presentation` also the rendered pages."""
    package = Path(__file__).parent
    # The glossary is rendered into the full report, so editing it re-renders the pages.
    rendering = [
        package / 'render.py',
        *sorted((package / 'report').glob('*.py')),
        package / 'report' / 'definitions.md',
    ]
    # Study export, table fetching, change diffing and the command dispatcher never affect analyses or rendering.
    excluded = ('studies.py', 'fetch.py', 'cli.py', 'render.py', 'changes.py', *COMPARISON_CODE)
    files = [p for p in sorted(package.glob('*.py')) if p.name not in excluded]
    # Bundled opening names label the opening analyses.
    files += sorted((package / 'data').rglob('*.tsv'))
    if presentation:
        files += rendering
    # Changes to pinned dependencies invalidate numerical analyses as well.
    files += [p for p in (package.parent / 'uv.lock', package.parent / 'pyproject.toml') if p.exists()]
    return file_inputs(files)


class Builder:
    """Checkpoint completed stages; failed stages never acquire a valid record."""

    def __init__(self, state_path: str | Path, force: bool = False) -> None:
        self.path, self.force = Path(state_path), force
        try:
            self.state: JsonObject = json.loads(self.path.read_text(encoding='utf-8'))
            if self.state.get('version') != 1 or not isinstance(self.state.get('steps'), dict):
                self.state = {}
        except (FileNotFoundError, ValueError):
            self.state = {}
        self.state.setdefault('version', 1)
        self.state.setdefault('steps', {})
        self.timings: list[JsonObject] = []
        _digests.clear()
        _resolved.clear()

    def step(
        self,
        name: str,
        inputs: Callable[[], Mapping[str, Any]],
        outputs: Sequence[str | Path],
        action: Callable[[], object],
    ) -> None:
        started = time.perf_counter()
        current = inputs()
        old = self.state['steps'].get(name, {})
        output_hashes = file_inputs(outputs)
        if (
            not self.force
            and old.get('inputs') == current
            and old.get('outputs') == output_hashes
            and all(output_hashes.values())
            and old.get('cache') == file_inputs(old.get('cache', {}))
        ):
            status = 'reused'
            print(f'Reusing {name}', flush=True)
        else:
            print(f'Building {name}', flush=True)
            if name in self.state['steps']:
                # Drop the record before executing: a failed or interrupted write
                # must not be trusted on a subsequent invocation.
                self.state['steps'].pop(name, None)
                write_json(self.path, self.state, cache=False)
            forget(outputs)
            with observe_cache() as watched:
                action()
            if current != inputs():
                raise ValueError(f'Inputs changed during {name}; rerun the batch')
            output_hashes = file_inputs(outputs)
            if not all(output_hashes.values()):
                raise ValueError(f'{name} did not produce all required outputs')
            self.state['steps'][name] = dict(inputs=current, outputs=output_hashes, cache=file_inputs(sorted(watched)))
            write_json(self.path, self.state, cache=False)
            status = 'built'
        self.timings.append(dict(step=name, status=status, seconds=time.perf_counter() - started))
        print(f'{name}: {status} in {self.timings[-1]["seconds"]:.2f}s', flush=True)


def _run_parallel_dag(
    runner: Builder,
    specs: Sequence[_StepSpec],
    workers: int,
    score_paths: Sequence[Path],
) -> set[str]:
    """Execute offline build steps across worker processes according to their dependency graph.

    All checkpoint reads/writes happen in the coordinator process so `.build-state.json` has a single writer.
    Returns the set of optional step names that failed and were skipped.
    """
    by_name = {spec.name: spec for spec in specs}
    done: set[str] = set()
    skipped: set[str] = set()
    in_flight: dict[Future[tuple[list[str], float, Any]], tuple[_StepSpec, Mapping[str, Any], float]] = {}
    active_names: set[str] = set()
    pool: ProcessPoolExecutor | None = None

    def is_reusable(spec: _StepSpec, current: Mapping[str, Any]) -> bool:
        old = runner.state['steps'].get(spec.name, {})
        if spec.is_evals_import:
            return old.get('inputs') == current and evals.STORE.is_file()
        if spec.is_hce_sync:
            return not runner.force and old.get('inputs') == current and hce.STORE.is_file()
        output_hashes = file_inputs(spec.outputs)
        return (
            not runner.force
            and old.get('inputs') == current
            and old.get('outputs') == output_hashes
            and all(output_hashes.values())
            and old.get('cache') == file_inputs(old.get('cache', {}))
        )

    def prepare_step(spec: _StepSpec) -> None:
        if spec.is_evals_import or spec.is_hce_sync:
            return
        print(f'Building {spec.name}', flush=True)
        if spec.name in runner.state['steps']:
            runner.state['steps'].pop(spec.name, None)
            write_json(runner.path, runner.state, cache=False)
        forget(spec.outputs)

    def finish_step(
        spec: _StepSpec, current: Mapping[str, Any], started: float, watched: Sequence[str], extra: Any
    ) -> None:
        if spec.is_evals_import:
            if extra['status'] in ('built', 'reused'):
                forget([evals.STORE])
                seconds = time.perf_counter() - started
                updated_inputs = dict(current, files=file_inputs([*score_paths, evals.STORE]))
                runner.state['steps'][spec.name] = dict(inputs=updated_inputs, outputs={}, cache={})
                write_json(runner.path, runner.state, cache=False)
                runner.timings.append(dict(step=spec.name, status=extra['status'], seconds=seconds))
                print(f'{spec.name}: {extra["status"]} in {seconds:.2f}s', flush=True)
            return
        if spec.is_hce_sync:
            if extra['status'] in ('built', 'reused'):
                forget([hce.STORE])
                seconds = time.perf_counter() - started
                prep_paths = [p.with_suffix('.preparation.json') for p in score_paths]
                updated_inputs = dict(current, files=file_inputs([*prep_paths, evals.STORE, hce.STORE]))
                runner.state['steps'][spec.name] = dict(inputs=updated_inputs, outputs={}, cache={})
                write_json(runner.path, runner.state, cache=False)
                runner.timings.append(dict(step=spec.name, status=extra['status'], seconds=seconds))
                print(f'{spec.name}: {extra["status"]} in {seconds:.2f}s', flush=True)
            return
        if current != spec.inputs():
            raise ValueError(f'Inputs changed during {spec.name}; rerun the batch')
        output_hashes = file_inputs(spec.outputs)
        if not all(output_hashes.values()):
            raise ValueError(f'{spec.name} did not produce all required outputs')
        runner.state['steps'][spec.name] = dict(
            inputs=current, outputs=output_hashes, cache=file_inputs(sorted(watched))
        )
        write_json(runner.path, runner.state, cache=False)
        seconds = time.perf_counter() - started
        runner.timings.append(dict(step=spec.name, status='built', seconds=seconds))
        print(f'{spec.name}: built in {seconds:.2f}s', flush=True)

    try:
        while len(done) < len(by_name):
            progressed = True
            to_run: list[tuple[_StepSpec, Mapping[str, Any], float]] = []
            while progressed:
                progressed = False
                ready = sorted(
                    (
                        spec
                        for spec in by_name.values()
                        if spec.name not in done
                        and spec.name not in active_names
                        and all(dep in done for dep in spec.deps)
                    ),
                    key=lambda spec: (spec.priority, spec.name),
                )
                to_run = []
                for spec in ready:
                    started = time.perf_counter()
                    current = spec.inputs()
                    if is_reusable(spec, current):
                        seconds = time.perf_counter() - started
                        runner.timings.append(dict(step=spec.name, status='reused', seconds=seconds))
                        print(f'Reusing {spec.name}\n{spec.name}: reused in {seconds:.2f}s', flush=True)
                        done.add(spec.name)
                        progressed = True
                        break
                    to_run.append((spec, current, started))

            if to_run:
                if pool is None and not in_flight and len(to_run) == 1:
                    spec, current, started = to_run[0]
                    try:
                        prepare_step(spec)
                        with observe_cache() as watched:
                            extra = _execute_task(spec.task)
                        finish_step(spec, current, started, sorted(str(p) for p in watched), extra)
                    except (ValueError, RuntimeError, FileNotFoundError) as exc:
                        if not spec.optional:
                            raise
                        print(f'Comparison {spec.name.removeprefix("comparison.")} skipped: {exc}', flush=True)
                        skipped.add(spec.name)
                    done.add(spec.name)
                    continue

                if pool is None:
                    pool = ProcessPoolExecutor(
                        max_workers=workers,
                        initializer=_init_worker,
                        initargs=(
                            str(evals.STORE),
                            str(evals.EXPORT),
                            str(evals.INDEX),
                            str(hce.STORE),
                            str(hce.STOCKFISH_DIR),
                        ),
                    )

                slots = workers - len(in_flight)
                for spec, current, started in to_run[:slots]:
                    prepare_step(spec)
                    active_names.add(spec.name)
                    future = pool.submit(_run_worker_task, spec.task)
                    in_flight[future] = (spec, current, started)

            if not in_flight:
                continue

            completed, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in completed:
                spec, current, started = in_flight.pop(future)
                active_names.discard(spec.name)
                try:
                    watched_paths, _, extra = future.result()
                except (ValueError, RuntimeError, FileNotFoundError) as exc:
                    if spec.optional:
                        print(f'Comparison {spec.name.removeprefix("comparison.")} skipped: {exc}', flush=True)
                        skipped.add(spec.name)
                        done.add(spec.name)
                        continue
                    for pending in in_flight:
                        pending.cancel()
                    raise
                except BaseException:
                    for pending in in_flight:
                        pending.cancel()
                    raise
                finish_step(spec, current, started, watched_paths, extra)
                done.add(spec.name)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return skipped


def build(
    white_pgn: str | Path,
    black_pgn: str | Path,
    *,
    white_config: str | Path | None = None,
    black_config: str | Path | None = None,
    directory: str | Path = 'reports/data',
    cache: str | Path = DEFAULT_CACHE,
    offline: bool = False,
    force: bool = False,
    comparisons: str | Path | None = None,
    import_evals: bool = True,
    evals_export: str | Path | None = None,
    sync_hce: bool = True,
    stockfish: str | Path | None = None,
    workers: int | None = None,
) -> JsonObject:
    started = time.perf_counter()
    pgns, configs = dict(white=white_pgn, black=black_pgn), dict(white=white_config, black=black_config)
    effective_workers = _resolve_workers(workers, (white_pgn, black_pgn))
    # Saved comparisons to rerun; the command line passes comparisons.json.
    saved = compare.load_registry(comparisons) if comparisons else []
    if not offline:
        # All network work happens here, so the stages below never wait on Lichess.
        for entry in saved:
            compare.load_inputs(entry['sources'], entry['name'], export=True)
        fetch.fetch(pgns, configs, cache, extra=compare.registry_tables(saved, pgns, configs))
    with build_session():
        return _build_offline(
            white_pgn,
            black_pgn,
            pgns,
            configs,
            saved,
            white_config=white_config,
            black_config=black_config,
            directory=directory,
            cache=cache,
            offline=offline,
            force=force,
            import_evals=import_evals,
            evals_export=evals_export,
            sync_hce=sync_hce,
            stockfish=stockfish,
            workers=effective_workers,
            started=started,
        )


def _build_offline(
    white_pgn: str | Path,
    black_pgn: str | Path,
    pgns: dict[str, str | Path],
    configs: dict[str, str | Path | None],
    saved: list[JsonObject],
    *,
    white_config: str | Path | None,
    black_config: str | Path | None,
    directory: str | Path,
    cache: str | Path,
    offline: bool,
    force: bool,
    import_evals: bool,
    evals_export: str | Path | None,
    sync_hce: bool,
    stockfish: str | Path | None,
    workers: int,
    started: float,
) -> JsonObject:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runner = Builder(directory / '.build-state.json', force)
    analysis_code, presentation_code = code_inputs(), code_inputs(presentation=True)
    package = Path(__file__).parent
    comparison_code = dict(presentation_code, **file_inputs([package / name for name in COMPARISON_CODE]))
    paths = [directory / f'{color}.json' for color in ('white', 'black')]
    cache = str(Path(cache).resolve())
    options = dict(
        command='run',
        cache=cache,
        offline=True,
        refresh=False,
        prior=[0.5, 0.5, 0.5],
        sparse_threshold=30,
        tolerance=1.0,
    )
    folder = report_directory(paths[0])
    results: list[Path] = []
    if workers > 1:
        source_file = evals.resolve_source(evals_export, rebuild_stale_index=True) if import_evals else None
        hce_binary = hce.resolve_binary(stockfish) if sync_hce else None
        specs: list[_StepSpec] = []
        for color, pgn, config, path in zip(
            ('white', 'black'), (white_pgn, black_pgn), (white_config, black_config), paths
        ):
            args_dict = dict(
                **options,
                color=color,
                pgn=str(Path(pgn).resolve()),
                config=str(Path(config).resolve()) if config else None,
                output=str(path.with_suffix('')),
            )
            specs.append(
                _StepSpec(
                    name=f'{color}.score',
                    deps=(),
                    priority=0,
                    inputs=cast(
                        Callable[[], JsonObject],
                        lambda args_dict=args_dict: dict(
                            code=analysis_code,
                            files=file_inputs([args_dict['pgn']]),
                            configuration=scoring.scored_configuration(scoring.load_config(args_dict['config'])),
                            color=args_dict['color'],
                            cache=cache,
                            prior=args_dict['prior'],
                            sparse_threshold=args_dict['sparse_threshold'],
                            tolerance=args_dict['tolerance'],
                        ),
                    ),
                    outputs=[path, path.with_suffix('.inspection.json')],
                    task=('score', args_dict),
                )
            )
        if source_file is not None:
            specs.append(
                _StepSpec(
                    name='evals.import',
                    deps=('white.score', 'black.score'),
                    priority=1,
                    inputs=cast(
                        Callable[[], JsonObject],
                        lambda source_file=source_file: dict(
                            code=file_inputs([package / 'evals.py', package / 'eval_index.py']),
                            files=file_inputs([*paths, evals.STORE]),
                            source=list(evals.source_identity(source_file)),
                            source_path=str(source_file.resolve()),
                        ),
                    ),
                    outputs=[],
                    task=('evals_import', [str(p) for p in paths], cache, str(source_file)),
                    is_evals_import=True,
                )
            )
        if hce_binary is not None:
            hce_exe, hce_engine_id = hce_binary
            prep_paths = [p.with_suffix('.preparation.json') for p in paths]
            hce_sync_deps = ['white.preparation', 'black.preparation']
            if source_file is not None:
                hce_sync_deps.append('evals.import')
            specs.append(
                _StepSpec(
                    name='hce.sync',
                    deps=tuple(hce_sync_deps),
                    priority=4,
                    inputs=cast(
                        Callable[[], JsonObject],
                        lambda hce_exe=hce_exe, hce_engine_id=hce_engine_id, prep_paths=prep_paths: dict(
                            code=file_inputs([package / 'hce.py']),
                            files=file_inputs([*prep_paths, evals.STORE, hce.STORE]),
                            engine_id=hce_engine_id,
                            binary=str(hce_exe.resolve()),
                        ),
                    ),
                    outputs=[],
                    task=('hce_sync', [str(p) for p in paths], str(hce_exe)),
                    is_hce_sync=True,
                )
            )
        family_priorities = dict(
            openings=2,
            vulnerabilities=3,
            character=3,
            preparation=3,
            ratings=4,
            hce=5,
            engine=6,
            insights=6,
        )
        for family in FAMILIES:
            for path in paths:
                color = path.stem
                required = [path] + [path.with_suffix(f'.{name}.json') for name in DEPENDENCIES.get(family, ())]
                deps = [f'{color}.score', *(f'{color}.{name}' for name in DEPENDENCIES.get(family, ()))]
                if family == 'engine':
                    required.append(evals.STORE)
                    if source_file is not None:
                        deps.append('evals.import')
                if family == 'hce':
                    required.extend((evals.STORE, hce.STORE))
                    if source_file is not None:
                        deps.append('evals.import')
                    if hce_binary is not None:
                        deps.append('hce.sync')
                specs.append(
                    _StepSpec(
                        name=f'{color}.{family}',
                        deps=tuple(deps),
                        priority=family_priorities[family],
                        inputs=cast(
                            Callable[[], JsonObject],
                            lambda required=required: dict(
                                code=analysis_code, files=file_inputs(required), cache=cache
                            ),
                        ),
                        outputs=[path.with_suffix(f'.{family}.json')],
                        task=('family', family, str(path), cache),
                    )
                )
        for color, config, path in zip(('white', 'black'), (white_config, black_config), paths):
            loaded = scoring.load_config(config)
            move_budget = budget.budget_from_config(loaded)
            order = chapter_order.order_from_config(loaded)
            keep_cfg = loaded.get(budget.KEEP_CONFIG_KEY, [])
            notations = budget.notations_from_config(loaded)
            budget_deps = [f'{color}.score']
            if source_file is not None and notations:
                budget_deps.append('evals.import')

            def make_budget_inputs(
                path: Path = path,
                move_budget: int = move_budget,
                order: str = order,
                keep_cfg: object = keep_cfg,
                notations: bool = notations,
            ) -> JsonObject:
                required = [path, evals.STORE] if notations else [path]
                return dict(
                    code=analysis_code,
                    files=file_inputs(required),
                    move_budget=move_budget,
                    chapter_order=order,
                    keep=keep_cfg,
                    trimmed_pgn_notations=notations,
                    cache=cache,
                )

            specs.append(
                _StepSpec(
                    name=f'{color}.budget',
                    deps=tuple(budget_deps),
                    priority=2,
                    inputs=make_budget_inputs,
                    outputs=[path.with_suffix('.budget.json'), budget.pgn_path(path, color, move_budget)],
                    task=('budget', str(path), cache, move_budget, order, keep_cfg, notations),
                )
            )
        correlation = directory / 'prepared-depth-gain-correlation.json'
        preparation_inputs = paths + [path.with_suffix('.vulnerabilities.json') for path in paths]
        specs.append(
            _StepSpec(
                name='correlations',
                deps=('white.score', 'black.score', 'white.vulnerabilities', 'black.vulnerabilities'),
                priority=5,
                inputs=lambda: dict(code=analysis_code, files=file_inputs(preparation_inputs), cache=cache),
                outputs=[correlation],
                task=('correlations', [str(p) for p in paths], str(correlation), cache),
            )
        )
        rating_correlation = directory / 'opponent-rating-score-correlation.json'
        rating_inputs = paths + [
            path.with_suffix(f'.{family}.json') for path in paths for family in ('ratings', 'vulnerabilities')
        ]
        specs.append(
            _StepSpec(
                name='rating-correlations',
                deps=(
                    'white.score',
                    'black.score',
                    'white.ratings',
                    'black.ratings',
                    'white.vulnerabilities',
                    'black.vulnerabilities',
                ),
                priority=5,
                inputs=lambda: dict(code=analysis_code, files=file_inputs(rating_inputs)),
                outputs=[rating_correlation],
                task=('rating_correlations', [str(p) for p in paths], str(rating_correlation)),
            )
        )
        comparison_outputs: list[tuple[str, Path]] = []
        for entry in saved:
            comp_name = entry['name']
            comp_color = entry['color']
            score_path = directory / f'{comp_color}.json'
            data_path = directory / 'comparisons' / f'{comp_name}.json'
            page_path = folder / 'comparisons' / f'{comp_name}.md'

            def make_comparison_inputs(
                entry: JsonObject = entry, comp_name: str = comp_name, score_path: Path = score_path
            ) -> JsonObject:
                files = [score_path, *compare.source_files(entry['sources'], comp_name)]
                saved_score = read_json_and_sha256(score_path)[0] if score_path.is_file() else {}
                _, chapters = (
                    chapter_order.saved_order_for_score(score_path, saved_score, digest(score_path) or '')
                    if saved_score
                    else (chapter_order.DEFAULT_ORDER, None)
                )
                return dict(code=comparison_code, entry=entry, files=file_inputs(files), chapters=chapters, cache=cache)

            step_name = f'comparison.{comp_name}'
            specs.append(
                _StepSpec(
                    name=step_name,
                    deps=(f'{comp_color}.score', f'{comp_color}.budget'),
                    priority=3,
                    inputs=make_comparison_inputs,
                    outputs=[data_path, page_path],
                    task=('comparison', entry, str(score_path), cache, offline),
                    optional=True,
                )
            )
            comparison_outputs.append((step_name, data_path))

        with defer_report_outputs():
            skipped = _run_parallel_dag(runner, specs, workers, paths)
        results = [data_path for step_name, data_path in comparison_outputs if step_name not in skipped]
    else:
        with defer_report_outputs():
            for color, pgn, config, path in zip(
                ('white', 'black'), (white_pgn, black_pgn), (white_config, black_config), paths
            ):
                args = SimpleNamespace(
                    **options,
                    color=color,
                    pgn=str(Path(pgn).resolve()),
                    config=str(Path(config).resolve()) if config else None,
                    output=str(path.with_suffix('')),
                )
                runner.step(
                    f'{color}.score',
                    cast(
                        Callable[[], JsonObject],
                        lambda args=args: dict(
                            code=analysis_code,
                            files=file_inputs([args.pgn]),
                            # The move budget and chapter order are left out, so changing them never rescores.
                            configuration=scoring.scored_configuration(scoring.load_config(args.config)),
                            color=args.color,
                            cache=cache,
                            prior=args.prior,
                            sparse_threshold=args.sparse_threshold,
                            tolerance=args.tolerance,
                        ),
                    ),
                    [path, path.with_suffix('.inspection.json')],
                    cast(Callable[[], object], lambda args=args: scoring.analyze(args)),
                )
            if (
                import_evals
                and (source_file := evals.resolve_source(evals_export, rebuild_stale_index=True)) is not None
            ):
                evals_started = time.perf_counter()
                evals_inputs = dict(
                    code=file_inputs([package / 'evals.py', package / 'eval_index.py']),
                    files=file_inputs([*paths, evals.STORE]),
                    source=list(evals.source_identity(source_file)),
                    source_path=str(source_file.resolve()),
                )
                old_evals = runner.state['steps'].get('evals.import', {})
                if old_evals.get('inputs') == evals_inputs and evals.STORE.is_file():
                    seconds = time.perf_counter() - evals_started
                    runner.timings.append(dict(step='evals.import', status='reused', seconds=seconds))
                    print(f'Reusing evals.import\nevals.import: reused in {seconds:.2f}s', flush=True)
                else:
                    sync = evals.sync_reports(paths, cache, export_path=source_file, rebuild_stale_index=False)
                    if sync['status'] in ('built', 'reused'):
                        forget([evals.STORE])
                        seconds = time.perf_counter() - evals_started
                        updated_inputs = dict(evals_inputs, files=file_inputs([*paths, evals.STORE]))
                        runner.state['steps']['evals.import'] = dict(inputs=updated_inputs, outputs={}, cache={})
                        write_json(runner.path, runner.state, cache=False)
                        runner.timings.append(dict(step='evals.import', status=sync['status'], seconds=seconds))
                        print(f'evals.import: {sync["status"]} in {seconds:.2f}s', flush=True)
            for family in FAMILIES:
                if family == 'hce' and sync_hce and (hce_binary := hce.resolve_binary(stockfish)) is not None:
                    hce_exe, hce_engine_id = hce_binary
                    hce_started = time.perf_counter()
                    prep_paths = [p.with_suffix('.preparation.json') for p in paths]
                    hce_inputs = dict(
                        code=file_inputs([package / 'hce.py']),
                        files=file_inputs([*prep_paths, evals.STORE, hce.STORE]),
                        engine_id=hce_engine_id,
                        binary=str(hce_exe.resolve()),
                    )
                    old_hce = runner.state['steps'].get('hce.sync', {})
                    if not runner.force and old_hce.get('inputs') == hce_inputs and hce.STORE.is_file():
                        seconds = time.perf_counter() - hce_started
                        runner.timings.append(dict(step='hce.sync', status='reused', seconds=seconds))
                        print(f'Reusing hce.sync\nhce.sync: reused in {seconds:.2f}s', flush=True)
                    else:
                        sync = hce.sync_reports(paths, stockfish=hce_exe)
                        if sync['status'] in ('built', 'reused'):
                            forget([hce.STORE])
                            seconds = time.perf_counter() - hce_started
                            updated_inputs = dict(hce_inputs, files=file_inputs([*prep_paths, evals.STORE, hce.STORE]))
                            runner.state['steps']['hce.sync'] = dict(inputs=updated_inputs, outputs={}, cache={})
                            write_json(runner.path, runner.state, cache=False)
                            runner.timings.append(dict(step='hce.sync', status=sync['status'], seconds=seconds))
                            print(f'hce.sync: {sync["status"]} in {seconds:.2f}s', flush=True)
                for path in paths:
                    required = [path] + [path.with_suffix(f'.{name}.json') for name in DEPENDENCIES.get(family, ())]
                    if family == 'engine':
                        # A new import changes the evaluations the engine view reads.
                        required.append(evals.STORE)
                    if family == 'hce':
                        required.extend((evals.STORE, hce.STORE))

                    def analyze(path: Path = path, family: str = family) -> None:
                        value = MODULES[family].analyze(path, cache)
                        write_companion(path, family, value)

                    runner.step(
                        f'{path.stem}.{family}',
                        cast(
                            Callable[[], JsonObject],
                            lambda required=required: dict(
                                code=analysis_code, files=file_inputs(required), cache=cache
                            ),
                        ),
                        [path.with_suffix(f'.{family}.json')],
                        analyze,
                    )
            for color, config, path in zip(('white', 'black'), (white_config, black_config), paths):
                # The move budget, chapter order, pinned lines and PGN notations decide only this step, the trimmed
                # PGN and rendering; the score and other analyses ignore them.
                loaded = scoring.load_config(config)
                move_budget = budget.budget_from_config(loaded)
                order = chapter_order.order_from_config(loaded)
                keep_cfg = loaded.get(budget.KEEP_CONFIG_KEY, [])
                notations = budget.notations_from_config(loaded)

                def budget_inputs(
                    path: Path = path,
                    move_budget: int = move_budget,
                    order: str = order,
                    keep_cfg: object = keep_cfg,
                    notations: bool = notations,
                ) -> JsonObject:
                    required = [path, evals.STORE] if notations else [path]
                    return dict(
                        code=analysis_code,
                        files=file_inputs(required),
                        move_budget=move_budget,
                        chapter_order=order,
                        keep=keep_cfg,
                        trimmed_pgn_notations=notations,
                        cache=cache,
                    )

                def trim(
                    path: Path = path,
                    move_budget: int = move_budget,
                    order: str = order,
                    keep_cfg: Any = keep_cfg,
                    notations: bool = notations,
                ) -> None:
                    budget.run(path, cache, move_budget, order, keep=keep_cfg, notations=notations)

                runner.step(
                    f'{color}.budget',
                    budget_inputs,
                    [path.with_suffix('.budget.json'), budget.pgn_path(path, color, move_budget)],
                    trim,
                )
            correlation = directory / 'prepared-depth-gain-correlation.json'
            preparation_inputs = paths + [path.with_suffix('.vulnerabilities.json') for path in paths]
            runner.step(
                'correlations',
                lambda: dict(code=analysis_code, files=file_inputs(preparation_inputs), cache=cache),
                [correlation],
                lambda: position_correlations.analyze(paths, correlation, cache=cache),
            )
            rating_correlation = directory / 'opponent-rating-score-correlation.json'
            rating_inputs = paths + [
                path.with_suffix(f'.{family}.json') for path in paths for family in ('ratings', 'vulnerabilities')
            ]
            runner.step(
                'rating-correlations',
                lambda: dict(code=analysis_code, files=file_inputs(rating_inputs)),
                [rating_correlation],
                lambda: write_json(rating_correlation, rating_correlations.analyze(paths)),
            )
        for entry in saved:
            results += compare_step(runner, entry, directory, folder, cache, offline, comparison_code)
    render_inputs = (
        paths
        + [path.with_suffix(f'.{family}.json') for path in paths for family in (*FAMILIES, 'budget')]
        + [correlation, rating_correlation]
        + results
    )
    previous = changes.load_snapshot(directory)
    current_hashes = changes.source_hashes(paths, pgns, configs, digest_fn=digest)
    snapshot: JsonObject | None = None
    diff: JsonObject | None = None
    if previous is None or previous.get('source_hashes') != current_hashes:
        snapshot = changes.capture(paths, pgns, configs, hashes=current_hashes)
        if previous is not None:
            diff = changes.compare(previous, snapshot)
    has_new_changes = bool(diff and diff['has_changes'])
    changes_page = folder / changes.REPORT_NAME
    include_changes = has_new_changes or changes_page.is_file()
    registry = directory / '.report-index.json'

    def render() -> None:
        generate(paths, require_complete=True, include_changes=include_changes)
        write_json(registry, {path.stem: path.name for path in paths})

    # Chapter and opening pages are outputs too, so a deleted page triggers a fresh render.
    pages = [folder / name for path in paths for name in page_names(read_json_and_sha256(path)[0])]
    runner.step(
        'render',
        lambda: dict(code=presentation_code, files=file_inputs(render_inputs), has_changes=include_changes),
        [folder / 'report.md', folder / 'summary.md', registry, *pages],
        render,
    )
    change_status: JsonObject
    if previous is None:
        change_status = dict(status='baseline', changed=False)
    elif has_new_changes and diff is not None:
        _, written_page = changes.write_report(directory, folder, diff)
        summary_line = changes.summary_text(diff)
        print(f'Changes report updated: {written_page} ({summary_line})', flush=True)
        change_status = dict(status='updated', changed=True, path=str(written_page), summary=summary_line)
    else:
        preserved = changes_page.is_file()
        if preserved:
            print(
                f'No repertoire changes since last build; previous change report preserved ({changes_page})',
                flush=True,
            )
        change_status = dict(
            status='unchanged', changed=False, preserved=preserved, path=str(changes_page) if preserved else None
        )
    if snapshot is not None:
        changes.save_snapshot(directory, snapshot)
    result = dict(
        created_at=datetime.now(UTC).isoformat(),
        seconds=time.perf_counter() - started,
        built=sum(t['status'] == 'built' for t in runner.timings),
        reused=sum(t['status'] == 'reused' for t in runner.timings),
        steps=runner.timings,
        changes=change_status,
    )
    runner.state['last_run'] = result
    write_json(runner.path, runner.state, cache=False)
    print(f'Batch complete in {result["seconds"]:.2f}s: {result["built"]} built, {result["reused"]} reused', flush=True)
    return result


def compare_step(
    runner: Builder,
    entry: JsonObject,
    directory: str | Path,
    folder: str | Path,
    cache: str,
    offline: bool,
    code: Mapping[str, str | None],
) -> list[Path]:
    """Rerun one saved comparison when its repertoire score or candidate changes. A failure is reported and
    skipped, so it never blocks the main reports; the previous comparison page is kept."""
    name, score = entry['name'], Path(directory) / f"{entry['color']}.json"
    data, page = Path(directory) / 'comparisons' / f'{name}.json', Path(folder) / 'comparisons' / f'{name}.md'

    def inputs() -> JsonObject:
        files = [score, *compare.source_files(entry['sources'], name)]
        saved_score = read_json_and_sha256(score)[0] if score.is_file() else {}
        _, chapters = (
            chapter_order.saved_order_for_score(score, saved_score, digest(score) or '')
            if saved_score
            else (chapter_order.DEFAULT_ORDER, None)
        )
        return dict(code=code, entry=entry, files=file_inputs(files), chapters=chapters, cache=cache)

    try:
        runner.step(
            f'comparison.{name}',
            inputs,
            [data, page],
            lambda: compare.run(
                entry['sources'],
                color=entry['color'],
                score=score,
                entry=entry.get('entry'),
                name=name,
                cache=cache,
                offline=offline,
                export=False,
            ),
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f'Comparison {name} skipped: {exc}', flush=True)
        return []
    return [data]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('white_pgn', nargs='?', help='Exported White PGN; omit both to use the Lichess studies')
    parser.add_argument('black_pgn', nargs='?')
    parser.add_argument('--sources', default=studies.SOURCES, help='JSON file with white and black study URLs')
    parser.add_argument('--studies', default=studies.DIRECTORY, help='Folder for exported study PGNs')
    parser.add_argument('--no-export', action='store_true', help='Use the previously exported study PGNs')
    parser.add_argument('--white-config', help='Configuration (default: configs/white.json, created if missing)')
    parser.add_argument('--black-config', help='Configuration (default: configs/black.json, created if missing)')
    parser.add_argument('--directory', default='reports/data')
    parser.add_argument('--cache', default=DEFAULT_CACHE)
    parser.add_argument('--offline', action='store_true', help='Use only cached Explorer tables and the last export')
    parser.add_argument('--force', action='store_true', help='Rebuild all analyses using existing cached evidence')
    parser.add_argument('--comparisons', default=compare.REGISTRY, help='Saved comparisons to rerun')
    parser.add_argument(
        '--no-evals-import',
        action='store_true',
        help='Skip automatic import from the local Lichess evaluation export',
    )
    parser.add_argument(
        '--evals-export',
        type=Path,
        default=None,
        help=f'Lichess evaluation export file to import from (default: {evals.EXPORT} when present)',
    )
    parser.add_argument(
        '--no-hce',
        action='store_true',
        help='Skip Stockfish 16 classical HCE evaluation sync for quiet leaves',
    )
    parser.add_argument(
        '--stockfish',
        type=Path,
        default=None,
        help=f'Path to Stockfish 16 binary for classical HCE (default: ${hce.ENV_BINARY} or {hce.STOCKFISH_DIR})',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help=(
            f'Worker processes for parallel offline stages (default: up to {default_workers()}; pass 1 for sequential)'
        ),
    )
    parser.add_argument(
        '--dry-run', action='store_true', help='Export the studies, then count the tables to fetch and stop'
    )
    add_token_option(parser)
    args = parser.parse_args()
    apply_token_file(parser, args)
    if (args.white_pgn is None) != (args.black_pgn is None):
        parser.error('give both PGN paths, or neither to use the exported studies')
    options = vars(args)
    sources, folder, no_export = options.pop('sources'), options.pop('studies'), options.pop('no_export')
    dry_run = options.pop('dry_run')
    options['import_evals'] = not options.pop('no_evals_import')
    options['sync_hce'] = not options.pop('no_hce')
    options.pop('token_file')
    for color in ('white', 'black'):
        options[f'{color}_config'] = scoring.config_path(color, options[f'{color}_config'])
    try:
        if args.white_pgn is None:
            # Capture an initial change baseline before `studies.export` overwrites existing study exports.
            if not (no_export or args.offline):
                changes.bootstrap_snapshot(
                    options['directory'],
                    studies.default_paths(folder),
                    dict(white=options['white_config'], black=options['black_config']),
                )
            # Offline builds never contact Lichess, so they reuse the last export.
            paths = studies.default_paths(folder) if no_export or args.offline else studies.export(sources, folder)
            options.update(white_pgn=paths['white'], black_pgn=paths['black'])
        if dry_run:
            pgns = dict(white=options['white_pgn'], black=options['black_pgn'])
            configs = dict(white=options['white_config'], black=options['black_config'])
            saved = compare.load_registry(options['comparisons'])
            extra = compare.registry_tables(saved, pgns, configs)
            fetch.fetch(pgns, configs, options['cache'], dry_run=True, extra=extra)
            if options['import_evals']:
                evals.survey_export(
                    pgns, configs, options['directory'], options['cache'], export_path=options['evals_export']
                )
            return
        build(**options)
    except (EOFError, zstandard.ZstdError) as exc:
        parser.exit(
            1,
            f'Build failed while reading the evaluation export: {exc}\n'
            'Evaluations found so far are kept; rerun with --no-evals-import to skip the export scan.\n',
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(
            1,
            f'Build failed: {exc}\nFetched tables and completed stages are kept; rerun the same command to continue.\n',
        )


if __name__ == '__main__':
    main()
