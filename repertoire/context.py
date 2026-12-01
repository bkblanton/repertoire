"""Shared loading and saving for the cache-only analysis stages.

Each stage reads a saved score, checks that its source PGN and cached evidence still match, rebuilds the
repertoire graph, and writes a companion JSON whose manifest ties it to that exact snapshot.
"""

import argparse
import hashlib
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from . import SCHEMA_VERSION
from .attribution import write_bytes
from .explorer import CacheMiss, Explorer
from .graph import Graph, parse
from .layout import data_json_bytes
from .model import Evidence
from .schema import CompanionManifest, JsonObject, Position
from .session import cached_file_sha256, read_json_and_sha256, record_written_json_bytes

DEFAULT_CACHE = '.cache/explorer'


def compact_companion(family: str, value: JsonObject) -> JsonObject:
    """Return a compact on-disk representation of `family` without mutating `value`."""
    if family == 'vulnerabilities':
        from .vulnerabilities import compact

        return compact(value)
    if family == 'character':
        from .character import compact

        return compact(value)
    if family == 'ratings':
        from .ratings import compact

        return compact(value)
    return value


def hydrate_companion(family: str, value: JsonObject) -> JsonObject:
    """Restore in-memory references for a compacted companion loaded from disk."""
    if family == 'vulnerabilities':
        from .vulnerabilities import hydrate

        return hydrate(value)
    return value


def selected_policy(manifest: JsonObject) -> dict[Position, str | Mapping[str, float]]:
    """The overall policy a score used: explicit overrides plus the winners of competing chapter alternatives."""
    return dict(manifest['configuration'].get('policy', {}), **manifest.get('selected_alternatives', {}))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    return cached_file_sha256(path)


class AnalysisContext:
    """A saved score result, the companion analyses it needs, and the cached evidence behind it."""

    companions: dict[str, JsonObject]
    companion_hashes: dict[str, str]
    evidence: Evidence
    missing: list[Position]
    provenance: dict[Position, dict[str, str]]

    def __init__(self, path: str | Path, companions: Iterable[str] = ()) -> None:
        self.path = Path(path)
        self.saved, self.report_sha256 = read_json_and_sha256(self.path)
        self.manifest: JsonObject = self.saved['manifest']
        self.source = Path(self.manifest['input_path'])
        self.color = self.saved['color'] == 'white'
        self.require_source()
        self.companions, self.companion_hashes = {}, {}
        for family in companions:
            value, digest = read_json_and_sha256(self.path.with_suffix(f'.{family}.json'))
            if not self.matches(value):
                raise ValueError(f'{family} belongs to a different score snapshot; regenerate it first')
            self.companions[family], self.companion_hashes[family] = hydrate_companion(family, value), digest
        self.evidence, self.missing, self.provenance = {}, [], {}
        self._graph: Graph | None = None

    @property
    def policy(self) -> dict[Position, str | Mapping[str, float]]:
        return selected_policy(self.manifest)

    @property
    def roots(self) -> dict[Position, float]:
        return self.manifest['root_weights']

    @property
    def sparse_threshold(self) -> int:
        return self.manifest['sparse_threshold']

    @property
    def graph(self) -> Graph:
        if self._graph is None:
            self._graph = parse(self.source, self.manifest['configuration'].get('exclude', []))
        return self._graph

    def matches(self, companion: JsonObject) -> bool:
        """Whether a companion analysis was made from this exact score result."""
        m = companion.get('manifest', {})
        return (
            companion.get('color') == self.saved['color']
            and m.get('report_sha256') == self.report_sha256
            and m.get('input_sha256') == self.manifest['input_sha256']
            and m.get('filters') == self.manifest['filters']
        )

    def require_source(self, during: str | None = None) -> None:
        if file_sha256(self.source) != self.manifest['input_sha256']:
            raise ValueError(f'PGN changed during {during}' if during else 'PGN changed since scoring; rescore first')

    def read_evidence(
        self, cache: str | Path, positions: Iterable[Position] | None = None, required: bool = False
    ) -> Evidence:
        """Read cached tables offline, by default the ones the score used; those must be unchanged.

        Misses are recorded in `missing`, or raise CacheMiss when `required`.
        """
        saved = self.manifest['evidence']
        explorer = Explorer(cache, self.manifest['filters'], offline=True)
        try:
            for k in saved if positions is None else positions:
                if k in self.evidence or k in self.missing:
                    continue
                try:
                    self.evidence[k] = explorer.get(k)
                except CacheMiss:
                    if required:
                        raise
                    self.missing.append(k)
                if k in saved and explorer.provenance.get(k) != saved[k]:
                    raise ValueError('Cached evidence changed since scoring; rescore first')
        finally:
            explorer.close()
        self.provenance.update(explorer.provenance)
        return self.evidence

    def scopes(self) -> list[JsonObject]:
        """The overall repertoire and every chapter, each with its first-entry starting weights."""
        result: list[JsonObject] = [
            dict(
                id='overall',
                name='Overall repertoire',
                starts=self.roots,
                policy_basis='overall policy',
                chapter=None,
                entry_probability=1.0,
                overall_policy_entry_probability=1.0,
                score=self.saved['overall'],
            )
        ]
        for c in self.saved['chapters']:
            weights = c['score'].get('first_entry_weights', {})
            if not weights and len(c['entries']) == 1:
                weights = {c['entries'][0]['position']: 1.0}
            result.append(
                dict(
                    id=c['id'],
                    name=c['name'],
                    starts={k: w for k, w in weights.items() if w},
                    policy_basis=c.get('policy_basis', 'overall policy'),
                    chapter=c['id'],
                    entry_probability=c['score'].get('entry_probability'),
                    overall_policy_entry_probability=c['score'].get('overall_policy_entry_probability'),
                    score=c['score'],
                )
            )
        return result

    def companion_manifest(self, **fields: Any) -> CompanionManifest:
        """Provenance shared by every companion: the score snapshot, its source and the cache reads."""
        manifest = dict(
            created_at=datetime.now(UTC).isoformat(),
            schema_version=SCHEMA_VERSION,
            report_path=str(self.path.resolve()),
            report_sha256=self.report_sha256,
            input_path=str(self.source),
            input_sha256=self.manifest['input_sha256'],
            filters=self.manifest['filters'],
            cache_only=True,
            network_requests=0,
            evidence=self.provenance,
            uncached_positions=self.missing,
        )
        manifest.update(fields)
        return cast(CompanionManifest, manifest)


def write_companion(path: str | Path, family: str, value: JsonObject) -> None:
    target = Path(path).with_suffix(f'.{family}.json')
    compacted = compact_companion(family, value)
    raw = data_json_bytes(compacted)
    write_bytes(target, raw)
    record_written_json_bytes(target, raw, compacted)


def stage_main(
    family: str,
    analyze: Callable[..., JsonObject],
    description: str | None,
    configure: Callable[[argparse.ArgumentParser], object] | None = None,
    options: Callable[[argparse.ArgumentParser, argparse.Namespace], Mapping[str, Any]] | None = None,
) -> None:
    """Command-line entry point shared by the cache-only stages.

    `configure(parser)` adds stage options; `options(parser, args)` validates them and returns extra
    keyword arguments for `analyze(path, cache, **kwargs)`.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('reports', nargs='+', type=Path, help='Saved score JSON files, with unchanged source PGNs')
    parser.add_argument('--cache', default=DEFAULT_CACHE)
    if configure:
        configure(parser)
    args = parser.parse_args()
    kwargs = options(parser, args) if options else {}
    try:
        for path in args.reports:
            value = analyze(path, args.cache, **kwargs)
            write_companion(path, family, value)
            print(f"{value['color']}: {family} analysis saved", flush=True)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f'{family.title()} analysis failed: {exc}\n')
    from .render import update_report_outputs

    update_report_outputs(args.reports[-1])
