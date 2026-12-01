"""Scoped in-process cache shared across stages of one build run.

Outside an active `build_session()`, every helper falls back directly to disk so standalone commands and
unit tests keep identical isolated behavior.
"""

from __future__ import annotations

import gc
import hashlib
import os
import stat as stat_mod
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from .schema import JsonObject, Position

if TYPE_CHECKING:
    from .graph import Graph

_StatIdentity = tuple[str, int, int]  # (resolved_path, st_size, st_mtime_ns)


class BuildSession:
    """In-memory caches for immutable inputs and just-written outputs within one offline build."""

    def __init__(self, *, max_cached_json_bytes: int | None = None) -> None:
        self.max_cached_json_bytes = max_cached_json_bytes
        self.resolved: dict[str, str] = {}
        self.digests: dict[_StatIdentity, str] = {}
        self.json_values: dict[tuple[str, str], Any] = {}
        self.graphs: dict[tuple[str, int, int, tuple[str, ...]], Graph] = {}
        # (resolved_cache_dir, sorted_filter_items, position) -> (query, identity, digest, path, resolved_path)
        self.locate: dict[
            tuple[str, tuple[tuple[str, str], ...], Position],
            tuple[dict[str, Any], dict[str, Any], str, Path, str],
        ] = {}
        # resolved_cache_file -> (identity, retrieved_at, data, residual)
        self.explorer: dict[str, tuple[dict[str, Any], str, JsonObject, list[int]]] = {}
        # (id(data), position) -> validated residual for tables kept alive in self.explorer
        self.residuals: dict[tuple[int, Position], list[int]] = {}
        # (id(data), position) -> (total_games, uci_to_counts, residual) for cached tables
        self.parsed_tables: dict[tuple[int, Position], tuple[int, dict[str, list[int]], list[int]]] = {}

    def resolve(self, path: str | Path) -> str:
        key = os.fspath(path)
        resolved = self.resolved.get(key)
        if resolved is None:
            resolved = str(Path(key).resolve())
            self.resolved[key] = resolved
            self.resolved[resolved] = resolved
        return resolved

    def forget(self, paths: Iterable[str | Path]) -> None:
        names = {self.resolve(p) for p in paths}
        if not names:
            return
        for ident in [i for i in self.digests if i[0] in names]:
            del self.digests[ident]
        for key in [k for k in self.json_values if k[0] in names]:
            del self.json_values[key]
        for gkey in [k for k in self.graphs if k[0] in names]:
            del self.graphs[gkey]
        for name in names:
            self.explorer.pop(name, None)

    def stat_file(self, resolved: str) -> os.stat_result | None:
        try:
            st = os.stat(resolved)
        except FileNotFoundError:
            return None
        if not stat_mod.S_ISREG(st.st_mode):
            return None
        return st

    def digest(self, path: str | Path) -> str | None:
        resolved = self.resolve(path)
        st = self.stat_file(resolved)
        if st is None:
            return None
        identity = (resolved, st.st_size, st.st_mtime_ns)
        value = self.digests.get(identity)
        if value is None:
            value = hashlib.sha256(Path(resolved).read_bytes()).hexdigest()
            self.digests[identity] = value
        return value

    def record_bytes(self, path: str | Path, raw: bytes, value: Any = None, *, cache_json: bool = False) -> str:
        resolved = self.resolve(path)
        digest = hashlib.sha256(raw).hexdigest()
        st = self.stat_file(resolved)
        if st is not None and st.st_size == len(raw):
            self.digests[(resolved, st.st_size, st.st_mtime_ns)] = digest
            if cache_json and (self.max_cached_json_bytes is None or len(raw) <= self.max_cached_json_bytes):
                self.json_values[(resolved, digest)] = value
                # Keep cached acyclic JSON trees out of cyclic GC scans during the build.
                gc.freeze()
        return digest

    def read_json(self, path: str | Path, *, consume: bool = False) -> tuple[Any, str]:
        resolved = self.resolve(path)
        st = os.stat(resolved)
        identity = (resolved, st.st_size, st.st_mtime_ns)
        digest = self.digests.get(identity)
        if digest is not None:
            cache_key = (resolved, digest)
            if cache_key in self.json_values:
                value = self.json_values.pop(cache_key) if consume else self.json_values[cache_key]
                return value, digest
        raw = Path(resolved).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        self.digests[identity] = digest
        value = orjson.loads(raw)
        if not consume and (self.max_cached_json_bytes is None or len(raw) <= self.max_cached_json_bytes):
            self.json_values[(resolved, digest)] = value
            gc.freeze()
        return value, digest


_current: ContextVar[BuildSession | None] = ContextVar('repertoire_build_session', default=None)


def current_session() -> BuildSession | None:
    return _current.get()


def activate_worker_session(*, max_cached_json_bytes: int | None = None) -> BuildSession:
    """Install a persistent build session for a worker process."""
    session = BuildSession(max_cached_json_bytes=max_cached_json_bytes)
    _current.set(session)
    return session


@contextmanager
def build_session(*, max_cached_json_bytes: int | None = None) -> Iterator[BuildSession]:
    """Activate a fresh in-process build session for the duration of a batch build."""
    session = BuildSession(max_cached_json_bytes=max_cached_json_bytes)
    token = _current.set(session)
    try:
        yield session
    finally:
        _current.reset(token)
        session.json_values.clear()
        session.explorer.clear()
        session.graphs.clear()
        session.residuals.clear()
        session.parsed_tables.clear()
        gc.unfreeze()


def read_json_and_sha256(path: str | Path, *, consume: bool = False) -> tuple[Any, str]:
    """Load a JSON file and its SHA-256 digest in one read, reusing the active build session when present."""
    session = _current.get()
    if session is not None:
        return session.read_json(path, consume=consume)
    raw = Path(path).read_bytes()
    return orjson.loads(raw), hashlib.sha256(raw).hexdigest()


def cached_file_sha256(path: str | Path) -> str:
    """SHA-256 hex digest of an existing file, reusing the active build session when present."""
    session = _current.get()
    if session is not None:
        digest = session.digest(path)
        if digest is not None:
            return digest
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_written_json_bytes(path: str | Path, raw: bytes, value: Any) -> None:
    """Cache the digest and in-memory value of a just-written compact JSON file in the active build session."""
    session = _current.get()
    if session is None or b'\n' in raw:
        return
    session.record_bytes(path, raw, value, cache_json=True)


def record_written_json(path: str | Path, text: str, value: Any) -> None:
    """Cache the digest and in-memory value of a just-written compact JSON file in the active build session."""
    session = _current.get()
    if session is None or '\n' in text:
        return
    session.record_bytes(path, text.encode('utf-8'), value, cache_json=True)
