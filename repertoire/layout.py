"""Where outputs go: readable reports above their supporting data directory, and the data file format."""

from pathlib import Path
from typing import Any

import orjson

_ORJSON_OPTIONS = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY


def report_directory(result_path: str | Path) -> Path:
    directory = Path(result_path).parent
    return directory.parent if directory.name == 'data' else directory


def data_json_bytes(value: Any) -> bytes:
    """Saved analysis JSON as compact UTF-8 bytes, for fast writes and hashing."""
    return orjson.dumps(value, option=_ORJSON_OPTIONS)


def data_json(value: Any) -> str:
    """Saved analysis JSON: compact, since the files are large and read by programs rather than people."""
    return data_json_bytes(value).decode('utf-8')
