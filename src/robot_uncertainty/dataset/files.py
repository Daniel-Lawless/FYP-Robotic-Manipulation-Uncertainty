from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from pathlib import Path

import numpy as np

HEX64 = re.compile(r"[0-9a-f]{64}")
ALLOWED_DTYPES = ("f8", "i8", "b1", "U")


class DatasetError(RuntimeError):
    """A dataset operation that must stop: integrity, configuration or protocol failure."""


class IntegrityError(DatasetError):
    """Persisted or computed evidence is inconsistent; nothing may be repaired automatically."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_hex64(value) -> bool:
    return type(value) is str and HEX64.fullmatch(value) is not None


def _check_finite(value, where: str = "value") -> None:
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{where}: non-finite number {value!r}")
    if type(value) in (list, tuple):
        for i, v in enumerate(value):
            _check_finite(v, f"{where}[{i}]")
    elif type(value) is dict:
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError(f"{where}: non-string key {k!r}")
            _check_finite(v, f"{where}.{k}")
    elif value is not None and type(value) not in (bool, int, float, str):
        raise TypeError(f"{where}: {type(value).__name__} is not a JSON value")


def dumps(value) -> bytes:
    """Canonical JSON bytes (sorted keys, compact, ASCII-safe UTF-8, no NaN)."""
    _check_finite(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def dumps_lines(rows) -> bytes:
    return b"".join(dumps(r) + b"\n" for r in rows)


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate JSON keys {sorted(k for k in keys if keys.count(k) > 1)}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-finite JSON number {name}")


def loads(data: bytes):
    """Strict JSON: UTF-8, no duplicate keys, no NaN/Infinity, no trailing data."""
    if type(data) is not bytes:
        raise TypeError("expected bytes")
    text = data.decode("utf-8")  # UnicodeDecodeError is a ValueError
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)


def loads_lines(data: bytes) -> list:
    if data and not data.endswith(b"\n"):
        raise ValueError("JSON Lines data must end with a newline")
    return [loads(line) for line in data.split(b"\n")[:-1]] if data else []


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """Write <name>.tmp, flush, fsync, os.replace to <name>, fsync the directory."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def create_new(path: Path, data: bytes) -> None:
    """Atomic write that refuses to replace an existing file."""
    if os.path.lexists(path):
        raise DatasetError(f"refusing to overwrite {path}")
    atomic_write(path, data)


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    for name, array in arrays.items():
        check_array_dtype(name, array)
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def check_array_dtype(name: str, array) -> None:
    if type(array) is not np.ndarray:
        raise TypeError(f"{name}: expected an ndarray")
    kind = array.dtype.str[1:] if array.dtype.kind != "U" else "U"
    if kind not in ALLOWED_DTYPES or array.dtype.kind == "O":
        raise TypeError(f"{name}: dtype {array.dtype} is not allowed")
    if array.dtype.kind in "fiu" and array.dtype.byteorder == ">":
        raise TypeError(f"{name}: big-endian arrays are not allowed")


def load_npz(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    for name, array in arrays.items():
        check_array_dtype(name, array)
    return arrays


def safe_child(base: Path, name: str) -> Path:
    """base/name, refusing names that are not a single plain component."""
    if (
        type(name) is not str
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise DatasetError(f"unsafe path component {name!r}")
    return Path(base) / name


def require_real_dir(path: Path, what: str) -> None:
    """path exists, is a directory and is not a symlink (no aliasing out of the dataset)."""
    if os.path.islink(path) or not path.is_dir():
        raise IntegrityError(f"{what} {path} is not a real directory")


def list_files(directory: Path) -> tuple[list[str], list[str]]:
    """(relative POSIX file paths, problems): every entry under directory, never following
    symlinks. Symlinks and special files are problems."""
    files, problems = [], []
    directory = Path(directory)
    for current, dirs, names in os.walk(directory, followlinks=False):
        current_path = Path(current)
        for d in list(dirs):
            if os.path.islink(current_path / d):
                problems.append(f"symlink {(current_path / d).relative_to(directory)}")
                dirs.remove(d)
        for n in names:
            full = current_path / n
            rel = full.relative_to(directory).as_posix()
            if os.path.islink(full) or not full.is_file():
                problems.append(f"not a regular file: {rel}")
            else:
                files.append(rel)
        if current_path != directory and not names and not dirs:
            problems.append(f"empty directory {current_path.relative_to(directory).as_posix()}")
    return sorted(files), problems


def read_bytes(path: Path) -> bytes:
    """A regular file's bytes; a symlink is refused, so no read leaves its directory."""
    if os.path.islink(path):
        raise IntegrityError(f"{path} is a symlink")
    with open(path, "rb") as handle:
        return handle.read()
