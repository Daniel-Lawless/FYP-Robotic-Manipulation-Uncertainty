from __future__ import annotations

import hashlib
import os
from pathlib import Path

from robot_uncertainty.dataset.cli import PROJECT_ROOT, PROTECTED
from robot_uncertainty.dataset.files import DatasetError

# Output locations for the pilot audit and its verification runner. Every supplied input
# (the dataset, a verification directory, predecessors) is immutable: an output may never
# lie inside one, after resolving symlinks and other aliases, and nothing is created until
# the location has been accepted.


def prepare_output_dir(out_dir: Path, protected_inputs) -> Path:
    """A fresh or empty directory outside every protected input and the frozen data
    directories; raises DatasetError before creating anything otherwise."""
    out = Path(out_dir)
    resolved = out.resolve()  # follows symlinks in every existing component
    guarded = [Path(p).resolve() for p in protected_inputs if p is not None]
    guarded += [(PROJECT_ROOT / p).resolve() for p in PROTECTED]
    for protected in guarded:
        if resolved == protected or resolved.is_relative_to(protected):
            raise DatasetError(f"refusing to write inside the protected input {protected}")
    if os.path.lexists(out):
        if not out.is_dir():
            raise DatasetError(f"{out} exists and is not a directory")
        if any(out.iterdir()):
            raise DatasetError(f"{out} is not empty; outputs never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    return out


def tree_digest(path: Path) -> str:
    """SHA-256 over every entry's relative path and content (symlinks by their target,
    never followed): equal digests mean byte-identical trees."""
    path = Path(path)
    digest = hashlib.sha256()
    for current, dirs, names in os.walk(path, followlinks=False):
        dirs.sort()
        for name in sorted(names + [d for d in dirs if os.path.islink(Path(current) / d)]):
            full = Path(current) / name
            rel = full.relative_to(path).as_posix()
            if os.path.islink(full):
                content = b"link:" + os.readlink(full).encode()
            else:
                with open(full, "rb") as handle:
                    content = hashlib.sha256(handle.read()).digest()
            digest.update(len(rel).to_bytes(8, "big") + rel.encode() + content)
    return digest.hexdigest()
