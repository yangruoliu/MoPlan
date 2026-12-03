"""Identities for resumable training and inference inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path) -> str:
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def model_identity(path) -> dict:
    root = Path(path).resolve(strict=True)
    files = {}
    for entry in sorted(root.rglob("*")):
        if entry.is_file():
            stat = entry.stat()
            files[str(entry.relative_to(root))] = (
                file_digest(entry) if entry.suffix in (".json", ".yaml", ".yml")
                else [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            )
    if not files:
        raise ValueError(f"empty model directory: {root}")
    return {"path": str(root), "files": files}


def checkpoint_identity(path, names) -> dict:
    root = Path(path).resolve(strict=True)
    return {"path": str(root), "files": {name: file_digest(root / name) for name in names}}
