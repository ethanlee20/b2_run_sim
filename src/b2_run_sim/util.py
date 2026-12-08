from __future__ import annotations

from hashlib import sha256
from pathlib import Path


def file_sha256(path: Path | str) -> str:
    path = Path(path)
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
