from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path


def file_sha256(path: Path | str) -> str:
    path = Path(path)
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path | str, content: str) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def tail_lines(
    path: Path | str,
    max_lines: int = 20,
    *,
    max_bytes: int = 65536,
) -> list[str]:
    if max_lines <= 0:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    size = path.stat().st_size
    if size == 0:
        return []
    with open(path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        data = f.read()
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if size > max_bytes and len(lines) > 1:
        lines = lines[1:]
    return lines[-max_lines:]
