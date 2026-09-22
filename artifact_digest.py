"""Small content-digest helpers kept outside the runtime construction package."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from util.io import canonical_json


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def value_digest(value: Any) -> str:
    payload = canonical_json(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
