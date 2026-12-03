"""Verify published historical bytes, tolerating Git checkout line ending conversion."""

from hashlib import sha256
from pathlib import Path


def read_verified(path: Path, expected: str) -> bytes:
    raw_bytes = path.read_bytes()
    if sha256(raw_bytes).hexdigest() == expected:
        return raw_bytes
    normalized = raw_bytes.replace(b"\r\n", b"\n")
    if sha256(normalized).hexdigest() == expected:
        return normalized
    raise ValueError(f"{path}: SHA-256 differs from the archived bytes.")
