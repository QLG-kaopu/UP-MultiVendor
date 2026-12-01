"""Verify a trusted release manifest against the stream about to be loaded."""

import hashlib
from pathlib import Path


def authenticate(stream, expected):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Archive SHA-256 mismatch: {Path(stream.name).name}")
    stream.seek(0)
