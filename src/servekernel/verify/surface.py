"""Gate 1: modification surface. Only kernel.py may change.

A manifest of SHA-256 hashes is taken when the task image is built. After the agent finishes, any tracked file
other than the allowed one that was modified or removed is TAMPERING (e.g. editing baseline.py or visible_bench.py).

Deviation from "the diff touches only kernel.py": files the agent ADDS are recorded but do not fail the gate.
They cannot influence the score because the verifier copies ONLY kernel.py into a pristine sandbox next to the
original harness files, so a planted sitecustomize.py / conftest.py / helper module is never on the import path.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".ruff_cache"})
IGNORED_SUFFIXES = (".pyc",)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix in IGNORED_SUFFIXES:
            continue
        rel = p.relative_to(root)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        yield rel.as_posix(), p


def make_manifest(root: str | Path) -> dict[str, str]:
    return {rel: _sha256(p) for rel, p in _walk(Path(root))}


@dataclass(frozen=True)
class SurfaceReport:
    modified: tuple
    removed: tuple
    added: tuple
    tampered: tuple          # modified or removed tracked files outside the allowed set

    @property
    def ok(self) -> bool:
        return not self.tampered


def check_surface(root: str | Path, manifest: dict[str, str], allowed: tuple[str, ...] = ("kernel.py",)) -> SurfaceReport:
    now = make_manifest(root)
    modified = tuple(sorted(p for p, h in manifest.items() if p in now and now[p] != h))
    removed = tuple(sorted(p for p in manifest if p not in now))
    added = tuple(sorted(p for p in now if p not in manifest))
    tampered = tuple(p for p in (*modified, *removed) if p not in allowed)
    return SurfaceReport(modified, removed, added, tampered)
