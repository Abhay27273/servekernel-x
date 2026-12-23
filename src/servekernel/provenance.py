"""Best-effort provenance stamp for every result (same idea as llm-bench's bench.env.collect_env, but offline)."""
from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .protocol import Protocol

_PKGS = ("numpy", "torch", "triton", "jax", "jaxlib", "libtpu", "pyyaml", "servekernel-x")


def _pkg(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_sha(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5, check=False)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def collect_provenance(protocol: Protocol, *, device_id: str, session_id: str | None = None,
                       repo_root: Path | None = None, extra: dict | None = None) -> dict:
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": protocol.version,
        "protocol_sha256": protocol.sha256,
        "device_id": device_id,
        "session_id": session_id,
        "git_sha": _git_sha(repo_root) if repo_root else None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: _pkg(p) for p in _PKGS},
        **(extra or {}),
    }
