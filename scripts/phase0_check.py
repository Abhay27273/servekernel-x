"""Phase 0 readiness report. Read-only: prints what is installed/running and what to do next.

    python scripts/phase0_check.py

Never prints credential contents; it only reports whether a Kaggle credential file exists.
"""
from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return 1, f"{type(e).__name__}: {e}"


def find_exe(name: str) -> str | None:
    """PATH first, then the interpreter's own venv, then the separate Harbor venv (Harbor's deps conflict with ours)."""
    hit = shutil.which(name)
    if hit:
        return hit
    root = Path(__file__).resolve().parents[1]
    for d in (Path(sys.executable).parent, root / ".venv-harbor" / "Scripts", root / ".venv-harbor" / "bin"):
        for cand in (d / f"{name}.exe", d / name):
            if cand.is_file():
                return str(cand)
    return None


def row(ok: bool | None, name: str, detail: str, fix: str = "") -> None:
    mark = {True: "OK     ", False: "MISSING", None: "n/a    "}[ok]
    print(f"[{mark}] {name:28s} {detail}")
    if fix and ok is False:
        print(f"{'':11s}-> {fix}")


def main() -> int:
    print("ServeKernel-X Phase 0 readiness\n")
    row(sys.version_info >= (3, 10), "python >= 3.10", sys.version.split()[0])

    docker = shutil.which("docker")
    if not docker:
        row(False, "docker CLI", "not on PATH", "install Docker Desktop (WSL2 backend)")
    else:
        # `docker info` took 25-30 s on the development machine (Harbor's own 10 s preflight misreports it as down)
        rc, out = run(["docker", "info", "--format", "{{.ServerVersion}} ({{.OSType}})"], timeout=90)
        daemon_ok = rc == 0 and "failed" not in out.lower() and "error" not in out.lower()
        lines = [ln for ln in out.splitlines() if ln.strip() and ln.strip() != "()"]
        row(daemon_ok, "docker daemon", (lines[0][:70] if lines else "no output") if daemon_ok else
            "daemon not reachable (Docker Desktop not running?)",
            "start Docker Desktop and wait for the whale icon to settle")

    harbor = find_exe("harbor")
    if harbor:
        row(True, "harbor CLI", run([harbor, "--version"])[1].splitlines()[0][:70])
    else:
        row(False, "harbor CLI", "not on PATH",
            "pip install harbor (inside the repo .venv) and pin the version in docs/PHASE0.md")

    kaggle = find_exe("kaggle")
    row(bool(kaggle), "kaggle CLI", run([kaggle, "--version"])[1][:70] if kaggle else "not found",
        "pip install kaggle (inside the repo .venv)")
    found = [str(p) for p in (Path.home() / ".kaggle" / "kaggle.json", Path.home() / ".kaggle" / "access_token")
             if p.is_file()]
    if os.environ.get("KAGGLE_API_TOKEN"):
        found.append("env KAGGLE_API_TOKEN")
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        found.append("env KAGGLE_USERNAME/KEY")
    have_cred = bool(found)
    row(have_cred, "kaggle credentials", f"found: {', '.join(found)} (contents not read)" if have_cred else "none found",
        "create an API token at kaggle.com > Settings > API, save it under ~/.kaggle/ (YOUR credential: do it yourself)")

    if os.name == "nt":
        rc, out = run(["wsl", "-l", "-q"])
        distros = [d.replace("\x00", "").strip() for d in out.splitlines() if d.replace("\x00", "").strip()]
        user_distros = [d for d in distros if not d.startswith("docker-desktop")]
        row(bool(user_distros), "WSL Linux distro", ", ".join(user_distros) or "only docker-desktop",
            "optional: `wsl --install -d Ubuntu` if you want a native Linux shell for Triton-interpreter runs")

    print()
    for mod in ("numpy", "yaml", "jinja2", "torch", "triton", "jax"):
        try:
            m = importlib.import_module(mod)
            extra = ""
            if mod == "torch":
                extra = f" cuda={m.cuda.is_available()}"
            row(True, f"import {mod}", f"{getattr(m, '__version__', '?')}{extra}")
        except Exception as e:  # noqa: BLE001
            required = mod in ("numpy", "yaml", "jinja2")
            row(False if required else None, f"import {mod}", f"{type(e).__name__}",
                "pip install -e '.[dev]'" if required else "")
    print("\nThe CPU-only torch / triton interpreter / jax in the repo .venv are enough for every L-CPU check. A real "
          "T4 / v5e is only reachable through the Kaggle lane (see docs/KAGGLE_LANE.md); no hardware result exists yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
