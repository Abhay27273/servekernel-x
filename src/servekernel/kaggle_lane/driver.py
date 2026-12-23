"""Thin wrapper over the `kaggle` CLI: push a notebook, poll its status, pull its output.

Credentials: the CLI reads its own token (env or ~/.kaggle). This module never opens, prints or forwards it. All
commands go through an injectable `runner`, so the logic is testable without a network or an account.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


class KaggleError(RuntimeError):
    pass


@dataclass(frozen=True)
class CmdResult:
    returncode: int
    stdout: str
    stderr: str


Runner = Callable[[list[str]], CmdResult]


def resolve_exe(name: str) -> str:
    """`kaggle` on PATH, else the copy installed next to this interpreter (a venv that was not activated)."""
    found = shutil.which(name)
    if found:
        return found
    for cand in (Path(sys.executable).parent / name, Path(sys.executable).parent / f"{name}.exe"):
        if cand.is_file():
            return str(cand)
    return name


def subprocess_runner(args: list[str]) -> CmdResult:
    args = [resolve_exe(args[0]), *args[1:]]
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    return CmdResult(p.returncode, p.stdout, p.stderr)


_STATUS_RE = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', re.IGNORECASE)
TERMINAL_OK = frozenset({"COMPLETE"})
TERMINAL_BAD = frozenset({"ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"})


def parse_status(stdout: str) -> str:
    m = _STATUS_RE.search(stdout)
    if not m:
        raise KaggleError(f"cannot parse kernel status from: {stdout.strip()[:200]!r}")
    return m.group(1).upper()


class KaggleCLI:
    def __init__(self, exe: str = "kaggle", runner: Runner = subprocess_runner, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.exe, self.run, self.sleep, self.clock = exe, runner, sleep, clock

    def _do(self, *args: str) -> CmdResult:
        r = self.run([self.exe, *args])
        if r.returncode != 0:
            raise KaggleError(f"`kaggle {' '.join(args[:2])}` failed (exit {r.returncode}): {(r.stderr or r.stdout).strip()[:500]}")
        return r

    def push(self, folder: str | Path, *, accelerator: str | None, timeout_s: int = 3600) -> str:
        args = ["kernels", "push", "-p", str(folder), "--timeout", str(int(timeout_s))]
        if accelerator:
            args += ["--accelerator", accelerator]
        return self._do(*args).stdout

    def status(self, ref: str) -> str:
        return parse_status(self._do("kernels", "status", ref).stdout)

    def wait(self, ref: str, *, poll_s: float = 30.0, max_wait_s: float = 4 * 3600.0, max_poll_errors: int = 8,
             on_status: Callable[[str], None] | None = None) -> str:
        """Poll until a terminal status. Returns it; raises on timeout. Backs off gently up to 5 minutes.

        A failed poll (a dropped connection through a corporate proxy, a 5xx) is not fatal: the notebook keeps running on
        Kaggle whatever happens to this process. Up to `max_poll_errors` CONSECUTIVE failed polls are retried; more than
        that re-raises the last error. `on_status` is called on every change of status (progress reporting)."""
        t0 = self.clock()
        delay = poll_s
        errors, last = 0, None
        while True:
            try:
                st = self.status(ref)
                errors = 0
            except KaggleError:
                errors += 1
                if errors > max_poll_errors:
                    raise
                self.sleep(poll_s)
                continue
            if st != last and on_status is not None:
                on_status(st)
            last = st
            if st in TERMINAL_OK or st in TERMINAL_BAD:
                return st
            if self.clock() - t0 > max_wait_s:
                raise KaggleError(f"{ref}: still {st} after {max_wait_s:.0f}s")
            self.sleep(delay)
            delay = min(delay * 1.5, 300.0)

    def output(self, ref: str, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        self._do("kernels", "output", ref, "-p", str(dest))
        return dest

    def quota(self) -> str:
        return self._do("quota").stdout

    def dataset_create(self, folder: str | Path) -> str:
        """Create a PRIVATE dataset (the CLI's default; `--public` is never passed)."""
        return self._do("datasets", "create", "-p", str(folder), "--dir-mode", "zip").stdout

    def dataset_version(self, folder: str | Path, message: str) -> str:
        return self._do("datasets", "version", "-p", str(folder), "-m", message, "--dir-mode", "zip").stdout

    def dataset_exists(self, ref: str) -> bool:
        """True when `<owner>/<slug>` is already on the account (`datasets status` exits non-zero for an unknown one)."""
        return self.run([self.exe, "datasets", "status", ref]).returncode == 0

    def dataset_wait_ready(self, ref: str, *, poll_s: float = 10.0, max_wait_s: float = 600.0) -> None:
        """Kaggle builds a dataset version asynchronously; a notebook pushed before `ready` can mount the OLD contents."""
        t0 = self.clock()
        while True:
            r = self.run([self.exe, "datasets", "status", ref])
            word = r.stdout.strip().lower()
            if r.returncode == 0 and word == "ready":
                return
            if r.returncode == 0 and word in {"error", "failed"}:
                raise KaggleError(f"dataset {ref} failed to build: {r.stdout.strip()[:200]}")
            if self.clock() - t0 > max_wait_s:
                raise KaggleError(f"dataset {ref} not ready after {max_wait_s:.0f}s (last status: {word or r.stderr.strip()[:100]!r})")
            self.sleep(poll_s)

    def dataset_push(self, folder: str | Path, ref: str, message: str) -> str:
        """Create the PRIVATE dataset, or add a version when it exists (a rebuilt bundle replaces the old contents)."""
        if self.dataset_exists(ref):
            return self.dataset_version(folder, message)
        return self.dataset_create(folder)
