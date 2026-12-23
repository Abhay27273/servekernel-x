"""Derive the four T3 (port) task directories from their sibling operator tasks.

A port task is the *target-language* variant of an existing operator task (same shape class, SOL, baseline, stub, oracle
and hidden-set generator) plus ONE extra file shipped to the agent: the other-language oracle of the sibling task,
as `source_kernel.py`. Only text that differs is rewritten here, so a port can never drift from its operator: the
drift guard is `tests/test_ports.py`. Run from the repo root; re-running is idempotent.

Deviation from the plan (docs/RUN_LOG.md): ports are Triton <-> Pallas only. A CUDA C++ source cannot be compiled or
validated on the machines this repository was built on, so no CUDA-source port is offered.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "specs"

# port id, target sibling, source sibling
PORTS = [
    ("port-rotary-triton-to-pallas", "rotary-tpu", "rotary-gpu"),
    ("port-rmsnorm-triton-to-pallas", "rmsnorm-residual-tpu", "rmsnorm-residual-gpu"),
    ("port-swiglu-pallas-to-triton", "silu-and-mul-gpu", "silu-and-mul-tpu"),
    ("port-int8gemm-triton-to-pallas", "quant-gemm-epilogue-tpu", "quant-gemm-epilogue-gpu"),
]
LANG = {"gpu": "triton", "tpu": "pallas"}
EXTRA_BANNED = {"pallas": ["triton"], "triton": ["jax", "jaxlib"]}   # the port must not wrap the source language's runtime


def derive(port_id: str, target: str, source: str) -> Path:
    src_dir, dst = SPECS / target, SPECS / port_id
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src_dir, dst, ignore=shutil.ignore_patterns("hidden", "__pycache__"))
    spec = (dst / "spec.yaml").read_text(encoding="utf-8")
    tgt_lang = LANG[target.rsplit("-", 1)[1]]
    src_lang = LANG[source.rsplit("-", 1)[1]]
    spec = re.sub(r"^id: .*$", f"id: {port_id}", spec, count=1, flags=re.MULTILINE)
    spec = re.sub(r"^tier: .*$", "tier: T3", spec, count=1, flags=re.MULTILINE)
    spec = re.sub(r"^banned_modules: \[", "banned_modules: [" + ", ".join(EXTRA_BANNED[tgt_lang]) + ", ", spec,
                  count=1, flags=re.MULTILINE)
    spec = spec.rstrip("\n") + f"\nsource_language: {src_lang}\nsource_task: {source}\n"
    (dst / "spec.yaml").write_text(spec, encoding="utf-8", newline="\n")
    instr = (dst / "instruction.md").read_text(encoding="utf-8")
    note = (f"## This is a port\n\nThe operator below is the same one the `{source}` task asks for in "
            f"{src_lang.capitalize()}; `/app/source_kernel.py` is a working {src_lang.capitalize()} implementation. Your job "
            f"is the {tgt_lang.capitalize()} version, scored exactly like a from-scratch {tgt_lang.capitalize()} task (S against "
            f"the speed of light of the target device). The two languages differ in memory model and tiling idioms: a "
            f"line-by-line transliteration is allowed and may be slow.\n\n")
    (dst / "instruction.md").write_text(note + instr, encoding="utf-8", newline="\n")
    return dst


def main() -> int:
    for port_id, target, source in PORTS:
        print("wrote", derive(port_id, target, source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
