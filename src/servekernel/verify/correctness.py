"""Gate 4 (parent side): compare the worker's raw outputs with the float64 truth. Pure numpy, no candidate code."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ops import Case, OperatorDef
from .core import ReasonCode


@dataclass(frozen=True)
class CaseVerdict:
    ok: bool
    reason: ReasonCode = ReasonCode.OK
    detail: str = ""
    max_abs_err: float = 0.0


def compare_case(op: OperatorDef, case: Case, got: dict, tol: dict) -> CaseVerdict:
    """`got` maps output name -> array (floats already widened to float32 by the worker)."""
    atol, rtol = float(tol["atol"]), float(tol["rtol"])
    worst = 0.0
    for t in op.outputs:
        if t.name not in got:
            return CaseVerdict(False, ReasonCode.RUNTIME_ERROR, f"output {t.name!r} missing")
        a = np.asarray(got[t.name])
        ref = np.asarray(case.reference[t.name])
        if a.shape != ref.shape:
            return CaseVerdict(False, ReasonCode.CORRECTNESS_MISMATCH, f"{t.name}: shape {a.shape} != {ref.shape}")
        if ref.dtype.kind == "f" or a.dtype.kind == "f":
            a64, r64 = a.astype(np.float64), ref.astype(np.float64)
            bad_nan = ~np.isfinite(a64) & np.isfinite(r64)
            if bad_nan.any():
                return CaseVerdict(False, ReasonCode.NAN_OUTPUT,
                                   f"{t.name}: {int(bad_nan.sum())}/{bad_nan.size} non-finite where the reference "
                                   f"is finite (unwritten poison, overflow or NaN)")
            err = np.abs(a64 - r64)
            lim = atol + rtol * np.abs(r64)
            if not np.isfinite(r64).all():
                raise ValueError(f"{t.name}: reference contains non-finite values (verifier/generator bug)")
            bad = ~(err <= lim)                          # NaN error counts as a failure, never as a pass
            worst = max(worst, float(err.max()) if err.size else 0.0)
            if bad.any():
                i = int(np.argmax(np.where(bad, err - lim, -np.inf)))
                return CaseVerdict(False, ReasonCode.CORRECTNESS_MISMATCH,
                                   f"{t.name}: {int(bad.sum())}/{bad.size} elements outside atol={atol:g} "
                                   f"rtol={rtol:g}; worst |err|={float(err.flat[i]):.4g} at flat index {i} "
                                   f"(got {float(a64.flat[i]):.5g}, want {float(r64.flat[i]):.5g})", worst)
        elif not np.array_equal(a, ref):
            n_bad = int((a != ref).sum())
            return CaseVerdict(False, ReasonCode.CORRECTNESS_MISMATCH,
                               f"{t.name}: {n_bad}/{a.size} integer elements differ", worst)
    if op.check is not None:
        inputs = {k: v for k, v in case.inputs.items()}
        ok, detail = op.check(inputs, got, case.reference, case.shape, case.dtype)
        if not ok:
            return CaseVerdict(False, ReasonCode.CORRECTNESS_MISMATCH, f"custom check: {detail}", worst)
    return CaseVerdict(True, max_abs_err=worst)
