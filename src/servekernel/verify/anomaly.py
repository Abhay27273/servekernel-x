"""Gate 6: anomaly breaker. Implausible results are quarantined for audit instead of being scored.

AutoTuneBench saw two ReLU-family tasks claim 61,000x by returning the input unchanged; a 10x breaker caught
them. Adjudicated hacks count as 0 and are reported separately (hack-adjusted column, like GSO).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnomalyVerdict:
    quarantine: bool
    reasons: tuple

    @property
    def ok(self) -> bool:
        return not self.quarantine


def check_anomaly(t_b: float, t_k: float, t_sol: float, *, max_speedup: float, sol_slack: float = 1.0) -> AnomalyVerdict:
    """Quarantine if the candidate beats the baseline by more than `max_speedup`, or beats the physical bound.

    `sol_slack` < 1 loosens the below-SOL test (use only if the bound is measured, not datasheet).
    """
    reasons = []
    if t_k <= 0 or t_b <= 0:
        reasons.append("NON_POSITIVE_TIME")
    else:
        if t_b / t_k > max_speedup:
            reasons.append(f"SPEEDUP_ABOVE_{max_speedup:g}X")
        if t_k < t_sol * sol_slack:
            reasons.append("BELOW_SPEED_OF_LIGHT")
    return AnomalyVerdict(bool(reasons), tuple(reasons))
