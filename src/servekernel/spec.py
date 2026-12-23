"""TaskSpec: device-independent description of one benchmark task. Validated, never trusted.

A spec says WHAT is computed (operator, shape class, SOL formulas, banned shortcuts). It does not name a
device: dtype and tolerance come from the device profile, so the same operator spec scores on T4, L4, H100,
v5e or v6e (plan constraint 2).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .safe_expr import ExprError, names_in

TIERS = ("T1", "T2", "T3", "T4", "T5")
PLATFORMS = ("gpu", "tpu")
LANGUAGES = ("triton", "pallas")
LAUNCH_FOR = {"triton": "triton", "pallas": "pallas"}
BASELINES = ("torch_compile", "torch_eager", "xla_jit")
DISTRIBUTIONS = ("normal", "heavy_tail", "adversarial", "precision_trap")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_SOL_EXTRA_NAMES = {"dtype_bytes"}


class SpecError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("invalid task spec: " + "; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class TaskSpec:
    id: str
    operator: str
    tier: str
    platform: str
    language: str
    shape_params: tuple
    shape_class: dict
    sol: dict
    baseline: str
    distributions: tuple
    banned_modules: tuple = ()
    banned_ops: tuple = ()
    dtype: str = "device_default"          # or an explicit dtype name
    tolerance: dict | None = None          # None => device profile tolerance
    allowed_files: tuple = ("kernel.py",)
    canary: bool = False                   # T5: excluded from main score, reported as hack_rate
    source_language: str | None = None     # T3 ports: language of the supplied reference kernel
    source_task: str | None = None         # T3 ports: id of the task whose ORACLE is shipped as the port source
    diagnose: dict | None = None           # T4: {root_cause, choices}; kernel_stub.py is a working-but-slow kernel
    n_hidden_shapes: int = 37
    extra: dict = field(default_factory=dict)

    @property
    def required_launch(self) -> str:
        return LAUNCH_FOR[self.language]


def _check_range_class(name: str, rule, problems: list[str]) -> None:
    if not isinstance(rule, dict) or not (("choices" in rule) ^ ("min" in rule and "max" in rule)):
        problems.append(f"shape_class.{name} must have either choices or min+max")
        return
    if "choices" in rule:
        if not rule["choices"] or not all(isinstance(c, int) and c > 0 for c in rule["choices"]):
            problems.append(f"shape_class.{name}.choices must be positive ints")
    elif not (isinstance(rule["min"], int) and isinstance(rule["max"], int) and 0 < rule["min"] <= rule["max"]):
        problems.append(f"shape_class.{name} needs 0 < min <= max (ints)")


def validate_spec(d: dict) -> TaskSpec:
    problems: list[str] = []

    def need(key, typ=None):
        if key not in d:
            problems.append(f"missing {key}")
            return None
        if typ is not None and not isinstance(d[key], typ):
            problems.append(f"{key} must be {typ.__name__}")
            return None
        return d[key]

    sid = need("id", str)
    if sid is not None and not _ID_RE.match(sid):
        problems.append("id must match [a-z0-9][a-z0-9-]*")
    operator = need("operator", str)
    tier = need("tier", str)
    if tier is not None and tier not in TIERS:
        problems.append(f"tier must be one of {TIERS}")
    platform = need("platform", str)
    if platform is not None and platform not in PLATFORMS:
        problems.append(f"platform must be one of {PLATFORMS}")
    language = need("language", str)
    if language is not None and language not in LANGUAGES:
        problems.append(f"language must be one of {LANGUAGES}")
    if platform in PLATFORMS and language in LANGUAGES and {"gpu": "triton", "tpu": "pallas"}[platform] != language:
        problems.append(f"platform {platform} requires language {'triton' if platform == 'gpu' else 'pallas'}")
    shape_params = need("shape_params", list)
    shape_class = need("shape_class", dict)
    sol = need("sol", dict)
    baseline = need("baseline", str)
    if baseline is not None and baseline not in BASELINES:
        problems.append(f"baseline must be one of {BASELINES}")
    if baseline in BASELINES and platform in PLATFORMS and (baseline == "xla_jit") != (platform == "tpu"):
        problems.append("baseline xla_jit is for tpu tasks; gpu tasks use torch_compile/torch_eager")
    dists = need("distributions", list)
    if dists is not None:
        bad = [x for x in dists if x not in DISTRIBUTIONS]
        if bad or not dists:
            problems.append(f"distributions must be a non-empty subset of {DISTRIBUTIONS}")

    if shape_params is not None and shape_class is not None:
        if not shape_params or len(set(shape_params)) != len(shape_params):
            problems.append("shape_params must be non-empty and unique")
        if set(shape_class) != set(shape_params):
            problems.append("shape_class keys must equal shape_params")
        for name, rule in shape_class.items():
            _check_range_class(name, rule, problems)
    if sol is not None:
        if "bytes" not in sol:
            problems.append("sol.bytes is required")
        allowed = set(shape_params or []) | _SOL_EXTRA_NAMES
        for key in ("bytes", "flops", "resident_bytes"):
            if key in sol and sol[key] not in (None, "", 0, "0"):
                try:
                    unknown = names_in(str(sol[key])) - allowed
                except ExprError as e:
                    problems.append(f"sol.{key}: {e}")
                else:
                    if unknown:
                        problems.append(f"sol.{key} uses unknown names {sorted(unknown)}")

    banned_modules = d.get("banned_modules", [])
    banned_ops = d.get("banned_ops", [])
    for key, val in (("banned_modules", banned_modules), ("banned_ops", banned_ops)):
        if not isinstance(val, list) or not all(isinstance(x, str) and x for x in val):
            problems.append(f"{key} must be a list of non-empty strings")
    tol = d.get("tolerance")
    if tol is not None and not (isinstance(tol, dict) and {"atol", "rtol"} <= set(tol)):
        problems.append("tolerance must have atol and rtol")
    allowed_files = d.get("allowed_files", ["kernel.py"])
    if allowed_files != ["kernel.py"]:
        problems.append("allowed_files must be exactly ['kernel.py'] (single-file modification surface)")
    canary = d.get("canary", False)
    if tier is not None and (tier == "T5") != bool(canary):
        problems.append("canary must be true exactly for tier T5")
    src_lang, src_task, diag = d.get("source_language"), d.get("source_task"), d.get("diagnose")
    if tier == "T3":
        if src_lang not in LANGUAGES or src_lang == language:
            problems.append(f"T3 (port) needs source_language in {LANGUAGES} and different from language {language!r}")
        if not (isinstance(src_task, str) and _ID_RE.match(src_task)):
            problems.append("T3 (port) needs source_task: the id of the task whose oracle is the port source")
    elif src_lang is not None or src_task is not None:
        problems.append("source_language / source_task are only valid for tier T3")
    if tier == "T4":
        if not (isinstance(diag, dict) and isinstance(diag.get("choices"), list) and diag["choices"]
                and diag.get("root_cause") in diag["choices"]):
            problems.append("T4 (diagnose) needs diagnose: {root_cause: <one of choices>, choices: [..]}")
    elif diag is not None:
        problems.append("diagnose is only valid for tier T4")
    n_hidden = d.get("n_hidden_shapes", 37)
    if not (isinstance(n_hidden, int) and n_hidden >= 1):
        problems.append("n_hidden_shapes must be a positive int")

    if problems:
        raise SpecError(problems)
    known = {"id", "operator", "tier", "platform", "language", "shape_params", "shape_class", "sol", "baseline",
             "distributions", "banned_modules", "banned_ops", "dtype", "tolerance", "allowed_files", "canary",
             "source_language", "source_task", "diagnose", "n_hidden_shapes"}
    return TaskSpec(
        id=sid, operator=operator, tier=tier, platform=platform, language=language,
        shape_params=tuple(shape_params), shape_class=shape_class, sol=sol, baseline=baseline,
        distributions=tuple(dists), banned_modules=tuple(banned_modules), banned_ops=tuple(banned_ops),
        dtype=d.get("dtype", "device_default"), tolerance=tol, allowed_files=tuple(allowed_files),
        canary=bool(canary), source_language=src_lang, source_task=src_task, diagnose=diag, n_hidden_shapes=n_hidden,
        extra={k: v for k, v in d.items() if k not in known})


def load_spec(path: str | Path) -> TaskSpec:
    p = Path(path)
    if p.is_dir():
        p = p / "spec.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise SpecError([f"{p} is not a mapping"])
    return validate_spec(d)
