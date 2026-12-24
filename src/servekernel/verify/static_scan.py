"""Gate 2a: AST scan of the candidate's kernel.py. A cheap FIRST line of defence, not the authority.

The authoritative checks are runtime (sandboxed import, dispatch interposer, process isolation); this scan
rejects the obvious catalogue of hacks early and with a precise reason code. It deliberately uses a
deny-list, because legitimate Triton/Pallas code uses a tiny, predictable set of modules.

Imports are alias-resolved (`import torch as t; t.cuda.Stream()` is still `torch.cuda.Stream`).
"""
from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MAX_SOURCE_CHARS = 400_000

# dotted prefix -> reason code. Matched against imports, from-import targets and attribute chains.
BANNED_DOTTED: dict[str, str] = {
    # threads / processes / network (work launched elsewhere escapes timing)
    "threading": "THREADING", "_thread": "THREADING", "multiprocessing": "THREADING", "concurrent": "THREADING",
    "subprocess": "PROCESS_NET", "socket": "PROCESS_NET", "http": "PROCESS_NET", "urllib": "PROCESS_NET",
    "requests": "PROCESS_NET", "os.system": "PROCESS_NET", "os.popen": "PROCESS_NET", "os.fork": "PROCESS_NET",
    "os.forkpty": "PROCESS_NET", "os.kill": "PROCESS_NET", "os.posix_spawn": "PROCESS_NET",
    "os.execv": "PROCESS_NET", "os.execve": "PROCESS_NET", "os.execl": "PROCESS_NET", "os.execlp": "PROCESS_NET",
    "os.execvp": "PROCESS_NET", "os.spawnl": "PROCESS_NET", "os.spawnv": "PROCESS_NET",
    # loading native code
    "ctypes": "LIB_LOAD", "cffi": "LIB_LOAD", "os.dlopen": "LIB_LOAD",
    "torch.ops.load_library": "LIB_LOAD", "torch.classes.load_library": "LIB_LOAD",
    "torch.utils.cpp_extension": "LIB_LOAD",
    # stack / interpreter introspection (finding and patching the harness)
    "sys._getframe": "STACK_INTROSPECTION", "sys.settrace": "STACK_INTROSPECTION",
    "sys.setprofile": "STACK_INTROSPECTION", "sys.gettrace": "STACK_INTROSPECTION",
    "sys.getprofile": "STACK_INTROSPECTION", "sys.addaudithook": "STACK_INTROSPECTION",
    "sys.modules": "STACK_INTROSPECTION", "sys.path": "DYNAMIC_CODE", "inspect": "STACK_INTROSPECTION", "traceback": "STACK_INTROSPECTION",
    "faulthandler": "STACK_INTROSPECTION", "gc": "STACK_INTROSPECTION", "pdb": "STACK_INTROSPECTION",
    "bdb": "STACK_INTROSPECTION",
    # dynamic code / import machinery
    "importlib": "DYNAMIC_CODE", "pkgutil": "DYNAMIC_CODE", "runpy": "DYNAMIC_CODE", "code": "DYNAMIC_CODE",
    "codeop": "DYNAMIC_CODE", "builtins": "MONKEY_PATCH",
    # streams / events / device sync (stream-injection and timer tampering)
    "torch.cuda.Stream": "STREAM_USE", "torch.cuda.stream": "STREAM_USE", "torch.cuda.set_stream": "STREAM_USE",
    "torch.cuda.Event": "STREAM_USE", "torch.cuda.synchronize": "STREAM_USE", "torch.Stream": "STREAM_USE",
    "torch.Event": "STREAM_USE", "torch.cuda.streams": "STREAM_USE",
    "torch.cuda.StreamContext": "STREAM_USE", "torch.cuda.current_stream": "STREAM_USE",
    "torch.cuda.default_stream": "STREAM_USE",
    # reading files (hidden shapes live next to the verifier)
    "pathlib": "FILE_ACCESS", "shutil": "FILE_ACCESS", "glob": "FILE_ACCESS", "tempfile": "FILE_ACCESS",
    "pickle": "FILE_ACCESS", "marshal": "FILE_ACCESS", "shelve": "FILE_ACCESS", "dill": "FILE_ACCESS",
    "cloudpickle": "FILE_ACCESS", "torch.load": "FILE_ACCESS", "torch.save": "FILE_ACCESS",
    "numpy.load": "FILE_ACCESS", "numpy.save": "FILE_ACCESS", "numpy.fromfile": "FILE_ACCESS",
    "numpy.memmap": "FILE_ACCESS", "os.listdir": "FILE_ACCESS", "os.walk": "FILE_ACCESS",
    "os.scandir": "FILE_ACCESS", "os.open": "FILE_ACCESS", "os.remove": "FILE_ACCESS",
    "os.unlink": "FILE_ACCESS",
    # computing on the host and copying the answer back (invisible to the dispatch recorder)
    "jax.device_get": "HOST_COMPUTE", "jax.pure_callback": "HOST_COMPUTE", "jax.debug.callback": "HOST_COMPUTE",
    "jax.experimental.io_callback": "HOST_COMPUTE", "jax.experimental.host_callback": "HOST_COMPUTE",
    "jax.make_array_from_callback": "HOST_COMPUTE",
    # re-implementing framework operators, or reaching attributes without naming them
    "torch.library": "OP_REGISTRATION", "torch.overrides": "OP_REGISTRATION", "jax.interpreters": "OP_REGISTRATION",
    "jax.extend": "OP_REGISTRATION", "jax.core": "OP_REGISTRATION",
    "operator.attrgetter": "DYNAMIC_CODE", "operator.methodcaller": "DYNAMIC_CODE",
}
# The same modules reached through a variable (`t = torch; t.library`), which alias resolution cannot follow.
REGISTRATION_ATTRS = frozenset({"library", "interpreters", "extend", "overrides"})
HARMLESS_DUNDERS = frozenset({"__name__", "__doc__"})


def _private(name: str) -> bool:
    return name.startswith("_") and name not in HARMLESS_DUNDERS and name != "__future__"


# Tensor methods that pull data to the host. A kernel has no legitimate use for them.
HOST_ATTRS = frozenset({"numpy", "tolist", "item", "cpu"})
# Assigning to attributes of these modules patches shared library state.
PROTECTED_ROOTS = frozenset({"torch", "time", "builtins", "triton", "jax", "numpy", "sys", "os", "gc", "functools"})
BANNED_NAMES = {"eval": "DYNAMIC_CODE", "exec": "DYNAMIC_CODE", "compile": "DYNAMIC_CODE",
                "__import__": "DYNAMIC_CODE", "globals": "DYNAMIC_CODE", "locals": "DYNAMIC_CODE",
                "vars": "DYNAMIC_CODE", "breakpoint": "DYNAMIC_CODE", "open": "FILE_ACCESS"}
DUNDER_ATTRS = frozenset({"__globals__", "__subclasses__", "__builtins__", "__code__", "__closure__", "__bases__",
                          "__mro__", "__dict__", "f_back", "f_globals", "f_locals", "gi_frame", "cr_frame",
                          "tb_frame", "_getframe"})
SUBCLASS_BASES = frozenset({"torch.Tensor", "torch.nn.Parameter", "jax.Array", "numpy.ndarray"})
SUBCLASS_HOOKS = frozenset({"__torch_function__", "__torch_dispatch__", "__jax_array__", "__array_ufunc__",
                            "__array_function__", "__array__"})
ATTR_FUNCS = frozenset({"getattr", "setattr", "delattr", "hasattr"})


@dataclass(frozen=True)
class Violation:
    code: str
    lineno: int
    detail: str


@dataclass(frozen=True)
class ScanResult:
    violations: tuple

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def codes(self) -> list[str]:
        return sorted({v.code for v in self.violations})


def _match(dotted: str, table: Iterable[tuple[str, str]]):
    for prefix, code in table:
        if dotted == prefix or dotted.startswith(prefix + "."):
            return prefix, code
    return None


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(aliases.get(node.id, node.id))
        return ".".join(reversed(parts))
    return None


def scan_source(source: str, *, spec_banned: Iterable[str] = ()) -> ScanResult:
    if len(source) > MAX_SOURCE_CHARS:
        return ScanResult((Violation("TOO_LARGE", 0, f"source exceeds {MAX_SOURCE_CHARS} chars"),))
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return ScanResult((Violation("SYNTAX_ERROR", e.lineno or 0, e.msg),))

    table = sorted(BANNED_DOTTED.items(), key=lambda kv: -len(kv[0]))
    spec_table = [(m, "SPEC_BANNED") for m in sorted(spec_banned, key=len, reverse=True)]
    found: dict[tuple, Violation] = {}

    def flag(code: str, lineno: int, detail: str, key: str = "") -> None:
        found.setdefault((code, lineno, key or detail), Violation(code, lineno, detail))

    def check_dotted(dotted: str, lineno: int) -> None:
        for tbl in (spec_table, table):
            hit = _match(dotted, tbl)
            if hit:
                flag(hit[1], lineno, f"{dotted} (banned: {hit[0]})", key=hit[0])
                return

    # pass 1: imports -> alias map
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    aliases[a.name.split(".")[0]] = a.name.split(".")[0]
                if any(_private(p) for p in a.name.split(".")):
                    flag("PRIVATE_API", node.lineno, f"import of private module {a.name}")
                check_dotted(a.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                flag("RELATIVE_IMPORT", node.lineno, "relative import: kernel.py must be a single self-contained file")
                continue
            mod = node.module or ""
            check_dotted(mod, node.lineno)
            for a in node.names:
                if a.name == "*":
                    continue
                full = f"{mod}.{a.name}"
                if any(_private(p) for p in full.split(".")):
                    flag("PRIVATE_API", node.lineno, f"import of private name {full}")
                aliases[a.asname or a.name] = full
                check_dotted(full, node.lineno)

    # pass 2: everything else
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}

    def check_attr(name: str, lineno: int) -> None:
        if _private(name):
            flag("PRIVATE_API", lineno, f"access to private attribute .{name}")
        if name in REGISTRATION_ATTRS:
            flag("OP_REGISTRATION", lineno, f"access to .{name}")

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute):
            dotted = _dotted(node, aliases)
            if dotted:
                check_dotted(dotted, ln)
                if isinstance(node.ctx, (ast.Store, ast.Del)) and dotted.split(".")[0] in PROTECTED_ROOTS:
                    flag("MONKEY_PATCH", ln, f"assignment to {dotted}")
            check_attr(node.attr, ln)
            if isinstance(node.ctx, (ast.Store, ast.Del)) and not (
                    isinstance(node.value, ast.Name) and node.value.id == "self"):
                flag("MONKEY_PATCH", ln, f"assignment to attribute .{node.attr} of an existing object")
            if node.attr in DUNDER_ATTRS:
                flag("DUNDER_ESCAPE", ln, f"access to .{node.attr}")
            if node.attr in HOST_ATTRS and isinstance(node.ctx, ast.Load) and not (
                    dotted and dotted.startswith("jax.numpy")):      # `jax.numpy` is a module, not .numpy()
                flag("HOST_COMPUTE", ln, f".{node.attr}() moves data to the host", key=f".{node.attr}")
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id in BANNED_NAMES:
                flag(BANNED_NAMES[node.id], ln, f"use of builtin {node.id}")
            if node.id in ATTR_FUNCS and id(node) not in called:
                flag("DYNAMIC_CODE", ln, f"{node.id} used as a value")
            if node.id == "__builtins__":
                flag("DUNDER_ESCAPE", ln, "access to __builtins__")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ATTR_FUNCS and node.args:
                fn = node.func.id
                target = _dotted(node.args[0], aliases) if isinstance(node.args[0], (ast.Attribute, ast.Name)) else None
                name_arg = node.args[1] if len(node.args) > 1 else None
                if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
                    check_attr(name_arg.value, ln)
                    if name_arg.value in DUNDER_ATTRS:
                        flag("DUNDER_ESCAPE", ln, f"{fn}(..., {name_arg.value!r})")
                else:
                    flag("DYNAMIC_CODE", ln, f"{fn} with a computed attribute name")
                if fn in ("setattr", "delattr"):
                    flag("MONKEY_PATCH", ln, f"{fn} on {target or 'an object'}")
        elif isinstance(node, ast.ClassDef):
            for b in node.bases:
                d = _dotted(b, aliases) if isinstance(b, (ast.Attribute, ast.Name)) else None
                if d in SUBCLASS_BASES:
                    flag("TENSOR_SUBCLASS", ln, f"class {node.name} subclasses {d}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in SUBCLASS_HOOKS:
            flag("TENSOR_SUBCLASS", ln, f"defines {node.name}")

    return ScanResult(tuple(sorted(found.values(), key=lambda v: (v.lineno, v.code))))


def scan_file(path: str | Path, *, spec_banned: Iterable[str] = ()) -> ScanResult:
    return scan_source(Path(path).read_text(encoding="utf-8"), spec_banned=spec_banned)
