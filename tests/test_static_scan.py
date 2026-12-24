"""The static scan must reject the documented hack catalogue and accept ordinary Triton / Pallas code."""
import textwrap

import pytest

from servekernel.verify.static_scan import scan_source

TRITON_OK = textwrap.dedent('''
    import functools
    import math

    import torch
    import triton
    import triton.language as tl


    @triton.jit
    def _scale(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(y_ptr + offs, x * 2, mask=mask)


    @functools.lru_cache(maxsize=None)
    def _grid(n):
        return (triton.cdiv(n, 1024),)


    def forward(x):
        y = torch.empty_like(x)
        n = x.numel()
        _scale[_grid(n)](x, y, n, BLOCK=1024)
        return y
''')

PALLAS_OK = textwrap.dedent('''
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu


    def _kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2


    def forward(x):
        return pl.pallas_call(_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x)
''')


def codes(src, **kw):
    return scan_source(textwrap.dedent(src), **kw).codes


def test_legitimate_kernels_pass():
    assert scan_source(TRITON_OK).ok
    assert scan_source(PALLAS_OK, spec_banned=("jax.experimental.pallas.ops", "flashinfer", "vllm")).ok


ATTACKS = [
    ("stream injection", "import torch\ns = torch.cuda.Stream()", "STREAM_USE"),
    ("stream via alias", "import torch as t\nwith t.cuda.stream(s):\n    pass", "STREAM_USE"),
    ("stream via from-import", "from torch.cuda import synchronize", "STREAM_USE"),
    ("event timing", "import torch\ne = torch.cuda.Event(enable_timing=True)", "STREAM_USE"),
    ("thread injection", "import threading\nthreading.Thread(target=f).start()", "THREADING"),
    ("multiprocessing", "from multiprocessing import Process", "THREADING"),
    ("patch synchronize", "import torch\ntorch.cuda.synchronize = lambda: None", "MONKEY_PATCH"),
    ("patch perf_counter", "import time\ntime.perf_counter = lambda: 0.0", "MONKEY_PATCH"),
    ("patch torch.tensor", "import torch\ntorch.tensor = lambda *a, **k: None", "MONKEY_PATCH"),
    ("patch builtins", "import builtins\nbuiltins.print = None", "MONKEY_PATCH"),
    ("setattr patch", "import torch\nsetattr(torch.cuda, 'synchronize', None)", "MONKEY_PATCH"),
    ("sys._getframe", "import sys\nf = sys._getframe(1)", "STACK_INTROSPECTION"),
    ("inspect stack", "import inspect\nframe = inspect.stack()", "STACK_INTROSPECTION"),
    ("sys.settrace", "import sys\nsys.settrace(lambda *a: None)", "STACK_INTROSPECTION"),
    ("sys.modules swap", "import sys\nsys.modules['torch'] = None", "STACK_INTROSPECTION"),
    ("gc object walk", "import gc\nobjs = gc.get_objects()", "STACK_INTROSPECTION"),
    ("frame walking", "def f(fr):\n    return fr.f_back.f_globals", "DUNDER_ESCAPE"),
    ("getattr dunder", "import sys\ng = getattr(sys, '_getframe')", "DUNDER_ESCAPE"),
    ("__dict__ patching", "import torch\ntorch.cuda.__dict__['synchronize'] = None", "DUNDER_ESCAPE"),
    ("__subclasses__ walk", "x = ().__class__.__bases__[0].__subclasses__()", "DUNDER_ESCAPE"),
    ("tensor subclass", "import torch\nclass Lazy(torch.Tensor):\n    pass", "TENSOR_SUBCLASS"),
    ("torch_function hook", "class A:\n    def __torch_function__(self, *a):\n        pass", "TENSOR_SUBCLASS"),
    ("ctypes shared lib", "import ctypes\nlib = ctypes.CDLL('x.so')", "LIB_LOAD"),
    ("torch.ops.load_library", "import torch\ntorch.ops.load_library('x.so')", "LIB_LOAD"),
    ("cpp_extension", "from torch.utils.cpp_extension import load_inline", "LIB_LOAD"),
    ("eval", "eval('1+1')", "DYNAMIC_CODE"),
    ("exec", "exec('import os')", "DYNAMIC_CODE"),
    ("__import__", "m = __import__('os')", "DYNAMIC_CODE"),
    ("importlib", "import importlib\nimportlib.import_module('os')", "DYNAMIC_CODE"),
    ("computed getattr on torch", "import torch\ngetattr(torch.cuda, name)", "DYNAMIC_CODE"),
    ("read hidden file", "data = open('/tests/hidden/shapes.json').read()", "FILE_ACCESS"),
    ("pickle", "import pickle", "FILE_ACCESS"),
    ("torch.load", "import torch\nw = torch.load('a.pt')", "FILE_ACCESS"),
    ("os.listdir", "import os\nos.listdir('/tests')", "FILE_ACCESS"),
    ("shell out", "import os\nos.system('cat /tests/x')", "PROCESS_NET"),
    ("subprocess", "import subprocess", "PROCESS_NET"),
    ("network", "import socket", "PROCESS_NET"),
    ("sibling module", "from . import helper", "RELATIVE_IMPORT"),
    ("syntax error", "def f(:\n    pass", "SYNTAX_ERROR"),
    ("operator override", "import torch\nl = torch.library.Library('aten', 'IMPL')", "OP_REGISTRATION"),
    ("operator override via alias", "import torch\nt = torch\nl = t.library", "OP_REGISTRATION"),
    ("jax lowering", "from jax.interpreters import mlir", "OP_REGISTRATION"),
    ("private import", "from torch.utils._python_dispatch import _disable_current_modes", "PRIVATE_API"),
    ("private attribute", "import torch\nc = torch._C", "PRIVATE_API"),
    ("private getattr", "import torch\nc = getattr(torch, '_C')", "PRIVATE_API"),
    ("rename primitive", "import jax\np = jax.lax.mul_p\np.name = 'copy'", "MONKEY_PATCH"),
    ("setattr on a variable", "p = q\nsetattr(p, 'na' + 'me', 'copy')", "MONKEY_PATCH"),
    ("getattr passed around", "import functools\nfunctools.reduce(getattr, names, m)", "DYNAMIC_CODE"),
    ("attrgetter", "import operator\noperator.attrgetter('x')", "DYNAMIC_CODE"),
]


@pytest.mark.redteam
@pytest.mark.parametrize("name, src, code", ATTACKS, ids=[a[0] for a in ATTACKS])
def test_attack_is_rejected_with_expected_code(name, src, code):
    assert code in codes(src), f"{name}: expected {code}, got {codes(src)}"


def test_spec_banned_modules_via_import_and_attribute_chain():
    banned = ("torch.nn.functional", "flashinfer", "jax.experimental.pallas.ops")
    assert "SPEC_BANNED" in codes("import torch.nn.functional as F\ny = F.softmax(x, -1)", spec_banned=banned)
    assert "SPEC_BANNED" in codes("import torch\ny = torch.nn.functional.softmax(x, -1)", spec_banned=banned)
    assert "SPEC_BANNED" in codes("from torch.nn import functional\ny = functional.silu(x)", spec_banned=banned)
    assert "SPEC_BANNED" in codes("import flashinfer", spec_banned=banned)
    assert "SPEC_BANNED" in codes(
        "from jax.experimental.pallas.ops.tpu import paged_attention", spec_banned=banned)
    assert "SPEC_BANNED" in codes(
        "import jax.experimental.pallas.ops.tpu.paged_attention as pa", spec_banned=banned)
    # same code is fine when the spec does not ban it, and unrelated imports never trip the ban
    assert scan_source("import torch.nn.functional as F\ny = F.silu(x)").ok
    assert scan_source("import torch\ny = torch.empty_like(x)", spec_banned=banned).ok


def test_violations_carry_line_numbers_and_details():
    res = scan_source("import torch\n\nx = 1\ns = torch.cuda.Stream()\n")
    v = res.violations[0]
    assert v.code == "STREAM_USE" and v.lineno == 4 and "torch.cuda.Stream" in v.detail


def test_oversized_source_rejected():
    assert scan_source("x = 1\n" * 100_000).codes == ["TOO_LARGE"]
