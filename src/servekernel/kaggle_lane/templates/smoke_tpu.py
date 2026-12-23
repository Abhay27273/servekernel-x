# ServeKernel-X G0 smoke test (TPU). Self-contained: no project code, no data. Runs one trivial Pallas kernel on
# the session's TPU and prints a JSON line that `servekernel kaggle pull` reads back. It also records WHY a TPU might be
# missing (JAX silently falls back to CPU), without printing any secret: only TPU / PJRT / JAX / XLA environment names.
import glob
import importlib.metadata as md
import importlib.util
import json
import os
import sys

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def _add(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]


def _ver(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


diag = {"default_backend": jax.default_backend(), "all_devices": [(d.platform, d.device_kind) for d in jax.devices()],
        "packages": {n: _ver(n) for n in ("jax", "jaxlib", "libtpu", "libtpu-nightly", "torch_xla", "tensorflow", "tensorflow-tpu")},
        "libtpu_importable": importlib.util.find_spec("libtpu") is not None,
        "device_nodes": sorted(glob.glob("/dev/accel*") + glob.glob("/dev/vfio/*")),
        "env": {k: v[:120] for k, v in os.environ.items() if k.startswith(("TPU", "PJRT", "JAX", "XLA", "CLOUD_TPU"))}}
try:
    diag["jax_devices_tpu"] = [str(d) for d in jax.devices("tpu")]
except Exception as e:  # noqa: BLE001 - the message is the diagnosis
    diag["jax_devices_tpu"] = f"{type(e).__name__}: {str(e)[:400]}"

tpus = [d for d in jax.devices() if d.platform == "tpu"]
res = {"kind": "smoke", "platform": "tpu", "jax": jax.__version__, "python": sys.version.split()[0],
       "devices": [d.device_kind for d in tpus], "diag": diag}
if tpus:
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    y = jnp.ones((8, 128), jnp.float32)
    out = pl.pallas_call(_add, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x, y)
    res["pallas_kernel_correct"] = bool(jnp.allclose(out, x + y))
else:
    res["pallas_kernel_correct"] = False
print("SERVEKERNEL_SMOKE " + json.dumps(res))
with open("smoke.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
