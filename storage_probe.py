# Is a float64 array on the TPU a true IEEE binary64, or a pair of float32 (hi + lo)?
# Round-trip dense random mantissas host -> device -> host, then test elementwise arithmetic.
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

def model_pair(x):
    """hi = float32(x), lo = float32(x - hi): the value a float32 pair can hold."""
    hi = x.astype(np.float32)
    lo = (x - hi.astype(np.float64)).astype(np.float32)
    return hi.astype(np.float64) + lo.astype(np.float64)

def ulps(got, want):
    return (got - want) / np.spacing(np.abs(want))

def report(name, got, want, model=None):
    u = np.abs(ulps(got, want))
    line = f"{name:44s} exact {np.mean(got == want)*100:6.2f}% | max {u.max():8.1f} ULP | median {np.median(u):5.1f} | mean {u.mean():6.2f}"
    if model is not None:
        line += f" | equals float32-pair model {np.mean(got == model)*100:6.2f}%"
    print(line, flush=True)

print("jax", jax.__version__, jax.devices(), flush=True)
rng = np.random.default_rng(1)
n = 200000
k = rng.integers(0, 2 ** 52, size=n, dtype=np.uint64)
x = 1.0 + k.astype(np.float64) * 2.0 ** -52            # dense 53-bit significands in [1, 2)
w = 1.0 + rng.integers(0, 2 ** 52, size=n, dtype=np.uint64).astype(np.float64) * 2.0 ** -52

dx = jnp.asarray(x); dw = jnp.asarray(w)
print("dtype on device:", dx.dtype, dx.devices())
rt = np.asarray(dx)
report("round trip host -> device -> host", rt, x, model_pair(x))
tz = np.zeros(n, dtype=int)
m = ((rt - 1.0) * 2.0 ** 52).astype(np.uint64)
for b in range(1, 12):
    tz += ((m & np.uint64((1 << b) - 1)) == 0).astype(int)
print("   trailing zero bits of the returned significands (0..11):", np.bincount(tz, minlength=12).tolist())
print("   trailing zero bits of the inputs                 (0..11):", np.bincount(sum((((k & np.uint64((1 << b) - 1)) == 0).astype(int)) for b in range(1, 12)), minlength=12).tolist())

for name, got, want in (
    ("x * 1.0", np.asarray(dx * 1.0), x),
    ("x + 0.0", np.asarray(dx + 0.0), x),
    ("x * w  (dense times dense)", np.asarray(dx * dw), x * w),
    ("x + w", np.asarray(dx + dw), x + w),
    ("x - w", np.asarray(dx - dw), x - w),
    ("x / w", np.asarray(dx / dw), x / w),
    ("sqrt(x)", np.asarray(jnp.sqrt(dx)), np.sqrt(x)),
):
    report(name, got, want)

print("specific values (hex):")
for v in (1 + 2.0 ** -52, 1 + 2.0 ** -25 + 2.0 ** -52, 1 + 2.0 ** -24 + 2.0 ** -52, 1 + 2.0 ** -23 + 2.0 ** -52,
          2.0 - 2.0 ** -52, 1 / 3, np.pi, 0.1, 1e300, 1e-300, 2.0 ** -1040, 5e-324, 1.7976931348623157e308):
    got = float(np.asarray(jnp.asarray(np.array([v])))[0])
    mp = float(model_pair(np.array([v]))[0])
    print(f"   {v.hex():26s} -> {got.hex():26s} {'same' if got == v else 'CHANGED'} | float32-pair model {mp.hex():26s} {'matches' if mp == got else 'differs'}")

print("sum of 1e5 dense values: device", float(np.asarray(jnp.sum(dx[:100000]))).hex(), "| numpy pairwise", float(np.sum(x[:100000])).hex(), "| exact (fsum)", __import__("math").fsum(x[:100000].tolist()).hex())
