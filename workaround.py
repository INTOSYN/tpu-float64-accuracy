"""A float64 matrix product on the TPU that does not go through dot_general: accuracy and cost."""
import time
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from fractions import Fraction
import tpu_f64_dot_model as M


@jax.jit
def matmul_rowwise(a, b):
    """a @ b for float64 arrays with elementwise multiplies and sums only (memory k*n per row of a)."""
    return lax.map(lambda row: jnp.sum(row[:, None] * b, axis=0), a)


mm = jax.jit(jnp.matmul)
put = lambda x: jnp.asarray(x, dtype=jnp.float64)
print("jax", jax.__version__, jax.devices(), flush=True)

print("1. the examples (device results)")
t = 2.0 ** -49
ex = [("[1, 2^-49] . [1, 128]", np.array([[1.0, t]]), np.array([[1.0], [128.0]]), None)]
for log_n in (16, 20, 24):
    n = 2 ** log_n
    a = np.full((1, n + 1), t); a[0, 0] = 1.0
    b = np.full((n + 1, 1), 128.0); b[0, 0] = 1.0
    ex.append((f"[1, 2^-49 x 2^{log_n}] . [1, 128 x 2^{log_n}]", a, b, 1.0 + n * 2.0 ** -42))
a = np.full((1, 100001), 3e-16); a[0, 0] = 1.0; b = np.full((100001, 1), 200.0); b[0, 0] = 1.0
ex.append(("[1, 3e-16 x 100000] . [1, 200 x 100000]", a, b, None))
ex.append(("[1, 2^-49, -1] . [1, 128, 1]", np.array([[1.0, t, -1.0]]), np.array([[1.0], [128.0], [1.0]]), None))
for name, a, b, exact in ex:
    if exact is None:
        exact = float(sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a[0], b[:, 0])))
    da, db = put(a), put(b)
    res = {"matmul": mm(da, db), "a @ b": da @ db, "jnp.dot": jnp.dot(da, db), "einsum": jnp.einsum("ik,kj->ij", da, db),
           "tensordot": jnp.tensordot(da, db, axes=1), "row-wise multiply+sum": matmul_rowwise(da, db)}
    print(f"   {name}: exact {exact!r}")
    for k, v in res.items():
        v = float(np.asarray(v).reshape(-1)[0])
        print(f"      {k:24s} {v!r:24} relative error {abs(v - exact) / abs(exact):.1e}", flush=True)

print("2. error in units of 2^-53 * sum|a||b| (maximum / median) and time per call")
rng = np.random.default_rng(33)
def stats(v, ex_, sc):
    e = np.abs(np.asarray(v) - ex_) / (sc * 2.0 ** -53)
    return f"{e.max():9.1f} /{np.median(e):5.1f}"
for spread in (0, 30):
    a = rng.standard_normal((32, 64)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (32, 64)))
    b = rng.standard_normal((64, 32)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (64, 32)))
    e_, sc = M.exact_dot(a, b), M.scale_dot(a, b)
    print(f"   32x64x32, exponent spread +-{spread}: matmul {stats(mm(put(a), put(b)), e_, sc)} | row-wise multiply+sum {stats(matmul_rowwise(put(a), put(b)), e_, sc)} | host NumPy {stats(a @ b, e_, sc)}", flush=True)

def timeit(f, *args, reps=5):
    np.asarray(f(*args))                      # compile + warm up
    t0 = time.perf_counter()
    for _ in range(reps):
        r = f(*args)
    np.asarray(r)
    return (time.perf_counter() - t0) / reps
for n in (128, 256, 512, 1024):
    a = rng.standard_normal((n, n)); b = rng.standard_normal((n, n))
    da, db = put(a), put(b)
    f32a, f32b = jnp.asarray(a, dtype=jnp.float32), jnp.asarray(b, dtype=jnp.float32)
    hi = jax.jit(lambda x, y: jnp.matmul(x, y, precision=lax.Precision.HIGHEST))
    t0 = time.perf_counter(); a @ b; th = time.perf_counter() - t0
    line = f"   n={n:5d}: float64 matmul {timeit(mm, da, db) * 1e3:9.2f} ms | float32 matmul (HIGHEST) {timeit(hi, f32a, f32b) * 1e3:8.2f} ms | host NumPy float64 {th * 1e3:8.2f} ms"
    if n <= 512:
        line += f" | row-wise multiply+sum {timeit(matmul_rowwise, da, db, reps=2) * 1e3:10.2f} ms"
    print(line, flush=True)
