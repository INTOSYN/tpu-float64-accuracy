"""Collect device outputs for offline analysis: (1) dot products where the model and the device differ,
(2) accumulation-order samples for larger inner dimensions."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import tpu_f64_dot_model as M

mm = jax.jit(lambda a, b: jnp.matmul(a, b, precision=lax.Precision.HIGHEST))
dev = lambda a, b: np.asarray(mm(jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)))
rng = np.random.default_rng(11)
out = {}
n = 0
for shape, count in (((4, 8, 4), 600), ((2, 16, 2), 300), ((2, 32, 2), 300), ((2, 64, 2), 300), ((2, 128, 2), 150), ((2, 256, 2), 100)):
    m, k, nn = shape
    bad = 0
    for _ in range(count):
        a = rng.standard_normal((m, k)); b = rng.standard_normal((k, nn))
        got = dev(a, b)
        if not np.array_equal(got, M.matmul(a, b)):
            out[f"a{n}"] = a; out[f"b{n}"] = b; out[f"g{n}"] = got; n += 1; bad += 1
    print(shape, "cases", count, "with a mismatch", bad, flush=True)
# every case of one small shape, for a complete picture
for t in range(200):
    a = rng.standard_normal((1, 8)); b = rng.standard_normal((8, 1))
    out[f"sa{t}"] = a; out[f"sb{t}"] = b; out[f"sg{t}"] = dev(a, b)

mmp = jax.jit(jnp.matmul)
def survive(K, i, j, l):
    a = np.zeros((1, K)); a[0, i] = 2.0 ** 64; a[0, j] = -2.0 ** 64; a[0, l] = 1.0
    return float(np.asarray(mmp(jnp.asarray(a), jnp.asarray(np.ones((K, 1)))))[0, 0])
for K, cnt in ((32, 3000), (64, 5000), (256, 3000)):
    rows = []
    for _ in range(cnt):
        i, j, l = (int(v) for v in rng.choice(K, 3, replace=False))
        rows.append((i, j, l, survive(K, i, j, l)))
    out[f"order{K}"] = np.array(rows)
    print("order samples K =", K, len(rows), flush=True)
np.savez_compressed("collected_cases.npz", **out)
print("saved", n, "mismatching cases")
