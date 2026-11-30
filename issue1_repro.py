import numpy as np, jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

def check(a, b, exact):
    a, b = jnp.asarray(a), jnp.asarray(b)
    mm = float(jnp.matmul(a, b)[0, 0])
    ew = float((a[:, :, None] * b[None, :, :]).sum(axis=1)[0, 0])
    print(f"exact {exact!r:22} matmul {mm!r:22} multiply+sum {ew!r}")

print(jax.__version__, jax.devices())
t = 2.0 ** -49
check(np.array([[1.0, t]]), np.array([[1.0], [128.0]]), 1 + 2.0 ** -42)
n = 65536
a = np.full((1, n + 1), t); a[0, 0] = 1.0
b = np.full((n + 1, 1), 128.0); b[0, 0] = 1.0
check(a, b, 1 + n * 2.0 ** -42)
check(np.array([[1.0, t, -1.0]]), np.array([[1.0], [128.0], [1.0]]), 2.0 ** -42)
