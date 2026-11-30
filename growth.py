"""How far does the loss grow? One term 1*1 and N terms 2^-49 * 128, all positive; exact sum 1 + N * 2^-42."""
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import tpu_f64_dot_model as M

mm = jax.jit(jnp.matmul)
elementwise = jax.jit(lambda a, b: jnp.sum(a[0] * b[:, 0]))
print("jax", jax.__version__, jax.devices(), flush=True)
t = 2.0 ** -49
for shape in ((1, 1), (2, 2)):
    for log_n in (10, 14, 16, 17, 18, 20, 22, 24):
        n = 2 ** log_n
        exact = 1.0 + n * 2.0 ** -42
        a = np.full((shape[0], n + 1), t); a[:, 0] = 1.0
        b = np.full((n + 1, shape[1]), 128.0); b[0, :] = 1.0
        try:
            got = float(np.asarray(mm(jnp.asarray(a), jnp.asarray(b)))[0, 0])
            alt = float(np.asarray(elementwise(jnp.asarray(a), jnp.asarray(b))))
        except Exception as exc:
            print(f"{shape[0]}x(N+1)x{shape[1]}  N=2^{log_n}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            continue
        model = float(M.matmul(a, b)[0, 0]) if log_n <= 20 else None
        host = float((a @ b)[0, 0])
        print(f"{shape[0]}x(N+1)x{shape[1]}  N=2^{log_n:<2d} exact {exact!r:22} matmul {got!r:22} rel. error {abs(got - exact) / exact:.2e} | elementwise {abs(alt - exact) / exact:.1e} | host NumPy {abs(host - exact) / exact:.1e}"
              + ("" if model is None else f" | model {'agrees' if model == got else 'gives ' + repr(model)}"), flush=True)

print("mixed magnitudes without a single dominant term: x_k = 10^(-16 * (k mod 2)), y_k = 3, all positive")
for log_n in (10, 16, 20):
    n = 2 ** log_n
    x = np.where(np.arange(n) % 2 == 0, 1.0, 1e-16)[None, :]
    y = np.full((n, 1), 3.0)
    from fractions import Fraction
    exact = float((n // 2) * 3 + (n // 2) * Fraction(1e-16) * 3)
    got = float(np.asarray(mm(jnp.asarray(x), jnp.asarray(y)))[0, 0])
    alt = float(np.asarray(elementwise(jnp.asarray(x), jnp.asarray(y))))
    print(f"   N=2^{log_n:<2d} exact {exact!r:24} matmul {got!r:24} rel. error {abs(got - exact) / exact:.2e} | elementwise {abs(alt - exact) / exact:.1e} | host NumPy {abs(float((x @ y)[0, 0]) - exact) / exact:.1e}", flush=True)
