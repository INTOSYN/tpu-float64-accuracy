"""Follow-up to scope.py: two-term examples for complex128, the triangular solve at several sizes, and which
operations the compiled programs contain."""
import collections
import re
import sys

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import lax

print("jax", jax.__version__, jax.devices(), flush=True)
put = lambda v: jnp.asarray(np.asarray(v))
t = 2.0 ** -49
s = 2.0 ** -42                                    # the small term, 2^-49 * 128


def show(name, f, want):
    try:
        got = np.asarray(f()).reshape(-1)[0]
        got = complex(got) if np.iscomplexobj(got) else float(got)
        print(f"   {name:44s} {got!r:44} {'exact' if got == want else 'WRONG, exact is ' + repr(want)}", flush=True)
    except Exception as exc:
        print(f"   {name:44s} {type(exc).__name__}: {str(exc).splitlines()[0][:110]}", flush=True)


print("1. complex128, two terms; s = 2^-42 = 2.2737367544323206e-13")
c = lambda v: np.asarray(v, dtype=np.complex128)
for label, a, b, want in (
        ("[1, 2^-49] . [1, 128]", [1, t], [1, 128], complex(1 + s, 0)),
        ("[1, 2^-49 j] . [1, 128]", [1, t * 1j], [1, 128], complex(1, s)),
        ("[1, 2^-49] . [1, 128 j]", [1, t], [1, 128j], complex(1, s)),
        ("[1, 2^-49 j] . [1, 128 j]", [1, t * 1j], [1, 128j], complex(1 - s, 0)),
        ("[1j, 2^-49] . [1j, 128]", [1j, t], [1j, 128], complex(-1 + s, 0)),
        ("[1 + 1j, 2^-49] . [1 - 1j, 128]", [1 + 1j, t], [1 - 1j, 128], complex(2 + s, 0))):
    a, b = c(a), c(b)
    show(f"matmul        {label}", lambda: jnp.matmul(put(a)[None, :], put(b)[:, None]), want)
    show(f"sum(a * b)    {label}", lambda: jnp.sum(put(a) * put(b)), want)

print("2. triangular solves: row 0 of U is [1, 1, 2^-49 x m], the exact solution is [0, 1, 128 x m]; x[0] in units of 2^-42")


def system(m):
    n = m + 2
    u = np.eye(n); u[0, 1] = 1.0; u[0, 2:] = t
    sol = np.full(n, 128.0); sol[0] = 0.0; sol[1] = 1.0
    rhs = sol.copy(); rhs[0] = 1.0 + m * s
    return u, sol, rhs


for m in (1, 64, 126, 127, 128, 254, 1024, 1150):
    u, sol, rhs = system(m)
    low, lrhs = u[::-1, ::-1].copy(), rhs[::-1].copy()
    row = f"   m = {m:5d} (n = {m + 2:5d})"
    for label, f, pick in (("solve_triangular upper x[0]", lambda: jsl.solve_triangular(put(u), put(rhs), lower=False), 0),
                           ("solve_triangular lower x[-1]", lambda: jsl.solve_triangular(put(low), put(lrhs), lower=True), -1),
                           ("linalg.solve x[0]", lambda: jnp.linalg.solve(put(u), put(rhs)), 0)):
        try:
            row += f" | {label} {float(np.asarray(f())[pick]) / s:g}"
        except Exception as exc:
            row += f" | {label} {type(exc).__name__}"
    print(row, flush=True)
u, sol, rhs = system(126)
inv = np.eye(128); inv[0, 1] = -1.0; inv[0, 2:] = -t
try:
    got = np.asarray(jnp.linalg.inv(put(u)))
    print(f"   jnp.linalg.inv of the m = 126 matrix: largest difference from the exact inverse {np.abs(got - inv).max():.3g}")
except Exception as exc:
    print(f"   jnp.linalg.inv: {type(exc).__name__}: {str(exc).splitlines()[0][:110]}")

print("3. operations in the compiled programs (text of jit(f).lower(...).compile().as_text())")
x = np.full(1025, t); x[0] = 1.0
y = np.full(1025, 128.0); y[0] = 1.0
rng = np.random.default_rng(0)
programs = (
    ("matmul 1 x 1025 x 1", jnp.matmul, (put(x)[None, :], put(y)[:, None])),
    ("matmul 4 x 1025, vector", jnp.matmul, (put(np.tile(x, (4, 1))), put(y))),
    ("matmul 4 x 8 x 4", jnp.matmul, (put(rng.standard_normal((4, 8))), put(rng.standard_normal((8, 4))))),
    ("matmul 4 x 1025 x 4", jnp.matmul, (put(np.tile(x, (4, 1))), put(np.tile(y[:, None], (1, 4))))),
    ("conv_general_dilated 1-D", lambda p, q: lax.conv_general_dilated(p, q, (1,), "VALID"), (put(x)[None, None, :], put(y)[None, None, :])),
    ("complex128 matmul 4 x 8 x 4", jnp.matmul, (put(c(rng.standard_normal((4, 8)))), put(c(rng.standard_normal((8, 4)))))),
    ("solve_triangular n = 128", lambda p, q: jsl.solve_triangular(p, q, lower=False), (put(u), put(rhs))),
    ("sum(x * y)", lambda p, q: jnp.sum(p * q), (put(x), put(y))),
)
for name, f, args in programs:
    try:
        txt = jax.jit(f).lower(*args).compile().as_text()
        ops = collections.Counter(re.findall(r"= \S+ ([a-z][a-z0-9-]*)\(", txt))
        calls = collections.Counter(re.findall(r'custom_call_target="([A-Za-z0-9_]+)"', txt))
        keep = {k: ops[k] for k in ("convolution", "dot", "while", "reduce", "reduce-window", "custom-call") if ops[k]}
        print(f"   {name:28s} {len(txt):8d} characters | {keep} | custom calls {dict(calls)}", flush=True)
        if name.startswith("complex128") and len(sys.argv) > 1:
            open(sys.argv[1], "w").write(txt)
    except Exception as exc:
        print(f"   {name:28s} {type(exc).__name__}: {str(exc).splitlines()[0][:110]}", flush=True)
