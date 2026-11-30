"""Device results for the examples used in the write-up."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import tpu_f64_dot_model as M

mm = jax.jit(lambda a, b: jnp.matmul(a, b, precision=lax.Precision.HIGHEST))
mulsum = jax.jit(lambda a, b: (a[:, :, None] * b[None, :, :]).sum(axis=1))
dev = lambda f, a, b: np.asarray(f(jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)))
print("jax", jax.__version__, jax.devices(), flush=True)

def show(title, a, b, exact):
    got = dev(mm, a, b)[0, 0]; alt = dev(mulsum, a, b)[0, 0]; host = (np.asarray(a) @ np.asarray(b))[0, 0]; model = M.matmul(a, b)[0, 0]
    rel = lambda v: abs(v - exact) / abs(exact)
    print(f"{title}\n   exact {exact!r}\n   device matmul        {got!r}  relative error {rel(got):.2e}  (model {'agrees' if model == got else 'differs: ' + repr(model)})"
          f"\n   device multiply+sum  {alt!r}  relative error {rel(alt):.2e}\n   host NumPy float64   {host!r}  relative error {rel(host):.2e}", flush=True)

t = 2.0 ** -49
a = np.array([[1.0, t]]); b = np.array([[1.0], [128.0]])
show("A. [1, 2^-49] . [1, 128]            (two positive terms; exact 1 + 2^-42)", a, b, 1.0 + 2.0 ** -42)
for n in (2 ** 6, 2 ** 10, 2 ** 14, 2 ** 16):
    a = np.full((1, n + 1), t); a[0, 0] = 1.0
    b = np.full((n + 1, 1), 128.0); b[0, 0] = 1.0
    show(f"B. [1, 2^-49 x {n}] . [1, 128 x {n}]   (all positive; exact 1 + {n} * 2^-42)", a, b, 1.0 + n * 2.0 ** -42)
for n in (10 ** 3, 10 ** 5):
    a = np.full((1, n + 1), 3e-16); a[0, 0] = 1.0
    b = np.full((n + 1, 1), 200.0); b[0, 0] = 1.0
    from fractions import Fraction
    exact = float(1 + n * Fraction(3e-16) * 200)
    show(f"C. [1, 3e-16 x {n}] . [1, 200 x {n}]   (all positive)", a, b, exact)
# the same inside a matrix product
n = 256
a = np.full((4, n), 3e-16); a[:, 0] = 1.0
b = np.full((n, 4), 200.0); b[0, :] = 1.0
show("D. the same pattern as rows of a 4 x 256 x 4 product (255 small terms)", a, b, float(1 + 255 * Fraction(3e-16) * 200))
a = np.array([[2.0 ** 64, -2.0 ** 64, 256.0, 0.0]] * 2); b = np.ones((4, 2))
show("E. [2^64, -2^64, 256, 0] . [1, 1, 1, 1]   (exact 256; float64 gets it exactly)", a, b, 256.0)

print("\nF. error against the exact dot product, in units of 2^-53 * sum|a_k||b_k| (maximum / median over all outputs)")
rng = np.random.default_rng(21)
def stats(v, ex, sc):
    e = np.abs(v - ex) / (sc * 2.0 ** -53)
    return f"{e.max():10.1f} /{np.median(e):6.1f}"
for label, spread in (("entries ~ N(0,1)", 0), ("N(0,1) * 2^U(-10,10)", 10), ("N(0,1) * 2^U(-20,20)", 20), ("N(0,1) * 2^U(-30,30)", 30), ("N(0,1) * 2^U(-40,40)", 40)):
    a = rng.standard_normal((24, 48)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (24, 48)))
    b = rng.standard_normal((48, 24)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (48, 24)))
    ex = M.exact_dot(a, b); sc = M.scale_dot(a, b)
    st = M.exact_dot(M.stored(a), M.stored(b))
    print(f"   {label:24s} device matmul {stats(dev(mm, a, b), ex, sc)} | device multiply+sum {stats(dev(mulsum, a, b), ex, sc)} | exact product of the stored operands {stats(st, ex, sc)} | host NumPy {stats(a @ b, ex, sc)}", flush=True)

print("\nG. signed zero and non-finite values")
z = np.asarray(jnp.asarray(np.array([-0.0, 0.0, np.inf, -np.inf, np.nan])))
print("   round trip of [-0.0, 0.0, inf, -inf, nan]:", z.tolist(), "signbit:", np.signbit(z).tolist())
with np.errstate(divide="ignore"):
    print("   1/x on device for x = -0.0:", float(np.asarray(1.0 / jnp.asarray(np.array([-0.0])))[0]), "| host:", float(np.divide(1.0, np.array([-0.0]))[0]))
x = jnp.asarray(np.array([3e38, 2e38, 1e38]))
print("   3e38 + 3e38, 2e38 * 2, 1e38 * 10 on device:", np.asarray(x[0] + x[0]).tolist(), np.asarray(x[1] * 2).tolist(), np.asarray(x[2] * 10).tolist())
print("   1e19 * 1e19, 1e20 * 1e19, 1e19 * 3.4e19 on device:", np.asarray(jnp.asarray(np.array([1e19, 1e20, 1e19])) * jnp.asarray(np.array([1e19, 1e19, 3.4e19]))).tolist())
print("   (1e-23)^2, (1e-22)^2, (1e-20)^2 on device:", np.asarray(jnp.asarray(np.array([1e-23, 1e-22, 1e-20])) ** 2).tolist(), "| exact 1e-46, 1e-44, 1e-40")
