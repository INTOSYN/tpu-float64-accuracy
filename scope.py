"""Which float64 operations lose the small terms? One large term 1 * 1 and N terms 2^-49 * 128 in every sum.
The exact result 1 + N * 2^-42 is representable in binary64 and in the float32 pair, and every partial sum is too,
so an implementation that adds the products in any order returns it exactly."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import lax

print("jax", jax.__version__, jax.devices(), flush=True)
put = lambda v: jnp.asarray(np.asarray(v))
t = 2.0 ** -49
N = 1024
EXACT = 1.0 + N * 2.0 ** -42
x = np.full(N + 1, t); x[0] = 1.0
y = np.full(N + 1, 128.0); y[0] = 1.0
dx, dy = put(x), put(y)


def line(name, f, want=EXACT, pick=None):
    try:
        got = np.asarray(f())
        got = got.reshape(-1)[0] if pick is None else got[pick]
        got = complex(got) if np.iscomplexobj(got) else (int(got) if np.issubdtype(got.dtype, np.integer) else float(got))
        verdict = "exact" if got == want else f"WRONG by {abs(got - want):.2e}"
        print(f"   {name:62s} {got!r:30} {verdict}", flush=True)
    except Exception as exc:
        print(f"   {name:62s} {type(exc).__name__}: {str(exc).splitlines()[0][:100]}", flush=True)


print(f"1. inner products, N = {N}, exact {EXACT!r}")
A = np.tile(x, (4, 1)); B = np.tile(y[:, None], (1, 4))
A3 = np.tile(x, (3, 2, 1)); B3 = np.tile(y[:, None], (3, 1, 2))
line("jnp.matmul(row, column)", lambda: jnp.matmul(dx[None, :], dy[:, None]))
line("jnp.dot(x, y)", lambda: jnp.dot(dx, dy))
line("jnp.vdot(x, y)", lambda: jnp.vdot(dx, dy))
line("jnp.inner(x, y)", lambda: jnp.inner(dx, dy))
line("jnp.einsum('i,i->', x, y)", lambda: jnp.einsum("i,i->", dx, dy))
line("jnp.tensordot(x, y, axes=1)", lambda: jnp.tensordot(dx, dy, axes=1))
line("A @ y, A of shape (4, N+1)", lambda: put(A) @ dy)
line("x @ B, B of shape (N+1, 4)", lambda: dx @ put(B))
line("A @ B, 4 x (N+1) x 4", lambda: put(A) @ put(B))
line("jnp.matmul, batch of 3, 2 x (N+1) x 2", lambda: jnp.matmul(put(A3), put(B3)))
line("jnp.einsum('bij,bjk->bik')", lambda: jnp.einsum("bij,bjk->bik", put(A3), put(B3)))
line("jnp.linalg.multi_dot([A, B, I])", lambda: jnp.linalg.multi_dot([put(A), put(B), jnp.eye(4)]))
line("jax.vmap(jnp.dot) over 4 rows", lambda: jax.vmap(jnp.dot)(put(A), put(B.T)))

print("2. convolution and correlation")
n2 = 33 * 31
E2 = 1.0 + (n2 - 1) * 2.0 ** -42
line("jnp.convolve(x, y[::-1], mode='valid')", lambda: jnp.convolve(dx, put(y[::-1].copy()), mode="valid"))
line("jnp.correlate(x, y, mode='valid')", lambda: jnp.correlate(dx, dy, mode="valid"))
line("lax.conv_general_dilated, 1-D, one output", lambda: lax.conv_general_dilated(dx[None, None, :], dy[None, None, :], (1,), "VALID"))
line("lax.conv_general_dilated, 2-D, 33 x 31 window", lambda: lax.conv_general_dilated(put(x[:n2].reshape(1, 1, 33, 31)), put(y[:n2].reshape(1, 1, 33, 31)), (1, 1), "VALID"), want=E2)
line("lax.conv_general_dilated, N+1 input channels, 1 x 1", lambda: lax.conv_general_dilated(dx[None, :, None], dy[None, :, None], (1,), "VALID"))

print("3. complex128")
line("matmul, real parts only", lambda: jnp.matmul(put(x.astype(np.complex128))[None, :], put(y.astype(np.complex128))[:, None]), want=complex(EXACT, 0.0))
xi = x.astype(np.complex128); xi[1:] = 1j * t
line("matmul, the small terms imaginary", lambda: jnp.matmul(put(xi)[None, :], put(y.astype(np.complex128))[:, None]), want=complex(1.0, N * 2.0 ** -42))
line("jnp.vdot, the small terms imaginary", lambda: jnp.vdot(put(np.conj(xi)), put(y.astype(np.complex128))), want=complex(1.0, N * 2.0 ** -42))

print("4. linear solves whose exact solution has x[0] = 0 (the first row of the matrix is [1, 1, 2^-49 x N])")
n = N + 2
U = np.eye(n); U[0, 1] = 1.0; U[0, 2:] = t
sol = np.full(n, 128.0); sol[0] = 0.0; sol[1] = 1.0
rhs = sol.copy(); rhs[0] = 1.0 + N * 2.0 ** -42                    # U @ sol, exactly
L = U[::-1, ::-1].copy(); lsol = sol[::-1].copy(); lrhs = rhs[::-1].copy()
line("jax.scipy.linalg.solve_triangular(U, b, lower=False), x[0]", lambda: jsl.solve_triangular(put(U), put(rhs), lower=False), want=0.0)
line("jax.scipy.linalg.solve_triangular(L, b, lower=True), x[-1]", lambda: jsl.solve_triangular(put(L), put(lrhs), lower=True), want=0.0, pick=-1)
line("jnp.linalg.solve(U, b), x[0]", lambda: jnp.linalg.solve(put(U), put(rhs)), want=0.0)
line("jax.scipy.linalg.solve(U, b), x[0]", lambda: jsl.solve(put(U), put(rhs)), want=0.0)
line("residual U @ x - b of the exact solution, first entry", lambda: put(U) @ put(sol) - put(rhs), want=0.0)

print("5. the same sum without dot_general (controls)")
line("jnp.sum(x * y)", lambda: jnp.sum(dx * dy))
line("jnp.cumsum(x * y)[-1]", lambda: jnp.cumsum(dx * dy), pick=-1)
line("jnp.sum(A[:, :, None] * B[None, :, :], axis=1)", lambda: jnp.sum(put(A)[:, :, None] * put(B)[None, :, :], axis=1))

print("6. int64 matmul (exact integer results)")
ia = np.array([[2 ** 31 + 1, 3]], dtype=np.int64); ib = np.array([[2 ** 31 + 1], [5]], dtype=np.int64)
line("[2^31 + 1, 3] . [2^31 + 1, 5]", lambda: jnp.matmul(put(ia), put(ib)), want=(2 ** 31 + 1) ** 2 + 15)
rng = np.random.default_rng(3)
ja = rng.integers(-2 ** 20, 2 ** 20, (1, 1000)).astype(np.int64); jb = rng.integers(-2 ** 20, 2 ** 20, (1000, 1)).astype(np.int64)
line("1000 terms below 2^20 in magnitude", lambda: jnp.matmul(put(ja), put(jb)), want=int(sum(int(p) * int(q) for p, q in zip(ja[0], jb[:, 0]))))
ka = np.array([[2 ** 40, 1, 1]], dtype=np.int64); kb = np.array([[2 ** 20], [1], [1]], dtype=np.int64)
line("[2^40, 1, 1] . [2^20, 1, 1]", lambda: jnp.matmul(put(ka), put(kb)), want=2 ** 60 + 2)

print("7. the compiled programs")
for name, f, args in (("matmul", jnp.matmul, (dx[None, :], dy[:, None])),
                      ("conv_general_dilated", lambda p, q: lax.conv_general_dilated(p, q, (1,), "VALID"), (dx[None, None, :], dy[None, None, :])),
                      ("solve_triangular", lambda p, q: jsl.solve_triangular(p, q, lower=False), (put(U), put(rhs))),
                      ("sum of products", lambda p, q: jnp.sum(p * q), (dx, dy))):
    try:
        txt = jax.jit(f).lower(*args).compile().as_text()
        print(f"   {name:22s} {len(txt):8d} characters | convolution ops {txt.count(' convolution(')} | X64SplitLow {txt.count('X64SplitLow')} | X64Combine {txt.count('X64Combine')} | while loops {txt.count(' while(')}", flush=True)
    except Exception as exc:
        print(f"   {name:22s} {type(exc).__name__}: {str(exc).splitlines()[0][:100]}", flush=True)
