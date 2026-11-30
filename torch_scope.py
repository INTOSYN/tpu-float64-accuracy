"""The checks of scope.py through PyTorch on the TPU device (torch_tpu). One large term 1 * 1 and N terms
2^-49 * 128 in every sum; the exact result 1 + N * 2^-42 is representable in binary64 and in the float32 pair."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

name = sys.argv[1] if len(sys.argv) > 1 else "tpu"
if name == "tpu":
    import torch_tpu  # noqa: F401
dev = torch.device(name)
print("torch", torch.__version__, "| device", dev, flush=True)
put = lambda v: torch.tensor(np.asarray(v), device=dev)
back = lambda v: v.to("cpu").numpy()
t = 2.0 ** -49
N = 1024
EXACT = 1.0 + N * 2.0 ** -42
x = np.full(N + 1, t); x[0] = 1.0
y = np.full(N + 1, 128.0); y[0] = 1.0
dx, dy = put(x), put(y)


def line(label, f, want=EXACT, pick=None):
    try:
        got = back(f())
        got = got.reshape(-1)[0] if pick is None else got[pick]
        got = complex(got) if np.iscomplexobj(got) else (int(got) if np.issubdtype(got.dtype, np.integer) else float(got))
        verdict = "exact" if got == want else f"WRONG by {abs(got - want):.2e}"
        print(f"   {label:62s} {got!r:30} {verdict}", flush=True)
    except Exception as exc:
        print(f"   {label:62s} {type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:100]}", flush=True)


print(f"1. inner products, N = {N}, exact {EXACT!r}")
A = np.tile(x, (4, 1)); B = np.tile(y[:, None], (1, 4))
A3 = np.tile(x, (3, 2, 1)); B3 = np.tile(y[:, None], (3, 1, 2))
line("torch.matmul(row, column)", lambda: torch.matmul(dx[None, :], dy[:, None]))
line("torch.dot(x, y)", lambda: torch.dot(dx, dy))
line("torch.inner(x, y)", lambda: torch.inner(dx, dy))
line("torch.einsum('i,i->', x, y)", lambda: torch.einsum("i,i->", dx, dy))
line("torch.mv(A, y), A of shape (4, N+1)", lambda: torch.mv(put(A), dy))
line("torch.mm(A, B), 4 x (N+1) x 4", lambda: torch.mm(put(A), put(B)))
line("torch.bmm, batch of 3, 2 x (N+1) x 2", lambda: torch.bmm(put(A3), put(B3)))
line("torch.nn.functional.linear(x, y)", lambda: F.linear(dx[None, :], dy[None, :]))

print("2. convolution")
line("torch.nn.functional.conv1d, one output", lambda: F.conv1d(dx[None, None, :], dy[None, None, :]))
n2 = 33 * 31
line("torch.nn.functional.conv2d, 33 x 31 window", lambda: F.conv2d(put(x[:n2].reshape(1, 1, 33, 31)), put(y[:n2].reshape(1, 1, 33, 31))), want=1.0 + (n2 - 1) * 2.0 ** -42)

print("3. complex128")
xi = x.astype(np.complex128); xi[1:] = 1j * t
line("matmul, real parts only", lambda: torch.matmul(put(x.astype(np.complex128))[None, :], put(y.astype(np.complex128))[:, None]), want=complex(EXACT, 0.0))
line("matmul, the small terms imaginary", lambda: torch.matmul(put(xi)[None, :], put(y.astype(np.complex128))[:, None]), want=complex(1.0, N * 2.0 ** -42))

print("4. linear solves whose exact solution has x[0] = 0 (the first row of the matrix is [1, 1, 2^-49 x N])")
n = N + 2
U = np.eye(n); U[0, 1] = 1.0; U[0, 2:] = t
sol = np.full(n, 128.0); sol[0] = 0.0; sol[1] = 1.0
rhs = sol.copy(); rhs[0] = 1.0 + N * 2.0 ** -42
line("torch.linalg.solve_triangular(U, b, upper=True), x[0]", lambda: torch.linalg.solve_triangular(put(U), put(rhs)[:, None], upper=True), want=0.0)
line("torch.linalg.solve(U, b), x[0]", lambda: torch.linalg.solve(put(U), put(rhs)), want=0.0)

print("5. the same sum without matmul (controls)")
line("(x * y).sum()", lambda: (dx * dy).sum())
line("torch.cumsum(x * y, 0)[-1]", lambda: torch.cumsum(dx * dy, 0), pick=-1)

print("6. int64 matmul (exact integer results)")
ia = np.array([[2 ** 31 + 1, 3]], dtype=np.int64); ib = np.array([[2 ** 31 + 1], [5]], dtype=np.int64)
line("[2^31 + 1, 3] . [2^31 + 1, 5]", lambda: torch.matmul(put(ia), put(ib)), want=(2 ** 31 + 1) ** 2 + 15)
ka = np.array([[2 ** 40, 1, 1]], dtype=np.int64); kb = np.array([[2 ** 20], [1], [1]], dtype=np.int64)
line("[2^40, 1, 1] . [2^20, 1, 1]", lambda: torch.matmul(put(ka), put(kb)), want=2 ** 60 + 2)
