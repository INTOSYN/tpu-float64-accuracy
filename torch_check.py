"""The same checks through PyTorch on the TPU device (torch_tpu): format, range, and the float64 matmul."""
import numpy as np
import torch
import tpu_f64_dot_model as M

dev = torch.device("tpu")
try:
    import torch_tpu
    ver = getattr(torch_tpu, "__version__", "?")
except Exception as exc:
    ver = f"import failed: {exc}"
print("torch", torch.__version__, "| torch_tpu", ver, "| float32 matmul precision:", torch.get_float32_matmul_precision(), flush=True)
put = lambda x: torch.tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=dev)
back = lambda t: t.to("cpu").numpy()

print("1. format")
rng = np.random.default_rng(0)
v = 1.0 + rng.integers(0, 2 ** 52, 100000).astype(np.float64) * 2.0 ** -52
r = back(put(v))
print("   dtype on device:", put(v).dtype, "| round trip unchanged", np.mean(r == v), "| equal to float32(v) + float32(v - float32(v))", np.mean(r == M.stored(v)))
print("   round trip of [0.1, pi, 1e300, 1e-300, 3.4028236e38, -0.0]:", back(put([0.1, np.pi, 1e300, 1e-300, 3.4028236e38, -0.0])).tolist())
x = put([1e20, 3e38, 6.62607015e-34, 1e-20])
print("   x * x:", back(x * x).tolist())
print("   x + x:", back(x + x).tolist())
print("   exp(100.0):", back(torch.exp(put([100.0]))).tolist(), "| torch.finfo(float64).max:", torch.finfo(torch.float64).max)

print("2. matmul examples (exact / matmul / elementwise multiply + sum)")
t = 2.0 ** -49
cases = [("[1, t] . [1, 128]", np.array([[1.0, t]]), np.array([[1.0], [128.0]]), 1 + 2.0 ** -42)]
n = 65536
a = np.full((1, n + 1), t); a[0, 0] = 1.0
b = np.full((n + 1, 1), 128.0); b[0, 0] = 1.0
cases.append(("65,537 positive terms", a, b, 1 + n * 2.0 ** -42))
cases.append(("[1, t, -1] . [1, 128, 1]", np.array([[1.0, t, -1.0]]), np.array([[1.0], [128.0], [1.0]]), 2.0 ** -42))
for setting in ("medium", "highest"):
    torch.set_float32_matmul_precision(setting)
    for name, a, b, exact in cases:
        ta, tb = put(a), put(b)
        mm = float(back(torch.matmul(ta, tb))[0, 0])
        ew = float(back((ta[:, :, None] * tb[None, :, :]).sum(dim=1))[0, 0])
        model = M.matmul(a, b)[0, 0]
        print(f"   [{setting:7s}] {name:26s} exact {exact!r:22} matmul {mm!r:22} multiply+sum {ew!r:22} model {'agrees' if model == mm else 'gives ' + repr(model)}", flush=True)

print("3. operand bits kept by matmul for 2^e (1 + 2^-j), e = -1 .. 8")
row = []
for e in range(-1, 9):
    last = 0
    for j in range(1, 53):
        a = np.zeros((4, 8)); a[0, 0] = np.ldexp(1.0 + 2.0 ** -j, e)
        if back(torch.matmul(put(a), put(np.ones((8, 4)))))[0, 0] != a[0, 0]:
            break
        last = j
    row.append(last + 1)
print("  ", row)

print("4. the NumPy model against torch.matmul on the TPU device")
def agree(cases):
    tot = ok = 0
    for a, b in cases:
        g = back(torch.matmul(put(a), put(b))); m = M.matmul(a, b)
        tot += g.size; ok += int(((g == m) | (np.isnan(g) & np.isnan(m))).sum())
    return f"{ok}/{tot}"
print("   standard normal 4x8x4, 300 cases:", agree([(rng.standard_normal((4, 8)), rng.standard_normal((8, 4))) for _ in range(300)]), flush=True)
print("   standard normal 16x16x16, 10 cases:", agree([(rng.standard_normal((16, 16)), rng.standard_normal((16, 16))) for _ in range(10)]), flush=True)
def dense(shape, lo, hi):
    k = rng.integers(0, 2 ** 52, size=shape, dtype=np.uint64).astype(np.float64)
    return np.ldexp(1.0 + k * 2.0 ** -52, rng.integers(lo, hi + 1, size=shape)) * rng.choice([-1.0, 1.0], size=shape)
print("   dense significands, exponents -40..40, 4x8x4, 100 cases:", agree([(dense((4, 8), -40, 40), dense((8, 4), -40, 40)) for _ in range(100)]), flush=True)
print("   standard normal 1xKx1, K = 3 .. 1024, 60 cases:", agree([(rng.standard_normal((1, k)), rng.standard_normal((k, 1))) for k in (3, 8, 64, 129, 512, 1024) for _ in range(10)]), flush=True)
