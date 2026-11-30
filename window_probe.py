# Which bits does a float64 matmul on TPU keep, as a function of the operand's exponent and of other entries?
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

mm = jax.jit(lambda a, b: jnp.matmul(a, b, precision=lax.Precision.HIGHEST))
ONES = np.ones((8, 4))

def out(a, b=ONES):
    return np.asarray(mm(jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)))

def kept_bits(scale):
    """Largest p such that scale * (1 + 2^-(p-1)) survives a product with 1.0 (p = significand bits kept)."""
    last = 0
    for j in range(1, 53):
        a = np.zeros((4, 8)); a[0, 0] = scale * (1.0 + 2.0 ** -j)
        if out(a)[0, 0] == a[0, 0]: last = j
        else: break
    return last + 1

print("jax", jax.__version__, jax.devices())
print("A. bits kept for x = 2^e * (1 + 2^-j), other entries zero, B = ones")
print("   e   :", " ".join(f"{e:3d}" for e in range(-9, 18)))
print("   bits:", " ".join(f"{kept_bits(2.0 ** e):3d}" for e in range(-9, 18)))

print("B. same, but the scale sits in B instead (A[0,0] = 1 + 2^-j, B = 2^e everywhere)")
row = []
for e in range(0, 9):
    last = 0
    for j in range(1, 53):
        a = np.zeros((4, 8)); a[0, 0] = 1.0 + 2.0 ** -j
        if out(a, ONES * 2.0 ** e)[0, 0] == a[0, 0] * 2.0 ** e: last = j
        else: break
    row.append(last + 1)
print("   e   :", " ".join(f"{e:3d}" for e in range(0, 9)))
print("   bits:", " ".join(f"{b:3d}" for b in row))

x = 2.0 ** -49 * (1.0 + 2.0 ** -40)          # needs 41 bits of its own
def case(name, a, b=ONES, want=None, idx=(0, 0)):
    got = out(a, b)[idx]
    print(f"   {name:58s} got {float(got).hex():24s} exact {float(want).hex():24s} {'EXACT' if got == want else 'DIFFERS'}")
print("C. is the window anchored per output element, per row/column, or per whole tensor?  x =", x.hex())
a = np.zeros((4, 8)); a[0, 0] = x
case("x alone in A", a, want=x)
a = np.zeros((4, 8)); a[0, 0] = x; a[3, 7] = 1.0
case("x in row 0, a 1.0 in another row and column of A (unrelated)", a, want=x)
a = np.zeros((4, 8)); a[0, 0] = x; a[3, 0] = 1.0
case("x in row 0, a 1.0 in another row, same column of A", a, want=x)
a = np.zeros((4, 8)); a[0, 0] = x; a[0, 7] = 1.0
b = ONES.copy(); b[7, :] = 0.0
case("x in row 0, a 1.0 in the same row times a zero in B", a, b, want=x)
a = np.zeros((4, 8)); a[0, 0] = x
b = ONES.copy(); b[5, 3] = 2.0 ** 40
case("x alone in A, one entry 2^40 in B in an unrelated place", a, b, want=x)
a = np.zeros((4, 8)); a[0, 0] = x; a[0, 1] = 1.0
case("x + 1.0 in the same row (true sum 1 + x)", a, want=1.0 + x)
a = np.zeros((4, 8)); a[0, 0] = x; a[3, 7] = 2.0 ** 60
case("x in row 0, 2^60 in an unrelated row and column", a, want=x)

print("D. random dense 64x64, entries scaled by 2^e: max and median error in units of the exact result's ULP")
rng = np.random.default_rng(0)
import fractions
for e in (0, 3, 7):
    a = rng.standard_normal((16, 16)) * 2.0 ** e; b = rng.standard_normal((16, 16))
    got = out(a, b)
    exact = np.array([[float(sum(fractions.Fraction(float(a[i, k])) * fractions.Fraction(float(b[k, j])) for k in range(16))) for j in range(16)] for i in range(16)])
    err = np.abs(got - exact) / np.spacing(np.abs(exact))
    cpu = np.abs(a @ b - exact) / np.spacing(np.abs(exact))
    print(f"   scale 2^{e}: TPU max {err.max():8.1f} median {np.median(err):6.1f} ULP | NumPy on host max {cpu.max():5.1f} median {np.median(cpu):4.1f} ULP")
