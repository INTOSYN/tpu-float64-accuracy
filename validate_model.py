"""Compare the NumPy model of the float64 dot lowering with what the TPU returns, bit for bit."""
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

import tpu_f64_dot_model as M

mm = jax.jit(lambda a, b: jnp.matmul(a, b, precision=lax.Precision.HIGHEST))


def device(a, b):
    return np.asarray(mm(jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)))


def same(x, y):
    return (x == y) | (np.isnan(x) & np.isnan(y))


def compare(name, cases, accumulate=("device",), show=3):
    total = 0
    agree = {acc: 0 for acc in accumulate}
    shown = 0
    for a, b in cases:
        got = device(a, b)
        total += got.size
        for acc in accumulate:
            model = M.matmul(a, b, accumulate=acc)
            ok = same(got, model)
            agree[acc] += int(ok.sum())
            if not ok.all() and shown < show and acc == accumulate[0]:
                i, j = np.argwhere(~ok)[0]
                print(f"      mismatch [{i},{j}]: device {float(got[i, j]).hex()} model {float(model[i, j]).hex()} exact {float(M.exact_dot(a, b)[i, j]).hex()}")
                shown += 1
    print(f"{name:66s} outputs {total:6d} | " + " | ".join(f"model[{acc}] agrees {agree[acc] / total * 100:6.2f}%" for acc in accumulate), flush=True)


rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
print("jax", jax.__version__, jax.devices(), flush=True)


def dense(shape, lo_exp=0, hi_exp=0, signed=True):
    k = rng.integers(0, 2 ** 52, size=shape, dtype=np.uint64).astype(np.float64)
    x = np.ldexp(1.0 + k * 2.0 ** -52, rng.integers(lo_exp, hi_exp + 1, size=shape))
    return x * (rng.choice([-1.0, 1.0], size=shape) if signed else 1.0)


# 1. one nonzero product, exponent sweep, all significand widths
cases = []
for e in range(-20, 21):
    for j in (1, 7, 20, 24, 25, 40, 47, 48, 49, 50, 52):
        a = np.zeros((4, 8)); a[0, 0] = np.ldexp(1.0 + 2.0 ** -j, e)
        cases.append((a, np.ones((8, 4))))
compare("1. single product 2^e (1 + 2^-j), B = ones", cases)

# 2. dense random significands, entries in [1, 2), signs random
compare("2. dense significands in [1, 2), 4x8x4", [(dense((4, 8)), dense((8, 4))) for _ in range(120)])
# 3. dense significands with exponents spread over 2^-12 .. 2^12
compare("3. dense significands, exponents -12..12, 4x8x4", [(dense((4, 8), -12, 12), dense((8, 4), -12, 12)) for _ in range(120)])
# 4. exponents spread over 2^-40 .. 2^40
compare("4. dense significands, exponents -40..40, 4x8x4", [(dense((4, 8), -40, 40), dense((8, 4), -40, 40)) for _ in range(120)])
# 5. small integers and integers up to 2^53
compare("5. integers below 2^20, 4x8x4", [(rng.integers(-2 ** 20, 2 ** 20, (4, 8)).astype(np.float64), rng.integers(-2 ** 20, 2 ** 20, (8, 4)).astype(np.float64)) for _ in range(60)])
compare("6. integers below 2^53, 4x8x4", [(rng.integers(-2 ** 53, 2 ** 53, (4, 8)).astype(np.float64), rng.integers(-2 ** 53, 2 ** 53, (8, 4)).astype(np.float64)) for _ in range(60)])
# 7. standard normal
compare("7. standard normal, 4x8x4", [(rng.standard_normal((4, 8)), rng.standard_normal((8, 4))) for _ in range(120)])
compare("8. standard normal, 3x64x3", [(rng.standard_normal((3, 64)), rng.standard_normal((64, 3))) for _ in range(40)])
compare("8b. standard normal, 2x100x2 and 2x1000x2 (K not a power of two)", [(rng.standard_normal((2, k)), rng.standard_normal((k, 2))) for k in (100, 1000) for _ in range(20)])
compare("8c. dense significands, exponents -40..40, 2x333x2", [(dense((2, 333), -40, 40), dense((333, 2), -40, 40)) for _ in range(30)])
compare("8d. standard normal, 16x16x16", [(rng.standard_normal((16, 16)), rng.standard_normal((16, 16))) for _ in range(20)])
# 9. the constructed cases of the analysis
cases = []
for d in (2.0 ** -49, 2.0 ** -45, 2.0 ** -41):
    for g in (1.0, 16.0, 128.0, 255.0):
        a = np.zeros((1, 8)); a[0, :2] = (1.0, d)
        b = np.zeros((8, 1)); b[:2, 0] = (1.0, g)
        cases.append((a, b))
        a = np.zeros((1, 8)); a[0, :3] = (1.0, d, -1.0)
        b = np.zeros((8, 1)); b[:3, 0] = (1.0, g, 1.0)
        cases.append((a, b))
compare("9. small term next to a large one (with and without cancellation)", cases, show=6)

# 10. accumulation inside one convolution: positive dense data, growing inner dimension
for k in (64, 256, 1024, 4096):
    cases = [(dense((2, k), signed=False), dense((k, 2), signed=False)) for _ in range(6)]
    compare(f"10. positive dense significands, 2x{k}x2", cases, accumulate=("device",), show=1)
for k in (256, 1024, 4096):
    cases = [(np.full((2, k), 127.0), np.full((k, 2), 127.0)), (np.full((2, k), 255.0), np.full((k, 2), 255.0)),
             (np.full((2, k), 32639.0), np.full((k, 2), 32639.0))]
    compare(f"11. constant matrices 127, 255, 32639; 2x{k}x2", cases, accumulate=("device",), show=3)

# 12. more shapes with signed data, where the order of the additions matters
compare("12. standard normal, 4x8x4 (1,000 cases)", [(rng.standard_normal((4, 8)), rng.standard_normal((8, 4))) for _ in range(1000)])
compare("13. standard normal, 2xKx2 for K = 12, 16, 24, 32, 64, 100, 128, 200, 256", [(rng.standard_normal((2, k)), rng.standard_normal((k, 2))) for k in (12, 16, 24, 32, 64, 100, 128, 200, 256) for _ in range(40)])
compare("14. standard normal, 1xKx1 for K = 3 .. 1024", [(rng.standard_normal((1, k)), rng.standard_normal((k, 1))) for k in (3, 8, 16, 31, 64, 128, 129, 256, 384, 512, 1000, 1024) for _ in range(40)])
compare("15. standard normal, 32x32x32 and 64x64x64", [(rng.standard_normal((n, n)), rng.standard_normal((n, n))) for n in (32, 32, 32, 64)])
compare("16. wide dynamic range (exponents -60..60), 8x16x8", [(dense((8, 16), -60, 60), dense((16, 8), -60, 60)) for _ in range(60)])
compare("17. matrix . vector with K = 8 (4x8x1 and 1x8x4)", [(rng.standard_normal((4, 8)), rng.standard_normal((8, 1))) for _ in range(150)] + [(rng.standard_normal((1, 8)), rng.standard_normal((8, 4))) for _ in range(150)])
