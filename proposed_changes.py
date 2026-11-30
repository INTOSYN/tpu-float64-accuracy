"""What two changes to the lowering would do, evaluated in the NumPy model (which reproduces the device bit for bit
in its 'tpu' variant): (1) form the cross terms a0*b1 + a1*b0 directly instead of 256 * (PS - P00 - P11);
(2) anchor the digit window on the IEEE exponent and use the spare eighth slice for the carry out of the top digit.
Change (2) needs change (1): the spare slice is what keeps the two slices of a pair on adjacent digit positions."""
import numpy as np
from fractions import Fraction
import tpu_f64_dot_model as M

VARIANTS = (("as compiled today", "tpu"), ("direct cross terms", "no_karatsuba"), ("direct cross terms + IEEE anchor", "anchor_ieee_no_karatsuba"))

print("1. operand bits kept for x = 2^e (1 + 2^-j), e = -9 .. 8")
for label, v in (("as compiled today", "tpu"), ("direct cross terms", "no_karatsuba"), ("direct cross terms + IEEE anchor", "anchor_ieee_no_karatsuba"),
                 ("IEEE anchor with the pairing kept (breaks)", "anchor_ieee")):
    row = []
    for e in range(-9, 9):
        last = 0
        for j in range(1, 53):
            a = np.zeros((1, 8)); a[0, 0] = np.ldexp(1.0 + 2.0 ** -j, e)
            if M.matmul(a, np.ones((8, 1)), variant=v)[0, 0] == a[0, 0]: last = j
            else: break
        row.append(last + 1)
    print(f"   {label:44s} {row}")

print("2. the examples (the last column of each row is what the device returns today, see growth_v5e.txt and demos_*.txt)")
t = 2.0 ** -49
cases = [("[1, 2^-49] . [1, 128]", np.array([[1.0, t]]), np.array([[1.0], [128.0]]), None)]
for log_n, rows in ((10, 1), (16, 1), (20, 1), (20, 2), (24, 1), (24, 2)):
    n = 2 ** log_n
    a = np.full((rows, n + 1), t); a[:, 0] = 1.0
    b = np.full((n + 1, rows), 128.0); b[0, :] = 1.0
    cases.append((f"[1, 2^-49 x 2^{log_n}] . [1, 128 x 2^{log_n}], {rows} x K x {rows}", a, b, 1.0 + n * 2.0 ** -42))
n = 100000
a = np.full((1, n + 1), 3e-16); a[0, 0] = 1.0
b = np.full((n + 1, 1), 200.0); b[0, 0] = 1.0
cases.append((f"[1, 3e-16 x {n}] . [1, 200 x {n}]", a, b, None))
cases.append(("[1, 2^-49, -1] . [1, 128, 1]", np.array([[1.0, t, -1.0]]), np.array([[1.0], [128.0], [1.0]]), None))
for name, a, b, exact in cases:
    if exact is None:
        exact = float(sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a[0], b[:, 0])))
    line = f"   {name:44s} exact {exact!r:22}"
    for label, v in VARIANTS:
        got = float(M.matmul(a, b, variant=v)[0, 0])
        line += f" | {label}: {got!r} (rel. error {abs(got - exact) / abs(exact):.1e})"
    print(line, flush=True)

print("3. error against the exact dot product in units of 2^-53 * sum|a_k||b_k| (maximum / median), 24x48x24, same data as the device run")
rng = np.random.default_rng(21)
def stats(v, ex, sc):
    e = np.abs(v - ex) / (sc * 2.0 ** -53)
    return f"{e.max():9.1f} /{np.median(e):5.1f}"
for label, spread in (("entries ~ N(0,1)", 0), ("N(0,1) * 2^U(-10,10)", 10), ("N(0,1) * 2^U(-20,20)", 20), ("N(0,1) * 2^U(-30,30)", 30), ("N(0,1) * 2^U(-40,40)", 40)):
    a = rng.standard_normal((24, 48)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (24, 48)))
    b = rng.standard_normal((48, 24)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (48, 24)))
    ex = M.exact_dot(a, b); sc = M.scale_dot(a, b)
    print(f"   {label:24s} " + " | ".join(f"{lab}: {stats(M.matmul(a, b, variant=v), ex, sc)}" for lab, v in VARIANTS), flush=True)
