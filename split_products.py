"""The mixing step taken out on the device itself, without touching the compiler.

On the host each operand is written as even + odd, so that the digit extraction of the float64 dot_general finds only
even-position digits in `even` and only odd-position digits in `odd`. In each of the four products even.even,
even.odd, odd.even and odd.odd, the three convolutions of a pair then carry one kind of term only: PS no longer adds a
leading product and a scaled cross term in the same float32 sum. The four device results are added exactly on the
host. If the small terms are lost in that mixing, they have to come back here."""
import math
import sys
from fractions import Fraction

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import tpu_f64_dot_model as M

mm = jax.jit(jnp.matmul)
put = lambda x: jnp.asarray(x, dtype=jnp.float64)
on_device = lambda a, b: np.asarray(mm(put(a), put(b)))


def _groups(x):
    """The even-position and the odd-position digits the device extracts from x, each summed."""
    d = M.digits(*M.to_pair(x)).astype(np.float64)
    return (d[0] + d[2]) + (d[4] + d[6]), (d[1] + d[3]) + (d[5] + d[7])


def _exact_sum(a, b, total):
    """True where a + b == total with no rounding (TwoSum)."""
    s = a + b
    bv = s - a
    av = s - bv
    return (s == total) & (((a - av) + (b - bv)) == 0)


def split_parity(x, rounds=8):
    """x -> (even, odd, mixed, cut). even + odd is exactly the value the dot uses for x (its seven digits).
    A clean split does not exist for every value: a digit of +-128 takes the sign of the low float32 half when it is
    extracted, and a part whose high half is a power of two has its window one position higher. `mixed` counts the
    elements where a digit of the other parity remains in a part, `cut` those where a part's lowest digit falls below
    its window."""
    shape = np.shape(x)
    u, inv = np.unique(np.asarray(x, np.float64).reshape(-1), return_inverse=True)
    value = M.digit_value(u)
    e, o = _groups(u)                           # one of the two can hold four digits and need more than 53 bits
    first = _exact_sum(e, value - e, value)     # then the other part takes what float64 rounded away
    assert (first | _exact_sum(value - o, o, value)).all(), "no exact first split"
    even, odd = np.where(first, e, value - o), np.where(first, value - e, o)
    best = None
    for _ in range(rounds):
        ee, eo = _groups(even)                  # what the device extracts from each part
        oe, oo = _groups(odd)
        mixed = np.abs(eo) + np.abs(oe)
        cut = np.abs(even - (ee + eo)) + np.abs(odd - (oe + oo))
        state = [even, odd, mixed + cut, mixed, cut]
        if best is None:
            best = [v.copy() for v in state]
        else:
            better = state[2] < best[2]
            for k, v in enumerate(state):
                best[k][better] = v[better]
        if not state[2].any():
            break
        new_even, new_odd = (even - eo) + oe, (odd - oe) + eo      # move the digits of the wrong parity across
        ok = _exact_sum(new_even, new_odd, value)
        even, odd = np.where(ok, new_even, even), np.where(ok, new_odd, odd)
    even, odd, _, mixed, cut = best
    assert _exact_sum(even, odd, value).all(), "the split changed the value"
    return even[inv].reshape(shape), odd[inv].reshape(shape), int((mixed[inv] != 0).sum()), int((cut[inv] != 0).sum())


def split_products(a, b, product):
    """a @ b as the exact sum of the four products of the split operands; `product` is the device or the model."""
    ae, ao, ma, ca = split_parity(a)
    be, bo, mb, cb = split_parity(b)
    prods = [product(x, y) for x in (ae, ao) for y in (be, bo)]
    total = np.zeros(prods[0].shape)
    for idx in np.ndindex(total.shape):
        total[idx] = math.fsum(float(p[idx]) for p in prods)
    return total, prods, f"{ma + mb} mixed, {ca + cb} cut"


if __name__ == "__main__":
    print("jax", jax.__version__, jax.devices(), flush=True)
    t = 2.0 ** -49
    cases = [("[1, 2^-49] . [1, 128]", np.array([[1.0, t]]), np.array([[1.0], [128.0]]), 1.0 + 2.0 ** -42)]
    for log_n, rows in ((10, 1), (16, 1), (16, 2), (20, 1), (20, 2), (24, 1), (24, 2)):
        n = 2 ** log_n
        a = np.full((rows, n + 1), t); a[:, 0] = 1.0
        b = np.full((n + 1, rows), 128.0); b[0, :] = 1.0
        cases.append((f"2^{log_n} small terms, {rows} x K x {rows}", a, b, 1.0 + n * 2.0 ** -42))
    n = 100000
    a = np.full((1, n + 1), 3e-16); a[0, 0] = 1.0
    b = np.full((n + 1, 1), 200.0); b[0, 0] = 1.0
    cases.append((f"[1, 3e-16 x {n}] . [1, 200 x {n}]", a, b, float(1 + n * Fraction(3e-16) * 200)))
    cases.append(("[1, 2^-49, -1] . [1, 128, 1]", np.array([[1.0, t, -1.0]]), np.array([[1.0], [128.0], [1.0]]), 2.0 ** -42))

    print("1. the examples: float64 matmul as compiled, and the sum of the four products of the split operands (all on the device)")
    for name, a, b, exact in cases:
        plain = float(on_device(a, b)[0, 0])
        total, prods, left = split_products(a, b, on_device)
        got = float(total[0, 0])
        note = ""
        if a.shape[1] <= 2 ** 16 + 1:                       # the model's prediction for each of the four products
            _, model, _ = split_products(a, b, M.matmul)
            same = sum(int(((p == q) | (np.isnan(p) & np.isnan(q))).sum()) for p, q in zip(prods, model))
            note = f" | model agrees on {same}/{sum(p.size for p in prods)} outputs of the four products"
        rel = lambda v: abs(v - exact) / abs(exact)
        print(f"   {name:38s} exact {exact!r:22} matmul {plain!r:22} (rel. error {rel(plain):.1e}) | four products {got!r:22} (rel. error {rel(got):.1e}) | elements not cleanly split: {left}{note}", flush=True)

    print("2. error against the exact dot product in units of 2^-53 * sum|a_k||b_k| (maximum / median), 24x48x24, same data as demos.py")
    rng = np.random.default_rng(21)

    def stats(v, ex, sc):
        e = np.abs(v - ex) / (sc * 2.0 ** -53)
        return f"{e.max():8.1f} /{np.median(e):5.1f}"

    for label, spread in (("entries ~ N(0,1)", 0), ("N(0,1) * 2^U(-10,10)", 10), ("N(0,1) * 2^U(-20,20)", 20), ("N(0,1) * 2^U(-30,30)", 30), ("N(0,1) * 2^U(-40,40)", 40)):
        a = rng.standard_normal((24, 48)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (24, 48)))
        b = rng.standard_normal((48, 24)) * np.ldexp(1.0, rng.integers(-spread, spread + 1, (48, 24)))
        ex = M.exact_dot(a, b); sc = M.scale_dot(a, b)
        plain = on_device(a, b)
        total, prods, left = split_products(a, b, on_device)
        mtotal, model, _ = split_products(a, b, M.matmul)
        same = sum(int((p == q).sum()) for p, q in zip(prods, model))
        print(f"   {label:22s} matmul {stats(plain, ex, sc)} | four products {stats(total, ex, sc)} | model of the four products {stats(mtotal, ex, sc)}"
              f" ({same}/{sum(p.size for p in prods)} outputs identical) | model with direct cross terms {stats(M.matmul(a, b, variant='no_karatsuba'), ex, sc)}"
              f" | of {a.size + b.size} elements not cleanly split: {left}", flush=True)
