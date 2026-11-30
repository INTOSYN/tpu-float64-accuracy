"""A NumPy model of how XLA:TPU computes a float64 dot_general (matmul), reconstructed from the compiled program
(jax.jit(f).lower(...).compile().as_text() on TPU v6e, jax 0.12.1, libtpu 0.0.53.2).

Stages, as they appear in the compiled program:
  1. storage      a float64 buffer is a pair of float32 (hi, lo): X64SplitLow -> hi, X64SplitHigh -> lo
  2. digits       each element becomes 8 float32 slices holding signed radix-256 digits; slice index = digit position mod 8;
                  the top position is q = floor((exponent(hi) + 1) / 8); positions q-6 .. q are kept, the eighth slice is zero
  3. pairing      E[u] = D[2u], O[u] = D[2u+1] / 256 (the odd slice scaled down by one digit) and the pair sum
                  S[u] = E[u] + O[u] (Karatsuba operands); everything is converted to bfloat16
  4. products     for the 16 pairs (u, v): three bf16 convolutions with float32 accumulation
                  P00 = E[u].E[v], P11 = O[u].O[v], PS = S[u].S[v]; the cross terms are recovered by subtraction as
                  256 * ((PS - P00) - P11), and the odd.odd part is restored as 65536 * P11;
                  inside one convolution the K products are added in float32 in an order that depends on the output
                  shape (see _device_order); an addend far below the others in its group is lost;
                  results are added into 8 float32 limbs, limb index = (slice_a + slice_b) mod 8
  5. recombine    the 8 limbs are summed with error-free additions into a float32 pair (hi, lo): X64Combine

`variant` selects the reconstruction ("tpu") or one of the changes discussed in the analysis.
"""
import math
from fractions import Fraction

import numpy as np

try:
    import ml_dtypes
    BF16 = ml_dtypes.bfloat16
except ImportError:  # bfloat16 rounding without ml_dtypes: keep 8 significant bits, round to nearest even
    BF16 = None

F32 = np.float32


def to_bf16(x):
    x = np.asarray(x, F32)
    if BF16 is not None:
        return x.astype(BF16).astype(F32)
    m, e = np.frexp(x.astype(np.float64))
    return np.ldexp(np.rint(m * 256.0), e - 8).astype(F32)


# --------------------------------------------------------------------------------------------- 1. storage
def to_pair(x):
    """float64 -> (hi, lo) float32, as a host -> device transfer does."""
    x = np.asarray(x, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        hi = x.astype(F32)
        lo = (x - hi.astype(np.float64)).astype(F32)
    return hi, lo


def from_pair(hi, lo):
    with np.errstate(invalid="ignore"):
        return hi.astype(np.float64) + lo.astype(np.float64)


def stored(x):
    """The value a float64 array holds once it is on the device."""
    return from_pair(*to_pair(x))


# --------------------------------------------------------------------------------------------- 2. digits
def _unit(p1):
    """float32 whose bit pattern is (127 + 8 * p1) << 23, computed in wrapping 32-bit arithmetic as the program does."""
    bits = ((127 + 8 * p1.astype(np.int64)) << 23) & 0xFFFFFFFF
    return bits.astype(np.uint32).view(F32)


def digits(hi, lo, variant="tpu"):
    """8 float32 slices of signed radix-256 digits (each digit carries its true magnitude)."""
    hi = np.ascontiguousarray(hi, F32)
    lo = np.ascontiguousarray(lo, F32)
    biased = ((hi.view(np.uint32) >> 23) & 255).astype(np.int64)
    ex = np.where(hi == 0, 0, biased - 126)          # exponent(hi) + 1 (frexp convention)
    if variant in ("anchor_ieee", "anchor_ieee_no_karatsuba"):
        ex = np.where(hi == 0, 0, biased - 127)      # proposed: anchor on the IEEE exponent, carry into the spare slice
    q = ex >> 3
    out = np.zeros((8,) + hi.shape, F32)
    zero = np.zeros_like(hi)

    def remainder(v, p1):
        u = _unit(p1)
        fin = np.isfinite(u)
        with np.errstate(all="ignore"):
            r = np.where(fin, np.fmod(v, np.where(fin & (u != 0), u, F32(1))), v).astype(F32)
        return np.where(p1 < -15, zero, r).astype(F32), u, fin

    def carry(rx, ry, u, fin):
        with np.errstate(all="ignore"):
            half = u * F32(0.5)
            c = (np.abs(rx) > half) | (np.abs(ry) > half) | ((np.abs(rx) == half) & (np.sign(rx) == np.sign(ry)))
            val = np.where(c, np.sign(rx + ry), F32(0)).astype(F32) * u
        return np.where(fin, val, F32(0)).astype(F32)

    for i in range(8):
        j = (i + 7) & 7
        p1 = q - ((q - i) & 7) + 1
        p2 = q - ((q - j) & 7) + 1
        rx1, u1, fin1 = remainder(hi, p1)
        ry1, _, _ = remainder(lo, p1)
        rx2, u2, fin2 = remainder(hi, p2)
        ry2, _, _ = remainder(lo, p2)
        with np.errstate(all="ignore"):
            val = (((rx1 - rx2) + (ry1 - ry2)) - carry(rx1, ry1, u1, fin1)) + carry(rx2, ry2, u2, fin2)
        spare = (q & 7) == j                          # the slice of position q - 7 (= q + 1 mod 8)
        if variant in ("anchor_ieee", "anchor_ieee_no_karatsuba"):
            # proposed: the spare slice holds the carry out of the top digit, +-2^(8(q+1)), instead of zero
            top = _unit(q + 1)
            with np.errstate(all="ignore"):
                r = np.fmod(hi, top).astype(F32)
                s = np.fmod(lo, top).astype(F32)
                val_spare = carry(r, s, top, np.isfinite(top))
            out[i] = np.where(spare, val_spare, val)
        else:
            out[i] = np.where(spare, F32(0), val)
    return out


# --------------------------------------------------------------------------------------------- 3 + 4. products
def _conv(a, b, accumulate):
    """sum_k a[i, k] * b[k, j] with float32 accumulation; operands hold bf16 values, products are exact in float32."""
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    m, k = a.shape
    n = b.shape[1]
    out = np.zeros((m, n), F32)
    if accumulate == "exact":                          # one rounding of the exact sum
        for i in range(m):
            for j in range(n):
                out[i, j] = F32(math.fsum((a64[i] * b64[:, j]).tolist()))
    elif accumulate == "sequential":                   # float32 running sum, in index order
        acc = np.zeros((m, n), F32)
        for kk in range(k):
            acc = (acc + np.outer(a[:, kk], b[kk]).astype(F32)).astype(F32)
        out = acc
    elif accumulate == "tree":                         # float32 pairwise tree over k with aligned blocks (measured on the device)
        p = (a.astype(F32)[:, :, None] * b.astype(F32)[None, :, :])          # [m, k, n], each product exact in float32
        while p.shape[1] > 1:
            if p.shape[1] % 2:
                p = np.concatenate([p, np.zeros((m, 1, n), F32)], axis=1)
            with np.errstate(all="ignore"):
                p = (p[:, 0::2, :] + p[:, 1::2, :]).astype(F32)
        out = p[:, 0, :] if k else out
    elif accumulate == "device":                       # the order measured on TPU v6e; it depends on the output shape
        p = (a.astype(F32)[:, :, None] * b.astype(F32)[None, :, :])          # [m, k, n]
        out = _device_order(p)
    else:
        raise ValueError(accumulate)
    return out


TILE = 128      # products are laid out in tiles of 128 along k; each of the 128 lanes first collects its tiles


def _fused4(g):
    """Four addends combined in one step: an addend far below the largest one is dropped before the sum is formed
    (measured: a term 2^-50 or smaller relative to the largest is lost even when the large terms cancel)."""
    g64 = g.astype(np.float64)
    top = np.max(np.abs(g64), axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        kept = np.where(np.abs(g64) >= top * 2.0 ** -40, g64, 0.0)
        return np.sum(kept, axis=1).astype(F32)


def _device_order(p):
    m, k, n = p.shape
    tiles = -(-k // TILE)
    pad = np.zeros((m, tiles * TILE, n), F32)
    pad[:, :k, :] = p
    t = pad.reshape(m, tiles, TILE, n)
    with np.errstate(all="ignore"):
        while t.shape[1] > 1:                             # lanes collect their tiles pairwise
            if t.shape[1] % 2:
                t = np.concatenate([t, np.zeros((m, 1, TILE, n), F32)], axis=1)
            t = (t[:, 0::2] + t[:, 1::2]).astype(F32)
        lanes = t[:, 0]                                   # [m, 128, n]
        if m == 1 and n == 1:                             # vector . vector: binary tree over 8 lanes, then ascending
            b8 = lanes.reshape(m, TILE // 8, 8, n)
            while b8.shape[2] > 1:
                b8 = (b8[:, :, 0::2] + b8[:, :, 1::2]).astype(F32)
            blocks = b8[:, :, 0]
        elif m == 1 or n == 1:                            # matrix . vector (measured for K = 8 only): fold k with k + K/2
            f = p
            while f.shape[1] > 1:
                if f.shape[1] % 2:
                    f = np.concatenate([f, np.zeros((m, 1, n), F32)], axis=1)
                h = f.shape[1] // 2
                f = (f[:, :h] + f[:, h:]).astype(F32)
            return f[:, 0, :]
        else:                                             # matrix . matrix: fused groups of four, pairs of groups, ascending
            g = lanes.reshape(m, TILE // 4, 4, n)
            g4 = np.stack([_fused4(g[:, i].transpose(0, 2, 1).reshape(-1, 4)).reshape(m, n) for i in range(TILE // 4)], axis=1)
            blocks = (g4[:, 0::2] + g4[:, 1::2]).astype(F32)
        acc = np.zeros((m, n), F32)
        for i in range(blocks.shape[1]):
            acc = (acc + blocks[:, i]).astype(F32)
    return acc


def limbs(da, db, variant="tpu", accumulate="device"):
    """8 float32 limbs of the product of two digit arrays (da: [8, m, k], db: [8, k, n])."""
    m, n = da.shape[1], db.shape[2]
    out = np.zeros((8, m, n), F32)
    if variant in ("no_karatsuba", "anchor_ieee_no_karatsuba"):   # 4 products per pair instead of 3, no mixing
        a = to_bf16(da)
        b = to_bf16(db)
        for sa in range(8):
            for sb in range(8):
                with np.errstate(all="ignore"):
                    out[(sa + sb) & 7] = out[(sa + sb) & 7] + _conv(a[sa], b[sb], accumulate)
        return out
    a = da.copy()
    b = db.copy()
    sa = np.zeros((4,) + a.shape[1:], F32)
    sb = np.zeros((4,) + b.shape[1:], F32)
    for i in range(4):
        a[2 * i + 1] = F32(0.00390625) * a[2 * i + 1]
        b[2 * i + 1] = F32(0.00390625) * b[2 * i + 1]
        sa[i] = to_bf16(a[2 * i] + a[2 * i + 1])
        sb[i] = to_bf16(b[2 * i] + b[2 * i + 1])
    a = to_bf16(a)
    b = to_bf16(b)
    for t in range(16):
        u, v = t >> 2, t & 3
        with np.errstate(all="ignore"):
            p00 = _conv(a[2 * u], b[2 * v], accumulate)
            out[(2 * u + 2 * v) & 7] = out[(2 * u + 2 * v) & 7] + p00
            p11 = _conv(a[2 * u + 1], b[2 * v + 1], accumulate)
            ps = _conv(sa[u], sb[v], accumulate)
            out[(2 * u + 2 * v + 1) & 7] = out[(2 * u + 2 * v + 1) & 7] + F32(256) * ((ps - p00) - p11)
            out[(2 * u + 2 * v + 2) & 7] = out[(2 * u + 2 * v + 2) & 7] + F32(65536) * p11
    return out


# --------------------------------------------------------------------------------------------- 5. recombine
def _two_sum(a, b):
    with np.errstate(all="ignore"):
        s = a + b
        bv = s - a
        av = s - bv
        return s, (a - av) + (b - bv)


def _pair_add(s0, e0, s1, e1):
    """(s0, e0) + (s1, e1) as the program does it; returns hi, lo and the finiteness flag it guards with."""
    with np.errstate(all="ignore"):
        fin = np.isfinite(s0) & np.isfinite(s1)
        s, e = _two_sum(s0, s1)
        t, f = _two_sum(e0, e1)
        w = e + t
        s1_ = s + w
        e1_ = w - (s1_ - s)
        g = e1_ + f
        h = s1_ + g
        hi = np.where(fin, h, s)
        lo = np.where(fin, g - (h - s1_), F32(0))
    return hi.astype(F32), lo.astype(F32)


def recombine(limb):
    s = [None] * 4
    e = [None] * 4
    for i in range(4):
        s[i], e[i] = _two_sum(limb[2 * i], limb[2 * i + 1])
    hi01, lo01 = _pair_add(s[0], e[0], s[1], e[1])
    hi23, lo23 = _pair_add(s[2], e[2], s[3], e[3])
    return _pair_add(hi01, lo01, hi23, lo23)


# --------------------------------------------------------------------------------------------- whole product
def matmul(a, b, variant="tpu", accumulate="device"):
    """float64 a @ b as the reconstructed program computes it. Returns the float64 the host reads back."""
    da = digits(*to_pair(a), variant=variant)
    db = digits(*to_pair(b), variant=variant)
    hi, lo = recombine(limbs(da, db, variant=variant, accumulate=accumulate))
    return from_pair(hi, lo)


def digit_value(x, variant="tpu"):
    """The value of x after digit extraction (sum of its digits), exactly, as float64 when representable."""
    d = digits(*to_pair(x), variant=variant).astype(np.float64)
    flat = d.reshape(8, -1)
    return np.array([math.fsum(flat[:, i].tolist()) for i in range(flat.shape[1])]).reshape(np.shape(x))


def exact_dot(a, b):
    """Correctly rounded float64 a @ b from the float64 values given (rational arithmetic)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    out = np.zeros((a.shape[0], b.shape[1]))
    fa = [[Fraction(float(v)) for v in row] for row in a]
    fb = [[Fraction(float(v)) for v in row] for row in b]
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            out[i, j] = float(sum(fa[i][k] * fb[k][j] for k in range(a.shape[1])))
    return out


def scale_dot(a, b):
    """sum_k |a_ik| |b_kj|: the natural scale of a dot product's rounding error."""
    return np.abs(np.asarray(a, np.float64)) @ np.abs(np.asarray(b, np.float64))
