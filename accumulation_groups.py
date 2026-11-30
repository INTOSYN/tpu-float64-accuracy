"""Matrix outputs (m, n >= 2): how are the K products of one convolution combined?
(a) inside a group of four: does a small term survive when two large terms cancel, as a function of the size ratio?
(b) across groups: placements of +2^64, -2^64, 1 for larger K."""
import itertools
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
mm = jax.jit(jnp.matmul)
print("jax", jax.__version__, jax.devices(), flush=True)

def run(a, b):
    return np.asarray(mm(jnp.asarray(a), jnp.asarray(b)))

# (a) K = 4 and K = 8, m = n = 2: A = [B, -B, x, 0...], Bmat = [1, 1, y, ...]; exact answer x * y
print("(a) small term x*y next to +-2^64 in one group of four (2xKx2); exact answer x*y")
for K in (4, 8):
    for x, y, label in ((1.0, 1.0, "2^-64"), (128.0, 1.0, "2^-57"), (128.0, 128.0, "2^-50"), (2.0 ** 8, 1.0, "2^-56 (next digit position)"),
                        (2.0 ** 16, 1.0, "2^-48 (two positions up)"), (2.0 ** 40, 1.0, "2^-24"), (2.0 ** 56, 1.0, "2^-8")):
        for pos in ((0, 1, 2), (0, 2, 1), (2, 3, 0), (0, 3, 1)) + (((0, 1, 5), (0, 5, 1)) if K == 8 else ()):
            a = np.zeros((2, K)); b = np.ones((K, 2))
            a[:, pos[0]] = 2.0 ** 64; a[:, pos[1]] = -2.0 ** 64; a[:, pos[2]] = x; b[pos[2], :] = y
            got = run(a, b)[0, 0]
            print(f"   K={K} ratio {label:28s} big at {pos[:2]}, small at {pos[2]}: got {got!r:>22} exact {x * y!r}")

# (b) placements for larger K, m = n = 2
out = {}
rng = np.random.default_rng(9)
for K in (8, 12, 16, 32, 64, 128, 256, 512):
    b = jnp.asarray(np.ones((K, 2)))
    perms = list(itertools.permutations(range(K), 3)) if K <= 12 else [tuple(int(v) for v in rng.choice(K, 3, replace=False)) for _ in range(2500)]
    rows = []
    for i, j, l in perms:
        a = np.zeros((2, K)); a[:, i] = 2.0 ** 64; a[:, j] = -2.0 ** 64; a[:, l] = 1.0
        rows.append((i, j, l, float(np.asarray(mm(jnp.asarray(a), b))[0, 0])))
    out[f"k{K}"] = np.array(rows)
    print(f"(b) 2x{K}x2: {len(rows)} placements, survive fraction {np.mean(np.array(rows)[:, 3] == 1.0):.4f}", flush=True)
# 1 x K x 1 with three or more tiles, to fix the order across tiles
for K in (384, 512, 1024):
    b = jnp.asarray(np.ones((K, 1)))
    rows = []
    for _ in range(2500):
        i, j, l = (int(v) for v in rng.choice(K, 3, replace=False))
        a = np.zeros((1, K)); a[0, i] = 2.0 ** 64; a[0, j] = -2.0 ** 64; a[0, l] = 1.0
        rows.append((i, j, l, float(np.asarray(mm(jnp.asarray(a), b))[0, 0])))
    out[f"v{K}"] = np.array(rows)
    print(f"(c) 1x{K}x1: {len(rows)} placements", flush=True)
np.savez_compressed("accumulation_groups.npz", **out)
