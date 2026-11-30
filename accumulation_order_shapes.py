"""Accumulation order inside one convolution for several output shapes (the order may depend on how the batch and
feature dimensions are laid out in the vector lanes)."""
import itertools
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
mm = jax.jit(jnp.matmul)
print("jax", jax.__version__, jax.devices(), flush=True)

def tree(i, j, l):
    span = 1
    while i // span != j // span: span *= 2
    return l // span != i // span

out = {}
for (m, K, n) in ((4, 8, 4), (2, 8, 2), (1, 8, 4), (4, 8, 1), (2, 16, 2), (8, 8, 8), (16, 8, 16), (3, 8, 5)):
    b = jnp.asarray(np.ones((K, n)))
    rows = []
    perms = list(itertools.permutations(range(K), 3)) if K <= 8 else [tuple(int(v) for v in np.random.default_rng(5 + t).choice(K, 3, replace=False)) for t in range(500)]
    for i, j, l in perms:
        a = np.zeros((m, K)); a[:, i] = 2.0 ** 64; a[:, j] = -2.0 ** 64; a[:, l] = 1.0
        got = np.asarray(mm(jnp.asarray(a), b))
        rows.append((i, j, l) + tuple(got.reshape(-1).tolist()))
    rows = np.array(rows)
    out[f"s{m}x{K}x{n}"] = rows
    res = rows[:, 3:] == 1.0
    uniform = bool((res == res[:, :1]).all())
    agree_tree = np.mean([(res[t] == tree(*map(int, rows[t, :3]))).all() for t in range(len(rows))]) * 100
    seq = np.mean([(res[t] == (rows[t, 2] > max(rows[t, 0], rows[t, 1]))).all() for t in range(len(rows))]) * 100
    print(f"{m}x{K}x{n}: all outputs of a case behave alike: {uniform}; binary tree agrees {agree_tree:6.2f}%; sequential ascending agrees {seq:6.2f}%; survive fraction {res.mean():.3f}", flush=True)
np.savez_compressed("accumulation_order_shapes.npz", **out)
