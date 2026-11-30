"""In which order does one convolution add its K products? Place +2^64, -2^64 and 1.0 at positions i, j, l of a
1 x K x 1 float64 product (B = ones). All three land in the same float32 accumulation; the 1.0 survives only if the
two large terms have cancelled before it is added."""
import itertools, sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

mm = jax.jit(jnp.matmul)
print("jax", jax.__version__, jax.devices(), flush=True)

def survive(K, i, j, l):
    a = np.zeros((1, K)); a[0, i] = 2.0 ** 64; a[0, j] = -2.0 ** 64; a[0, l] = 1.0
    return float(np.asarray(mm(jnp.asarray(a), jnp.asarray(np.ones((K, 1)))))[0, 0])

for K in (8, 16):
    table = {}
    for i, j, l in itertools.permutations(range(K), 3):
        table[(i, j, l)] = survive(K, i, j, l)
    vals = sorted(set(table.values()))
    print(f"K={K}: results seen {vals}; 1.0 survives in {sum(v == 1.0 for v in table.values())} of {len(table)} placements")
    rules = {
        "sequential ascending (survives iff l > max(i, j))": lambda i, j, l: l > max(i, j),
        "sequential descending (survives iff l < min(i, j))": lambda i, j, l: l < min(i, j),
        "always": lambda i, j, l: True,
        "never": lambda i, j, l: False,
    }
    for b in (2, 4, 8):
        rules[f"blocks of {b}, then ascending over blocks: survives iff i, j in one block and (l in a later block or l after both in the block)"] = (
            lambda i, j, l, b=b: (i // b == j // b) and (l // b != i // b or l > max(i, j)))
        rules[f"blocks of {b} summed exactly, then ascending over blocks"] = (
            lambda i, j, l, b=b: (i // b == j // b == l // b) or ((i // b == j // b) and True) or (l // b > max(i // b, j // b)))
    def tree(i, j, l, K=K):
        # balanced binary tree over k: survives iff the lowest common ancestor of i and j does not contain l
        span = 1
        while (i // span) != (j // span):
            span *= 2
        return (l // span) != (i // span)
    rules["balanced binary tree over k (survives iff l lies outside the smallest aligned block holding i and j)"] = tree
    for name, rule in rules.items():
        agree = sum((table[t] == 1.0) == bool(rule(*t)) for t in table)
        print(f"   {agree / len(table) * 100:6.2f}%  {name}")
    if K == 8:
        print("   survive matrix for l (rows: i, cols: j), '.' = lost, digit = l values that survive (K=8):")
        for i in range(K):
            print("   ", " ".join("".join(str(l) for l in range(K) if l not in (i, j) and table[(i, j, l)] == 1.0).ljust(6, ".") if i != j else "------" for j in range(K)))

rng = np.random.default_rng(3)
for K in (64, 256, 1024, 100, 1000):
    ok = n = surv = 0
    for _ in range(600):
        i, j, l = rng.choice(K, 3, replace=False)
        got = survive(K, int(i), int(j), int(l)) == 1.0
        span = 1
        while (i // span) != (j // span):
            span *= 2
        ok += got == ((l // span) != (i // span)); n += 1; surv += got
    print(f"K={K}: 600 random placements, 1.0 survives in {surv}; balanced-binary-tree rule agrees {ok / n * 100:6.2f}%", flush=True)
