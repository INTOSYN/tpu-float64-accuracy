"""A single small term next to a large one: a = [2^p, 2^(p-i)], b = [1, 2^j], exact 2^p (1 + 2^(j-i)).
For which gaps i, j is the small term lost, and for which is it returned short? All cases in one batched matmul
and, for p = 0, one at a time; both compared with the model."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import tpu_f64_dot_model as M

print("jax", jax.__version__, jax.devices(), flush=True)
cases = [(p, i, j) for p in (0, 3, 7) for i in range(72) for j in range(-24, 72) if -52 <= j - i <= 0]
A = np.array([[[2.0 ** p, 2.0 ** (p - i)]] for p, i, j in cases])
B = np.array([[[1.0], [2.0 ** j]] for p, i, j in cases])
exact = np.array([2.0 ** p * (1.0 + 2.0 ** (j - i)) for p, i, j in cases])
large = np.array([2.0 ** p for p, i, j in cases])
small = np.array([2.0 ** (p + j - i) for p, i, j in cases])
got = np.asarray(jnp.matmul(jnp.asarray(A), jnp.asarray(B)))[:, 0, 0]
model = np.array([M.matmul(A[k], B[k])[0, 0] for k in range(len(cases))])
print(f"{len(cases)} two-term products in one batched matmul: equal to the model {int((got == model).sum())}, equal to the exact value {int((got == exact).sum())}", flush=True)
mm = jax.jit(jnp.matmul)
sub = [k for k, c in enumerate(cases) if c[0] == 0]
one = np.array([float(np.asarray(mm(jnp.asarray(A[k]), jnp.asarray(B[k])))[0, 0]) for k in sub])
print(f"{len(sub)} of them one at a time (p = 0): equal to the batched result {int((one == got[sub]).sum())}, equal to the model {int((one == model[sub]).sum())}", flush=True)


def ranges(v):
    out = []
    for x in sorted(v):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(f"{a}" if a == b else f"{a}..{b}" for a, b in out) or "-"


kept = (got - large) / small                      # the part of the small term in the result; 1 when it is right
for p in (0, 3, 7):
    print(f"large term 2^{p} * 1, small term 2^({p}-i) * 2^j. Columns: i | j with the small term lost | j with 255/256 of it returned | other wrong results")
    for i in range(72):
        idx = [k for k, c in enumerate(cases) if c[0] == p and c[1] == i]
        lost = [cases[k][2] for k in idx if kept[k] == 0.0]
        short = [cases[k][2] for k in idx if kept[k] == 255.0 / 256.0]
        other = [f"j={cases[k][2]}: {kept[k]:.6g}" for k in idx if kept[k] not in (0.0, 1.0, 255.0 / 256.0)]
        if lost or short or other:
            print(f"   i={i:2d} | {ranges(lost)} | {ranges(short)} | {'; '.join(other) or '-'}")
wrong = got != exact
lost = kept == 0.0
short = kept == 255.0 / 256.0
rel = small / large
print(f"wrong results: {int(wrong.sum())} of {len(cases)} | term lost: {int(lost.sum())}, largest lost term 2^{int(np.log2(rel[lost].max())) if lost.any() else 0} of the large one"
      f" | term returned short by 1/256: {int(short.sum())}, largest such term 2^{int(np.log2(rel[short].max())) if short.any() else 0} of the large one")
for label, a, b in (("[1, 2^-49] . [1, 2^15]", [[1.0, 2.0 ** -49]], [[1.0], [2.0 ** 15]]), ("[1, 2^-49] . [1, 2^7]", [[1.0, 2.0 ** -49]], [[1.0], [2.0 ** 7]])):
    v = float(np.asarray(mm(jnp.asarray(np.array(a)), jnp.asarray(np.array(b))))[0, 0])
    print(f"   {label}: device {v!r}, elementwise {float(np.asarray(jnp.sum(jnp.asarray(np.array(a))[0] * jnp.asarray(np.array(b))[:, 0])))!r}")
