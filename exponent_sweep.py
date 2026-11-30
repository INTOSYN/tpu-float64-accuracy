import numpy as np, jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

mm = jax.jit(jnp.matmul)
ones = np.ones((8, 4))

def kept_bits(scale):                      # x = scale * (1 + 2^-j), one nonzero product, exact answer x
    last = 0
    for j in range(1, 53):
        a = np.zeros((4, 8)); a[0, 0] = scale * (1.0 + 2.0 ** -j)
        if np.asarray(mm(jnp.asarray(a), jnp.asarray(ones)))[0, 0] != a[0, 0]: break
        last = j
    return last + 1

print(jax.__version__, jax.devices())
print([kept_bits(2.0 ** e) for e in range(-1, 9)])

