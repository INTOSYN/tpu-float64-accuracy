import numpy as np, jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

print(jax.__version__, jax.devices())
back = lambda v: np.asarray(jnp.asarray(np.asarray(v, dtype=np.float64))).tolist()
print("round trip      ", back([0.1, np.pi, 1e300, 1e-300, 3.4028236e38, -0.0]))
x = jnp.asarray(np.array([1e20, 3e38, 6.62607015e-34, 1e-20]))
print("x * x           ", np.asarray(x * x).tolist())
print("x + x           ", np.asarray(x + x).tolist())
print("exp(100.0)      ", float(jnp.exp(jnp.asarray(np.array(100.0)))))
f = jnp.finfo(jnp.float64)
print("finfo(float64)  ", f.max, f.tiny, f.eps, f.nmant)
rng = np.random.default_rng(0)
v = 1.0 + rng.integers(0, 2 ** 52, 100000).astype(np.float64) * 2.0 ** -52
hi = v.astype(np.float32); pair = hi.astype(np.float64) + (v - hi).astype(np.float32)
r = np.asarray(jnp.asarray(v))
print("round trip of 100000 dense significands: unchanged", np.mean(r == v), "| equal to float32(v) + float32(v - float32(v))", np.mean(r == pair))
