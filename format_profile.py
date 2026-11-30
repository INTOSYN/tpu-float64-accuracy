# Precision and range of float64 on the device, as a function of magnitude.
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

def rt(x):
    return np.asarray(jnp.asarray(np.asarray(x, dtype=np.float64)))

print("jax", jax.__version__, jax.devices(), flush=True)
print("finfo(float64) as JAX reports it: max", jnp.finfo(jnp.float64).max, "tiny", jnp.finfo(jnp.float64).tiny, "eps", jnp.finfo(jnp.float64).eps, "nmant", jnp.finfo(jnp.float64).nmant)

# 1. range: which powers of two survive a round trip
es = np.arange(-1074, 1024)
p2 = np.ldexp(1.0, es)
back = rt(p2)
ok = back == p2
print("1. powers of two 2^e that survive a round trip: e from", int(es[ok].min()), "to", int(es[ok].max()))
print("   below that they come back as", sorted(set(back[es < es[ok].min()].tolist()))[:3], "| above as", sorted(set(back[es > es[ok].max()].tolist()))[:3])
print("   float32: max 2^128*(1-2^-24) =", float(np.finfo(np.float32).max), "| smallest normal 2^-126 | smallest subnormal 2^-149")
for v in (3.4028234e38, 3.4028236e38, 3.5e38, 1e39, 1.1754944e-38, 1e-38, 1e-40, 1.5e-45, 7e-46):
    print(f"   {v!r:>16} -> {float(rt([v])[0])!r}")

# 2. sparse precision: largest j with 2^e (1 + 2^-j) surviving the round trip
print("2. bits kept for sparse values 2^e * (1 + 2^-j), by e")
row = {}
for e in list(range(-150, -100, 2)) + [-64, -32, 0, 32, 64, 100, 120, 126, 127]:
    j = np.arange(1, 53)
    x = np.ldexp(1.0 + np.ldexp(1.0, -j), e)
    good = rt(x) == x
    row[e] = int(j[good].max()) + 1 if good.any() else (1 if rt([np.ldexp(1.0, e)])[0] == np.ldexp(1.0, e) else 0)
print("   " + " ".join(f"{e}:{b}" for e, b in row.items()))

# 3. dense precision: error of a round trip for full 53-bit significands, by e
print("3. dense 53-bit significands scaled by 2^e: round-trip error in ULP (max / median), and worst case in bits kept")
rng = np.random.default_rng(2)
k = rng.integers(0, 2 ** 52, size=20000, dtype=np.uint64).astype(np.float64)
for e in (-140, -130, -120, -110, -100, -64, 0, 64, 120, 127):
    x = np.ldexp(1.0 + k * 2.0 ** -52, e)
    y = rt(x)
    u = np.abs(y - x) / np.spacing(x)
    print(f"   e={e:5d}: max {u.max():14.1f} ULP  median {np.median(u):10.1f}  -> at least {53 - int(np.ceil(np.log2(max(u.max(), 1)))) - 1} bits correct in the worst case; exact {np.mean(y == x)*100:5.1f}%")

# 4. arithmetic leaving the float32 range
print("4. arithmetic whose exact result is an ordinary double")
a = jnp.asarray(np.array([1e20, 1e-20, 6.62607015e-34, 1e200, 3e38, 2.0 ** 100]))
print("   inputs on device      :", np.asarray(a).tolist())
print("   a * a                 :", np.asarray(a * a).tolist())
print("   numpy (binary64)      :", (np.array([1e20, 1e-20, 6.62607015e-34, 1e200, 3e38, 2.0 ** 100]) ** 2).tolist())
print("   exp(100.0)            :", float(np.asarray(jnp.exp(jnp.asarray(np.array([100.0]))))[0]), "| numpy", float(np.exp(100.0)))
print("   1e30 * 1e30 / 1e30    :", float(np.asarray(jnp.asarray(np.array([1e30])) * 1e30 / 1e30)[0]))
print("   matmul [[1e25]]@[[1e25]]:", np.asarray(jnp.matmul(jnp.asarray(np.array([[1e25]])), jnp.asarray(np.array([[1e25]])))).tolist())
