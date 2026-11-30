"""Bit-pattern comparison of the model with the device outputs saved in this repository (TPU v6e, the .npz files).

No TPU is needed: the inputs are rebuilt exactly as collect_cases.py, accumulation_groups.py and
accumulation_order_shapes.py built them, and the saved device results are compared with the model's results as
uint64 bit patterns, so the sign of a zero and the payload of a NaN count."""
import re

import numpy as np
import tpu_f64_dot_model as M

bits = lambda x: np.ascontiguousarray(np.asarray(x, np.float64)).view(np.uint64)
totals = [0, 0, 0, 0]


def report(name, device, model):
    device = np.asarray(device, np.float64).reshape(-1)
    model = np.asarray(model, np.float64).reshape(-1)
    same = int((bits(device) == bits(model)).sum())
    zero = int((device == 0).sum())
    negzero = int(((device == 0) & np.signbit(device)).sum())
    for k, v in enumerate((device.size, same, zero, negzero)):
        totals[k] += v
    print(f"   {name:34s} outputs {device.size:6d} | identical bit patterns {same:6d} | zero results on the device {zero:6d} (negative zero {negzero})", flush=True)


def probe(m, K, n, i, j, l):
    a = np.zeros((m, K)); a[:, i] = 2.0 ** 64; a[:, j] = -2.0 ** 64; a[:, l] = 1.0
    return M.matmul(a, np.ones((K, n)))


print("1. collected_cases.npz")
z = np.load("collected_cases.npz")
n = 0
dev, mod = [], []
while f"a{n}" in z:
    dev.append(z[f"g{n}"].reshape(-1)); mod.append(M.matmul(z[f"a{n}"], z[f"b{n}"]).reshape(-1)); n += 1
report(f"{n} random products, 4x8x4 .. 2x256x2", np.concatenate(dev), np.concatenate(mod))
report("200 random products, 1x8x1", [z[f"sg{t}"][0, 0] for t in range(200)], [M.matmul(z[f"sa{t}"], z[f"sb{t}"])[0, 0] for t in range(200)])
for K in (32, 64, 256):
    rows = z[f"order{K}"]
    report(f"+2^64, -2^64, 1 in 1x{K}x1", rows[:, 3], [probe(1, K, 1, *map(int, r[:3]))[0, 0] for r in rows])

print("2. accumulation_groups.npz")
z = np.load("accumulation_groups.npz")
for key in z.files:
    K = int(key[1:]); rows = z[key]
    m = 2 if key[0] == "k" else 1
    report(f"+2^64, -2^64, 1 in {m}x{K}x{m}", rows[:, 3], [probe(m, K, m, *map(int, r[:3]))[0, 0] for r in rows])

print("3. accumulation_order_shapes.npz")
z = np.load("accumulation_order_shapes.npz")
for key in z.files:
    m, K, n = (int(v) for v in re.match(r"s(\d+)x(\d+)x(\d+)", key).groups()); rows = z[key]
    report(f"+2^64, -2^64, 1 in {m}x{K}x{n}", rows[:, 3:], [probe(m, K, n, *map(int, r[:3])).reshape(-1) for r in rows])

print(f"total: {totals[0]} outputs, {totals[1]} with identical bit patterns, {totals[0] - totals[1]} different;"
      f" {totals[2]} zero results on the device, {totals[3]} of them negative zero")
