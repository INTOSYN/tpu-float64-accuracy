import argparse
from importlib.metadata import version
import re

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


def dot(left, right):
    return jnp.matmul(left, right, precision=lax.Precision.HIGHEST)


def mul_reduce(left, right):
    return (left[:, :, None] * right[None, :, :]).sum(axis=1)


def vector_dot(left, right):
    return dot(left[0], right[:, 0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("platform", choices=("tpu", "cpu"))
    parser.add_argument("--hlo", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    device = jax.devices(args.platform)[0]
    print(device.platform, device.device_kind, {key: version(key) for key in ("jax", "jaxlib", "libtpu")}, flush=True)
    zeros = np.zeros((4, 8), dtype=np.float64)
    ones = np.ones((8, 4), dtype=np.float64)
    inputs = (jax.device_put(zeros, device), jax.device_put(ones, device))
    programs = {}
    for name, function in (("matmul", dot), ("mul_reduce", mul_reduce), ("vector_dot", vector_dot)):
        lowered = jax.jit(function).lower(*inputs)
        programs[name] = lowered.compile()
        ir = programs[name].as_text()
        print(name, "custom_calls", sorted(set(re.findall(r'custom_call_target="([^"]*)"', ir))))
        print(name, "ops", {op: ir.count(" " + op + "(") for op in ("convolution", "dot", "reduce", "while")}, flush=True)
        if args.hlo:
            print("BEGIN HLO", name)
            print(ir)
            print("END HLO", name, flush=True)

    def run(name, left, right):
        value = programs[name](jax.device_put(left, device), jax.device_put(right, device))
        assert value.device == device and value.dtype == np.float64
        return float(np.asarray(value).flat[0])

    for exponent in (48, 49, 50, 51, 52):
        delta = 2.0 ** -exponent
        for case, values, reference in (
            ("single", (1.0 + delta, 0.0), 1.0 + delta),
            ("split_sum", (1.0, delta), 1.0 + delta),
            ("cancel", (1.0 + delta, -1.0), delta),
            ("isolated", (delta, 0.0), delta),
        ):
            left = zeros.copy()
            left[0, :2] = values
            result = {name: run(name, left, ones).hex() for name in programs}
            print(case, exponent, "reference", reference.hex(), result, flush=True)
    spacing = np.spacing(1.5)
    for base in (1.0, 1.5):
        offsets = range(33)
        measured = []
        for offset in offsets:
            left = zeros.copy()
            left[0, 0] = base + offset * spacing
            measured.append(int((run("matmul", left, ones) - base) / spacing))
        print("ULP offsets 0..32", base, measured, flush=True)


if __name__ == "__main__":
    main()
