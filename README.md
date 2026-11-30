# float64 on Google TPU: Accuracy Measurements and Behavioral Model

An independent empirical study of how `float64` behaves on Google TPUs (v5e and v6e) through JAX and PyTorch (`torch_tpu`). This work is not affiliated with Google. Everything in this repository comes from running test programs on the devices and reading the program text printed by JAX's public interface `jax.jit(f).lower(...).compile().as_text()`. No TPU backend source or binary code is included.

## Summary of Findings

1. **`float64` storage and exponent range (`issue2_repro.py`, `storage_probe.py`, `format_profile.py`).**
   On a TPU, a `float64` array behaves as a pair of `float32` values `(hi, lo)`: 49 significand bits in the worst case for dense values (more when the low bits are sparse), the `float32` exponent range (`3.4028234e38` survives the transfer, `3.4028236e38` becomes `inf`), and `NaN` from overflow in `*` and `+` (`1e20 * 1e20 -> nan`, `3e38 + 3e38 -> nan`; `exp(100.0)` gives `inf`). Arithmetic results in the tested underflow cases become zero, including one inside the `float32` subnormal range (`(6.62607015e-34)^2 -> 0.0`, `(1e-20)^2 -> 0.0`, although `1.4e-45` survives a round trip). Below `2^-102` (`~2e-31`) a stored value keeps fewer bits because `lo` becomes subnormal, and arithmetic there has `float32` precision (`x + x` for `x = 6.62607015e-34` is off by a relative `4.3e-9`). `-0.0` reads back as `+0.0`. Meanwhile, `jnp.finfo(jnp.float64)` still reports IEEE `binary64` (`1.8e308`, 52 mantissa bits), and so does `torch.finfo(torch.float64)`.

2. **`float64` `dot_general` and convolutions drop small terms (`issue1_repro.py`, `growth.py`, `scope.py`, `scope2.py`, `gap_check.py`).**
   When one product in a contraction is much larger than the others, `dot_general` (`jnp.matmul`, `@`, `jnp.dot`, `jnp.einsum`, `jnp.tensordot`) drops whole terms:
   - `[1, 2^-49] · [1, 128]` returns `1.0` instead of `1 + 2^-42`; with `N` such positive terms the result falls short by `N * 2^-42` times the large term in every case measured, up to `3.8e-6` at `N = 2^24` (`16,777,216` terms), the largest size run.
   - A second form of the same loss: a small term of up to `2^-34` of the largest product can come back `1/256` short (`[1, 2^-49] · [1, 2^15]` returns `1 + 255/256 * 2^-34`). Of 10,230 two-term products over all exponent gaps, 330 are wrong on the device: 230 with the term dropped and 100 with it `1/256` short.
   - Elementwise multiply-and-sum (`jnp.sum(x * y)`, `jnp.cumsum`) on the same TPU is exact, showing the loss comes from the contraction lowering rather than the `float32`-pair format.
   - Convolutions (`jnp.convolve`, `lax.conv_general_dilated`), `complex128` matrix products (`[1, 2^-49j] · [1, 128]` returns `(1 - 2^-42) + 0j`, corrupting the real part as well), `solve_triangular`, and `jnp.linalg.solve` (returning `2.9e-11` for an exact `0` component) inherit the same loss. PyTorch (`torch_tpu`) returns the same values in the checks that were run through it (`torch_check.py`, `torch_scope.py`).

3. **Mechanism in the lowering and on-device verification (`tpu_f64_dot_model.py`, `proposed_changes.py`, `split_products.py`).**
   After splitting each operand into signed radix-256 digit slices `D[0] .. D[7]`, the lowering takes them in pairs: `E[u] = D[2u]`, `O[u] = D[2u+1] / 256` and the pair sum `S[u] = E[u] + O[u]`. It computes `P00 = E[u]·E[v]`, `P11 = O[u]·O[v]` and `PS = S[u]·S[v]`, and recovers the cross terms in `float32` by subtraction, as `256 * ((PS - P00) - P11)`. Inside `PS`, a large element's leading product and a much smaller element's scaled cross term (`2^64` lower in the same slice) are accumulated into one `float32` sum, rounding the small contribution away before `P00` is subtracted. Forming the cross terms directly (`E[u]·O[v] + O[u]·E[v]`) removes the loss of these terms in the behavioral model. The same effect is seen on real TPU v5e hardware without modifying the compiler (`split_products.py` splits each operand on the host into even- and odd-position digits and adds the four device products): the examples above become exact up to `N = 2^24`, and the maximum error on `N(0,1) · 2^U(-30, 30)` random matrices falls from `5,282.7` to `78.3` in units of `2^-53 * sum|a_k||b_k|`.

## Upstream Reports

- [openxla/xla#54232](https://github.com/openxla/xla/issues/54232): `[XLA:TPU] float64 dot_general drops small terms: an all-positive dot product is off by 3.8e-6`
- [jax-ml/jax#43000](https://github.com/jax-ml/jax/issues/43000): `Document float64 on TPU: float32-pair precision (about 49 bits), float32 exponent range, NaN from overflow in + and *`

Detected by Aritheia.

## Quick Start

### Without a TPU (any CPU machine with Python and NumPy)

`tpu_f64_dot_model.py` runs purely in NumPy (`ml_dtypes` optional). What the TPU returns for the first example, and what it would return with direct cross terms:

```bash
python -c "import numpy as np, tpu_f64_dot_model as M; a = np.array([[1.0, 2.0**-49]]); b = np.array([[1.0], [128.0]]); print(M.matmul(a, b)[0, 0], M.matmul(a, b, variant='no_karatsuba')[0, 0])"
```

This prints `1.0 1.0000000000002274`. The full evaluation is

```bash
python proposed_changes.py
```

It runs the reconstructed TPU lowering alongside two direct-cross-term variants on the constructed test cases and random dynamic-range matrices, and reproduces `proposed_changes_model.txt` exactly. It needs about 5 minutes and about 11 GB of memory because of the two cases with `2^24` terms.

### On a Google TPU VM

Requires `jax` (with `libtpu`), `numpy`, and `ml_dtypes` (`torch` + `torch_tpu` only for `torch_check.py` and `torch_scope.py`):

```bash
python issue1_repro.py          # minimal reproduction for dot_general term loss
python issue2_repro.py          # minimal reproduction for float32-pair range and NaN overflow
python validate_model.py 202    # model against device, 52,860 outputs
python split_products.py        # on-device verification via host digit-parity split
```

## Test Environments

Measurements were collected on two TPU generations:

- **TPU v6e** (`ct6e-standard-1t`): `jax 0.12.1`, `jaxlib 0.12.1`, `libtpu 0.0.53.2`, Python 3.13
- **TPU v5e**: `jax 0.11.2`, `jaxlib 0.11.2`, `libtpu 0.0.50` (and `torch 2.14.1` with `torch_tpu` for PyTorch checks)

Files ending in `_v6e.txt` / `_v5e.txt` (and `.log`) are the unedited outputs of the corresponding scripts, with runtime initialization log lines stripped; the two exceptions are listed under "Notes on specific files".

## Behavioral Model and Validation

`tpu_f64_dot_model.py` reconstructs the compiled `float64` `dot_general` pipeline stage by stage:

| Stage | In the compiled program | In `tpu_f64_dot_model.py` |
|---|---|---|
| 1. `float64` as a `float32` pair | `X64SplitLow`, `X64SplitHigh`, `X64Combine` | `to_pair`, `from_pair` |
| 2. Signed radix-256 digits in 8 slices (7 kept, 8th zero) | First two `while` loops | `digits` |
| 3. `E[u] = D[2u]`, `O[u] = D[2u+1] / 256`, pair sums `S[u] = E[u] + O[u]`, cast to `bfloat16` | Third `while` loop | Start of `limbs` |
| 4. Three products per pair (`P00`, `P11`, `PS`), cross terms recovered as `256 * ((PS - P00) - P11)`, results into 8 `float32` limbs | Fourth `while` loop (`convolution` ops for a matrix result, `reduce` ops in their place for a vector or scalar result) | `limbs`, `_conv` |
| 4a. Order of the `float32` additions inside one product, by output shape | Not in the program text; measured on the device | `_device_order` |
| 5. Error-free limb recombination | Final loop and two fusions | `recombine` |

`matmul(a, b)` returns the `float64` array read back on the host (`variant="tpu"` by default; `variant="no_karatsuba"` and `variant="anchor_ieee_no_karatsuba"` evaluate the two lowering changes).

In five validation runs on the devices, the model returns the same value as the hardware for **all 139,932 compared outputs**:

| Device & path | Script & raw output | Outputs compared | Identical |
|---|---|---|---|
| TPU v6e (`jax 0.12.1`, seed 101) | `validate_model.py` → `validate_model_v6e.txt` | 52,860 | 52,860 (100%) |
| TPU v5e (`jax 0.11.2`, seed 202) | `validate_model.py` → `validate_model_v5e.txt` | 52,860 | 52,860 (100%) |
| TPU v5e via `torch.matmul` (`torch 2.14.1`, `torch_tpu`) | `torch_check.py` → `torch_check_v5e.txt` | 9,020 | 9,020 (100%) |
| TPU v5e, four products of split operands | `split_products.py` → `split_products_v5e.txt` | 11,552 | 11,552 (100%) |
| TPU v5e, 10,230 two-term exponent-gap products (batched + 3,410 single) | `gap_check.py` → `gap_check_v5e.txt` | 13,640 | 13,640 (100%) |
| **Total** | | **139,932** | **139,932 (100%)** |

In these runs outputs are compared with `==` on `float64`, with NaN matching NaN. For a finite nonzero result that is the same bit pattern; the sign of a zero result is not compared.

A second check compares bit patterns and needs no TPU. The `.npz` files hold 160,464 device outputs from v6e (random products and the accumulation-order probes), and `bitwise_check.py` rebuilds the inputs and compares the model with them as `uint64` (`bitwise_check_output.txt`, about 6 minutes on a workstation). 159,628 are identical, including all 111,648 zero results, none of which is a negative zero. The 836 that differ are all probes with a matrix result and a long inner dimension: 1 of 2,500 at 2x256x2 and 835 of 2,500 at 2x512x2. These mismatches are consistent with an incomplete model of the order in which blocks of products are added.

## Scripts and Raw Outputs

| Script | Raw output(s) | What it measures |
|---|---|---|
| `issue1_repro.py`, `issue2_repro.py` | `issue_scripts_output_v5e.txt` | Minimal standalone reproductions quoted in the two upstream issues (TPU v5e and host CPU) |
| `demos.py` | `demos_v5e.txt`, `demos_v6e.txt` | Core examples, random-matrix error statistics, overflow, and signed zero |
| `growth.py` | `growth_v5e.txt` | Linear error growth with the number of small positive terms (`N = 2^10 .. 2^24`) |
| `gap_check.py` | `gap_check_v5e.txt` | Sweep of 10,230 two-term exponent gaps (`1` down to `2^-52`): dropped terms vs `255/256` terms, device vs model |
| `scope.py`, `torch_scope.py` | `scope_v5e.txt`, `torch_scope_v5e.txt` | Inner-product variants, 1D/2D/multi-channel convolutions, `complex128`, `solve_triangular`, `linalg.solve`, and `int64` control in JAX and PyTorch |
| `scope2.py` | `scope2_v5e.txt` | Two-term `complex128` products, linear solves across 8 matrix sizes (128-column block boundary), and HLO op counts |
| `split_products.py` | `split_products_v5e.txt` | On-device verification of removing the mixing step by splitting operands into even- and odd-position digits on the host |
| `proposed_changes.py` | `proposed_changes_model.txt` | Model evaluation of direct cross terms and IEEE exponent window anchoring |
| `workaround.py` | `workaround_v5e.txt`, `workaround_v6e.txt` | Row-wise elementwise multiply-and-sum workaround: accuracy and runtime (`workaround_v6e.txt` is from an earlier 4-case version) |
| `storage_probe.py` | `storage_probe_v5e.txt`, `storage_probe_v6e.txt` | Host → TPU → host round trip of 200,000 dense significands and elementwise accuracy |
| `format_profile.py` | `format_profile_v5e.txt`, `format_profile_v6e.txt` | Exponent range and precision across magnitudes |
| `window_probe.py`, `exponent_sweep.py` | `window_probe_v5e.txt`, `window_probe_v6e.txt`, `exponent_sweep_v6e.txt` | Significand bits kept in `matmul` (`48 .. 53`) as a function of operand exponent mod 8 |
| `accumulation_order.py`, `accumulation_order_shapes.py`, `accumulation_groups.py`, `collect_cases.py` | `accumulation_order_v6e.txt`, `accumulation_order_shapes_v6e.txt`, `accumulation_groups_v6e.txt`, `*.npz` | Probing intra-convolution `float32` summation order by placing `+2^64`, `-2^64`, and `1` at `(i, j, l)` |
| `compare_paths.py` | `compare_paths_v6e_tpu.log`, `compare_paths_v6e_cpu.log` | Comparison of `matmul`, multiply-then-sum, and vector `dot` (`--hlo` prints compiled program text on any TPU) |
| `torch_check.py` | `torch_check_v5e.txt` | Format, range, `matmul`, and the model against `torch.matmul` through PyTorch (`torch_tpu`) on v5e |
| `bitwise_check.py` | `bitwise_check_output.txt` | Bit-pattern comparison of the model with the device outputs saved in the `.npz` files; runs without a TPU |

### Notes on specific files

- **`.npz` archives (`collected_cases.npz`, `accumulation_*.npz`):** Recorded device outputs used offline to fit the intra-convolution addition order.
- **Omitted compiled program texts:** The full compiled program texts are not included in this repository. In `compare_paths_v6e_tpu.log`, the three listings are replaced by one-line placeholders (the first exception to "unedited"; the second is `workaround_v6e.txt`, produced by an earlier four-example version of the script); running `python compare_paths.py --hlo` on any TPU prints them directly, and `python scope2.py <file>` writes the `complex128` program text.
- **Vector vs matrix lowering (`scope_v5e.txt` §7):** Searching vector-output programs for ` convolution(` finds zero matches because programs with a vector or scalar result have `reduce` ops in place of the `convolution` ops (`scope2_v5e.txt` §3 lists op counts; its regex omits `while`, whose return type is a tuple).
- **Order-dependent example (`demos_*.txt` Example E, `workaround_v6e.txt` #4):** `[2^64, -2^64, 256, 0] · ones` depends on summation order in any floating-point format and is therefore not used in the upstream bug report; `[1, 2^-49, -1] · [1, 128, 1]` is exact under every summation order in both `binary64` and the `float32` pair.

## Workaround

A `float64` matrix product that avoids `dot_general` (`workaround.py`):

```python
import jax, jax.numpy as jnp
from jax import lax

@jax.jit
def matmul_rowwise(a, b):
    return lax.map(lambda row: jnp.sum(row[:, None] * b, axis=0), a)
```

On TPU v5e it is right on all six constructed examples (relative error at most `4.4e-16`), where `matmul`, `@`, `jnp.dot`, `jnp.einsum` and `jnp.tensordot` are all wrong, and its maximum error on `N(0,1) · 2^U(-30, 30)` data is `106.5` units against `3,076.6`. It is 2 to 3 times slower (`0.49` ms against `0.21` ms at 128x128, `4.83` ms against `1.52` ms at 512x512). It does not change the format: about 49 bits and the `float32` range remain.

## Scope and Limitations

- The order of the `float32` additions inside one product was measured at `K = 8` for matrix · vector. For matrix · matrix with a long inner dimension the model is incomplete: with the `+2^64, -2^64, 1` probes it differs from the device in 1 of 2,500 placements at 2x256x2 and in 835 of 2,500 at 2x512x2, which is consistent with a wrong order across blocks of products. The five validation runs show no mismatch.
- Only single-chip TPU v5e and v6e configurations were tested.
- The growth of the loss, the split products, the other operations, the exponent-gap sweep and the PyTorch checks were run on v5e only. Everything measured on both generations agrees.
- The loss was measured up to `N = 2^24` small terms. No larger sizes were run.
- Among linear-algebra routines only `solve_triangular` and `linalg.solve` were tested. Cholesky, QR, eigenvalue and SVD routines were not.
- Two statements are inferred from results and operation counts and were not traced through the program text: that a `complex128` product uses three `float64` products (9 `convolution` ops where a `float64` product has 3), and that the solves work in blocks of 128.

## License

Released under the [MIT License](LICENSE).
