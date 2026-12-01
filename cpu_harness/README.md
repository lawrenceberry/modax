# modax 0.7.0 on the CPU

> **This file is Sam Hewson's record of branch `cpu-target-0.7` of
> `sh2099/modax`,** merged into modax's `cpu` branch. The launcher, the
> examples and the reference arrays run on the `cpu` branch as they are. It
> differs from what is described below in three ways. Finite differences
> remain as a fallback where Enzyme cannot run (`MODAX_CPU_DERIVATIVES`),
> in double precision only. The batched error weights of issue 2 are fixed.
> And the CPU target has tests of its own (`tests/test_cpu_target.py`,
> `tests/test_enzyme_cpu.py`).
>
> On x86-64 Linux (Ryzen 9 7950X, 32 threads, 2026-12-01), with the pins of
> `build_enzyme_toolchain.sh` and `numba-enzyme-cuda==0.3.1` installed with
> `--no-deps`: DISCO-EB 2.5.0 gives 132 passed, 1 skipped (6 min 51 s),
> DISCO-CMB 0.2.1 13 passed (7 min 43 s, 15.0 GB peak) and modax 272 passed,
> 6 skipped, none failed (12 min; `test_blocks.py` allows 2e-7 on the CPU).
> Against the arrays in `reference/gpu-check-0.7/`, the `cpu` branch on
> that machine is within 3.5e-6 of the M4 Pro in P(k), 2.1e-5 of the column
> maximum in its Jacobian, and 4.5e-5, 2.4e-4 and 1.8e-6 in the TT, EE and
> lensing-potential `C_l`: inside the spread between the M4 Pro and the GPU
> in every row of the table below.

What the CPU target of branch `cpu-target-0.7` is, what was measured on it,
and how it differs from a GPU. `QUICKSTART.md` beside this file sets it up.

## What changed from upstream 0.7.0

- `modax/_target.py` (new) chooses the target at import and supplies the
  names the kernels are written in: on CUDA numba-cuda-mlir's own, on the
  CPU plain-numba stand-ins. Every other module imports them from there.
- `modax/_enzyme_cpu.py` (new) builds Enzyme's forward sweeps for the CPU
  and links them into the kernels. The CPU target has no other derivatives.
- `modax/_vendor/ast_transforms/` (new) is numba-cuda-mlir 0.5.1's
  `ast_transforms` package (NVIDIA, Apache-2.0, `LICENSE` beside it), with
  its import paths changed and nothing else. modax 0.7 writes loops over
  `consteval`, which numba-cuda-mlir unrolls before typing; plain numba has
  no such pass, so the CPU target runs this copy. It is applied when
  `cuda.jit` is given `experimental_ast_transforms=True` or, left unsaid,
  when the function can see `consteval`, which is numba-cuda-mlir's rule.
  Whether to carry NVIDIA's code this way is an open question for upstream.
- The kernel builders (`_generated.py`, `_blocks.py`) write the CPU kernel
  as a parallel loop over trajectories for each block. On the device every
  block shares one launch and a reader waits for the nodes its upstream
  publishes. Here the blocks run one after another in dependency order, so
  a wait returns at once.
- The launch (`_jax_numba_custom_call.py`) calls the CPU kernel through
  `jax.pure_callback`.
- `modax/_precision.py` installs single precision in plain numba on the CPU
  (`install_single_typing` in `_target.py`).
- `pyproject.toml`: the two CUDA packages are not dependencies on macOS.
- Tests take `cuda` from `modax._target`; four modules that test the CUDA
  compile path alone skip on the CPU.

`MODAX_TARGET=cpu` forces the CPU target where the CUDA stack is installed.
`MODAX_SERIAL=1` makes the kernel's loops serial, for debugging.

## Results on an M4 Pro (14 cores), 2026-11-30

| Suite, unedited | Result | Time |
|---|---|---|
| modax 0.7.0 | 204 passed, 6 skipped, 1 failed | 7 min 40 s |
| DISCO-EB 2.5.0 | 132 passed, 1 skipped (14 slow tests deselected) | 4 min 15 s |
| DISCO-CMB 0.2.1 | 13 passed | 4 min 38 s, 6.3 GB peak |

modax's skips are the four CUDA-only modules, the one test that reads the
GPU's cache size and SM count, and `test_gradsolve_reference.py` (gradsolve
not installed). `test_precision.py`, single precision in a process of its
own, passes.

Times, DISCO-EB 2.5.0 (single precision, its default):

| | First call | Warm |
|---|---|---|
| P(k), 32 modes, 1 cosmology | 31 s | 0.013 s |
| `jacfwd` of P(k) in 2 parameters | 45 s | 0.026 s |
| P(k), 128 cosmologies (DISCO-EB's test) | | 0.57 s |
| DISCO-CMB grid (default, l to 3400) | 52 s | |
| lensed spectra, 1 cosmology | 5 s | 0.07 s |

Nothing compiled is cached on disk, so each process pays the first call.

### The one failing modax test

`test_blocks.py::test_the_reader_reads_the_upstream_between_its_steps`
asks the upstream `b' = -a b`, solved at `rtol = 1e-8`, to be within about
1.1e-7 of `exp(-a t)`; the CPU's error is 1.16e-7. It is not the blocks: a
plain `modax.solve` of the same equation gives the same numbers
(`reference/gpu-check-0.7/plain.py`):

| | Tsit5 | Rodas5P |
|---|---|---|
| CPU against GPU | equal to 1e-16 | differ by about 1e-7 |
| error against `exp(-a t)` | 3e-10 on both | up to 1.3e-7 (CPU), 9.2e-8 (GPU) |
| rejected steps, three trajectories | 0 on both | 0, 6, 18 (CPU); 0, 9, 11 (GPU) |

Rodas5P rejects steps on a scalar linear decay on both devices and takes a
different step sequence on each. The likely reading, not confirmed, is that
its error estimate is at rounding level on this problem, so last-digit
differences decide which steps are rejected. The GPU passes the test with a
third of the allowance to spare. The test is left as upstream wrote it.

## Against a GPU

calx069, RTX A400 (4 GB), upstream modax 0.7.0 and DISCO-EB 2.5.0 with
DISCO-EB's locked CUDA 13 stack. Scripts and arrays are in
`reference/gpu-check-0.7/`.

| Same inputs, CPU against GPU | Largest difference | Median |
|---|---|---|
| `delta_c`, `delta_b`, `R`, 32 modes, a = 1e-5 to 1 | 1e-4 for a >= 1e-3, 1.8e-3 before | 1e-6 |
| P(k), 32 modes | 2.1e-4 | 1e-6 |
| `jacfwd` of P(k) in `omega_c`, `omega_b`, of the column's largest | 7.5e-5 | 1e-6 |
| `C_l` TT, l = 2 to 90 | 7.2e-5 | 2.7e-5 |
| `C_l` EE, l = 2 to 90 | 2.3e-4 | 3.5e-5 |
| `C_l` lensing potential, l = 2 to 90 | 1.7e-6 | 7e-7 |

DISCO-EB's tolerance is 1e-4. The `C_l` are on a grid of multipoles to 100:
the 4 GB card cannot hold DISCO-CMB's default tables, and 6 of DISCO-CMB's
13 tests run out of memory on it.

The GPU path of this branch: modax's suite on calx069 from upstream's source
and from this branch's gives 235 passed, 8 failed, 3 skipped both times,
the same tests (the 8 need matplotlib, which was not installed). Outputs
and generated kernel source were not compared bit for bit.

On the same GPU, DISCO-EB 2.5.0's own suite gives 131 passed, 1 failed:
`test_recfast_matches_class[N128]`, the baryon sound speed 1.03 percent from
CLASS against a gate of 1 percent, with classy 3.4.3. The CPU passes it with
classy 3.3.4 and 3.4.2. Not looked into.

## Single precision: where the CPU is not the GPU

DISCO-EB 2.5 always solves in single precision. On the CPU:

- **States, steps, error control: float32,** by the same changes to numba's
  typing that the device target makes to numba-cuda-mlir's.
- **Enzyme's sweeps: double.** The float32 arguments are widened, the
  derivative taken in double and the result rounded. In float32 on the CPU
  the explicit time derivative of DISCO-EB's baryon sound speed is NaN for
  a below about 3e-7 (an intermediate overflows). The NaN enters the node
  table the perturbations read, and they accept no step. On the GPU the
  same float32 derivative is finite but rounding noise: -2.3e-7 at
  a = 2e-7, where double gives 1.4e-17 (`reference/gpu-check-0.7/cs2_gpu.py`).
  Why the device does not overflow is not known; its optimisation passes
  run before Enzyme on the CPU (`MODAX_ENZYME_PREPASSES`) did not remove
  the NaN.
- **Integer-only operations stay double** (`i / n`, `math.sqrt(i)`): numba's
  lowering returns a double for them whatever their typing says.
- **Division is IEEE's.** The device's link options (approximate division,
  denormals flushed to zero) have no counterpart.

Not checked: that the compiled single-precision kernel holds no other
double arithmetic.

## Not done on this branch

- A Linux run.
- CPU tests of its own (the 0.5 branch's `test_cpu_target.py` and
  `test_enzyme_cpu.py` are not adapted yet), so `test_enzyme_jacobian.py`
  has no CPU counterpart here.
- A bit-for-bit comparison of the CUDA path with upstream.
- Runs with `MODAX_SERIAL=1 NUMBA_BOUNDSCHECK=1`.
