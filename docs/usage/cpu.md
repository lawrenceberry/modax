# Running on the CPU

modax compiles the same kernels for the CPU with plain numba. Each trajectory
runs on one core, and a launch uses every core. Sam Hewson wrote this target.

## Installing

```bash
pip install modax-solvers "numba==0.61.2" "llvmlite==0.44.0" "numpy<2.3"
```

Tsit5 without sensitivities needs nothing else. Stiff methods, derivatives and
blocks that other blocks read also need Enzyme. Without it they raise an error
that names what is missing.

On Linux the `numba-enzyme-cuda` wheel brings Enzyme and its LLVM 15
tools. On macOS, build them with `cpu_harness/build_enzyme_toolchain.sh` and
point `NUMBA_ENZYME_TOOLS` at their directory. Until a release after 0.4.0,
`numba-enzyme-cuda` must come from its
[`cpu-amd` branch](https://github.com/lawrenceberry/numba-enzyme/tree/cpu-amd).

```bash
python -c "from numba_enzyme import inkernel; print(inkernel.unavailable())"  # None when Enzyme can run
```

## Choosing the target

modax picks the CPU at import when `numba-cuda-mlir` or `numba-enzyme-cuda` is
missing, as on macOS. With both installed, ask for it, even on a machine
without a GPU:

```bash
MODAX_TARGET=cpu JAX_PLATFORMS=cpu python my_solve.py
```

`JAX_PLATFORMS=cpu` keeps JAX's own arrays on the CPU. `modax.target` names the
target in use: `"cuda"`, `"cpu"` or `"hip"`
([AMD GPUs](amd.md)).

## Differences from CUDA

`modax.solve`, blocks and JAX's transformations work as on a GPU, except that:

- Results agree with a GPU's to the solve's tolerance, not bit for bit.
- `Auto` picks a method per trajectory, where a GPU picks one per warp of 32.
- Blocks run one after another, each after the blocks it reads.
- In single precision, Enzyme differentiates in double and rounds the result.
  Operations on integers only, such as `i / n`, also stay in double.
- A callback that Enzyme differentiates cannot call `np.zeros`. Use
  `cuda.local.array` with a constant size.
- `cache`, `trajectories_per_block` and `max_registers` have no effect.

## Writing your own device code

`modax.device` exports the names device functions are written in, so one source
serves every target:

```python
from modax.device import consteval, cuda, real_type, types

@cuda.jit(device=True)
def helper(y, out):
    scratch = cuda.local.array(8, types.float64)
    ...
```

`real_type()` is the numba type of a real in the current precision, and
`available()` says whether a solve can run here. On the CPU, `cuda.jit` unrolls
`consteval` when it decorates the function, so the values `consteval` reads must
exist by then.

## Debugging

Exceptions and out-of-bounds indices are silent inside the parallel loop.
`MODAX_SERIAL=1 NUMBA_BOUNDSCHECK=1` runs one thread with bounds checks.
`MODAX_POISON=1` fills local arrays with NaN, which exposes reads of
uninitialised memory.
