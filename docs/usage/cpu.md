# Running on the CPU

modax compiles the same kernels for the CPU where it has no GPU stack to
compile them for. Each trajectory then runs on one core, and a launch uses
every core. Sam Hewson wrote this target.

## Choosing the target

modax picks the target once, when it is imported:

| | Target |
|---|---|
| `numba-cuda-mlir` and `numba-enzyme-cuda` both installed | CUDA |
| either one missing (macOS has neither) | CPU |
| `MODAX_TARGET=cpu` | CPU, beside an installed CUDA stack |
| `MODAX_TARGET=cuda` | CUDA, and an import error without the stack |

The choice looks at the installed packages, not at the machine. A machine
with the CUDA stack and no usable GPU needs `MODAX_TARGET=cpu`. JAX has its
own setting: `JAX_PLATFORMS=cpu` keeps the arrays around a solve on the CPU
too.

```bash
MODAX_TARGET=cpu JAX_PLATFORMS=cpu python my_solve.py
```

`modax.target` is `"cuda"`, `"cpu"` or `"hip"` ([AMD GPUs](amd.md)), and nothing else about a solve
changes: `modax.solve`, blocks, `jax.jvp`, `jax.jacfwd`, `jax.grad` and
`jax.vmap` work as on a GPU.

## Differences from a GPU

- **Single precision differentiates in double.** With
  `modax.set_precision("single")` the states, the steps and the error
  control are float32 as on a GPU, but Enzyme's sweeps widen their
  arguments, differentiate in double and round the result. An operation on
  integers only (`i / n`, `math.sqrt(i)`) also stays double, and a division
  is IEEE's. With finite differences single precision raises.
- **Step sequences differ in the last digits.** The arithmetic is IEEE on
  both targets, but the math library and the contraction of products and
  sums into FMAs differ, so a solve agrees with a GPU's to its tolerance
  and not bit for bit.
- **`Auto` switches per trajectory.** On a GPU the 32 lanes of a warp vote
  on each step's method. On the CPU a warp is one lane.
- **A graph of blocks runs one block after another**, every block after
  the blocks it reads. On a GPU they run side by side in one launch.
- **`cache=True` keeps nothing.** The on-disk kernel cache belongs to
  numba-cuda-mlir.
- `trajectories_per_block` and `max_registers` describe a CUDA launch and
  have no effect.

## Derivatives

Rodas5P needs the Jacobian of the right-hand side, and the sensitivities
need its directional derivatives. `MODAX_CPU_DERIVATIVES` chooses where the
CPU target gets them:

| Value | Derivatives |
|---|---|
| `auto` (default) | Enzyme where it can run, else finite differences with one warning |
| `enzyme` | Enzyme, and an import error where it cannot run |
| `differences` | finite differences |

**Enzyme** gives the derivatives a GPU solve has, exact to rounding. It
needs numba 0.61 with llvmlite 0.44, `numba-enzyme-cuda`, and LLVM 15's
`opt`, `llvm-link` and `llvm-extract` with the Enzyme plugin. The
`numba-enzyme-cuda` wheel carries those tools on Linux. On macOS
`cpu_harness/build_enzyme_toolchain.sh` builds them, and
`MODAX_ENZYME_TOOLS` names their directory.

```bash
pip install modax-solvers "numba==0.61.2" "llvmlite==0.44.0" "numpy<2.3"
python -c "from modax import _enzyme_cpu; print(_enzyme_cpu.unavailable())"  # None when Enzyme can run
```

**Finite differences** need nothing more. They are accurate to about
$10^{-8}$ of a quantity's scale on smooth functions. A difference cannot see
past a switch on the state the way a derivative does, so a right-hand side
with such switches gets correct values and wrong sensitivities. A callback
that Enzyme differentiates may hold `cuda.local.array` scratch of constant
size, and may not allocate with `np.zeros`.

## Device code of your own

A package that compiles device functions beside modax's kernels takes the
names it writes them in from `modax.device`. They are numba-cuda-mlir's on
the CUDA target and plain-numba stand-ins on the CPU target, so one source
serves both:

```python
from modax.device import consteval, cuda, real_type, types

@cuda.jit(device=True)
def helper(y, out):
    scratch = cuda.local.array(8, types.float64)
    ...
```

`modax.device.real_type()` is the numba type of a real in the precision in
force, and `modax.device.available()` says whether a solve can run here.
On the CPU target `cuda.jit` unrolls `consteval` when it decorates the
function, with a copy of numba-cuda-mlir's own pass, so the values a
`consteval` expression reads must exist by then.

## Debugging

A kernel runs inside a parallel loop, where an exception or an
out-of-bounds index is silent. `MODAX_SERIAL=1 NUMBA_BOUNDSCHECK=1` runs the
trajectories in one thread with bounds checking. `MODAX_POISON=1` starts
every local array as NaN, which shows a read of memory nothing has written.
