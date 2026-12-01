# Running on AMD GPUs

modax compiles its kernels for AMD GPUs through
[`numba.hip`](https://rocm.github.io/hip-python/user_guide/4_numba_hip.html),
the Numba backend of ROCm's hip-python. The target is called `hip`.

:::{warning}
No AMD device has run this target yet. ROCm's compiler takes every kernel of
the test suite through typing, lowering, linking and code generation for
`gfx1100`, and that is the extent of the checks. Expect the first runs on
hardware to find faults.
:::

## Installing

The target needs three things beside modax.

1. **ROCm.** A system installation, or AMD's wheels in the environment:

   ```bash
   pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1100]==10.0.*"
   ```

   Replace `gfx1100` with the device's architecture. `rocm-bootstrap-detect`
   from the `rocm-bootstrap` package prints it.

2. **`numba-hip`**, from PyPI. Its bindings follow a ROCm release, so the
   two must match: `rocm-bindings-compiler` 10.0 reads the bitcode of ROCm
   10.0 and refuses that of 10.2.

   ```bash
   pip install "modax-solvers[amd]"
   ```

   This is the package built from the
   [hip-python](https://github.com/ROCm/hip-python) monorepo. The archived
   `ROCm/numba-hip` repository is not used.

3. **numba 0.61 and llvmlite 0.44**, which the `amd` extra pins. Enzyme's
   LLVM 15 tools read the IR these versions write. The tools come with the
   `numba-enzyme-cuda` wheel on Linux.

## Choosing the target

| | Target |
|---|---|
| `MODAX_TARGET=hip` (or `amd`) | HIP, and an import error where `numba.hip` does not import |
| `numba.hip` imports and NVIDIA's driver library does not load | HIP |
| the CUDA stack installed, otherwise | CUDA |
| neither | CPU |

`modax.target` is then `"hip"`. `modax.solve`, blocks, `jax.jvp`,
`jax.jacfwd`, `jax.grad` and `jax.vmap` keep their meaning.

```bash
MODAX_TARGET=hip python my_solve.py
```

## How it differs from CUDA

- **The launch copies through the host.** A solve reaches the kernel through
  `jax.pure_callback`, as on the CPU target. The launch copies the inputs to
  the device with `hip.to_device` and copies the outputs back. JAX itself
  may run on the CPU or on a ROCm build.
- **The blocks of a graph launch one after another.** On CUDA one launch
  holds every block and a reader waits for its upstream's nodes. Here each
  block gets its own launch after the blocks it reads, so a reader finds
  every node published.
- **A lane decides for itself.** `numba.hip` has no warp vote. `Auto` picks
  its method per lane and each lane leaves its loop when it is done, as on
  the CPU target.
- **Derivatives are Enzyme's, taken of the device's own code.** `numba.hip`
  lowers with llvmlite before ROCm's LLVM sees the IR. modax differentiates
  that IR with the LLVM 15 Enzyme tools, moves the result back to AMD's
  conventions and links it into the kernel as bitcode
  (`modax/_enzyme_hip.py`). The Jacobian takes one sweep per colour.
- **Double precision only.** `modax.set_precision("single")` raises.
- **No kernel cache and no register cap.** `cache=True` and `max_registers`
  have no effect.
- **A callback must be Python that `numba.hip` compiled.** Enzyme cannot
  differentiate a device function that links C++ or LLVM files of its own.

## Compiling without a device

`MODAX_HIP_ARCH` names an architecture where the machine has no AMD GPU.
`numba.hip` then compiles for it, and a launch can build its code object:

```python
import os
os.environ["MODAX_TARGET"] = "hip"
os.environ["MODAX_HIP_ARCH"] = "gfx1100"

from modax import _jax_numba_custom_call as launches

launches.HipLaunch.run = lambda self, args, outputs: print(
    len(self.code_object(args, outputs)), "bytes"
)
```

Every solve then compiles its kernel and returns zeros.
`tests/test_hip_target.py` uses this to build the kernels of several solves
on a machine with ROCm's compiler and no AMD GPU.
