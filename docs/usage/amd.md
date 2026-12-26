# Running on AMD GPUs

modax compiles its kernels for AMD GPUs through
[`numba.hip`](https://rocm.github.io/hip-python/user_guide/4_numba_hip.html),
the Numba backend of ROCm's hip-python.

:::{note}
The test suite passes on an MI300X (`gfx942`) with ROCm 10.0. For `gfx1100` it
has only been compiled. Other architectures are untested.
:::

## Installing

Install ROCm 10.0, either on the system or from AMD's wheels. Replace `gfx1100`
with your device's architecture, which `rocm-bootstrap-detect` from the
`rocm-bootstrap` package prints:

```bash
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1100]==10.0.*"
```

The ROCm release must match the bindings of `numba-hip`: those for 10.0 fail
with ROCm 10.2. Then install modax:

```bash
pip install "modax-solvers[hip]"
pip uninstall cuda-bindings
pip install --force-reinstall --no-deps hip-python-interop
```

NVIDIA's `cuda-bindings` and `hip-python-interop` install the same
`cuda.bindings` module, so an environment serves AMD or NVIDIA GPUs but not
both. With uv, run `uv sync --extra hip --no-install-package cuda-bindings`.

Until a release after 0.4.0, `numba-enzyme-cuda` must come from its
[`cpu-amd` branch](https://github.com/lawrenceberry/numba-enzyme/tree/cpu-amd).

## Choosing the target

modax picks AMD at import when `numba.hip` imports and NVIDIA's driver library
does not load. To ask for it:

```bash
MODAX_TARGET=hip python my_solve.py
```

`modax.target` is then `"hip"`.

## Differences from CUDA

`modax.solve`, blocks and JAX's transformations work as on CUDA, except that:

- Each launch copies its inputs and outputs through the host, so JAX may be a
  CPU or a ROCm build.
- Blocks launch one after another, each after the blocks it reads.
- `Auto` picks a method per trajectory, where CUDA picks one per warp.
- In single precision, Enzyme differentiates in double and rounds the result.
- Enzyme cannot differentiate a callback that links C++ or LLVM files.
- `cache` and `max_registers` have no effect.

## Compiling without a device

`MODAX_HIP_ARCH` names the architecture to compile for on a machine with ROCm's
compiler and no AMD GPU. Replace the launch to build each kernel's code object.
Every solve then returns zeros:

```python
import os
os.environ["MODAX_TARGET"] = "hip"
os.environ["MODAX_HIP_ARCH"] = "gfx1100"

from modax import _jax_numba_custom_call as launches

launches.HipLaunch.run = lambda self, args, outputs: print(
    len(self.code_object(args, outputs)), "bytes"
)
```
