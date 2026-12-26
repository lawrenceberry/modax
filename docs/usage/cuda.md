# Running on NVIDIA GPUs

modax compiles each solve into one CUDA kernel with
[numba-cuda-mlir](https://github.com/NVIDIA/numba-cuda-mlir) and runs one
trajectory per GPU thread. JAX launches the kernel directly, so the arrays stay
on the GPU.

## Installing

```bash
pip install "modax-solvers[cuda13]"   # or [cuda12]; Python 3.10 needs cuda12
```

You need an NVIDIA driver and a GPU of compute capability 6.0 or later. The
wheels bring the rest of the CUDA stack, Enzyme included. Do not install
upstream `numba-enzyme` beside `numba-enzyme-cuda`, since both provide the
`numba_enzyme` module.

## Choosing the target

modax picks CUDA at import when `numba-cuda-mlir` and `numba-enzyme-cuda` are
installed, unless it finds a working [AMD](amd.md) stack and no NVIDIA driver.
It does not check for a GPU, so a machine without one needs
[`MODAX_TARGET=cpu`](cpu.md). To require CUDA, and get an error when a package is
missing:

```bash
MODAX_TARGET=cuda python my_solve.py
```

`modax.target` is then `"cuda"`.

## Launch options

`modax.solve` takes three options that affect only the launch and compilation:

- `trajectories_per_block` sets the threads per CUDA block. The default is 32,
  one warp.
- `max_registers` caps the registers per thread. A lower cap can fit more
  trajectories on the GPU at once but may spill to slower memory.
- `cache=True` keeps the compiled kernel on disk, so later processes load it
  instead of compiling. `NUMBA_CACHE_DIR` sets the directory.

[Single precision](running.md#precision) also speeds up most consumer GPUs, which
have far fewer FP64 cores than FP32 ones.

## Pascal and Volta

CUDA 13 dropped the architectures before Turing, and its linker accepts
`sm_75` and later. A GPU of compute capability 6.x (P100, GTX 10 series) or
7.0 (V100) needs the CUDA 12 stack, which modax installs on Python 3.10:

```bash
uv venv --python 3.10
uv pip install "modax-solvers[cuda12]"
```

On Python 3.11 and later the dependencies bring CUDA 13, whichever extra you
name. Keep CUDA 13 packages out of the environment: beside CUDA 12's linker,
`cuda.bindings` loads the newer one, which refuses these GPUs.

PTX has no `nanosleep` below compute capability 7.0. In a launch of several
[blocks](sparse.md#composing-solves), a reader that waits for its upstream sleeps 500 ns
between two reads of the upstream's progress. On Pascal it reads again at
once. The results are the same.

## Blackwell

On compute capability 10.0 and later, modax compiles for `sm_90`, the newest
target Enzyme's LLVM 15 tools can read, and links for the GPU itself.
`NUMBA_ENZYME_CUDA_CC` overrides the target.
