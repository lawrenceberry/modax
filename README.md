<p align="center">
  <img alt="modax logo" src="docs/assets/modax.svg" width="480">
</p>

<h1 align="center">modax</h1>

<!--
The coverage badge reads a gist that the `tests` workflow rewrites on every
push to main; the id below is the repository variable COVERAGE_GIST_ID.
These badges sit above the `overview` snippet marker, so the documentation
site does not repeat them.
-->
<p align="center">
  <a href="https://github.com/lawrenceberry/modax/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/lawrenceberry/modax/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/lawrenceberry/modax/actions/workflows/tests.yml"><img alt="coverage" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fgist.githubusercontent.com%2Flawrenceberry%2Fb451e14a9620fabb0d49c345f13b5414%2Fraw%2Fmodax-coverage.json"></a>
  <a href="https://github.com/lawrenceberry/modax/actions/workflows/lint.yml"><img alt="lint" src="https://github.com/lawrenceberry/modax/actions/workflows/lint.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/lawrenceberry/modax/actions/workflows/types.yml"><img alt="types" src="https://github.com/lawrenceberry/modax/actions/workflows/types.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/modax-solvers/"><img alt="PyPI" src="https://img.shields.io/pypi/v/modax-solvers"></a>
  <a href="https://pypi.org/project/modax-solvers/"><img alt="Downloads" src="https://img.shields.io/pypi/dm/modax-solvers"></a>
  <a href="https://pypi.org/project/modax-solvers/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/modax-solvers"></a>
  <a href="https://docs.jax.dev/"><img alt="JAX" src="https://img.shields.io/badge/JAX-compatible-3f51b5"></a>
  <a href="https://arxiv.org/abs/2609.35661"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2609.35661-b31b1b.svg"></a>
  <a href="https://www.conventionalcommits.org/en/v1.0.0/"><img alt="Conventional Commits" src="https://img.shields.io/badge/Conventional%20Commits-1.0.0-%23FE5196?logo=conventionalcommits&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="https://lawrenceberry.github.io/modax/">Documentation</a> •
  <a href="https://arxiv.org/abs/2609.35661">Paper</a> •
  <a href="#citation">Citation</a>
</p>

<!-- start:overview -->

`modax` is a library of GPU-accelerated ODE solvers optimised for solving **massive ensembles** (1k-100k) of low-dimensional (<200D) ODE trajectories, built on JAX and Numba-CUDA-MLIR. Applications include: Bayesian parameter estimation, uncertainty quantification and the integration of physically uncoupled systems.

Every solver is compiled as a **custom CUDA kernel** using Numba-CUDA-MLIR. Each ODE trajectory is solved within its own CUDA thread and results are exposed to JAX as an XLA FFI custom call. Calls to `modax` therefore behave as ordinary JAX primitives. They are `jit`-traceable, auto-differentiable and a `vmap` over a single solve lowers to one native ensemble launch.

<!-- end:overview -->

The [documentation](https://lawrenceberry.github.io/modax/) covers the solver
API and explains how to use the library. The [paper](https://arxiv.org/abs/2609.35661) details the technical implementation, example applications and performance benchmarks against other GPU-accelerated ODE libraries in Julia and Python.

## Installation

<!-- start:install -->

```bash
pip install "modax-solvers[cuda13]"   # or [cuda12]; Python 3.10 needs cuda12
```

There is no system library to install first: every dependency ships wheels,
the AMD ordering included. A solve runs on an NVIDIA GPU, or without one on
the CPU, one trajectory per core (see "Running on the CPU" in the
documentation). The Enzyme-derived
Jacobians come from
[numba-enzyme-cuda](https://pypi.org/project/numba-enzyme-cuda/), the
CUDA-enabled fork of numba-enzyme, which carries its own LLVM 15 and Enzyme
binaries and provides the `numba_enzyme` import package, so upstream
`numba-enzyme` must not be installed alongside it. See
[wheels/README.md](https://github.com/lawrenceberry/modax/blob/main/wheels/README.md) for what is in the wheel and why.

Any GPU of compute capability 7.0 or later runs it. On Blackwell (10.0 and
up) the kernels and their Enzyme derivatives are compiled for `sm_90`, the
newest target whose LLVM dialect Enzyme's LLVM 15 toolchain reads, and linked
for the GPU itself; `NUMBA_ENZYME_CUDA_CC` overrides that target.

<!-- end:install -->

## Quickstart

<!-- start:quickstart -->

This example demonstrates a stiff decay chain A → B → C, solved for 1000 rate constants at once, with
a declared sparsity pattern (i.e. which inputs affect which outputs):

```python
import jax.numpy as jnp
import modax
import numpy as np


def ode_fn(y, t, p):  # tuples of scalars in and out
    return -p[0] * y[0], p[0] * y[0] - p[1] * y[1], p[1] * y[1]


sparsity = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]], dtype=bool)
params = jnp.stack([jnp.logspace(0, 4, 1000), jnp.ones(1000)], axis=1)
y0 = jnp.array([1.0, 0.0, 0.0])
t_span = jnp.linspace(0.0, 10.0, 11)

# Rodas5P, the default method, suits a stiff system
y = modax.solve(ode_fn, y0, t_span, params, sparsity=sparsity)  # (1000, 11, 3)
```

<!-- end:quickstart -->

## Development

<!-- start:development -->

The repository uses [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/lawrenceberry/modax.git && cd modax
uv sync                 # CPU
uv sync --extra cuda13  # or --extra cuda12, for GPU

uv run pytest tests     # most tests skip themselves without a GPU
uv run ruff format && uv run ruff check --fix
uv run ty check
uv run pre-commit install   # the checks above, and a commit-message check
```

Without the CUDA packages the kernels compile for the CPU with plain numba
(`modax/_target.py`). macOS gets that from `uv sync`, since neither package
has a macOS build. On Linux they are dependencies, and `numba-enzyme-cuda`
needs glibc 2.38; to leave numba-CUDA out (a machine without a usable GPU,
or an older glibc):

```bash
uv sync --no-install-package numba-cuda-mlir
```

Where the whole CUDA stack is installed, `MODAX_TARGET=cpu` selects the CPU
target.

The CPU target differentiates with Enzyme where it can, as CUDA does
(`modax/_enzyme_cpu.py`), and with finite differences otherwise.
`MODAX_CPU_DERIVATIVES` chooses: `auto` (the default; Enzyme if available,
else differences with one warning), `enzyme` (fail without it) or
`differences`. Enzyme on the CPU needs:

- numba 0.61 and llvmlite 0.44, which numba-enzyme's lowering is written
  for (`uv.lock` has them; an environment with a newer numba gets finite
  differences);
- `numba-enzyme-cuda`;
- LLVM 15's `opt`, `llvm-link` and `llvm-extract` with the Enzyme plugin.
  On Linux the `numba-enzyme-cuda` wheel brings them. On macOS
  `cpu_harness/build_enzyme_toolchain.sh` builds them and an environment
  with the pins, and `MODAX_ENZYME_TOOLS` points modax at them (see
  `cpu_harness/README.md`).

Finite differences are good to about 1e-8 of a quantity's scale on smooth
functions, but they cannot see past a switch on the state the way a
derivative does. For DISCO-EB they give the right values and wrong
derivatives, so use Enzyme there. Enzyme's derivatives are exact to
rounding, and on stiff problems with sensitivities a solve is several times
faster with them.

The CPU target runs a trajectory per core and keeps no kernel cache. In
single precision its Enzyme sweeps still differentiate in double, and
finite differences are refused. A package that compiles device code of its
own takes `cuda`, `types` and `consteval` from `modax.device`, which are
numba-cuda-mlir's on a GPU and plain-numba stand-ins on the CPU, and
`modax.target` says which. `cpu_harness/` has Sam Hewson's launcher for an
unedited DISCO-EB 2.5 and DISCO-CMB 0.2, a build of the Enzyme toolchain
for an Apple Silicon Mac, and his measurements against a GPU.

AMD GPUs run the same kernels through `numba.hip`, the Numba backend of
ROCm's [hip-python](https://github.com/ROCm/hip-python) (the `hip` target):

```bash
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1100]==10.0.*"
pip install "modax-solvers[amd]"
MODAX_TARGET=hip python my_solve.py
```

The ROCm release must match `numba-hip`'s bindings. The target is double
precision only, differentiates with Enzyme as the others do
(`modax/_enzyme_hip.py`), and launches through the host. No AMD device has
run it yet: ROCm's compiler builds its kernels, and nothing has executed
them (`docs/usage/amd.md`).

The documentation (Sphinx with MyST and autodoc) builds in an environment of
its own, the package's CPU install plus the docs group:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-docs
uv sync --no-default-groups --group docs
uv run --no-sync sphinx-autobuild docs docs/_build/html   # live preview
uv run --no-sync sphinx-build -W docs docs/_build/html    # what CI runs
```

<!-- end:development -->

## Citation

<!-- start:citation -->

If you use modax in your research, please cite the
[arXiv article](https://arxiv.org/abs/2609.35661):

```bibtex
@misc{berry2026acceleratingmassiveensemblesordinary,
      title={Accelerating massive ensembles of ordinary differential equations}, 
      author={Lawrence Berry and Will Handley and Oliver Hahn and Nils Schöneberg},
      year={2026},
      eprint={2609.35661},
      archivePrefix={arXiv},
      primaryClass={astro-ph.IM},
      url={https://arxiv.org/abs/2609.35661}, 
}
```

The authors of modax thank the open-source developers of JAX, Numba-CUDA-MLIR,
diffrax, torchdiffeq and DiffEqGPU.jl, whose work provided both a foundational
reference and points of comparison for this new library.

<!-- end:citation -->

## License

<!-- start:license -->

modax is released under the
[MIT License](https://github.com/lawrenceberry/modax/blob/main/LICENSE).

<!-- end:license -->
