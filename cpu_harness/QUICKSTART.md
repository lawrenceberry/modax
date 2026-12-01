# Quick start: DISCO-EB 2.5 and DISCO-CMB 0.2 on the CPU

> **Written by Sam Hewson for branch `cpu-target-0.7` of `sh2099/modax`.**
> modax's `cpu` branch merges it, and everything below runs there with
> `MODAX_07` pointing at a checkout of that branch (or with the checkout
> named `modax-0.7`). The Linux recipe at the end has been run on it: the
> results are at the top of `README.md`. DISCO-EB and DISCO-CMB also have
> `cpu` branches of their own, which read `modax.device` and need neither
> the launcher nor the `numba_cuda_mlir` stand-in.

modax 0.7.0 with a CPU target (branch `cpu-target-0.7` of this fork) runs
DISCO-EB v2.5.0 and DISCO-CMB v0.2.1 without a GPU. Neither is edited.

For an Apple Silicon Mac. Needs `git`, `uv`, `cmake` and the Xcode
command-line tools; about 1 GB of disk once built (4.5 GB during the build)
and about ten minutes. Linux has not been run on this branch yet (see the
end).

## Set up

Everything goes side by side in one directory, which is where the launcher
looks by default.

```bash
mkdir disco-cpu && cd disco-cpu

git clone -b cpu-target-0.7 https://github.com/sh2099/modax.git modax-0.7
git clone -b v2.5.0 https://github.com/cosmo-sims/DISCO-EB.git DISCO-EB-2.5
git clone -b v0.2.1 https://github.com/cosmo-sims/DISCO-CMB.git DISCO-CMB-0.2

# LLVM 15 tools, the Enzyme plugin and a Python environment, into ./enzyme-toolchain
modax-0.7/cpu_harness/build_enzyme_toolchain.sh
```

## Run

```bash
export PYTHONDONTWRITEBYTECODE=1     # keeps the checkouts clean

modax-0.7/cpu_harness/disco --modax 0.7 modax-0.7/cpu_harness/examples/pk_2.5.py
modax-0.7/cpu_harness/disco --modax 0.7 modax-0.7/cpu_harness/examples/cmb_0.2.py
```

`disco` takes what `python` takes: a script, `-m module` or `-c code`. Your
own scripts need no change: the launcher supplies the `numba_cuda_mlir` name
DISCO-EB imports before the script starts. Its first line says what ran,
e.g. `disco: modax 0.7.0 (..., cpu, enzyme derivatives, numba 0.61.2),
discoeb source (0c10197), discocmb source (b04fcfa)`.

On an M4 Pro (14 cores):

- `pk_2.5.py`: P(k) at 32 modes takes 31 s on the first call, which compiles
  the kernel, and 0.013 s after; its derivative in two parameters 45 s and
  0.026 s. It prints P = 81116.3 Mpc^3 at the peak.
- `cmb_0.2.py`: 59 s in all, 52 s of it the grid, 5 s the first lensed
  spectra and 0.07 s those of a new cosmology; 6.7 GB of memory at its peak.
  It prints TT = 6385.931 muK^2 at l = 220.

Nothing compiled is kept between processes, so every run pays the first
call again.

The test suites:

```bash
(cd DISCO-EB-2.5  && ../modax-0.7/cpu_harness/disco --modax 0.7 -m pytest tests -p no:cacheprovider --benchmark-disable)
(cd DISCO-CMB-0.2 && ../modax-0.7/cpu_harness/disco --modax 0.7 -m pytest tests -p no:cacheprovider --benchmark-disable)
(cd modax-0.7 && MODAX_ENZYME_TOOLS=$PWD/../enzyme-toolchain ../enzyme-toolchain/venv/bin/python -m pytest tests -p no:cacheprovider)
```

Expected on an M4 Pro: DISCO-EB 132 passed, 1 skipped (4 min; its 14 slow
tests are deselected); DISCO-CMB 13 passed (5 min, 6 GB); modax 204 passed,
6 skipped, 1 failed (8 min). The failure is
`test_blocks.py::test_the_reader_reads_the_upstream_between_its_steps`, a
tolerance missed by 5 percent; `README.md` says why.

## Know before use

- **Derivative sweeps are in double.** DISCO-EB solves in single precision.
  The states, steps and error control are float32 here as on a GPU, but
  Enzyme's sweeps differentiate in double and round the result. In float32
  on the CPU one of DISCO-EB's derivatives is NaN and no perturbation step
  is accepted. `README.md` has the measurement on both devices.
- **The CPU and a GPU agree to the solver's tolerance, not to the last
  digit:** a median of 1e-6 and at most 2e-4 in P(k) and in the `C_l`.
- **CLASS version.** DISCO-CMB's lensing test needs classy 3.4 (its lock has
  3.4.2, which the toolchain script installs). Against classy 3.3.4 the
  lensing potential at l = 11 is 0.66 percent off and that test fails; the
  two CLASS versions differ by 0.56 percent there.
- **Batched derivatives** with error weights of shape `(N, n_vars)` given to
  a plain `modax.solve` under `jax.vmap(jax.jacfwd(f))` raise on 0.7.0, on a
  GPU too ([lawrenceberry/modax#2](https://github.com/lawrenceberry/modax/issues/2)).
  DISCO-EB 2.5.0's own `vmap(jacfwd(P(k)))` is right.
- **Other layouts:** `MODAX_07`, `DISCO_EB`, `DISCO_CMB`, `ENZYME_TOOLCHAIN`
  and `DISCO_PYTHON` override each location.
- **Earlier stacks:** DISCO-EB 2.1.0 runs on branch `cpu-target-0.5` and
  2.0.1 on `cpu-target-0.3`; each has its own `cpu_harness/QUICKSTART.md`.

## Linux (x86-64)

Not run on this branch. On `cpu-target-0.5` the recipe was: no toolchain to
build, because `numba-enzyme-cuda`'s Linux wheel carries the LLVM 15 tools
and the Enzyme plugin (it needs glibc 2.38: Ubuntu 24.04, not RHEL 9); an
environment with the pins of `build_enzyme_toolchain.sh` and
`uv pip install --no-deps numba-enzyme-cuda==0.3.1`; and
`DISCO_PYTHON` pointing at it. `--no-deps` keeps the CUDA packages out, so
modax takes the CPU target. The same should hold here.
