# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Project Overview

GPU-accelerated ODE solvers for massive ensembles (1-100k) of low-dimensional
(<200D) trajectories, built on JAX and Numba-CUDA-MLIR. Each solver is a
hand-written CUDA kernel running one CUDA thread per trajectory, exposed to JAX as an
XLA FFI custom call. Applications: Bayesian parameter inference, uncertainty
quantification, and integrating physically uncoupled systems.

## Commands

```bash
# Install dependencies (uses uv)
uv sync                 # CPU
uv sync --extra cuda13  # or --extra cuda12, for GPU

# Run tests
uv run pytest

# Run tests with coverage, as CI does. `tests/` explicitly: a bare `pytest`
# also collects `reference/tests/`, the Julia/DiffEqGPU benchmarks.
uv run pytest tests --cov --cov-report=term-missing

# Run a specific test file / test
uv run pytest tests/test_solvers.py
uv run pytest tests/test_examples.py -v

# Format and lint
uv run ruff format
uv run ruff check --fix

# Type check (scoped to modax/ by [tool.ty.src] in pyproject.toml)
uv run ty check

# Install the pre-commit hooks once; they then run the three checks above on
# every commit, and conventional-pre-commit checks every commit message
# against Conventional Commits (`feat: ...`, `fix(scope): ...`, `perf: ...`).
# `--all-files` runs the file checks over the whole repository.
uv run pre-commit install
uv run pre-commit run --all-files

# Docs (Sphinx + MyST + autodoc, sphinx-book-theme). Build them in their OWN
# environment: the project with its CPU dependencies plus the docs group, and
# not the dev group. autodoc imports modax, which needs no GPU.
export UV_PROJECT_ENVIRONMENT=.venv-docs
uv sync --no-default-groups --group docs
uv run --no-sync sphinx-autobuild docs docs/_build/html  # live preview
uv run --no-sync sphinx-build -W docs docs/_build/html   # as CI builds it
```

## CI

Five workflows, all in `.github/workflows/`:

- **`lint.yml`** — `ruff format --check` and `ruff check`, on every push to
  `main` and every pull request. Its own workflow rather than a job in
  `tests.yml` because GitHub renders a status badge per *workflow*, and the
  README carries one for it. The ruff version is pinned in the workflow's
  `env` and again as the `rev` in `.pre-commit-config.yaml`; bump the two
  together, or a commit that passes locally can fail in CI over formatting
  alone.
- **`types.yml`** — `ty check`, same triggers, with a badge of its own. It
  installs the project without the dev group (`--no-default-groups`, about
  a quarter of the full environment) and runs ty from `uvx`, pinned in the
  workflow's `env` like ruff and kept in step with the pre-commit `rev`.
- **`tests.yml`** — the test suite under `pytest --cov`, same triggers. It
  runs on the runner named by the **repository variable `GPU_RUNNER`**:
  GitHub's GPU-enabled larger runners take a label chosen when the runner
  group is created, so there is nothing to hard-code. Unset, the job falls
  back to `ubuntu-latest`, where everything needing a driver skips itself and
  only the host-side remainder runs — green, but saying little. On a push to
  `main` it writes the coverage percentage to a gist for the README badge,
  which wants the variable `COVERAGE_GIST_ID` and a secret `GIST_TOKEN` with
  the `gist` scope; without them that step is skipped rather than failed, so a
  fork's pull request does not go red over a secret it cannot have. It is not
  gated on `GPU_RUNNER`, so read the number with the runner in mind: a
  fallback run skips everything needing a driver and the badge then reports
  the coverage of the host-side remainder, rising to the real figure on the
  first run with a device.
- **`docs.yml`** — the site, below.
- **`publish.yml`** — the PyPI release, by python-semantic-release
  (`[tool.semantic_release]` in `pyproject.toml`). Every push to `main` reads
  the Conventional Commits since the last `v*` tag; a `feat`, `fix`, `perf`
  or breaking change bumps `version`, updates `CHANGELOG.md` and the
  project's entry in `uv.lock`, commits as `chore(release): vX.Y.Z`, tags,
  builds and uploads by trusted publishing. Anything else releases nothing.
  So **do not bump `version` by hand**, and since the commit message decides
  the release, the `conventional-pre-commit` hook guards it. PyPI's trusted
  publisher is registered against this file's name and the `pypi`
  environment. The release job runs in `lawrenceberry/modax` only (`if:
  github.repository == ...`), so a push to a fork's `main` releases nothing.

`ty` is scoped to `modax/` by `[tool.ty.src]` in `pyproject.toml`, which is
what both CI and the pre-commit hook read (the hook is deliberately passed no
filenames — checking a file alone would report imports it cannot see). The
exclusion is not tidiness: `tests/`, `examples/` and `reference/` splat
`**kwargs` dicts into `solve`, which ty resolves against every keyword in turn,
and lean on blackjax and diffrax, neither of which ships type information.
Inside `modax/` the check is clean and the few suppressions are narrow and
in-line — CUDA intrinsics (`cuda.grid`, `cuda.threadIdx`) that numba only
materialises during lowering, and cvxopt's untyped `amd`.

Coverage counts `modax/` only and `[tool.coverage.report]` excludes
`cuda.jit` bodies: CPython never executes a line of device code, so counting it
as unreached would measure the compiler rather than the tests.

The site is `docs/` (configured by `docs/conf.py`, navigation in the
toctrees of `docs/index.md`), and `.github/workflows/docs.yml`
publishes it to GitHub Pages on every push to `main`. The long-form prose
lives in `docs/`; `README.md` is kept to an overview, installation and
development setup. What the two share is not duplicated: the pages pull the
README's `overview`, `install`, `quickstart`, `development`, `citation`
and `license` sections, `LICENSE`, `wheels/README.md` and the examples'
READMEs in with MyST's `include` directive, so the `<!-- start:name -->` /
`<!-- end:name -->` markers in those files are load-bearing. Docstrings are
rendered by autodoc with napoleon (Google style), so a cross-reference in
one is a Sphinx role, ``:py:obj:`modax._sparsity` ``; single backticks are
the default role, `py:obj`, so they render as code and link when they
resolve. Write pages in MyST: `$...$` math, `:::` fences for sphinx-design's
grids and dropdowns.

Most solver tests need a GPU and are skipped when `numba_cuda_mlir` is
unavailable, every test module guarding itself on `cuda.is_available()`.
`tests/test_examples.py` compiles the examples' device callbacks with
`cuda.compile_ptx`, which exercises the full numba typing and lowering pipeline
for a named compute capability -- but it initialises the CUDA driver on the way
and raises `CudaSupportError` where there is none, so `_compile_device` skips
without one. Very little of the suite therefore runs on a machine with no GPU.

## Architecture

### Solvers (`modax/`)

| Method   | Type                   | Use for           | File          |
|----------|------------------------|-------------------|---------------|
| Tsit5    | Explicit RK (order 5)  | Non-stiff systems | `_tsit5.py`   |
| Rodas5P  | Rosenbrock-W (order 5) | Stiff systems     | `_rodas5P.py` |

Both are private kernel builders; `modax.solve` is the only entry point.

Every kernel takes a **save hook**: a function `hook(y, t, p) -> tuple`,
shaped like `ode_fn`, whose values the kernel keeps at every save time, so the
solve returns `(history, quantities)` with quantities `(N, n_save, n_out)`
(`save_history=False` then keeps only the final state). There is no
`hook_size`: `quantity_count` types the hook for the tuple signature with
`compile_device` and reads the length of its return type. It lets derived
per-save quantities -- the source functions of a line-of-sight integral -- be
kept instead of the whole history.

The quantities differentiate and `vmap` like the history. Under both rules the
solvers return `(hist, quantities, stats)` (`RawOutput` in `_sensitivity.py`),
and `_solve._run` turns the user's hook into the kernel's
`hook(save_idx, y, t, p_row, acc)` with `quantity_hook` for the launch's spec,
which stores each save's values and then one Enzyme tangent per direction.
A directional launch's quantity tangents are its tangents along the
directions it was given, like the history's. There is no `sensitivity=` to
ask for a joint launch by hand: forward mode integrates a column per tangent
by itself (the directional mode, below). DISCO-EB held an `eps` column in a
leaf of its own until that mode replaced it. `tests/test_save_hook.py` pins all of it against the history.

Shared support modules:

- **`_numba_common.py`** — what the kernels share: the `cuda.jit` coercion
  for user callbacks, the per-call `SolveSettings`, the `PIDGains` and the
  step-controller device function (`make_step_controller`, which every kernel
  calls once per attempted step), the error weights and the shared kernel
  signature.
- **`_options.py`** — `KernelOptions`, the method and launch options of one
  solve, and the key of every kernel cache.
- **`_codegen.py`** — `compile_device_source`, the one place generated device
  source is exec'd and registered with `linecache`. Both emitters below use it.
- **`_jax_numba_custom_call.py`** — the XLA FFI shim. Compiles a launcher,
  registers it as an FFI target, and exposes `ffi_abi_call` so a numba kernel
  becomes a JAX primitive.
- **`_jax_common.py`** — the JAX-facing glue: ensemble shape normalisation
  into the `EnsembleInputs` a launch reads (`prepare_inputs`), the JAX launch
  itself (`ensemble_ffi_call`), and `make_custom_vmap_solver`, whose
  `custom_vmap` rule lowers an outer `jax.vmap` over a single solve into one
  native ensemble launch. There is no direct numba launch path: every solve,
  the benchmark scripts included, goes through `solve` and the XLA custom
  call.
- **`_sparsity.py`** — colours a sparsity pattern's column intersection graph
  and defines `CompressedJacobian`, the layout the Enzyme sweeps write into.
- **`_sparse_direct.py`** — orders a pattern with AMD, factorises it
  symbolically, and compiles a sparse LU and sparse triangular solves for it as
  `cuda.jit(device=True)` functions. The AMD ordering comes from `cvxopt`,
  which ships SuiteSparse's AMD in a wheel, so nothing here needs a system
  library; `ordering="natural"` skips the ordering entirely and those two are
  the whole of `ORDERINGS`. `scikit-sparse` supplied this until it was
  retired -- no wheels, and it compiles against SuiteSparse's headers -- and
  CHOLMOD's extra orderings went with it, having measured as AMD's own fill
  (`colamd`, `nesdis`, `best`) or worse (`metis`: 660 against 484 on the
  Einstein-Boltzmann-like pattern). `tests/test_sparse_direct.py` pins the fill
  AMD leaves against the values CHOLMOD gave.

Because the solvers go through `jax.ffi.ffi_call`, they are `jit`-traceable and
usable inside `lax.scan`/`vmap` — see `examples/bbn_estimation`, which calls one
from a BlackJAX nested-sampling likelihood.

### Solver API

```python
# Implicit, the default: df/dy and df/dt are derived from ode_fn
y = modax.solve(ode_fn, y0, t_span, params, rtol=..., atol=..., first_step=...)

# The method and its options are one object; everything else is the problem
# or the launch
y = modax.solve(ode_fn, y0, t_span, params, method=modax.Rodas5P(lu_precision="fp64"))
y = modax.solve(ode_fn, y0, t_span, params, method=modax.Tsit5(backend="local"))
```

`modax.solve` (`modax/_solve.py`) has an explicit signature and no `**kwargs`.
A method's numerics live on its object (`modax/_methods.py`): `Rodas5P`'s
`lu_precision`, `gains` and `ordering`, `Tsit5`'s `gains` and `backend`.
`solve` builds one `KernelOptions` (`modax/_options.py`: the method plus the
launch options, hashable, the key every kernel cache uses) and `_run`
launches it. The kernel follows from the system and the method alone, never
from the launch options (`_make_jax_launch`): a hierarchy or a split system
runs on the hierarchy kernel, a plain system on Rodas5P's or Tsit5's own,
and a plain `Auto` solve as a one-block hierarchy (`_one_block`). Every
kernel takes the same arguments (`SOLVER_ARGTYPES`), the save hook's rows
included, and every one has the save hook, `save_history`,
`trajectories_per_block`, `max_registers` and `cache`. Tsit5 ignores
`sparsity`. `modax.clear_caches()` drops every compiled kernel.

`y0` is `(n_vars,)` or `(N, n_vars)`; `params` is `(n_params,)` or
`(N, n_params)`; the result is `(N, n_save, n_vars)`. `return_stats=True` adds a
dict of per-trajectory step counters.

`first_step` reaches the kernel as a launch-time scalar, so it cannot be
derived on the host from `t_span` — that argument is traced. Omitting it (or
passing a non-positive value) hands the kernel a sentinel, and it starts from
1e-6 of its own integration window.

`trajectories_per_block` is one thread's worth of work each, defaulting to a
warp. Nothing on chip bounds it, since every per-trajectory buffer is
thread-local; `KernelOptions` holds the default and rejects a
non-positive count.

`sparsity` takes an `(n_vars, n_vars)` mask, a scipy sparse matrix, or an
`(nnz, 2)` index array. It compresses the Jacobian by colouring *and* selects a
compiled sparse direct linear solve; `ordering` picks its fill-reducing
permutation. See below.

### Sparsity, colouring, and the sparse direct solver

One kernel, one trajectory per CUDA thread: the state, the ten stage vectors,
`df/dt`, the step controller and the iteration matrix are all that thread's own
local memory. Nothing is shared and nothing synchronises inside a step.

**The Jacobian costs one sweep per colour, not one per column.** Forward-mode AD
returns `J v`, never `J`, so a column at a time costs `n_vars + 1` sweeps. But
two columns sharing no row are *structurally orthogonal* — their contributions
to `J v` cannot collide — so seeding both at once returns both intact. Colouring
the column intersection graph (`modax/_sparsity.py`, NetworkX greedy, best of
five strategies) finds the fewest such groups. DISCO-EB's 50-variable
Einstein-Boltzmann system takes **12 colours**: 13 sweeps where a column at a
time takes 51.

`CompressedJacobian` is the result and the layout: entry `(r, c)` lives at
`r * n_colours + colour[c]`, rows dense and columns compressed. With no pattern
every column gets its own colour, `n_colours == n_vars`, and this *is* the dense
row-major matrix — so the dense path is not a special case, just the
uninformative end of the same mechanism.

**The pattern must be a superset of the true nonzeros.** Colouring a superset
only costs sweeps; colouring a subset silently corrupts the entries where two
columns of a group do overlap after all. `_check_orthogonal` rejects a colouring
that violates this, because it is the one way the scheme can be quietly wrong.
It need *not* cover the factorisation's fill-in, which gets slots of its own.

**`sparsity` is the whole interface.** There is no `linear_solver` argument and
no protocol to satisfy: the kernel builds the solver from the pattern itself.
With none it is `dense_lu_solver` over the dense colour grid; with one it is
`modax/_sparse_direct.py`, which compiles a direct sparse LU and a pair of
sparse triangular solves for that exact structure — any pattern, no structure
assumed, which is the win a hand-written solver bought without the hand-written
solver. The two are the same `(factorize_local, solve_local)` shape, so the
kernel has no branch. Four host-side steps at kernel-build time:

1. **Order.** The symmetrised pattern goes to SuiteSparse's AMD, through
   cvxopt's wheel. AMD rather than COLAMD because COLAMD orders columns to
   bound fill under whatever row permutation *partial pivoting* chooses,
   and there is
   no pivoting here — the pattern is compiled in and cannot depend on the
   numbers. AMD's permutation is symmetric, so `I/(h*gamma)`'s diagonal stays on
   the diagonal and every pivot exists structurally. (CHOLMOD's `order="colamd"`
   runs AMD anyway on a symmetric analysis, so the two are not even distinct
   here.)
2. **Factorise symbolically.** Pattern-only Gaussian elimination gives the exact
   `L + U`, fill included. Exact, and value-independent: a sample factorisation
   would drop an entry wherever those particular numbers cancelled, and the
   buffer would then be short by one slot in a kernel with no way to say so.
3. **Lay out.** One CSR image of `L + U` — CSR because all three routines read it
   *by rows*: the up-looking factorisation, the forward substitution and the back
   substitution. `L` strictly left of the diagonal and `U` from it rightwards,
   sharing the buffer, since the factorisation is in place and a unit diagonal
   needs no storage. `nnz(L + U)` is the whole footprint.
4. **Compile.** Two `cuda.jit(device=True)` functions. Where the structure fits
   they are emitted as straight-line code with every slot a *literal*; above
   `MAX_UNROLLED_SUBSTITUTIONS` / `MAX_UNROLLED_UPDATES` they fall back to loops
   over index tables in constant memory. Either way the factorisation's inner
   merge — which slot of row `i` each update from row `k` lands in, the part a
   runtime sparse solver spends its time searching for — is resolved on the
   host.

The unrolling is where most of the speed is, and for a reason worth knowing:
table-driven, a sparse routine spends a broadcast load on the index of every
value before it can issue the load of the value itself, and that dependent pair
is only free when there are enough other trajectories in flight to cover it.
DISCO-EB's single-cosmology case is 128 trajectories — four warps on a 46-SM
device — and nothing covers it. Unrolling costs no registers either, since the
kernel indexes both the matrix and the right-hand side with loop variables of
its own and so neither can leave local memory whatever this does. Measured at
N128: **528 ms** table-driven, **419 ms** with the solves unrolled, **398 ms**
with the factorisation unrolled too, against **509 ms** for the hand-written
Schur solver. `tests/test_sparse_direct.py` runs the two emissions against each
other and requires them bit-identical.

No pivoting is sound here for the same reason the Jacobian may be approximate:
Rodas5P satisfies the Rosenbrock-**W** order conditions to second order, so an
inexact factorisation costs order (2, with 1 for the embedded estimator) and
step-size control rather than convergence, and a pivot that reaches zero
leaves an infinity, the error norm goes to NaN, the step is rejected, and the
smaller step puts a larger `1/(h*gamma)` on that very diagonal.

It also decouples colouring from storage, which a hand-written solver could not.
Such a solver owned its buffer, so it had to declare its own fill-in in the
pattern to have somewhere to put it, and paid colours for that — DISCO-EB's 12
rather than 11. Here the fill has slots of its own by construction, so the
pattern may be as tight as it really is; `CompressedJacobian.n_slots` is what
lets the buffer be larger than the slots any entry claims.

On DISCO-EB's 50-variable Einstein-Boltzmann Jacobian AMD returns a *perfect*
elimination order — zero fill, `nnz(L + U) == nnz(J) == 238`, one slot per
entry — and the order it finds is the hand-written Schur solver's: peel each
free-streaming hierarchy from its truncated end inwards, where every variable has
degree two, then eliminate the dense core last. It replaced that solver and is
22% faster than it. `docs/usage/sparse.md` carries the full
design argument — why AMD and not COLAMD, why no pivoting, why symbolic, why
CSR, why unrolled — and is what to read before touching any of it.

**A negative value in a constant index table is fatal, and silent.** An `int32`
read out of a `cuda.const` array promotes as though it were *unsigned* once it
enters arithmetic: with `t[i] == -1`, `t[i] + 4` evaluates to `2 ** 32 + 3`, so
an index built that way addresses nothing in particular and nothing complains.
It cost an afternoon here, where a destination offset was stored relative to a
source slot and came out negative for the first few rows; the factorisation was
wrong, every step was rejected, and the solve returned its initial state.
`_pack` now rejects a table with any negative entry, and every table the module
builds is an offset, so non-negativity is the natural form anyway. Casting with
`np.int64(...)` first is the other way out.

Forward sensitivities work with either solver: the joint iteration matrix is
block lower triangular with the same `M0` on every diagonal block, so only the
`n_vars` block is ever factorised, and the coupling between blocks is a forward
substitution the kernel does itself.

The colouring and the storage are separate questions, which is what lets the
pattern be declared as tightly as it really is. A solver owning its own buffer
had to declare its fill-in in the pattern to have somewhere to put it, and paid
colours for that — DISCO-EB's 12 rather than 11.

Things to know when touching this:

- **`ode_fn` is always the tuple form.** There is no `jac_fn` any more; the
  Jacobian and `df/dt` both come from Enzyme, and the tuple form is what Enzyme
  reads.
- **Loops over the state are fine since numba-enzyme runs `O3` before Enzyme.**
  As lowered by numba, a runtime index into the tuple (or into a thread-local
  array) carries a bounds check whose failure path is a `cmpxchg` Enzyme
  refuses ("cannot handle unknown instruction"), and numba's `range` loops have
  a data-dependent step SCEV cannot unroll. numba-enzyme's pre-Enzyme pipeline
  (`NUMBA_ENZYME_CUDA_PREPASSES`, default `default<O3>,function(sroa,instcombine)`)
  canonicalises and fully unrolls the loops, folds the checks and promotes the
  local arrays, so Enzyme sees the hand-unrolled callback. Before that pipeline
  existed callbacks had to index with constants only, which is why the
  reference systems are AST-generated; `test_enzyme_jacobian.py` now also
  checks a looped right-hand side. The return is still a tuple of `n_vars`
  scalars.
- **The seed table's zero row doubles as the null parameter direction**, so it
  is widened to `max(n_vars, n_params)`. It was `n_vars` once, and every `df/dt`
  silently read past the row whenever there were more parameters than states.
- **The sensitivity rows have their own `df/dt`**
  (`write_sensitivity_time_derivative`). Dropping it does not merely lose order:
  those rows of `dT` are thread-local and hold whatever was there before, so
  every step is rejected and the solve silently returns its initial state.
- `t_span` is `(n_save,)`, shared, or `(N, n_save)`, one grid per trajectory
  (its start, saves and end). The kernels always take it flat, `n_save` or
  `N * n_save` long, with an `int32` scalar `time_rows` (1 or `N`), and
  each reads its row at offset `(i if time_rows > 1 else 0) * n_save`. A
  shared grid then reaches the launch without a reshape, which cost 0.15 ms
  of eager dispatch per solve when it was 2-D. A batched `t_span` under
  `jax.vmap` becomes per-trajectory grids.
  `max_registers` caps the per-thread register count.

### Writing ODE callbacks

Callbacks are compiled with `numba_cuda_mlir`, which constrains them:

- Take and return **fixed-size tuples of scalars**, not arrays. The body may
  loop over them and over `cuda.local.array` scratch (see above); only the
  signature is fixed.
- Use `math`, not `numpy`/`jax.numpy`.
- **Device code cannot call a plain Python helper.** Either inline the shared
  work or pre-decorate the helper with `@cuda.jit(device=True)`.
- Closed-over arrays land in CUDA **constant memory** (64 KiB per module), and
  numba emits one copy *per reference site*. Pack related tables into a single
  array and bind it to a local before indexing — see `make_mode_ode` in
  `examples/mukhanov_sasaki/main.py`.

A callback that also has to run under `jax` — every example here has a Diffrax
baseline to compare against — is written **once** and built twice, by
`examples/dual_backend.py`: the body is a factory over the handful of names
the two backends spell differently (`math.exp`/`jnp.exp`, `max`/`jnp.maximum`,
…), and `build_rhs` returns it as `.device` (the tuple form), `.jax` (arrays)
and `.host` (the device arithmetic in plain Python, which is how
`tests/test_examples.py` compares the two without a GPU). What such a body
must avoid is an `if` on a value that varies, since a traced one cannot be
branched on at all: `maximum`/`minimum`, or a branchless
`a + (b - a) * (x > c)`, serve both. A helper it shares with the rest of the
module goes through `build_fn`, whose `.device` member is a
`cuda.jit(device=True)` function — Enzyme inlines straight through it.

### Derived Jacobians

Rodas5P takes no `jac_fn`. `_rodas5P.make_kernel` forward-differentiates `ode_fn`
with [numba-enzyme][ne], as it stands and with no adapter around it: a
callback of the documented shape already reaches Enzyme as a function of flat
scalars returning a struct, because numba-cuda-mlir flattens a tuple argument
into one scalar parameter per element and lowers a tuple return to a struct
returned by value. The kernel uses `jvp` — a directional derivative — because a
seed need not be a unit vector: a whole colour group goes in at once and the
sparsity pattern says which output component belongs to which column (see
"Sparsity, colouring, and custom linear solvers"). Seeding the time argument
instead of the state gives the whole `df/dt`, so
`n_colours + 1` sweeps supply both matrices the kernel needs — `n_vars + 1` when
there is no pattern to exploit. numba-enzyme also exposes `jacfwd`, which fills
the whole matrix; that would put `n_vars ** 2` doubles in per-thread local
memory, where one group at a time keeps the working set at `O(n_vars)` and folds
straight into the LU buffer.

**The seed rows are literals, several to a call.** The derivative links as LTO
IR and nvJitLink inlines it into the kernel before constant propagation, so a
seed the compiler can *see* folds: the zero components kill their tangent
arithmetic and a colour sweep collapses to its own group's columns. The same
seed read through a loop variable arrives in registers and cannot fold, and
that version of this kernel sat at the 168-register cap with a 13 KB spill
frame and cost 114 ms of DISCO-EB's 128 ms regression against a hand-written
Jacobian (see numba-enzyme's
`test_a_compile_time_jvp_direction_folds_and_is_faster`).
`_make_literal_seed_jacobian` therefore generates the writer with the colour
loop unrolled: one `jvp` call per `SEED_BATCH` colours, each seed row a
literal index into the constant-memory table, and one literal store per entry
the colour holds. Batching is what recovers the rest: the sweeps in one call
share one Enzyme entry, so once inlined the primal work they have in common --
for a right-hand side whose coefficients depend on `t` alone, all of it -- is
one computation for LLVM to CSE rather than one per sweep. Measured at N128:
665.9 ms with the loop, 594.7 ms with literal seeds, 508.8 ms with eight seeds
per call, against 552 ms for the hand-written Jacobian the sweeps replaced.

Enzyme's `opt` pipeline is `-passes=enzyme,adce,globaldce,instnamer`.
`instcombine` used to sit in it and had to come out: on a large kernel it
canonicalises a clamp into `llvm.smax.i64`, and the vendored LLVM's NVPTX path
emits a `.smax` token ptxas rejects. The input IR is clean; the intrinsic is
introduced by the pass. Small systems never hit it, so this only showed up at
DISCO-EB's 50 variables.

Forward mode is what makes a sweep worth a whole column: a sweep of a
scalar-output primal yields one Jacobian *entry*. Reverse mode reaches a whole
row per sweep by slicing the right-hand side into scalar components, which
dead-code elimination then shrinks — that was measured to win the solve below
roughly 16 state variables, but it needs `n_vars` primals and `n_vars` Enzyme
differentiations against forward's one apiece, with `O(n_vars ** 2)` generated
device source against `O(n_vars)`. A cold first solve at 96 state variables took
171 s that way against 49 s this way.

Things to know when touching this:

- The derivative's call shape **mirrors the primal's argument list**, each
  tuple argument supplied as a contiguous array. So the kernel passes the same
  `y[i]` and `p[i]` rows it already passes to `ode_fn`, and the call is five
  arguments at any `n_vars`; numba-enzyme's entry point loads the scalars out
  of those rows before handing them to Enzyme. There is no generated Python
  here at all, and no module either: the derivative is a signature and one
  `jvp` call inside `_rodas5P.make_kernel`.
- The column index runs over the primal's **flattened** arguments, which is why
  `df/dt` is free: `t` is the argument after the state. It is a run-time
  argument and the unit seed is built inside the derivative, so this is one
  Enzyme build at any `n_vars`, and nothing materialises a tangent vector.
- numba-enzyme keys its derivative cache on the primal's lowered IR and gives
  the primal internal linkage, so two ODEs that differ only in what they close
  over cannot share a derivative. Both are local changes to that package —
  check `wheels/README.md` before upgrading it.
- The derivative is linked as NVVM LTO IR, not PTX, so nvJitLink inlines it
  into the kernel. That is what keeps the per-column buffers in registers —
  linked as PTX they cost `2 * n_vars` doubles of local memory per thread, and
  the solve is 10-20% slower.
- An explicit signature is **required**, and not only because an array cannot
  say how long the tuple it stands for is. The callbacks are duck-typed on
  indexing, so the kernel's own calls specialise `ode_fn` for array arguments
  (see `make_cuda_local_vector_writer`); only the signature says the
  derivative wants the tuple form.
- The five-argument call inlines, so the kernel's PTX is byte-identical across
  processes and the CUDA JIT cache hits. Spelling the state out as one scalar
  per component instead makes the call a star call at `n_vars=48`, which
  numba-cuda-mlir will not inline, leaving a wrapper in the kernel named after
  an `id()` that changes every process — that cost 13.0 s a warm compile
  against 10.1 s here.

The dependency is `numba-enzyme-cuda`, the fork published under its own name
because upstream's PyPI release has no CUDA backend — see `wheels/README.md`,
which lists every local change made to numba-enzyme and how a new one is cut.

[ne]: https://github.com/Qruise-ai/numba-enzyme

`lu_precision` (`"fp32"`/`"fp64"`) selects the LU precision for implicit
solvers. Rodas5P is not a full W-method: with an inexact iteration matrix it
drops to order 2 (order 1 for the embedded estimator), with an additional error
that scales with the perturbation and that the step controller absorbs by
taking smaller steps. At the level of FP32 rounding that costs little, and the
`"fp32"` default halves the LU buffer's footprint.

### Forward sensitivities

Both solvers carry a `jax.custom_jvp` rule (`modax/_sensitivity.py`), so
`jax.jvp` and `jax.jacfwd` work with respect to `y0` and `params`. Reverse
mode (`grad`, `value_and_grad`, `vjp`, `jacrev`, `linearize`) rides on the
same launch: a column per moving input, transposed by JAX (2026-11-23,
below). Asking for a
derivative integrates one column along each tangent jointly with the
state,

```
d/dt [y, s] = [f(t, y, p), J_y s + J_p dp],    s(t0) = dy0
```

a system of `2 n_vars` components per direction whatever the parameter
count, so a `jvp` returns the value from the same solve (`jacfwd` with
`has_aux` does the same for a gradient). `t_span` is not differentiable
and raises. The docs' `usage/gradients.md` carries the contraction step by
step, the design argument and the proof that a stiff ODE has an equally
stiff sensitivity system; this is what to know before touching the code.

- **The rule sits outside `custom_vmap`, not inside.** `custom_vmap`'s own JVP
  path traces to a jaxpr, which instantiates every symbolic zero; the rule uses
  `symbolic_zeros=True` to see *which* arguments are being differentiated,
  which is what counts the moving columns below.
- **Forward mode is directional, and the seeds are native** (2026-11-18).
  A launch's parameter row is `(p, dp_0, ..., dp_{d-1})` and its `y0`
  `[y, dy0_0, ...]` (`SensitivitySpec(n_vars, n_params, n_dirs)`,
  `row_width`, `direction_offset`). The callbacks are handed the whole row
  unwrapped and read the `p` at its front; numba-enzyme reads a tuple
  argument by its declared width, so the derivatives built for `n_params`
  read the same. The sweep for column `b` seeds the parameters with the row
  window `p_row[direction_offset(b):][:n_params]`. `own_params` is the
  kernels' way back from the row width to `n_params`. This replaced a
  generated wrapper reading `p + sum_b eps_b dp_b` from a row `(p, eps,
  dp)` with unit seeds on the `eps` columns, which needed a mirrored
  hierarchy and a forced-inline wrapper and did the same arithmetic once
  inlined. The hierarchy's `seed` copies `dp_b` from `p_local` into `pbuf`,
  beside the upstream Hermite seeds, and every block carries every
  direction.
- **There is no column system any more** (2026-11-18). A column per
  differentiated input (`n_vars (1 + n_vars + D)` with everything moving)
  served reverse mode, `jit`-staged tangents and `jacfwd` with more
  directions than inputs. Reverse mode now launches unit directions
  (below); staged tangents go directional; and the last raises (below).
  `SensitivitySpec` describes directions only.
- **Reverse mode transposes the forward Jacobian** (2026-11-23, at the
  user's direction; it raised from 2026-11-18 until then). A directional
  launch takes the tangents as data, so JAX cannot transpose it, and
  reverse mode's tangents have no values to launch along. `_reverse_mode`
  spots `grad`, `vjp`, `jacrev` and `linearize` by their
  `partial_eval.JaxprTracer` tangents (through `BatchTracer`s), and
  `_transposable_tangent` then maps the directional solver over the unit
  direction of every moving input with `jax.vmap(..., out_axes=(None,
  0))`, the path `jacfwd` takes, so the primal stays unmapped and comes
  from the same launch. The tangent it returns is `einsum(S, dtheta)`,
  which JAX transposes into `S^T ybar`. The unit directions are shared by
  the ensemble, since a trajectory reads its own row only, so `grad` over
  `(N, k)` parameters costs `k` columns a thread with no outer `vmap`. The
  cost is `jacfwd`'s: no adjoint is solved. Under `jit` the tangents are
  `DynamicJaxprTracer`s for `jit(jvp(f))` and `grad(jit(f))` alike, so
  the second goes directional and fails at transposition with JAX's
  "Linearization failed" error; `jit(grad(f))` works. Second order through
  the solve fails in either mode, the launch having no derivative rule.
- **`jacfwd` adds columns** (`_jax_common.make_directional_solver`).
  `jacfwd` maps the tangents with the primals fixed and demands an unmapped
  primal output. The solver's vmap rule folds the mapped axis into the
  direction axis and launches the kernel built for that many directions
  (one kernel per count), so a trajectory and all its directions share one
  thread. Mapped primals are other trajectories and flatten into the
  ensemble. Measured on DISCO-EB's 55-state hierarchy, five parameters
  moving six of nine inputs (RTX 4070 SUPER), against the column system:
  128 trajectories 1.79 s against 3.57 s (nine columns) and 1.99 s (six);
  16,384 trajectories 3.58 s against 6.97 s and 3.72 s.
- **`max_directions_per_thread` spreads directions over replicas**
  (2026-11-18, replacing `Derivatives`, whose per-launch method, error
  weights and register cap were dropped at the user's direction: a
  differentiated launch now uses the solve's own). With an integer `k`,
  `_along` splits the directions into `ceil(total / k)` groups of one
  width, pads the last with zero directions, and `_replicated` runs each
  group beside a copy of its trajectory in one launch (`run_for(n_dirs,
  copies)` repeats 2-D error weights). `k = 1` is a thread per
  (trajectory, direction): DISCO-EB's 128-trajectory derivative in 0.38 s
  against 1.79 s as columns, since an idle device absorbs the copies, and
  16,384 trajectories in 4.49 s against 3.58 s, since they repeat the
  primal.
- **More directions than moving inputs raise.** The rule counts a
  trajectory's moving inputs (`n_vars` for a live `y0`, plus the widths of
  the live leaves) and hands the count to `make_directional_solver`, whose
  vmap rule raises a ValueError when the folded directions exceed it.
  `jacfwd` over an ensemble's `(N, k)` parameters is the case: every
  trajectory would get `N k` directions, nearly all zero for it. The
  message points to `jax.vmap(jax.jacfwd(f))`, which gives each thread `k`.
- **`params` is a pytree.** `modax/_params.py` concatenates the leaves
  into the kernel's row, and the rule takes them as separate arguments,
  `(y0, t_span, *leaves)`, so a leaf whose tangent is a `SymbolicZero`
  counts no moving column and gets a zero direction.
- **Everything is a directional derivative, never a Jacobian.** `J_y s_b +
  J_p dp_b` is `jvp` of `ode_fn` seeded with `(s_b, 0, dp_b)`: one sweep per
  column at any `n_vars`, where unit columns would cost `n_vars + 1`. The joint Jacobian's
  coupling block applied to a vector, and the sensitivity rows' `dF/dt`, are
  `jvp(jvp(ode_fn))` (forward over forward) with the second direction set to the
  state increment or to the time direction. Composing makes the derivative of
  the whole tangent map, so the call carries a fourth direction for the inner
  one's own variation; the solver passes zero for it, which leaves the plain
  bilinear form. Both the tuple-shaped `jvp` and its composability are
  modax-driven additions to the numba-enzyme fork, where every endpoint now
  composes over a `jvp`; see `wheels/README.md`.
- **The zero directions are windows into one constant-memory table**,
  `seed_table`, `max(n_vars, n_params)` zeros. A per-thread buffer could not
  promote to registers. The Jacobian's colour seeds have a table of their own
  (`CompressedJacobian.seed_table`).
- **Rodas5P factorises the state block only.** The joint iteration matrix is
  block lower triangular with the same `M0 = I/(h*gamma) - J_y` on every
  diagonal block, so `block_solve` is a forward substitution against one
  factorisation: state row first, then each sensitivity row with its right-hand
  side corrected by `L_k k_y`. The LU is `n_vars`-sized, not `n_aug`-sized.
  Do not be tempted back to the block-diagonal approximation: the method stays
  convergent under it, since the W conditions hold to second order, but the
  error constant does not survive — 201x the steps on a bilinear right-hand
  side, measured, and
  `test_joint_solve_costs_about_what_the_plain_solve_costs` is the guard.
- **The batch no longer has to be re-sized for a joint solve.** The stage
  vectors that hold the augmented state are thread-local, so only the
  `n_sens` costs local memory rather than the block's trajectory count.
- **Step control includes the sensitivities by default.** `sens_error_control`
  flips it. With it off, the sensitivity components get zero error weight and
  `n_error` keeps the norm dividing by `n_vars`, so the joint solve takes the
  plain solve's steps and returns its value — Tsit5 bit for bit, Rodas5P to
  round-off.
- **The writers are where the augmentation lives**, not a generated augmented
  callback: the kernels are parameterised on a `SensitivitySpec` and otherwise
  integrate the larger system unchanged. Both writers now own a whole trajectory
  per thread, so each writes its own local arrays with no barrier inside a
  device function its callers invoke under a divergent `if running`.

### Hierarchies of one-way-coupled blocks (`modax/_hierarchy.py`, `Hierarchy.from_sparsity`)

- `Block(rhs, n, reads=(...), outputs=..., n_outputs=..., sparsity=...)` and
  `Hierarchy(root, layout=None)` (exported from `modax`) describe a DAG of
  blocks: a block's `rhs(y, t, p[, q])` takes the quantities the blocks it
  reads publish (`q`, block after block), and publishes through `outputs(y,
  t, p[, q])` (its states when `None`). `solve(Hierarchy(root), ...)` takes
  the blocks' states upstream first (or in `layout`'s order).
  `modax.solve(Hierarchy.from_sparsity(ode_fn, n, pattern, max_driver), ...)`
  (`modax/_split.py`) finds a two-block hierarchy from a single `ode_fn`: the strongly connected
  components of the pattern, in topological order, that read only
  components already taken, within `max_driver` states, publish their
  states (the *driver*);
  the rest reads them. The driver is closed under dependence (a row that only
  integrates driver states joins it). `from_sparsity` compiles nothing,
  so its `driver` and `main` show the split before any solve. Both generated right-hand sides come
  from the user's `ode_fn`: zeros for the other block's states (dead code
  after inlining) or the quintic read from the parameter row
  (`reads_from_params=True`, which spares the main block a wrapper and the
  cold build a copy of the 55-state IR).
- **The kernel is generated source** (`_emit_kernel`): per block its
  buffers, its node ring (`NODES`, `NODES_SENS` with directions), and an
  *advance* loop emitted recursively -- a block advances until its dense
  output reaches what its reader needs, stepping its own upstream first.
  Every block but the sink keeps nodes (state, rate, `y'' = J y' + df/dt`,
  the same for its sensitivity rows, and for its published quantities their
  values and first two derivatives); a reader's step is clamped to the last
  node of every block it reads; the quintic Hermite over the reader's step
  is built from the dense outputs at the step's ends and written into the
  thread's local parameter row (`hermite_slot`), where the reader's generated
  `rhs_b` evaluates it. The per-block device functions (`_block_functions`)
  are the step, the joint writer, the Jacobian writer with coupling
  directions, the second derivatives, and the quantity sweeps.
- **Inherited error.** A reader's estimate takes the upstream's dense output
  as exact, so the upstream's error reaches it unmeasured. The reader's
  Jacobian sweep carries one more direction per upstream, the upstream's
  (signed) error estimate over the piece the step lies in, seeded through
  the Hermite values (and through the quantity function: a published
  quantity's error is `D o[(eps_y, 0, eps_upstream)]`), which returns `b =
  df/dq . epsilon` for free; over the upstream step `H` that moves a slow row
  by `H b` and a self-damping row by `b / |J_rr|`, so `H |b| / (1 + H gamma
  |J_rr|)` against the row's tolerance is the inherited error. It goes into
  the *upstream's* step proposal (the largest since its last step counts like
  its own estimate), never into the reader's norm: the upstream's error is
  already made when the reader sees it, and a term that does not shrink with
  the reader's step only makes its controller cut steps without end (ten
  times the steps when tried). Passing `b` through the reader's own `M^-1`
  instead was a runaway once the step was clamped to a shrinking upstream
  step. On DISCO-EB at thermal weight 0.1 it costs 11 percent and takes P(k)
  from 5.5e-4 to 3.2e-4 of the weight-1 answer.
- The inherited error counts in the upstream's proposal and, capped at 1,
  in its controller history. Uncapped, ``SAFETY err^E1 ep1^E2`` stopped
  contracting on a rejection once ``ep1 > 1`` (PI gains), and three
  trajectories of a 128-cosmology CMB batch rejected the same recombination
  step 20 000 times at ``z ~ 1000``; the block's own error alone in the
  history contracted but cost DISCO-EB 20 percent (0.46 to 0.55 s).
- **Sensitivities.** A block carries the parameter directions and the
  initial-state directions of its own and its upstream states (`dirs`,
  `pos`); its parameter seed for a direction carries the Hermite
  coefficients of the upstream quantities' sensitivities (`hseed`), so one
  sweep returns `J_y S + J_p + df/dq S_q`. A published quantity's `S_q` and
  `S_q'` are first- and second-order sweeps of the quantity function at the
  node; `S_q''` would be a third-order sweep, which numba-enzyme does not
  compose (depth 3 miscounts the level arguments), so each piece's end
  curvatures of `S_q` come from the quintic through value and rate at the
  piece's start, midpoint and end (`_CURV_LEFT/_RIGHT`, `nQ2` right of a
  node and `nQ2l` left of it).
- **Warp vote.** Lanes advance an upstream block together (`cuda.any_sync`
  over the warp's `lane_mask`; every lane with room in its ring steps when
  any lane needs to). Without it each lane advanced when its own step ran
  out of dense output, the warp executed the upstream code at nearly every
  step, and the saving over a lockstep split vanished (0.75 s against 0.62 s
  for DISCO-EB's 128 x 128 batch). Every lane stays in every loop that votes
  until all are done, so the generated code guards per-lane work with `if`,
  never `continue`, around a nested vote.
- The eight Rosenbrock stages of a block are one loop that dispatches to
  literal-coefficient stage functions: numba's untyped inlining deep-copies
  the inlined right-hand side at every call site at every level of the call
  tree, and eight call sites per block cost a 50-state system ten minutes of
  `copy.deepcopy`; one site per block builds in under three. The generated
  right-hand sides, the sparse solver, the Jacobian writers and the steps are
  compiled on their own (`inline="never"`): DISCO-EB's 55-state kernel builds
  in 35-40 s.
- numba-cuda-mlir's LLVM 7 translation: an array element re-read inside the
  branch of a comparison on it (`if fabs(a[q, j]) > ...: x = a[q, j]`)
  comes out as bitcode libNVVM cannot parse ("Invalid record"); read it into
  a local first. A ternary over two arrays becomes a select of memrefs; use
  two loops.
- Write exponentials with a capped argument in an upstream block's
  providers: an `exp` that overflows to `inf` makes the sweep's derivative
  `inf/inf = NaN`, and a NaN error norm rejects the block's step forever.
- `tests/test_hierarchy.py` pins a three-block diamond with nonlinear
  published quantities (and its sensitivities) against the joint solve;
  `tests/test_split.py` the pattern split.

### Kernel cache (`modax/_kernel_cache.py`)

- `solve(..., cache=True)` keeps the compiled kernel on disk under numba's
  cache (`modax/__pycache__`, or `NUMBA_CACHE_DIR`). numba's own index key
  pickles the kernel's closure, and a pickled `MLIRDispatcher` carries a uuid
  drawn afresh in every process, so that key never matched twice.
  `content_digest` hashes what the code is built from instead -- bytecode,
  constants, closure cells, the globals a function reads, arrays,
  dispatchers' `py_func`s, numba-enzyme placeholders' primal attributes,
  package versions -- and `ContentKeyedCache` puts the digest in the key. A
  55-state DISCO-EB kernel then loads in about 5 s where the build takes
  150 s. numba-enzyme has a cache of its own (keyed on the lowered IR), but
  on a kernel-cache hit nothing is lowered at all.

### Kernel design

- One CUDA thread per trajectory; per-trajectory adaptive stepping, so lanes in
  a warp diverge and the block runs until its slowest trajectory finishes.
  Rodas5P needs no barrier at all: a finished thread simply returns.
- In-kernel LU factorisation, entirely in thread-local memory.
- Tsit5's is the same shape, with `backend="shared"` and `backend="local"`
  choosing where the state and its seven stage vectors live: per-block
  shared memory laid out `(n_vars, trajectories_per_block)`, or the thread's own `cuda.local`
  arrays. The integrator is one device function over nine 1-D vectors and the
  two kernels only allocate differently, so they are bit-identical
  (`tests/test_solvers.py` pins it). Both run a warp per block, and that is
  what a small ensemble's speed turns on: in 128-thread blocks a 1000-Lorenz
  solve sat on one SM at 6.9 ms, in 32-thread blocks it is 3.2 ms in either
  memory space, because at these sizes the local arrays are promoted to
  registers. Shared's shared-memory footprint caps the blocks an SM holds
  and loses by up to 14% at 100000 trajectories, so `"auto"` takes it only
  where the system fits (16 components) and the ensemble is at most 16384;
  measured on an RTX 4070 SUPER. The launch carries no scratch either way:
  it once held the vectors in transposed global scratch that XLA allocated,
  and that path went for simplicity. The shared kernel takes its column
  views one device function below the kernel, because numba-cuda-mlir
  mis-types a column slice of a statically shaped shared array in the kernel
  itself.

### Reference and benchmarks

- `reference/systems/python/` — test systems (Lorenz, VdP, Robertson,
  Brusselator, Bateman, Kaps, heat), each exposing `ode_fn` in
  numba-compatible tuple form plus `make_scenario` for ensembles. Nothing
  consumes a hand-written Jacobian any more, so the systems no longer carry
  one; `tests/test_enzyme_jacobian.py` checks the Enzyme-derived Jacobian
  against JAX's forward-mode AD of the same `ode_fn`.
  `_tuple_codegen.py` builds these callbacks for parameterised dimensions from
  one expression string per component, so every index is a literal.
- `reference/solvers/python/` — Diffrax, scipy, Julia (DiffEqGPU),
  torchdiffeq and gradsolve baselines. The torchdiffeq one solves the ensemble as a single
  `(n_vars, N)` tensor under one adaptive step, and applies the tuple-form
  callback to that batch directly, which works because the non-stiff systems
  are pure arithmetic. torch comes from PyTorch's CUDA 13 index so it shares
  the CUDA 13 packages the rest of the environment uses -- its PyPI wheels
  pull `nvidia-*-cu12` packages that unpack over the CUDA 13 ones -- and
  `cuda-toolkit[nvvm]` in the dev group keeps NVVM on the toolkit release
  torch pins, since a newer NVVM emits PTX the older nvJitLink refuses.
  The gradsolve one (`gradsolve_engines.py`) puts gradsolve's two NVIDIA Warp
  kernels behind the same signature, labelled `gradsolve tsit5` and
  `gradsolve rosenbrock23` in the plots: Tsit5, refused above 64 state
  variables on a GPU, and Rosenbrock23, order 2 and refused above 12. Both
  are timed through gradsolve's public `solve`, which returns the final state
  to the host, and the stiff one has no JAX bridge at all. They take a
  callback only through gradsolve's translation of its `jnp` form into a
  Warp function, which covers plain arithmetic and the elementwise
  transcendentals but not a `select` or a closed-over table.
  `make_value_and_grad` times gradsolve's record-and-replay gradient, with
  and without the record. gradsolve's hand-written CUDA kernel and its
  pure-JAX engines are deliberately left out. gradsolve needs Python 3.11, so
  on 3.10 the dev group leaves it out and the gradsolve cases fail to import.
- `benchmarks/` — scaling, dimensionality and divergence benchmarks behind the
  figures of the "Accelerating massive ensembles of ODEs" paper, plus a
  Jacobian-density sweep (`stiff_vdp_sparsity`) and a value-and-gradient
  sweep (`stiff_vdp_gradient`: modax under `vmap(jacfwd)` with `has_aux`,
  `jit_value_and_jacfwd`, Diffrax under `value_and_grad`). Each caches
  timings in `results.json` and writes a
  per-GPU CSV and plot. Two drivers: `_sweep.py` for one axis over an
  ensemble of identical trajectories, `_divergence.py` for the
  divergence knob. Every point is measured in a child process
  (`_worker.py`) capped at `CASE_TIMEOUT_SECONDS` (180 s), compilation
  included, because neither an XLA compile nor a CUDA sync can be
  interrupted from inside the process; an overrun is cached as a timeout and
  left off the plot. The Julia gradient case integrates `vdp_sens`, the ring
  with its hand-derived forward sensitivities, since DiffEqGPU differentiates
  neither ensemble backend.
- `examples/` — worked problems, each with its own README.
