# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Project Overview

GPU-accelerated ODE solvers for massive ensembles (1-100k) of low-dimensional
(<200D) trajectories, built on JAX and Numba-CUDA-MLIR. Every solve runs one
generated CUDA kernel with one thread per trajectory, exposed to JAX as an
XLA FFI custom call. Applications: Bayesian parameter inference, uncertainty
quantification, and integrating physically uncoupled systems.

## Commands

```bash
# Install dependencies (uses uv)
uv sync                 # CPU
uv sync --extra cuda13  # or --extra cuda12, for GPU
uv sync --extra hip     # AMD GPUs (numba.hip; ROCm itself comes separately)

# Run tests
uv run pytest

# Run tests with coverage, as CI does. `tests/` explicitly: a bare `pytest`
# also collects `reference/tests/`, the Julia/DiffEqGPU benchmarks.
uv run pytest tests --cov --cov-report=term-missing

# Run a specific test file / test
uv run pytest tests/test_solvers.py
uv run pytest tests/test_examples.py -v

# The same suite on the CPU target (plain numba, no GPU needed)
MODAX_TARGET=cpu JAX_PLATFORMS=cpu uv run pytest tests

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

| Method   | Type                   | Use for                  | Constants     |
|----------|------------------------|--------------------------|---------------|
| Tsit5    | Explicit RK (order 5)  | Non-stiff systems        | `_tsit5.py`   |
| Rodas5P  | Rosenbrock-W (order 5) | Stiff systems            | `_rodas5P.py` |
| Auto     | Switches between them  | Stiff some of the time   | `_methods.py` |

One generated kernel (`_generated.py`) steps every method, and
`modax.solve` is the only entry point. `_rodas5P.py` also holds the dense
LU and the Jacobian writer.

Every solve takes a **save hook**: a function `hook(y, t, p) -> tuple`,
shaped like `ode_fn`, whose values the kernel keeps at every save time, so the
solve returns `(history, quantities)` with quantities `(N, n_save, n_out)`
(`save_history=False` then keeps only the final state). There is no
`hook_size`: `quantity_count` types the hook for the tuple signature with
`compile_device` and reads the length of its return type. It lets derived
per-save quantities -- the source functions of a line-of-sight integral -- be
kept instead of the whole history.

The quantities differentiate and `vmap` like the history. Under both rules the
solvers return `(hist, quantities, stats)` (`RawOutput` in `_sensitivity.py`).
The kernel builds its own hook from the user's (`_generated._make_hook`),
which stores each save's values and then one Enzyme tangent per direction,
so a directional launch's quantity tangents are its tangents along the
directions it was given, like the history's. There is no `sensitivity=` to
ask for a joint launch by hand: forward mode integrates a column per tangent
by itself (the directional mode, below). `tests/test_save_hook.py` pins all
of it against the history.

Shared support modules:

- **`_numba_common.py`**: the `cuda.jit` coercion for user callbacks
  (`as_cuda_device`), the per-call `SolveSettings`, the controller's
  `PIDGains`, the error weights and the kernel signature
  (`solver_argtypes`).
- **`_options.py`**: `KernelOptions`, the method and launch options of one
  solve, and with the `System` the key of every kernel cache.
- **`_codegen.py`**: `tuple_store` and `exec_source`. Everything that
  needs literal indices or coefficients is a closure unrolled with
  numba-cuda-mlir's experimental `consteval` (`for j in consteval(range(n))`
  copies the body with `j` a literal, `consteval(x)` makes a closure value a
  constant), which compiles to what a generated source with the same
  literals did: the sparse LU, the Jacobian writer, the stages and advances,
  the selectors, the reader's table search and wrappers, `state_outputs`.
  Variable-length tuples are built in the unrolled loop (`out = out +
  (v,)`), and a variable number of arguments goes through `f(*args)`, which
  numba accepts for a function compiled out of line but not for an inlined
  closure. `consteval` evaluates both branches of an `if consteval(...)`
  before pruning one, so iterate over prepared tuples rather than index past
  an end inside a pruned branch. Only the two kernel entry points, whose
  parameter lists vary, are still source, exec'd by `exec_source`. numba's
  IR inliner reads a callee's original bytecode and would skip the
  transform, so `_compile_once._transform_inlined_callees` hands it the
  transformed function. The transform reads the source with
  `inspect.getsource`: do not edit modax's files while a test run compiles.
- **`_jax_numba_custom_call.py`**: the XLA FFI shim. Compiles a launcher,
  registers it as an FFI target, and exposes `ffi_abi_call` so a numba kernel
  becomes a JAX primitive.
- **`_jax_common.py`**: the JAX-facing glue: ensemble shape normalisation
  into the `EnsembleInputs` a launch reads (`prepare_inputs`), the JAX launch
  itself (`ensemble_ffi_call`), and `make_custom_vmap_solver`, whose
  `custom_vmap` rule lowers an outer `jax.vmap` over a single solve into one
  native ensemble launch. There is no direct numba launch path: every solve,
  the benchmark scripts included, goes through `solve` and the XLA custom
  call.
- **`_sparsity.py`**: colours a sparsity pattern's column intersection graph
  and defines `CompressedJacobian`, the layout the Enzyme sweeps write into.
- **`_sparse_direct.py`**: orders a pattern with AMD, factorises it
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
y = modax.solve(ode_fn, y0, t_span, params, method=modax.Tsit5())
```

`modax.solve` (`modax/_solve.py`) has an explicit signature and no `**kwargs`.
A method's numerics live on its object (`modax/_methods.py`): `Rodas5P`'s
`lu_precision`, `gains` and `ordering`, `Tsit5`'s `gains`.
`solve` builds a `System` (`_system`: the callbacks, the pattern and the
hook) and one `KernelOptions` (`modax/_options.py`: the method plus the
launch options, hashable), and `_run` launches the generated kernel
(`modax/_generated.py`) built for the two (`_make_jax_launch`). Every
kernel takes the same arguments (`solver_argtypes()`), the save hook's rows
included, and every method has the save hook, `save_history`,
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

On DISCO-EB's 42-state perturbation Jacobian (LCDM, 2026-11-28) AMD leaves
29 fill-in entries beside the 150 nonzeros. Its order is the hand-written Schur
solver's: peel each free-streaming hierarchy from its truncated end inwards,
where every variable has degree two, then eliminate the dense core last. It
replaced that solver and is 22% faster than it. `docs/usage/sparse.md` carries the full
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
  (`sens_dt` in `_generated.py`). Dropping it does not merely lose order:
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

Rodas5P takes no `jac_fn`. `_generated.make_generated_kernel` forward-differentiates `ode_fn`
with [numba-enzyme][ne], as it stands and with no adapter around it: a
callback of the documented shape already reaches Enzyme as a function of flat
scalars returning a struct, because numba-cuda-mlir flattens a tuple argument
into one scalar parameter per element and lowers a tuple return to a struct
returned by value. The kernel uses `jvp` — a directional derivative — because a
seed need not be a unit vector: a whole colour group goes in at once and the
sparsity pattern says which output component belongs to which column (see
"Sparsity, colouring, and the sparse direct solver"). Seeding the time argument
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
  `y` and `p` rows it already passes to `ode_fn`, and the call's arity does
  not grow with `n_vars`: the output, the three primal arguments and three
  directions per sweep. numba-enzyme's entry point loads the scalars out of
  those rows before handing them to Enzyme. The derivative itself is a
  signature and one `jvp` call (`_sensitivity.make_tangent`).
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
  (the kernel's `write`), and only the signature says the derivative wants
  the tuple form.
- The fixed-arity call inlines, so the kernel's PTX is byte-identical across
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

Every solve carries a `jax.custom_jvp` rule (`modax/_sensitivity.py`, and
`_blocks._make_graph_fn` for blocks), so `jax.jvp` and `jax.jacfwd` work
with respect to `y0` and `params`. Reverse mode (`grad`, `value_and_grad`,
`vjp`, `jacrev`, `linearize`) rides on the same launch: a column per moving
input, transposed by JAX (below). Asking for a derivative integrates one
column along each tangent jointly with the state,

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
- **Forward mode is directional, and the seeds are native.**
  A launch's parameter row is `(p, dp_0, ..., dp_{d-1})` and its `y0`
  `[y, dy0_0, ...]` (`SensitivitySpec(n_vars, n_params, n_dirs)`,
  `row_width`, `direction_offset`). The callbacks are handed the whole row
  unwrapped and read the `p` at its front; numba-enzyme reads a tuple
  argument by its declared width, so the derivatives built for `n_params`
  read the same. The sweep for column `b` seeds the parameters with the row
  window `p_row[direction_offset(b):][:n_params]`. `own_params` is the
  kernel's way back from the row width to `n_params`. The kernel's `seed`
  copies `dp_b` from `p_local` into `pbuf`, beside the seeds of
  a reader's inputs, and every block carries every direction. `SensitivitySpec`
  describes directions only.
- **Reverse mode transposes the forward Jacobian.** A directional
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
  "Linearization failed" error; `jit(grad(f))` works.
- **Second order: the directional launch has a JVP rule of its own**
  (2026-12-12; `second_rule` in `_jax_common.make_directional_solver` and
  `_blocks._directional`, outside `custom_vmap` as the solve's rule is). Its
  derivative along one more direction `v` is a launch with
  `SensitivitySpec.pairs`: the inner directions' columns, `v`'s column,
  and for each pair `(a, b)` the column `h' = J_y h + D2 f [u_a, u_b] +
  J_p ddp`, `u_a = (s_a, 0, dp_a)`. `n_sens` counts every column, so the
  kernel's layout (`size`, the hook's rows, the table's blocks, `hseed`)
  is unchanged; `_Plan.n1`, `n2` and `pairs` tell the orders apart, and
  only `_joint_with_pairs`, `_stage_solve_with_pairs`, `_hook_with_pairs`
  and `_publisher_with_pairs` read them. A pair's window of the parameter
  row and its `dy0` hold the second-order seeds: the tangent of `dp_a` and
  `dy0_a` along `b`, zero unless the solve's inputs are nonlinear in what
  is differentiated. The rate of `h` is `jvp(jvp(f))` with `w = (h, 0,
  ddp)` fourth; its row of the joint Jacobian applied to the stage
  increments of the state and of the two columns, and its `dF/dt`, are
  `make_third_tangent`, `jvp(jvp(jvp(f)))`, called `(out, x, u, v, w, a,
  b, c, d)` for `D3 f[u, v, a] + D2 f[b, v] + D2 f[u, c] + D2 f[w, a] + D
  f[d]`. Third order needs numba-enzyme's fix of the nested levels'
  parameter list (a level takes a direction per argument of the level
  below, 8 groups at depth 3; it built 6). A reader's seed for `h` is the
  block of its inputs' second-order tangents, which the upstream
  publishes with slopes from one third-order sweep. `second(n_in,
  n_out)` is a `custom_vmap`: a `vmap` over the inner directions alone or
  the outer directions alone folds into more columns (`fold_pairs`,
  `unfold_outer`), anything else ensembles. `max_directions_per_thread =
  k` gives a thread one outer direction and `w` inner ones with their
  pairs, `2 w + 1 <= k` columns and `w = 1` at least
  (`second_order_width`, `_along_second`, `_blocks._second_along`). `jax.hessian`,
  `jacfwd(jacfwd)`, a JVP of `jacfwd`, `by_forward_mode` under either, and
  `vmap` of them work; reverse mode outermost raises
  `REVERSE_OVER_DERIVATIVE`, and third order fails at the FFI call.
  The third-order sweep is exact, with no option to approximate it
  (2026-12-13, the user's decision: a Hessian is exact and free of finite
  differences, or absent). Central differences of second-order sweeps and
  leaving `D3 f[u, v, a]` out were both written and removed. They were
  tried because DISCO-EB's float32 Hessian was NaN throughout: Enzyme's
  quotient rule `(da b - a db) / (b b)` nested three times divides by
  `b^8`, zero in float32 for `1 / a` at the start scale factor 2e-7, so
  the sweep was NaN even along zero directions. numba-enzyme now spells
  every division by a value as a product with `pow(b, -1)` before a
  third-level Enzyme pass (`_divisions_as_powers`), whose rule forms
  `pow(b, -4)` at most, and turns the powers back into reciprocals after
  it. A division by a constant becomes a product with its reciprocal:
  the quotient rule folds the constant's eighth power, a literal zero
  for 6e-10. A divisor whose fourth power leaves float32 still fails,
  the same bound the quotient rule sets at second order. With one
  rescaling in RECFAST, DISCO-EB's float32 Hessian is then 5e-5 of its
  largest entry from the float64 one.
  The pairs are `n_in x n_out`, with no use of a Hessian's symmetry: the
  rule cannot see that the two sets of directions are the same. A kernel
  with every pair in one thread unrolls `advance` over `n (1 + 2 d + d^2)`
  components and compiles slowly (two blocks of one state, `d = 4`: 180
  s; one direction a thread: under 1 s). `tests/test_second_order.py`
  pins it against closed forms.
- **`jacfwd` adds columns** (`_jax_common.make_directional_solver`).
  `jacfwd` maps the tangents with the primals fixed and demands an unmapped
  primal output. The solver's vmap rule folds the mapped axis into the
  direction axis and launches the kernel built for that many directions
  (one kernel per count), so a trajectory and all its directions share one
  thread. Mapped primals are other trajectories and flatten into the
  ensemble. Measured on DISCO-EB's 55-state system, five parameters moving
  six of nine inputs (RTX 4070 SUPER): 1.79 s for 128 trajectories, 3.58 s
  for 16,384.
- **`max_directions_per_thread` spreads directions over replicas.** With
  an integer `k`, `_along` splits the directions into `ceil(total / k)`
  groups of one width, pads the last with zero directions, and
  `_replicated` runs each group beside a copy of its trajectory in one
  launch (`run_for(n_dirs, copies)` repeats 2-D error weights). A
  differentiated launch uses the solve's own method, error weights and
  register cap. `k = 1` is a thread per (trajectory, direction):
  DISCO-EB's 128-trajectory derivative in 0.38 s against 1.79 s with every
  direction in its trajectory's thread, since an idle device absorbs the
  copies, and 16,384 trajectories in 4.49 s against 3.58 s, since they
  repeat the primal.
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
- **The zero directions are windows into one thread-local array**, `zero`,
  `max(p_local, size)` zeros (`_make_run`). The Jacobian's colour seeds are
  a constant-memory table (`CompressedJacobian.seed_table`) whose last row
  is zero.
- **Rodas5P factorises the state block only.** The joint iteration matrix is
  block lower triangular with the same `M0 = I/(h*gamma) - J_y` on every
  diagonal block, so `stage_solve` is a forward substitution against one
  factorisation: state row first, then each sensitivity row with its right-hand
  side corrected by `L_k k_y`. The LU is `n_vars`-sized, not `n_aug`-sized.
  Do not be tempted back to the block-diagonal approximation: the method stays
  convergent under it, since the W conditions hold to second order, but the
  error constant does not survive — 201x the steps on a bilinear right-hand
  side, measured, and
  `test_joint_solve_costs_about_what_the_plain_solve_costs` is the guard.
- **A joint solve keeps the block size.** The stage vectors that hold the
  augmented state are thread-local, so the directions cost each thread
  local memory and leave the block's trajectory count alone.
- **Step control includes the sensitivities by default.** `sens_error_control`
  flips it. With it off, the sensitivity components get zero error weight and
  `n_error` keeps the norm dividing by `n_vars`, so the joint solve takes the
  plain solve's steps and returns its value — Tsit5 bit for bit, Rodas5P to
  round-off.
- **`"scaled"` measures each column against its own size** (`column_error_fn`).
  With `True` a sensitivity much smaller than `atol` counts as resolved
  whatever its error: DISCO-EB's `dP/dz_re` was 53 percent off at the worst
  wave number, and 0.1 with `"scaled"`. A fixed weight did not replace it: 1000
  resolved `z_re`, and 100 stopped `Omega_m`, whose column is large, in single
  precision. A stiff block in single precision may not resolve its
  smallest columns either (DISCO-EB's recombination block did not), so
  `Block(sens_error_control=)` sets it block by block.
- **The writers are where the augmentation lives** (`write`, `sens_dt`,
  `stage_solve`), not a generated augmented callback: the kernel is
  parameterised on a `SensitivitySpec` and otherwise integrates the larger
  system unchanged.

### The generated kernel and blocks (`modax/_generated.py`, `modax/_blocks.py`)

- **One kernel for every method.** `make_generated_kernel(System,
  n_params, options)` builds the kernel of one system for Rodas5P, Tsit5
  or `Auto` (the warp votes on the method), and `make_graph_kernel` puts a
  graph of systems in one launch (below). The lane's solve is a closure,
  `_make_run`'s `run`, in which every feature is a constant flag the
  compiler prunes. The parts that need literals unroll with `consteval`
  (`_codegen`). The plan (`_Plan`) is one system, with its inputs'
  block when it reads an upstream.
- **Reading** (the reader block). The callbacks become `(y, t, p, u)`.
  The table is `(R, capacity, (1 + n_dirs) (1 + 2 m))`, a node per upstream
  step and a tail past the last that repeats its values a long time later,
  so the lane's search stops without a count. Before a step the lane finds the table's piece around `t + h` (a
  forward scan from the piece the step starts in: a fixed number of probes
  with the step capped to match cost DISCO-EB 16 ms of 70, and holding the
  piece's nodes in thread-local memory 6 ms) and evaluates its cubic Hermite
  for value and slope there (`table_eval_fn`), and for the value at the
  method's stage times inside the step (`stage_times`, `stage_reader`). The
  local parameter row holds one time's inputs, value and slope
  (`_block_writer`). Each stage swaps its own in (`_turner`), and a system
  with sensitivities swaps the start's back before the stage's solve, whose
  coupling is the Jacobian there. The generated wrapper (`_wrap`) reads
  `value + (t - t_block) slope`, so the `t`-seeded sweep at the step's start
  returns `df/du du/dt`. The row cannot hold every stage's inputs with an
  index picked at run time: Enzyme refuses the bounds check.
  Until 2026-12-28 a step read its inputs as one cubic through its two ends,
  which its error estimate could not see miss a sudden change.
  A NaN input
  stops the lane and fills its remaining saves with NaN.
- **Sensitivities.** The table holds every direction's tangents beside the
  values (`(1 + n_dirs)` blocks of `1 + 2 m` a node), which the upstream
  publishes. The lane's seed for a direction is its window of
  the parameter row plus the values and slopes of the inputs' tangents
  (`hseed`, `seed`), so one sweep returns `J S + J_p dp + df/du du/dtheta`.
  Reverse mode through the chain works, but on DISCO-EB it was 12 percent
  off `jacfwd` in `T_cmb` and `N_eff` at `rtol=1e-4` in single precision,
  0.07 percent in double at 1e-6: a unit column per initial state, left out
  of error control, is large at low `k` and cancels in the physical
  combination. `modax.by_forward_mode` around the function of the
  parameters avoids it: a forward column per moving argument element
  (symbolic zeros skip the rest), transposed by JAX. With
  `independent_rows=True` (`_row_columns`) a column seeds one element in
  every row of a batch of independent problems, so the batch costs a
  column per element of one row. DISCO-EB's `solve_eb` wraps itself so:
  its NUTS gradient of 2 cosmologies went 6.4 s -> 0.68 s, and 8 fit.
- **Blocks** (`modax/_blocks.py`). `solve([a, b, ...], (y0_a,
  y0_b, ...), t_span, params)` with `Block(..., reads=...)`: any graph
  without loops, the list in any order (`_upstream_first` sorts it). A
  block's outputs are its save hook's quantities, or its state without one
  (`state_outputs`). There is no separate `outputs` argument. A block with
  readers publishes them at its start and after
  every accepted step (`_make_publisher`, `System.outputs`), with exact
  slopes, `D q [(f, 1, 0)]`, and for each direction the tangent `D q [(s,
  0, dp)]` and its slope `D2 q [(s, 0, dp), (f, 1, 0)] + D q [(s', 0, 0)]`.
  A block that reads and publishes wraps its outputs with its inputs
  (`_wrap`), so the time sweep takes in `du/dt`. With `node_times`
  (`System.dense_nodes`, the kernel's `grid` argument) a block also
  publishes inside its steps, from the continuous extension, its slopes
  from the extension's derivative (`publish_at`); only in one launch.
  `save_ends` gives a block the solve's first and last save times alone
  (`_flat_primals`). `save_states` (`System.save_states`, the kernel's
  `PICKED` flag) evaluates only the hook's states at a save, from
  `_rodas5P.picked_dense`, NaN in the others. The tail node goes after the last, NaN when the lane
  failed or ran out of `max_nodes`. All
  publishers share one table, each at its own rows, and a reader takes a
  row per upstream (`rows` is `(N, n_upstreams)`, `System.upstreams` the
  widths). `params` is one row for every block. A block's batch is its
  `y0`'s and `t_span`'s broadcast with its upstreams', a block nothing
  reads also takes every leaf's, and a leaf that would widen a block's
  batch (DISCO-EB's `k` in the background) is NaN in its row and has no
  tangent there (`_Node.foreign`). A shared parameter is one input: the
  graph has one JVP rule (`_make_graph_fn`), forward mode one direction
  through every block, reverse mode a unit direction per moving input,
  then `einsum` against each node's tangent (`_Node.lineage` maps a
  trajectory to its rows in every ancestor). Grouped directions
  (`max_directions_per_thread`) run the whole graph once per group, side
  by side (`_Graph.copies`), as `jax.vmap` over primals does.
- **One launch for all** (`make_graph_kernel`). Each block's lanes take the
  CUDA blocks after those of the blocks it reads, dispatched by separate
  ifs on the block index: an if/elif chain over three runs produced bitcode
  libNVVM's LLVM 7 reader rejects ("Inserted value type doesn't match
  aggregate type"). A publisher raises a count per row
  after each node (`membar.gl`, then `atomic.exch`); a reader waits once
  per step until each upstream row's last published node lies past the
  step's end (`wait_for_one`, `wait_for_nodes` for several: an atomic
  read, `nanosleep`, then a fence). PTX has `nanosleep` from sm_70, and a
  kernel that names it does not link for Pascal, so `_waits(sleeps)`
  builds the pair with or without it and `_can_sleep` asks the compile
  target. `tests/test_pascal.py` links both for a pretended sm_60
  device, which takes a CUDA 12 toolkit: CUDA 13's nvJitLink accepts
  sm_75 and later. `cuda.threadfence` has no lowering in
  numba-cuda-mlir, and LLVM 7 rejects `llvm.fence`, so `_cuda_extras.py`
  lowers it to inline PTX. A counter read with `ldcv` in a loop is hoisted
  out of it (its asm has no side effects): use an atomic. DISCO-EB's
  reader sits at the 255-register cap with a 4.6 KB spill frame, and its
  main loop is fragile: the waits inlined into it, or `cuda.ldcg` loads in
  it, cost half its speed whether or not they ran; arrays of piece
  indices for several upstreams cost 8 percent; and a boolean `failed`
  flag set in one branch and tested after cost 352 bytes of spill and 3
  ms. So the wait is out of line (`inline="never"`), one upstream keeps
  the scalar search (`one_table_eval_fn`) and several the generated
  `table_eval_fn`, and the reader reads the table with plain loads, which
  are safe because every node fills whole 128-byte lines (the launch pads
  the node width): no line holds part of an unpublished node when a
  reader first loads it. The counts start from zeros aliased to their
  output (`input_output_aliases`). Check registers and local memory
  (`cuFuncGetAttribute`) after touching `run`. On the 128x128 P(k): 42 ms
  of GPU time against 8.7 + 37.3 ms for two launches.
- **Warp vote.** Every lane stays in the loop until all are done, so the
  generated code guards per-lane work with `if`, never `continue`, around
  a vote.
- The eight Rosenbrock stages are unrolled into the step (`run_stages`) and
  the step into the kernel: DISCO-EB's perturbations (42 states, a 450
  instruction right-hand side) ran twice as fast as in any loop over the
  stages, since the compiler shares what stages at one time compute. With
  `Rodas5P(stage_loop=True)` the step loops instead (`loop_stages`: one call
  site for the right-hand side, each stage's combinations literal, picked by
  `_select`), which compiles in half the time and wins for a long right-hand
  side over few states, such as DISCO-EB's recombination block, whose
  unrolled step stalled on instruction fetches (no_instruction half its
  stall cycles). A full loop with the tableau in constant arrays doubled the
  dynamic instructions. `Rodas5P(fuse_stages=True)` (`run_fused`) generates
  each unrolled stage as one function that takes the right-hand side's tuple
  straight into its rows of `k`, every index a literal, with no `work`
  buffer between. With the advances literal too (`make_advance`, each
  called by name: numba copies a `_select` whole into every call site before
  pruning it), every access to `k`, `u` and `y` in the step is a literal, and
  LLVM promotes them out of local memory: DISCO-EB's spectra kernel kept 160
  bytes of local arrays in place of 2 kB, and its solves at 128 cosmologies
  ran 20 to 35 percent faster. A loop over a 48-state vector, which LLVM
  left rolled, had kept them all in memory. Without sensitivities a stage is solved in its own row of
  `k` either way (`IN_PLACE`), and the Jacobian writer clears only the
  LU's fill-in. A reader's generated wrappers that return more than one value,
  the sparse LU, the Jacobian writer and the waits stay out of line
  (`inline="never"`), since numba's untyped inlining copies a callee at
  every call site.
- numba-cuda-mlir's LLVM 7 translation: an array element re-read inside the
  branch of a comparison on it (`if fabs(a[q, j]) > ...: x = a[q, j]`)
  comes out as bitcode libNVVM cannot parse ("Invalid record"). Read it into
  a local first. A ternary over two arrays becomes a select of memrefs. Use
  two loops.
- Write exponentials with a capped argument in a differentiated right-hand
  side: an `exp` that overflows to `inf` makes the sweep's derivative
  `inf/inf = NaN`, and a NaN error norm rejects the step forever. Single
  precision overflows at `e^88`.
- numba-enzyme cannot differentiate a function that calls one of its own
  derivative products (a hook that calls `jvp(f)`), and it does not follow
  a plain Python function called from generated code two levels down: pass
  device functions.
- `tests/test_blocks.py` pins blocks, both launches and derivatives through
  them against analytic solutions.

### Precision (`modax/_precision.py`)

- `modax.set_precision("single" | "double")`, double by default, once per
  process and before any kernel is built. Kernel code reads
  `_precision.REAL_T` and `_precision.REAL_NP` at build time. Single
  precision installs a patch of numba-cuda-mlir's typing (float literals
  and integer conversions to float32).

### The CPU target (`modax/_target.py`, `modax/_vendor/`)

Without `numba_cuda_mlir` and `numba_enzyme` (macOS has neither), or with
`MODAX_TARGET=cpu`, the kernels compile with plain numba. `_target.py` decides
at import and exports `cuda`, `types`, `consteval` and the dispatcher class
every other module imports from it. On CUDA they are numba-cuda-mlir's own.
`modax.device` re-exports them for packages that compile device code beside
modax's, and `modax.target` names the target. Sam Hewson wrote the
target on v0.5.0's hand-generated kernels (branch `cpu-target-0.5` of
`sh2099/modax`, merged here), and this is its port to the one generated
kernel. His own port to v0.7.0, `cpu-target-0.7`, is merged too, and where
the two ports did the same thing the code is his: `_target.py`, the CPU
entry points in `_generated.py`, single precision, the vendored `consteval`
pass and `cpu_harness/build_enzyme_toolchain.sh`. This port adds the
launch lock, the solve without Enzyme, `modax.device`, the batched error
weights of issue 2 and the CPU target's own tests.

- **A lane's `run` is the same text on both targets**
  (`_generated._make_run`). Only the entry point differs, the two
  functions that are generated source. On CUDA `kernel` finds the
  lane from the thread's index. On the CPU it takes the same arguments and
  is a parallel loop that calls `run(i, ...)` for every lane
  (`_target.kernel_lines`, `jit_kernel`). A warp is one lane there:
  `cuda.ballot_sync` is the lane's own predicate and `cuda.any_sync`
  returns it, so `Auto` switches per trajectory and the step sequences
  differ from a GPU's. Keep `run` free of CPU branches: a change there
  that needs one cannot be checked where it matters.
- **A graph runs its blocks one after another** (the CPU branch of
  `_generated.make_graph_kernel`), each a parallel loop, in the
  upstream-first order `solve_blocks` already gives them. The runs are the
  device's, built with the same `writes` and `waits`. A reader finds its
  upstreams' rows of the table complete, so every wait returns at once, and
  `cuda.atomic.add`, `cuda.atomic.exch`, `cuda.ldcg`, `cuda.threadfence`
  and `cuda.nanosleep` are plain stand-ins. `_cuda_extras.py`, the
  inline-PTX fence, is imported on CUDA only.
- **Threads claim trajectories** from an atomic counter, since trajectories
  differ widely in cost and numba's default layer splits a loop statically.
  One launch runs at a time (`_target._LAUNCH_LOCK`): numba's workqueue
  layer aborts when two parallel regions start at once, and JAX may call
  back from two threads.
- **The launch is `jax.pure_callback`** (`_jax_numba_custom_call._cpu_call`)
  in place of the XLA custom call: the same arguments in the same order,
  the outputs allocated zeroed on the host. It copies the inputs to
  contiguous arrays, since XLA hands out read-only views that numba types
  differently.
- **`consteval` is unrolled by numba-cuda-mlir's own pass**, a copy of
  version 0.5.1's `ast_transforms` package under `modax/_vendor/` (NVIDIA,
  Apache-2.0, its `LICENSE` beside it and in the wheel) with only its import
  paths changed. numba-cuda-mlir has no macOS build, so
  the CPU target cannot import it. Do not edit, format or lint those files:
  ruff, ty and coverage exclude them. The CPU `cuda.jit` runs the pass
  (`_target._unroll`) when it is given `experimental_ast_transforms=True`
  or, left unsaid, when the function's globals or closure hold `consteval`,
  which is numba-cuda-mlir's rule. It runs when the function is decorated,
  not at the first compile, so such a function sees its closure as it is
  then. Bump the copy with numba-cuda-mlir: a form the newer pass accepts
  would otherwise compile on CUDA and fail on the CPU.
- **Single precision patches plain numba** (`_target.install_single_typing`,
  called by `_precision._install_single_typing`): a Python float and a
  float64 scalar type as float32 and an integer meeting a float32 converts
  to it, as on the device. Three things differ. Enzyme's sweeps
  differentiate in double (`_sensitivity._in_double`, `_widening`: the
  float32 arguments go into float64 stack arrays and the result is
  rounded), because a derivative's intermediates span more decades than
  its function's: one stiff system's time derivative, about $10^{-17}$ at
  its start, is NaN in float32 and no step is accepted. An operation on
  integers only (`i / n`, `math.sqrt(i)`) stays double, since numba's
  lowering returns a double whatever its template says. Division is
  IEEE's, the device's link options having no counterpart. A package that
  wants single precision on a GPU only reads `modax.target` first.
- **`cache=True` keeps nothing**: the on-disk cache is numba-cuda-mlir's.
- **The derivatives are numba-enzyme's on every target.**
  `_sensitivity.make_tangent` and its two higher orders are
  `numba_enzyme.jvp`, composed with itself. On CUDA it takes a device
  function and a signature of tuples. On the CPU and HIP targets
  (`_host_lowered_sweep`) it takes a signature of float64 arrays and
  returns a function that compiled code calls as `(out, y, t, p, dy, dt,
  dp)`, built when numba types its first call. Those are numba-enzyme's
  `njit` and `hip` backends, and its README and module docstrings say how
  they work. The kernel takes CUDA's own Jacobian writer
  (`_make_literal_seed_jacobian` with `SEED_BATCH = 1`, one direction a
  sweep), so the derivatives are CUDA's to rounding. `cuda.local.array` is
  numba-enzyme's stack array (`numba_enzyme.njit.make_stack_array`), a
  zeroed `alloca`, since Enzyme cannot see through NRT allocation. A size
  numba cannot see as a constant falls back to `np.zeros`, and a
  derivative reaching one (or any `np.zeros`) refuses to build. Needs
  numba 0.61 / llvmlite 0.44 (the LLVM 15 tools read typed-pointer IR),
  numba-enzyme-cuda 0.5.0 or later, and LLVM 15 tools with the Enzyme
  plugin: the wheel's own on Linux, `NUMBA_ENZYME_TOOLS` on macOS
  (`cpu_harness/build_enzyme_toolchain.sh`). `NUMBA_ENZYME_KEEP=dir` keeps
  every build's IR files. Not done: an on-disk cache and several
  directions a sweep.
- **Without Enzyme the package imports and Tsit5 solves.** A kernel that
  needs no derivative never types a sweep, since `run` prunes those calls
  on constant flags. The first sweep a kernel builds checks
  `numba_enzyme.inkernel.unavailable()` once a process and raises
  `EnzymeUnavailable` with what is missing, so a stiff method, a
  sensitivity or a publishing block fails when its kernel compiles. The
  error reaches the caller inside JAX's callback error. Where numba-enzyme
  does not import at all (macOS before the toolchain script has run),
  `_sensitivity._refusing` raises at the same point and `cuda.local.array`
  is a heap array.
- `MODAX_SERIAL=1 NUMBA_BOUNDSCHECK=1` is the debug mode. An exception or an
  out-of-bounds index inside the parallel loop is silent. `MODAX_POISON=1`
  starts every local array as NaN.
- `tests/test_cpu_target.py` checks the launch loop, a graph of two
  blocks, the choice of target and, in a subprocess with an empty
  `NUMBA_ENZYME_TOOLS`, what runs without Enzyme.
  `tests/test_enzyme_cpu.py` checks the sweeps as modax calls them, to
  rounding, and skips without Enzyme. numba-enzyme's own tests cover the
  backends. The rest of the suite runs on either target
  (`MODAX_TARGET=cpu JAX_PLATFORMS=cpu uv run pytest tests`), except what
  drives numba-CUDA itself (`test_blackwell.py`, `test_kernel_cache.py`,
  `test_enzyme_jacobian.py`, the PTX checks of `test_examples.py`), which
  skips on the CPU target.
- `cpu_harness/build_enzyme_toolchain.sh` (not imported) builds the LLVM 15
  tools, the Enzyme plugin and an environment with the numba 0.61 pins on
  an Apple Silicon Mac. Sam's records of the CPU target against a GPU and
  the report behind issue 2 are on the `cpu-target-*` branches of
  `sh2099/modax`.
- **Second order** (v0.8.0's columns for pairs of directions) needs the
  third-order sweep, which is `jvp` composed three times on every target:
  numba-enzyme runs Enzyme once more over the order below.
  `tests/test_second_order.py` passes on the CPU target.

### The HIP target (`modax/_target.py`)

AMD GPUs, through `numba.hip` (the `numba-hip` package of ROCm's hip-python
monorepo, not the archived `ROCm/numba-hip` repository). The test suite
passes on an MI300X (below). Without a device, ROCm's compiler still builds
every kernel of the suite for `gfx1100`. `docs/usage/amd.md` is the user's
page.

- **Choice.** `MODAX_TARGET=hip` (or `amd`), or automatically where
  `numba.hip` imports and NVIDIA's driver library does not load
  (`_target._choose`). `numba.hip` imports only against the ROCm release
  its bindings were built for: `rocm-bindings-compiler` 10.0 refuses the
  bitcode of ROCm 10.2 ("Unknown attribute kind").
- **Names.** `_hip_namespace` gives `cuda` its HIP meanings. `jit`,
  `local.array`, `const.array_like`, `shared.array` and `grid` are
  numba.hip's. numba.hip types its stubs as attributes of its own module, so
  the namespace registers an attribute template for `local`, `const` and
  `shared`. The votes, the atomics, `ldcg`, `threadfence` and `nanosleep`
  take the CPU target's meanings: numba.hip has no warp vote and no atomics
  on arrays. `consteval` loops unroll with the vendored pass, as on the CPU.
  numba-cuda-mlir's `inline`, `max_registers` and
  `experimental_ast_transforms` are dropped.
- **Kernels** (`_generated.py`). A lane is `cuda.grid(1)`. A graph is one
  kernel with a leading `stage` argument and one launch per block, each
  after the blocks it reads, so the stand-in atomics and waits are correct
  for the reason they are on the CPU.
- **Launch** (`HipLaunch` in `_jax_numba_custom_call.py`). Through
  `jax.pure_callback`, as the CPU target: `hip.to_device` the host arrays,
  launch, copy the outputs back. A zero-size array goes as one element a
  dimension. No XLA custom call, so JAX may be a CPU build.
- **Derivatives** are numba-enzyme's `hip` backend, reached through
  `numba_enzyme.jvp` as on the CPU. numba.hip lowers with llvmlite before
  ROCm's LLVM sees anything, so that backend differentiates the device's
  own IR with the LLVM 15 tools and hands the sweep back as bitcode, which
  the calling device function links. Its module docstring has the steps.
- **First runs on a device** (MI300X, `gfx942`, CSD3's `ukaea-mi300x`,
  2026-12-23, ROCm 10.0 wheels on the nodes' driver 7.1.9). Tsit5 was right
  at once. Every kernel that called a sweep hung or rejected every step:
  the driver passed a null pointer for numba's return slot, the
  differentiated function stores a null there even when it returns
  `None`, and a store to address zero is unreachable code to the device's
  compiler. A check that only compiles cannot see this. The driver now gives
  the slot storage (numba-enzyme's `hip._first_driver`).
- **Single precision on the device** (the same node, 2026-12-24). Small
  systems were right at once. A 50-state stiff system's second derivatives
  were not numbers, and one third-order sweep failed to build in Enzyme's
  type analysis. Both fixes are numba-enzyme's: its `hip` backend spells
  float32 divisions as powers before Enzyme from the second order and
  every division from the third (`hip.POWER_KINDS`), as its CUDA backend
  does from the third, and it runs `sroa` after each Enzyme pass. The
  sweep differentiates in double, but the function keeps float32
  values wherever a
  callback stores one in a float32 local array, and two orders of the
  quotient rule divide by a divisor's fourth power.
- **Linking traps.** numba.hip links its inputs last to first, so a
  `linkonce_odr` sweep arrives before its caller and LLVM drops it: the
  sweeps are `weak_odr`. `sin` and `llvm.sin.f64` can both be declared in
  one module and map to one device function: rename in the text and drop
  the second declaration, since llvmlite renames a clash apart
  (`NUMBA_HIP__ZL3sind.1`, undefined at load). Enzyme's dead loads of
  `@enzyme_dup` reach the device linker as undefined symbols without
  `function(dce),globaldce` after the `enzyme` pass.
- **`O3` before Enzyme** (`numba_enzyme.hip.PREPASSES`, numba-enzyme's own
  pipeline on CUDA). As numba lowers it, a function keeps tuples in memory
  and Enzyme's type analysis loses the integers that index them: one
  callback failed with "cannot handle unknown binary operator" on an
  `add nsw i64`. With the pipeline a 55-state stiff system's blocks and
  their `jacfwd` compile for `gfx1100`, about 30 s a kernel.
- **Without a device.** `MODAX_HIP_ARCH=gfx1100` replaces numba.hip's
  lookups of the current device (`_compile_without_device`), and
  `HipLaunch.code_object` builds a launch's kernel.
  `tests/test_hip_target.py` does so in a child process, since the target
  is chosen at import.
- **Second order.** Each order's sweep takes scratch arrays of `n_out`
  from the device function that calls it: one at first order, three at
  second and seven at third, the lower sweep's result and scratch each
  with its direction. A Hessian's kernel compiles for `gfx1100` with no
  symbol undefined.
- **Single precision** is the CPU target's: numba.hip types with numba's
  own contexts, so `install_single_typing` makes its kernels float32, and
  the sweeps differentiate in double behind `_sensitivity._widening`.
- **One vendor an environment.** `hip-python-interop` and NVIDIA's
  `cuda-bindings` both install the module `cuda.bindings`. After `uv sync
  --extra hip` numba.hip fails to import (`cuda.bindings.runtime has no
  attribute CUjitInputType`). `uv sync --extra hip --no-install-package
  cuda-bindings`, or uninstall `cuda-bindings` and reinstall
  `hip-python-interop`. `_hip_unavailable` says so.
- **Not done.** A kernel cache. A zero-copy launch from a ROCm build of
  JAX. Several directions a sweep (`SEED_BATCH` is 1, as on the CPU). Any
  measurement.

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

- One CUDA thread per trajectory, with per-trajectory adaptive stepping, so
  lanes in a warp diverge and the block runs until its slowest trajectory
  finishes. Nothing synchronises: a lane that finishes stays in the loop
  for its warp's votes (`cuda.any_sync`) until the warp is done.
- In-kernel LU factorisation, entirely in thread-local memory. Every working
  vector, Tsit5's seven stages included, is the thread's own `cuda.local`
  array, and the launch carries no global scratch.
- A warp per block by default (`trajectories_per_block=32`), which is what a
  small ensemble's speed turns on: in 128-thread blocks a 1000-trajectory
  Lorenz solve sat on one SM at 6.9 ms, in 32-thread blocks it took 3.2 ms
  (RTX 4070 SUPER), the local arrays promoted to registers at these sizes.
- Resident stacks in L2 (`l2_resident_shared_memory`, applied by
  `make_launch`). A large implicit system's lanes keep kilobytes of stack
  each, more than L1 holds, so every step streams them through L2. When the
  blocks the registers allow would hold more stack than L2, the launch caps
  the blocks per SM, through a dynamic shared memory request in the 8 KB
  carveout, at the most whose stacks fill at most `L2_FRACTION` (0.9) of
  L2, and at no fewer than three. A grid the GPU holds at once keeps its
  occupancy. DISCO-EB's spectra with massive neutrinos (7.2 KB per lane, 8
  blocks of 32 allowed, 3 fit) run 6-17 percent faster at 32 to 128
  cosmologies, bitwise alike. Two blocks hide too little latency, four or
  more overflow L2, a cap on stacks that already fit loses (W0WACDM's 3 KB
  lanes at 7 blocks instead of 8: 3 percent slower), and so does a cap on a
  grid of one wave (their P(k) of 128 cosmologies: 1-2 percent).
  Below sm_70 there is no cap: Pascal's shared memory is a fixed pool, so
  the driver takes the carveout and ignores it, and a cap through the
  whole pool made an 8-variable solve 29 percent slower (P100).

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
  (`_worker.py`) capped at `CASE_TIMEOUT_SECONDS` (600 s), compilation
  included, because neither an XLA compile nor a CUDA sync can be
  interrupted from inside the process; an overrun is cached as a timeout and
  left off the plot. The Julia gradient case integrates `vdp_sens`, the ring
  with its hand-derived forward sensitivities, since DiffEqGPU differentiates
  neither ensemble backend.
- `examples/` — worked problems, each with its own README.
