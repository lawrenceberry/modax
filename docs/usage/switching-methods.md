# Switching between methods

If your problem is stiff in some regions and non-stiff in others, you can use `Auto(Tsit5(), Rodas5P())` to switch between the explicit Tsit5 method and the implicit Rodas5P method automatically. The solve steps explicitly while the problem is not stiff and implicitly while it is stiff, similar to how OrdinaryDiffEq.jl's `AutoSwitch` works.

## Stiffness switching

After every attempted step, accepted or rejected, a trajectory estimates its
Jacobian's largest eigenvalue magnitude. Tsit5 gets it for free from its last
two stages, $\max_j |k_{7,j} - k_{6,j}| / |y_{n+1,j} - g_{6,j}|$ (Hairer and
Wanner II, p. 22). Rodas5P uses $\|J\|_\infty$. A step is stiff when the
estimate times the next step size exceeds 0.9 of Tsit5's stability size.

More than `maxstiffstep` (10) stiff steps in a row switch the trajectory to
Rodas5P and double the step (`dtfac`). More than `maxnonstiffstep` (3)
non-stiff steps switch it back and halve the step, including rejected attempts.
On the GPU, the entire 32 thread warp steps with Rodas5P if any lane requires it.

## What Auto works with

`Auto` runs on a kernel generated for the system, which also serves
[regimes](sparse.md#regimes-holding-settled-states-still) and
[tables of inputs](composing.md). Three limits apply:

- *No sensitivities.* A differentiated `Auto` solve raises
  `NotImplementedError`. Use `Rodas5P()`, or a plain `Tsit5()` solve, under
  `jax.jvp` and `jax.jacfwd`.
- *No regimes.* An `Auto` solve given `regimes=` takes every step in full.
- *No tabulating.* `tabulate=` takes `Rodas5P()`. A solve that reads
  `inputs=` may use `Auto`.
