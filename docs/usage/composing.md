# Composing solves

Two solves compose through a table. The first integrates a system and keeps
some of its quantities at its own steps (`tabulate=`). The second reads those
quantities as functions of time in its right-hand side (`inputs=`). The
coupling runs one way: the second system reads the first, and nothing feeds
back.

```python
import jax.numpy as jnp
import modax

def background(y, t, p):               # b' = -a b
    return (-p[0] * y[0],)

def quantities(y, t, p):               # the quantities the readers need
    return (y[0], y[0] * y[0])

def reader(y, t, p, u):                # u: the quantities at time t
    return (-p[0] * y[0] + u[0], u[1] - y[1])

# three backgrounds, one row of the table each
a = jnp.array([[0.4], [1.0], [2.0]])
hist, table = modax.solve(background, jnp.array([1.0]), t_span, a,
                          tabulate=modax.Tabulate(quantities))

# six readers, two per background
k = jnp.array([[0.3], [3.0], [0.3], [3.0], [0.3], [3.0]])
y = modax.solve(reader, jnp.zeros(2), t_span, k,
                inputs=table, input_rows=jnp.array([0, 0, 1, 1, 2, 2]))
```

## When it pays

Consider an ensemble whose right-hand side contains a part that many
trajectories share: a background that depends on a few of the parameters,
read by perturbations that depend on all of them. A cosmological background
depends on the cosmology, and every wavenumber of that cosmology evolves on
it. Integrated as one system, every trajectory repeats the background, and
the background's states sit in every Jacobian. A state that many others read
is a full column of the Jacobian, and a full column fills in a sparse
factorisation.

Composed, three things change:

- *The shared part runs once.* The tabulating solve has one trajectory per
  distinct background, and `input_rows` points every reader at its row.
- *The reader's system shrinks.* The background's states leave the reader's
  state, its Jacobian sweeps and its factorisation. The inputs enter the
  right-hand side as known functions of time.
- *Each solve steps for itself.* The background and the readers each hold
  their own error to `rtol` and `atol`, with steps set by their own dynamics
  and, if need be, with different tolerances.

The composition costs a second launch and the table's memory, and the readers
see the background through an interpolant. For a system whose trajectories
each have a background of their own, a single solve is simpler.

## The tabulating solve

`tabulate=modax.Tabulate(quantities)` makes the solve return a
{py:class}`~modax.Table` after the history. `quantities(y, t, p) -> tuple` has
the form of the right-hand side and compiles the same way. The solve needs
`Rodas5P`, and takes no `save_hook`, `regimes` or `inputs`.

```python
hist, table = modax.solve(f, y0, t_span, params, tabulate=modax.Tabulate(q))
hist, table, stats = modax.solve(..., tabulate=modax.Tabulate(q), return_stats=True)
```

The table has one row per trajectory. A row holds a node where its
trajectory starts and one at the end of every accepted step. A node holds the
time $t_j$, the $m$ quantities $q_j$ and their time derivatives along the
trajectory,

$$\dot q_j = \frac{\partial q}{\partial y}\,f(y_j, t_j, p) + \frac{\partial q}{\partial t},$$

which the kernel computes with one forward sweep of `quantities` seeded with
the rates. The last node sits at the last save time exactly.

| Attribute | Shape | Holds |
|-----------|-------|-------|
| `table.nodes` | `(R, capacity, 1 + 2m)` | per row and node: the time, the values, the rates |
| `table.count` | `(R,)` | the nodes each row holds |
| `table.times` | `(R, capacity)` | $t_j$ |
| `table.values` | `(R, capacity, m)` | $q_j$ |
| `table.rates` | `(R, capacity, m)` | $\dot q_j$ |

The places past a row's last node repeat its values at a much later time, so
a reader needs no count.

Between two nodes the table is their cubic Hermite interpolant. With
$h = t_{j+1} - t_j$ and $s = (t - t_j)/h$,

$$q(t) = (1 - 3s^2 + 2s^3)\,q_j + h\,(s - 2s^2 + s^3)\,\dot q_j + (3s^2 - 2s^3)\,q_{j+1} + h\,(s^3 - s^2)\,\dot q_{j+1},$$

with an error of $O(h^4)$. `table(t)` evaluates it at the times `t` and
returns `(R, len(t), m)`:

```python
table(jnp.linspace(0.0, 2.0, 33))      # (R, 33, m)
```

By default the nodes are the solve's own steps, so they lie close together
where its equations change quickly and far apart elsewhere. Two options of
{py:class}`~modax.Tabulate` control them:

- `capacity` (4096) is the most nodes a row holds. A row that needs more, or
  whose trajectory stops at `max_steps`, ends in a node of NaN values at the
  last save time. Check a table before reading it:
  `jnp.isnan(table.values).any(axis=(1, 2))` flags the failed rows. A reader
  of a failed row cannot step into its last piece. It stops there, uses up its
  `max_steps`, and its remaining save times hold the state it reached.
- `max_spacing` is the most two neighbouring nodes may lie apart, as a share
  of $|t|$. The solve keeps its own steps. A step longer than the spacing gets
  extra nodes inside it, with states from the solver's continuous extension,
  so such a node costs a call of `quantities` and no step. `table.count` then
  exceeds the number of accepted steps. A step gets at most 63 nodes inside
  it. The spacing is relative to $t$, so it
  suits a solve that starts away from $t = 0$, in a logarithmic or conformal
  time for example. 0 (the default) keeps one node per accepted step.

The cubic's error between two nodes grows with the fourth power of their
distance, and the error control of the tabulating solve places the nodes for
its own fifth-order steps, not for the cubic. Set `max_spacing` when the
readers need the inputs more accurately than that:

```python
tabulate = modax.Tabulate(quantities, max_spacing=0.02)   # nodes at most 2% of |t| apart
```

## The reading solve

`inputs=table` changes the callbacks' signatures. The right-hand side becomes
`f(y, t, p, u)`, a `save_hook` becomes `hook(y, t, p, u)` and a
[regime](sparse.md#regimes-holding-settled-states-still)'s `wish` becomes
`wish(y, t, p, u)`, with `u` the tuple of the table's $m$ quantities at
time `t`.

`input_rows` holds each trajectory's row of the table, `(N,)` integers.
Without it, trajectory `i` reads row `i`, and every trajectory reads the row
of a table that has one. Each row must reach from the reader's first save
time to its last. It may reach further.

A reader takes any method: `Rodas5P`, `Tsit5` or `Auto`. Before a step over
$[t, t + h]$ it evaluates the table's cubic at both ends: the value and the
slope of every input. Through those four numbers it puts the cubic of the
step, and the stages and the Jacobian sweeps read each input as that one
polynomial in $t$, however many nodes the step spans. A save hook reads the
table's own piece at its save time.

```python
def hook(y, t, p, u):
    return (y[0] + u[0],)

y, kept = modax.solve(reader, y0, t_span, k, inputs=table, input_rows=rows,
                      save_hook=hook)
```

## Derivatives

Forward mode passes through both solves. A {py:class}`~modax.Table` is a JAX
pytree, and under `jax.jvp` or `jax.jacfwd` its values and rates carry the
tangents of the solve that made it. The reader seeds each direction with the
inputs' tangents beside its own parameters, so one forward sweep of its
right-hand side returns

$$J_y\,S + J_p + \frac{\partial f}{\partial u}\,\frac{\partial u}{\partial\theta}.$$

```python
def model(theta):                      # theta = (a, scale)
    _, table = modax.solve(background, jnp.array([1.0]), t_span, theta[:1][None, :],
                           tabulate=modax.Tabulate(quantities))
    y = modax.solve(reader, jnp.zeros(2), t_span, theta[1] * k,
                    inputs=table)   # every reader reads the table's one row
    return y[:, -1, 0]

jax.jvp(model, (theta,), (direction,))
jax.jacfwd(model)(theta)               # a column per parameter, in both solves
jax.jit(jax.jacfwd(model))(theta)
jax.vmap(jax.jacfwd(model))(thetas)    # one background and its readers per theta
```

`max_directions_per_thread` on the reading solve spreads its directions over
threads, as it does for [any solve](gradients.md#implementation). A
differentiated reader needs `Rodas5P`.

Reverse mode cannot pass through a table: the reader's Jacobian in the table
has a column per node, and `jax.grad` of `model` raises `NotImplementedError`.
The composition has few parameters, though, and
{py:func}`modax.by_forward_mode` uses them. It wraps a function of arrays that
returns one array, takes its Jacobian with `jax.jacfwd` when reverse mode asks
for it, and hands JAX the product of that Jacobian with the tangent to
transpose:

```python
loss = lambda theta: jnp.sum((modax.by_forward_mode(model)(theta) - observed) ** 2)
grad = jax.grad(loss)(theta)           # one jacfwd of model
```

The cost is forward mode's, a column per parameter, as for
[reverse mode through one solve](gradients.md#reverse-mode). Forward mode
passes through the wrapper unchanged, and `jit` goes outside the reverse-mode
transform.
