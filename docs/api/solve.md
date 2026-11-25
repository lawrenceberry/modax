# solve

`modax.solve` is the one entry point. It integrates an ensemble of
trajectories of one right-hand side. The method is one object, `method=`:
{py:class}`~modax.Tsit5`, {py:class}`~modax.Rodas5P` (the default) or
{py:class}`~modax.Auto`, which switches between them, each carrying its own
options (see {doc}`methods`). Every other argument describes the problem or
the launch. Importing `modax` enables JAX float64, and the solvers compute in
double precision unless {py:func}`modax.set_precision` says otherwise.

```{eval-rst}
.. autofunction:: modax.solve
```

Every problem size and set of options compiles a kernel of its own, cached
for the life of the process. A process that sweeps problem sizes can drop
them.

```{eval-rst}
.. autofunction:: modax.clear_caches
```

## Step control

```{eval-rst}
.. autoclass:: modax.PIDGains
```

## Regimes

```{eval-rst}
.. autoclass:: modax.Regimes
```

## Tables of inputs

Two solves compose through a table: one keeps quantities at its own steps
(`tabulate=`), the other reads them as functions of time (`inputs=`). See
[Composing solves](../usage/composing.md).

```{eval-rst}
.. autoclass:: modax.Tabulate

.. autoclass:: modax.Table
   :special-members: __call__

.. autofunction:: modax.by_forward_mode
```

## Precision

```{eval-rst}
.. autofunction:: modax.set_precision

.. autofunction:: modax.precision
```
