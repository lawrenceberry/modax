# Exploiting sparsity

Rodas5P takes a `sparsity` pattern describing which inputs of the right-hand
side affect which outputs. It is the only argument involved: there is no
linear solver to write or to select, because the kernel builds one from the
pattern itself.

```python
y = modax.solve(ode_fn, y0, t_span, params,
                sparsity=pattern)   # (n_vars, n_vars) mask, scipy sparse, or (nnz, 2)
```

The pattern is used in two places. The Jacobian is recovered in one Enzyme
sweep per colour of the pattern's column intersection graph rather than one
per column, since columns that share no row can be seeded together and the
pattern says which output component belongs to which. And the iteration
matrix $M = I/(h\gamma) - J$ is factorised by a direct sparse solver compiled
for that exact structure, an in-kernel sparse LU and a pair of sparse
triangular solves in place of the dense ones, still one trajectory per thread.
The pattern must be a superset of the true non-zeros: colouring a superset
only costs extra sweeps, whereas colouring a subset silently corrupts the
entries where two columns of a group overlap after all. It need not include
the fill-in of the factorisation, which is computed from it. Without a pattern
every column gets its own colour and the matrix is a dense row-major array
factorised with partial pivoting; this is the same mechanism at its
uninformative end, and the dense and sparse solvers have the same shape, so
the kernel does not branch between them.

| Module | What it does |
|--------|--------------|
| `modax/_sparsity.py` | colours the pattern's column intersection graph and defines `CompressedJacobian`, the layout the Enzyme sweeps write into |
| `modax/_sparse_direct.py` | orders the pattern, factorises it symbolically, and compiles the sparse LU and triangular solves for that structure |

## Ordering

The variables are reordered to reduce fill-in using SuiteSparse's approximate
minimum degree (AMD) algorithm, which reaches the package through
[cvxopt](https://cvxopt.org); its wheel carries AMD, so no system library is
needed. `method=modax.Rodas5P(ordering="natural")` skips the reordering, and
those are the two options.

AMD was chosen over COLAMD, the other obvious candidate. COLAMD orders the
columns so that fill stays bounded whatever row permutation partial pivoting
later chooses, which is the right objective when there will be pivoting. There
is none here, because the pattern is compiled into the kernel and cannot
depend on the numbers. COLAMD's permutation is also one-sided, so it moves the
diagonal off the diagonal, whereas this factorisation needs the diagonal where
$I/(h\gamma)$ puts it. AMD instead approximately minimises the fill of the
Cholesky factor of $S + S^\top$, which is the standard bound on the fill of an
unpivoted LU of $S$, and it does so with a symmetric permutation $P S P^\top$
that leaves every diagonal entry in place. UMFPACK and SuperLU use it in their
symmetric modes for the same reasons, and an iteration matrix is about as
close to structurally symmetric as an unsymmetric matrix gets.

CHOLMOD's other orderings were available while scikit-sparse was a dependency,
and measuring them is what led to its removal: `colamd`, `nesdis` and `best`
each reproduced AMD's fill exactly, and `metis` produced more fill wherever it
differed.

## Pivoting

There is no pivoting. The pattern has to be fixed at compile time and the same
in every thread, so rows cannot be swapped on the numbers, and doing so would
in any case reintroduce the warp divergence that one trajectory per thread is
there to avoid. Two things make the omission safe. Because the permutation is
symmetric, the diagonal of $M$ stays on the diagonal, so $I/(h\gamma)$
guarantees that every pivot is structurally present and grows without bound as
the step shrinks. And Rodas5P satisfies the Rosenbrock-W order conditions to
second order, so an approximate factorisation costs order and step size rather
than convergence; a badly conditioned pivot is a matter for the step-size
controller. A pivot that reaches exactly zero leaves an infinity in the
factors, the error norm becomes NaN, the step is rejected, and the smaller step
puts a larger $1/(h\gamma)$ on that diagonal.

## Symbolic factorisation

The pattern of $L + U$ is obtained by Gaussian elimination on the pattern
alone, which is exact: it is what the numeric factorisation will touch, no
more and no less. Factorising a sample matrix and recording where the
non-zeros land cannot be, since a coefficient that happens to vanish for those
particular numbers, or an exact cancellation, drops an entry another
right-hand side would need, and the buffer is then one slot short in a kernel
with no way to report it. The symbolic pass is also cheaper, needing neither a
plausible matrix nor a device. It is implemented as a dense boolean
elimination over the whole matrix, one numpy row OR per update, so it is
$O(n^3)$ time at worst and $O(n^2)$ bytes. For the tens to a few hundred
variables these solvers target this takes milliseconds, and a sparse symbolic
algorithm would gain nothing.

## Sparse storage

The factorised pattern is laid out as a single compressed sparse row (CSR)
image of $L + U$. CSR rather than CSC because each of the three routines that
reads the matrix reads it by rows: the up-looking factorisation takes row $i$
and subtracts multiples of the rows above it, the forward substitution is a
dot product of row $i$ of $L$ with the solution so far, and the back
substitution is the same over row $i$ of $U$. One row-major image therefore
serves all three, where CSC would have to be transposed for two of them, and a
column-oriented factorisation would still leave the solves wanting rows. $L$
and $U$ share the image, $L$ strictly left of the diagonal and $U$ from the
diagonal rightwards, since the factorisation is in place and a unit diagonal
needs no storage. The buffer is thus exactly $\mathrm{nnz}(L + U)$ elements of
per-thread local memory, and that is the solver's entire footprint.

The Jacobian is written straight into this buffer. Colouring and storage are
separate questions, and the colour sweeps deposit $-J$ at the CSR slots the
factorisation will read, after the buffer has been cleared wherever it holds
slots no sweep writes, such as the fill-in. Nothing is staged through global
memory and read back, and nothing is expanded to a dense matrix in between.
One consequence is that the pattern can be declared as tightly as it really
is. A hand-written solver that owned its own buffer had to declare its fill-in
in the pattern to have somewhere to put it, and paid extra colours for doing
so.

## Compiled code

Where the structure is small enough, the factorisation and the two triangular
solves are emitted as straight-line code with every slot a literal; above
`MAX_UNROLLED_SUBSTITUTIONS` and `MAX_UNROLLED_UPDATES` they fall back to
loops over index tables in constant memory. The reason is latency. A
table-driven sparse routine spends a broadcast load on the index of every
value before it can issue the load of the value itself, and that dependent
pair of loads is only hidden when enough other trajectories are in flight to
cover it, and an ensemble of a few warps on a device of tens of SMs has
nothing to hide it with. Unrolling costs no registers,
because the kernel indexes both the matrix and the right-hand side with loop
variables of its own elsewhere, so neither can leave local memory; the
exchange is index loads for instruction count. On a small ensemble of a
50-variable system, unrolling the triangular solves cut the solve time by
about a fifth, and unrolling the factorisation as well by a quarter. The two
emissions are tested against each other and required to agree bit for bit.

## Composing solves

Some ensembles read the same functions of time in many trajectories, such as
a background that depends on a few parameters under perturbations that
depend on all of them. One system would integrate the background in every
trajectory and put its states in every Jacobian. Instead, give
{py:func}`modax.solve` a list of {py:class}`modax.Block`s. A block that
`reads` others takes their outputs at `t` as a fourth argument, `u`. A
block's outputs are what `solve` would return for it: its save hook's
quantities, or its state when it has no hook.

```python
import jax
import jax.numpy as jnp
import modax

def background(y, t, p):               # b' = -a b
    return (-p[0] * y[0],)

def kept(y, t, p):                     # what the reader needs of it
    return (y[0], y[0] * y[0])

def reader(y, t, p, u):                # p = (a, k), u = kept at t
    return (-p[1] * y[0] + u[0], u[1] - y[1])

a = jnp.array([[0.4], [1.0], [2.0]])   # three backgrounds, (3, 1)
k = jnp.array([[[0.3]], [[3.0]]])      # two readers of each, (2, 1, 1)
# any pytree: the leaves concatenate into the row, so {"a": a, "k": k},
# whose leaves come in key order, gives the same p = (a, k)
params = (a, k)
bg = modax.Block(background, save_hook=kept)
blocks = [bg, modax.Block(reader, reads=bg)]
(b, q), y = modax.solve(blocks, (jnp.ones((3, 1)), jnp.zeros(2)), t_span, params)
# b is (3, n_save, 1), q (3, n_save, 2) and y (2, 3, n_save, 2)
```

The blocks form any graph without loops. A block may read several others,
`reads=(bg, other)`, and then `u` holds the first one's outputs followed by
the next's. Several blocks may read one, and a block may read some and be
read by others. The list may come in any order, and `solve` returns one
entry per block in that order.

Each block has its own method, sparsity pattern, save hook and ensemble.
All of them read `params` as the same row, its leaves concatenated. A
block's batch shape is that of its `y0` and `t_span` broadcast with those of
the blocks it reads, and a block that nothing reads also broadcasts every
parameter's. Here the background's is `(3,)` and the reader's `(2, 3)`, so
reader trajectory `(k, r)` reads background trajectory `r`. A parameter
that would widen a block's batch shape, as `k` would the background's, has
no single value for its trajectories, and its row holds NaN there.

Between two of a block's nodes its readers see the cubic Hermite polynomial
through the outputs and their slopes there. Both are exact: the kernel takes
the slope of $q(y(t), t, p)$ as one forward-mode sweep along the rates,
$\dot q = \partial_y q \, f + \partial_t q$. A block's own steps therefore
set its readers' accuracy, with an error of order $h^4$ in their size, and
no grid of samples has to be chosen. A trajectory publishes at most
`max_nodes` nodes, 2048 by default. One that runs out stops, and its readers
stop with it, their remaining saves NaN.

A block whose steps follow some states can step over a fast change in an
output its readers need, one that no state of its own resolves. Give it
`node_times`, a fixed increasing array, and it also publishes at those times
inside its steps, from its continuous extension: the values, and the slopes
from the extension's derivative, with no right-hand side to evaluate. Its
readers then see the outputs at least that densely, and `max_nodes` must
cover these nodes too. A block whose readers take all they need from its
nodes and whose own saves nobody reads can save at the ends alone,
`save_ends=True`, which spares it the continuous extension and save hook at
every save time.

All the blocks share one kernel launch. Each block's trajectories take the
CUDA blocks after those of the blocks it reads, and a reader waits until its
upstreams have published the nodes its next step needs, so readers integrate
while their upstreams are still running.

Derivatives pass through every block. A parameter that several read is one
input: forward mode carries its tangent through all of them, and reverse mode
launches a unit direction per moving input of the solve and transposes the
resulting Jacobian, as for a single system.

```python
def loss(a, k):
    _, y = modax.solve(blocks, (jnp.ones((3, 1)), jnp.zeros(2)), t_span, (a, k))
    return jnp.sum(y[..., -1, 0] ** 2)

jax.grad(loss, argnums=(0, 1))(a, k)
```

Reverse mode moves every initial state it is given as a column of its own.
When a few parameters set the initial states, as a cosmology sets the modes'
initial conditions, those columns can be large and cancel in the physical
combination, which magnifies each column's integration error. Wrap the
function of the few parameters in {py:func}`modax.by_forward_mode`, which
answers reverse mode with a `jax.jacfwd`, a column per parameter.
