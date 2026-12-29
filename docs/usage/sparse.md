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

Some stiff systems contain a block of equations that couples one way to many
other components in the state. modax can integrate such a system as several
*blocks*, each with its own steps and, if need be, its own method, instead
of as one system.

```python
import math
import modax
from modax import Block

def thermal(y, t, p):                      # an upstream block: states y, parameters p
    return (-p[0] * y[0] + math.cos(t),)

def published(y, t, p):                    # what downstream blocks require of it
    return (math.sin(y[0]), y[0] * t)

def main_rhs(y, t, p, u):                  # u: the upstream outputs at t, in order
    return (-p[1] * (y[0] - u[0]) + u[1],)

driver = Block(thermal, save_hook=published)
main = Block(main_rhs, reads=driver)
q, y = modax.solve([driver, main], (y0_driver, y0_main), t_span, params)
```

A {py:class}`modax.Block` is a set of states with a right-hand side of its
own. It may `read` other blocks, whose outputs it receives at `t` as the
tuple `u` (block after block, in the order of `reads`). A block's outputs
are its save hook's quantities, or its states when it has no hook. The
blocks form a directed acyclic graph: nothing feeds back. `solve` takes them
as a list in any order, with one `y0` per block, and returns one result per
block in the same order. Every block reads `params` as the same row, and
each carries its own `sparsity`, the pattern of its right-hand side with
respect to its own states.

Each block may use a different method, and the blocks step independently:

```python
from modax import Block, Rodas5P, Tsit5

background = Block(expansion, save_hook=rates, method=Tsit5())
thermal = Block(recombination, reads=background, save_hook=opacity,
                method=Rodas5P())
main = Block(boltzmann, reads=(background, thermal), sparsity=pattern,
             method=Rodas5P(lu_precision="fp32"))

blocks = [background, thermal, main]
sol = modax.solve(blocks, (y0_bg, y0_th, y0_main), t_span, params,
                  rtol=1e-4, atol=1e-4)
```

All the blocks run in one kernel launch, and a reader waits only for the
upstream steps its next step needs. Between two of a block's steps its
readers see the cubic Hermite polynomial through its outputs and their exact
slopes, so the block's own step control sets their accuracy. A reader
evaluates that polynomial at every time its method evaluates the right-hand
side, so a change upstream inside a long step reaches its error estimate.

That estimate watches the reader's state. A sharp change upstream that hardly
moves the state, but matters to its derivative in a parameter, can still pass
within a step or two. `sens_error_control="scaled"` holds each derivative to
the tolerance relative to its own size, so that the steps resolve it
([gradients](gradients.md)). `Block(..., sens_error_control=...)` overrides it for one block.
