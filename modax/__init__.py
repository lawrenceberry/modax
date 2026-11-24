"""GPU-accelerated ODE solvers for massive ensembles of trajectories."""

import jax

# Before anything below traces a JAX function: the solvers work in float64.
jax.config.update("jax_enable_x64", True)

import modax._single  # noqa: E402,F401  the experiment: every real in the kernels is float32
from modax._hierarchy import Block, Hierarchy, Regimes  # noqa: E402
from modax._methods import Auto, Rodas5P, Tsit5  # noqa: E402
from modax._numba_common import PIDGains  # noqa: E402
from modax._solve import SharedBlock, clear_caches, solve  # noqa: E402

__all__ = [
    "Auto",
    "Block",
    "Hierarchy",
    "PIDGains",
    "Regimes",
    "Rodas5P",
    "SharedBlock",
    "Tsit5",
    "clear_caches",
    "solve",
]
