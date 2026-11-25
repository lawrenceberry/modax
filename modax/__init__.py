"""GPU-accelerated ODE solvers for massive ensembles of trajectories."""

import jax

# Before anything below traces a JAX function: the solvers work in float64.
jax.config.update("jax_enable_x64", True)

from modax._hierarchy import Block, Hierarchy, Regimes  # noqa: E402
from modax._methods import Auto, Rodas5P, Tsit5  # noqa: E402
from modax._numba_common import PIDGains  # noqa: E402
from modax._precision import precision, set_precision  # noqa: E402
from modax._solve import clear_caches, solve  # noqa: E402

__all__ = [
    "Auto",
    "Block",
    "Hierarchy",
    "PIDGains",
    "Regimes",
    "Rodas5P",
    "Tsit5",
    "clear_caches",
    "precision",
    "set_precision",
    "solve",
]
