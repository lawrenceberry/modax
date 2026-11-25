"""GPU-accelerated ODE solvers for massive ensembles of trajectories."""

import jax

# Before anything below traces a JAX function: the solvers work in float64.
jax.config.update("jax_enable_x64", True)

from modax._generated import Regimes  # noqa: E402
from modax._methods import Auto, Rodas4PW, Rodas5P, Tsit5  # noqa: E402
from modax._numba_common import PIDGains  # noqa: E402
from modax._precision import precision, set_precision  # noqa: E402
from modax._solve import (  # noqa: E402
    Table,
    Tabulate,
    by_forward_mode,
    clear_caches,
    solve,
)

__all__ = [
    "Auto",
    "PIDGains",
    "Regimes",
    "Rodas4PW",
    "Rodas5P",
    "Table",
    "Tabulate",
    "Tsit5",
    "by_forward_mode",
    "clear_caches",
    "precision",
    "set_precision",
    "solve",
]
