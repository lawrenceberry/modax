"""GPU-accelerated ODE solvers for massive ensembles of trajectories."""

import jax

# Before anything below traces a JAX function: the solvers work in float64.
jax.config.update("jax_enable_x64", True)

from modax import _precision  # noqa: E402
from modax._hierarchy import Block, Hierarchy  # noqa: E402
from modax._methods import Auto, Rodas5P, Tsit5  # noqa: E402
from modax._numba_common import PIDGains  # noqa: E402
from modax._precision import set_precision  # noqa: E402
from modax._solve import clear_caches, solve  # noqa: E402

__all__ = [
    "Auto",
    "Block",
    "Hierarchy",
    "PIDGains",
    "Rodas5P",
    "Tsit5",
    "clear_caches",
    "precision",
    "set_precision",
    "solve",
]


def __getattr__(name: str) -> str:
    # ``modax.precision`` reads the setting in force, like a property: a module has none,
    # and a name bound at import would keep the value it had then.
    if name == "precision":
        return _precision.precision()
    raise AttributeError(f"module 'modax' has no attribute {name!r}")
