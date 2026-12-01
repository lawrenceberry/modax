# ruff: noqa: E402, E702
"""Plain double-precision solve of b' = -a b per method: error and step counts.  python plain.py"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import modax

np.set_printoptions(precision=4, linewidth=200)
A = jnp.array([0.4, 1.5, 2.0])[:, None]
T = jnp.linspace(0.0, 2.0, 5)


def f(y, t, p):
    return (-p[0] * y[0],)


for m in (modax.Rodas5P(), modax.Tsit5()):
    for first in (None, 1e-3):
        y, stats = modax.solve(
            f,
            jnp.ones((3, 1)),
            T,
            A,
            method=m,
            rtol=1e-8,
            atol=1e-10,
            first_step=first,
            return_stats=True,
        )
        print(
            type(m).__name__,
            "first_step",
            first,
            {
                k: np.asarray(v).tolist()
                for k, v in (
                    stats._asdict() if hasattr(stats, "_asdict") else dict(stats)
                ).items()
            },
        )
        print(
            "  err",
            np.asarray(y[:, :, 0] - jnp.exp(-A * T))[1],
            "y[1,-1] = %.17g" % float(y[1, -1, 0]),
        )
