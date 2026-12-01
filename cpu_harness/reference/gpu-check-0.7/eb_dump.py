# ruff: noqa: E402, E702
"""solve_eb histories and P(k) with its derivative for one LCDM cosmology, saved.

python eb_dump.py OUT.npz
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from discoeb import LCDM, solve_eb
from discoeb.observables.power_spectrum import matter_power_spectrum

C = LCDM.from_density_parameters(
    Omega_m=0.3142,
    Omega_b=0.0494,
    H_0=67.32,
    A_s=2.1e-9,
    n_s=0.966,
    T_cmb=2.7255,
    Y_He=0.2454,
    N_eff=3.046,
)
K = np.geomspace(1e-4, 1.0, 32)
A = np.array([1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0])
KEEP = ("delta_c", "delta_b", "R")
t = time.time()
v = solve_eb(C, K, A, keep=KEEP)
print("first", round(time.time() - t, 2), v.shape, v.dtype)
t = time.time()
v = solve_eb(C, K, A, keep=KEEP)
print("warm", round(time.time() - t, 3))


def pk(theta):
    c = C.replace(omega_c=theta[0], omega_b=theta[1])
    w = solve_eb(c, K, [1.0], keep=("delta_c", "delta_b"))
    dc, db = jnp.unstack(w[0, :, :, -1])
    return matter_power_spectrum(
        K,
        delta_c=dc,
        delta_b=db,
        omega_c=c.omega_c,
        omega_b=c.omega_b,
        A_s=c.A_s,
        n_s=c.n_s,
        k_p=c.k_p,
    )


theta = jnp.asarray([float(C.omega_c), float(C.omega_b)])
t = time.time()
p = pk(theta)
jac = jax.jacfwd(pk)(theta)
print("pk + jac first", round(time.time() - t, 2))
t = time.time()
jac = jax.jacfwd(pk)(theta)
print("jac warm", round(time.time() - t, 3))
np.savez(
    sys.argv[1], hist=np.asarray(v, np.float64), pk=np.asarray(p), jac=np.asarray(jac)
)
print(np.asarray(p)[::8])
print(np.asarray(jac)[::8])
