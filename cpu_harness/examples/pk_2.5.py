"""DISCO-EB 2.5.0 on the CPU target: P(k) and its derivative in two parameters.

cpu_harness/disco --modax 0.7 cpu_harness/examples/pk_2.5.py

DISCO-EB's public API only, as a script written for a GPU would use it.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from discoeb import LCDM, solve_eb
from discoeb.observables.power_spectrum import matter_power_spectrum

jax.config.update("jax_enable_x64", True)

planck = LCDM.from_density_parameters(
    Omega_m=0.3142, Omega_b=0.0494, H_0=67.32,
    A_s=2.1e-9, n_s=0.966, T_cmb=2.7255, Y_He=0.2454, N_eff=3.046,
)  # fmt: skip
k = np.geomspace(1e-4, 1.0, 32)


def pk(theta):
    c = planck.replace(omega_c=theta[0], omega_b=theta[1])
    v = solve_eb(c, k, [1.0], keep=("delta_c", "delta_b"))
    delta_c, delta_b = jnp.unstack(v[0, :, :, -1])
    return matter_power_spectrum(
        k, delta_c=delta_c, delta_b=delta_b, omega_c=c.omega_c, omega_b=c.omega_b,
        A_s=c.A_s, n_s=c.n_s, k_p=c.k_p,
    )  # fmt: skip


def timed(f):
    start = time.perf_counter()
    out = jax.block_until_ready(f())
    return out, time.perf_counter() - start


theta = jnp.asarray([float(planck.omega_c), float(planck.omega_b)])
p, first = timed(lambda: pk(theta))
_, warm = timed(lambda: pk(theta))
jacobian, first_jac = timed(lambda: jax.jacfwd(pk)(theta))
_, warm_jac = timed(lambda: jax.jacfwd(pk)(theta))

peak = int(np.argmax(p))
print(f"P(k): first call {first:.1f} s, warm {warm:.3f} s")
print(
    f"jacfwd in (omega_c, omega_b): first call {first_jac:.1f} s, warm {warm_jac:.3f} s"
)
print(f"peak: k = {k[peak]:.4g} / Mpc, P = {float(p[peak]):.6g} Mpc^3")
print(
    f"dP/d omega_c = {float(jacobian[peak, 0]):.6g}, dP/d omega_b = {float(jacobian[peak, 1]):.6g}"
)
