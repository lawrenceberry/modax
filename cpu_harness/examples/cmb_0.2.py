"""DISCO-CMB 0.2.1 on DISCO-EB 2.5.0 on the CPU target: lensed TT, TE and EE of one cosmology.

cpu_harness/disco --modax 0.7 cpu_harness/examples/cmb_0.2.py

The default grid (multipoles to 3400). About 6 GB of memory at its peak.
"""

import time

import jax
import numpy as np
from discocmb import Grid, lensed_spectra, solve_cmb
from discoeb import LCDM

jax.config.update("jax_enable_x64", True)

planck = LCDM.from_density_parameters(
    Omega_m=0.3142, Omega_b=0.0494, H_0=67.32,
    A_s=2.1e-9, n_s=0.966, T_cmb=2.7255, Y_He=0.2454, N_eff=3.046,
)  # fmt: skip
ells = np.array([2, 10, 30, 100, 220, 540, 810, 1200, 2000, 2500])


def timed(f):
    start = time.perf_counter()
    out = f()
    return out, time.perf_counter() - start


def spectra(cosmology):
    _, cl, _ = solve_cmb([cosmology], grid=grid)
    lensed = lensed_spectra(cl, grid)
    return {name: np.asarray(getattr(lensed, name))[0] for name in ("tt", "te", "ee")}


# The grid and its operators come from a fiducial cosmology, once.
grid, setup = timed(lambda: Grid.from_fiducial(planck))
lensed, first = timed(lambda: spectra(planck))
# a cosmology not seen before: nothing of it is cached, nothing compiles
_, fresh = timed(lambda: spectra(planck.replace(omega_c=1.01 * planck.omega_c)))

# C_l is in units of T_cmb^2
scale = ells * (ells + 1) / (2.0 * np.pi) * (2.7255e6) ** 2
print(f"grid {setup:.1f} s, first call {first:.1f} s, a new cosmology {fresh:.2f} s")
print("lensed D_l in muK^2")
print("    l          TT          TE          EE")
for ell, s in zip(ells, scale):
    print(
        f"{ell:5d} {lensed['tt'][ell] * s:11.3f} {lensed['te'][ell] * s:11.4f} {lensed['ee'][ell] * s:11.5f}"
    )
