# ruff: noqa: E402, E702
"""solve_cmb for the two cosmologies of DISCO-CMB's test_spectra_match_class, saved.

    python cmb_dump.py TESTS_DIR OUT.npz [LMAX]

With LMAX the grid projects only ELL_NODES up to it (a 4 GB card cannot hold
the default tables) and the lensing convolution is left out.
"""

import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
from cosmologies import _perturbed_cosmologies, cosmologies_of
from discocmb import Grid, lensed_spectra, solve_cmb
from discocmb.grids._grids import ELL_NODES
from discoeb import LCDM

lmax = int(sys.argv[3]) if len(sys.argv) > 3 else None
batch = cosmologies_of(LCDM, _perturbed_cosmologies(2))
t = time.time()
grid = Grid.from_fiducial(
    batch[0], **({"ells": ELL_NODES[ELL_NODES <= lmax]} if lmax else {})
)
print("grid", round(time.time() - t, 2), "s")
for label in ("first", "warm"):
    t = time.time()
    _, cl, _ = solve_cmb(batch, grid=grid)
    out = {n: np.asarray(getattr(cl, n)) for n in ("tt", "te", "ee", "pp")}
    if not lmax:
        lensed = lensed_spectra(cl, grid)
        out |= {
            "l" + n: np.asarray(getattr(lensed, n)) for n in ("tt", "te", "ee", "bb")
        }
    print(
        label,
        round(time.time() - t, 2),
        "s",
        {k: (v.shape, str(v.dtype)) for k, v in out.items()},
    )
np.savez(sys.argv[2], **out)
