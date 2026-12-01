# ruff: noqa: E402, E702
"""CLASS spectra of test_lensing's two cosmologies, through the test's own _class_spectra, saved.

python class_ref.py TESTS_DIR OUT.npz
"""

import importlib.metadata
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from cosmologies import _perturbed_cosmologies
from test_lensing import _class_spectra

out = {}
for i, param in enumerate(_perturbed_cosmologies(2)):
    unlensed, lensed = _class_spectra(param)
    out |= {f"{n}{i}": v for n, v in unlensed.items()} | {
        f"l{n}{i}": v for n, v in lensed.items()
    }
np.savez(sys.argv[2], **out)
print("classy", importlib.metadata.version("classy"))
