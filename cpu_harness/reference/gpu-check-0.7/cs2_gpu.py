# ruff: noqa: E402, E702
"""The float32 Enzyme time derivative of DISCO-EB's cs2 (and others) on the GPU at early a.

python cs2_gpu.py P_BG.npy NAME...
"""

import sys

import numpy as np
from discoeb import LCDM
from discoeb.solver import _kernel as K
from numba_cuda_mlir import cuda

import modax
from modax import _sensitivity

modax.set_precision("single")
print("precision", modax.precision if hasattr(modax, "precision") else "?")
R = np.float32
p = np.load(sys.argv[1]).astype(R)
model, kern = K.joint_kernel(LCDM)
cols = K._parameter_layout(
    LCDM.resolved() if hasattr(LCDM, "resolved") else LCDM, ()
).columns
bg, others = model.stages()
A = np.array([2e-7, 1e-6, 1e-5, 1e-4, 1e-3], R)
for name in sys.argv[2:]:
    fn = model.build_function(
        (name,), inputs=("y", "a"), params=cols, states=bg, name="probe_" + name
    )
    tan = _sensitivity.make_tangent(fn, 1, 5, p.size)

    @cuda.jit
    def go(res, ys, a, p, dy, dp):
        for i in range(a.size):
            tan(res[i], ys[i], a[i], p, dy, np.float32(1.0), dp)

    ys = np.tile(np.array([9.268221e-02, 0.0, 1.0, 2.0, 0.0], R), (A.size, 1))
    ys[:, 4] = 2.7255 / A
    res = cuda.to_device(np.zeros((A.size, 1), R))
    go[1, 1](
        res,
        cuda.to_device(ys),
        cuda.to_device(A),
        cuda.to_device(p),
        cuda.to_device(np.zeros(5, R)),
        cuda.to_device(np.zeros_like(p)),
    )
    print(name, "d/da at a =", A, "->", res.copy_to_host().ravel())
