# CPU against GPU, modax 0.7.0 / DISCO-EB 2.5.0 / DISCO-CMB 0.2.1

Run on 2026-11-30. GPU: calx069, RTX A400, upstream modax 0.7.0 and
DISCO-EB 2.5.0 with DISCO-EB's locked CUDA 13 stack. CPU: M4 Pro, this
branch. `../../README.md` has the numbers.

| File | What |
|---|---|
| `eb_dump.py`, `eb25_gpu.npz`, `eb25_cpu.npz` | `solve_eb` histories, P(k) and its jacobian |
| `cmb_dump.py`, `cmb_gpu_100.npz`, `cmb_cpu_100.npz` | `solve_cmb` on a grid of multipoles to 100 (third argument `100`) |
| `cs2_gpu.py` | the float32 time derivative of the baryon sound speed on the GPU |
| `plain.py` | Rodas5P and Tsit5 on `b' = -a b`: errors and step counts |
| `class_ref.py` | CLASS spectra through DISCO-CMB's own test helper, to compare classy versions |

The GPU's pytest logs are not here yet.
