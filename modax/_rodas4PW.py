"""The Rodas4PW tableau.

Rodas4PW is Steinebach's adaptation of the fourth-order, L-stable Rodas4P
into a Rosenbrock-W method (OrdinaryDiffEq.jl pull request 3672): nine
stages, ``gamma = 1/4``, an embedded third-order error estimate and a
stiff-aware interpolant of two terms. Rodas5P satisfies the W conditions to
second order only, so an inexact iteration matrix costs it order. Rodas4PW
satisfies them to its full order: it is of order 4 for any matrix in place
of the Jacobian. The generated kernel steps it with the code that steps
Rodas5P (:mod:`modax._generated`).
"""

from __future__ import annotations

# fmt: off
# Rodas4PW coefficients, verbatim from OrdinaryDiffEq.jl's Rodas4PWTableau
# (OrdinaryDiffEqRosenbrockTableaus 2.1.0). In Julia's RodasTableau
# convention stage ``i`` evaluates ``f`` at ``u_i = y + sum_j A[i, j] k_j``
# and solves ``(I/(h*gamma) - J) k_i = f(u_i) + h d_i df/dt + sum_j C[i, j]/h
# k_j``; the step is ``y + sum_i b_i k_i`` with ``b = (A[9, 1:8], 1)``, so it
# is the ninth stage's argument plus the ninth increment, and the embedded
# error is ``k_9`` alone (``btilde = e_9``).
GAMMA = 0.25
N_STAGES = 9

A_ROWS = (
    (),
    (2.0,),
    (2.9351406859394085, -0.2900839547917462),
    (2.5023808526102953, 0.16405393216724992, 0.5533771741907447),
    (3.750686547696225, -3.4281864369523043, 3.040310330969146, 3.9186650053435343),
    (6.144641638053066, -3.5875118429024027, 4.896418320248426, 3.22902579478038,
     1.8769572180937995),
    (7.024950636618132, -0.16004404386219917, 3.011738084182477, 2.6255276779916845,
     1.064210639984151, 1.458733196183423),
    (2.435229134779613, -3.645692955953369, 1.8428193142644484, -1.3604738908042335,
     1.9007297861385437, 1.2049388559324536, 0.5873423923113256),
    (2.435229134779612, -3.6456929559533693, 1.8428193142644478, -1.3604738908042329,
     1.9007297861385437, 1.2049388559324536, 0.5873423923113257, 1.0),
)
C_ROWS = (
    (),
    (-8.0,),
    (0.11431136138808462, 5.111960520884256),
    (-8.68739530736641, -0.21553233254388848, -2.2134894813624935),
    (-10.812900826181544, 5.419387230163944, -6.845923178683723, -5.6022546699245925),
    (-13.17876026787501, 8.4031432262977, -14.402912022742473, -1.8949265796948946,
     -7.507992684163551),
    (2.4245226070350387, 3.916211538629165, 6.334875580590554, -18.204882737666242,
     11.2386753540205, 4.394215434356857),
    (12.966547752453305, 1.6658702157873542, -1.952036642801561, 44.8607385053866,
     -16.33815656155744, -7.339351477557218, 6.415927010710538),
    (-3.4230613926569706, 10.549037870633642, -22.013331787653808, 59.20345912605831,
     -38.48170615459573, -17.83635248514032, 5.0140912391709005, -5.714232814492047),
)
# The stage times c_i, as fractions of the step; the last two are the end point.
C_NODES = (0.0, 0.5, 0.806306160182747, 0.5500769630661511, 0.645123695869199,
           0.7460176197877518, 0.38581216095480647, 1.0, 1.0)
# Time-derivative ("d_i") coefficients of the h*d_i*df/dt stage term
# (Hairer-Wanner II.7); without it the method drops below order 4 when df/dt
# is nonzero. d_8 = d_9 = 0.
D_ROW = (0.25, -0.25, -0.062353072468327386, -0.24498696841659628, -0.3146820705324951,
         -0.16763676372651826, 0.10469903956242915, 0.0, 0.0)
# The stiff-aware interpolant: y(theta) = (1 - theta) y_n + theta (y_{n+1} +
# (1 - theta) (h_1 + theta h_2)) with h_r = sum_i H[r, i] k_i.
H_ROWS = (
    (19.326241878617953, 18.943207258475802, 11.990640119156923, -42.76033014071441,
     23.570367385919752, 11.996875016051995, -3.7778736016207493, 0.10148390967516945,
     -0.6270551105086559),
    (-20.792924064234402, -10.322183190927602, -32.8905146007957, 97.07885073371318,
     -59.78903774380889, -27.711940798533377, 8.498985815232789, -4.4886424302198185,
     -1.745889778976401),
)
# fmt: on

# The step controller: the error order the exponents divide by, and how far a
# step may grow or shrink at once. Order 4 with a third-order embedding, so
# one more than the method's order, as Rodas5P's ORDER is one more than five.
ORDER = 5
FACTOR_MIN = 0.2
FACTOR_MAX = 6.0

# Where the method with an empty matrix, every stage solved against
# ``I / (h gamma)`` alone, is stable on the negative real axis: to ``h
# |lambda| = 2.69``. On the imaginary axis its stability polynomial exceeds
# one from ``h |lambda| = 0.03`` on.
JACOBIAN_FREE_REAL_STABILITY = 2.69
