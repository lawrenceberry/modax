import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


def _have_cuda() -> bool:
    try:
        from modax._target import cuda
    except ImportError:
        return False
    return bool(cuda.is_available())


def _build_numba_callbacks():
    from modax._target import cuda

    @cuda.jit(device=True)
    def decay_device(y, t, p):
        return (-p[0] * y[0],)

    return decay_device


def _plain_numba_decay(y, t, p):
    return (-p[0] * y[0],)


def _solver_cases():
    if not _have_cuda():
        return []

    from modax import Rodas5P, Tsit5, solve

    decay = _build_numba_callbacks()
    return [
        ("tsit5", solve, (decay,), {"method": Tsit5()}),
        ("rodas5P", solve, (decay,), {"method": Rodas5P()}),
    ]


_SOLVER_CASES = _solver_cases()


@pytest.mark.skipif(not _have_cuda(), reason="numba_cuda_mlir unavailable")
@pytest.mark.parametrize(
    ("name", "solve_fn", "args", "kwargs"),
    _SOLVER_CASES,
)
def test_solver_vmap_over_params_matches_native_ensemble(name, solve_fn, args, kwargs):
    del name
    y0 = jnp.array([1.0])
    t_span = jnp.array([0.0, 0.5, 1.0])
    params = jnp.array([[0.5], [1.0], [2.0], [4.0]])
    solve_kwargs = {
        "rtol": 1e-5,
        "atol": 1e-7,
        "first_step": 0.1,
        "max_steps": 256,
        **kwargs,
    }

    direct = solve_fn(*args, y0, t_span, params, **solve_kwargs)
    vmapped = jax.vmap(lambda p: solve_fn(*args, y0, t_span, p, **solve_kwargs))(params)

    np.testing.assert_allclose(vmapped[:, 0], direct, rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not _have_cuda(), reason="numba_cuda_mlir unavailable")
@pytest.mark.parametrize(
    ("name", "solve_fn", "args", "kwargs"),
    _SOLVER_CASES,
)
def test_solver_vmap_over_y0_and_params_matches_native_ensemble(
    name, solve_fn, args, kwargs
):
    del name
    y0s = jnp.array([[1.0], [2.0], [3.0], [4.0]])
    t_span = jnp.array([0.0, 0.5, 1.0])
    params = jnp.array([[0.5], [1.0], [2.0], [4.0]])
    solve_kwargs = {
        "rtol": 1e-5,
        "atol": 1e-7,
        "first_step": 0.1,
        "max_steps": 256,
        **kwargs,
    }

    direct = solve_fn(*args, y0s, t_span, params, **solve_kwargs)
    vmapped = jax.vmap(lambda y0, p: solve_fn(*args, y0, t_span, p, **solve_kwargs))(
        y0s, params
    )

    np.testing.assert_allclose(vmapped[:, 0], direct, rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not _have_cuda(), reason="numba_cuda_mlir unavailable")
def test_solvers_auto_jit_plain_python_callbacks():
    from modax import Tsit5, solve

    y0 = np.array([1.0], dtype=np.float64)
    t_span = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    params = np.array([[0.5], [1.0], [2.0]], dtype=np.float64)
    solve_kwargs = {
        "rtol": 1e-5,
        "atol": 1e-7,
        "first_step": 0.1,
        "max_steps": 256,
    }
    expected = y0[0] * np.exp(-params[:, 0, None] * t_span[None, :])

    tsit5_sol = solve(
        _plain_numba_decay, y0, t_span, params, method=Tsit5(), **solve_kwargs
    )
    rodas5P_sol = solve(
        _plain_numba_decay,
        y0,
        t_span,
        params,
        **solve_kwargs,
    )
    np.testing.assert_allclose(tsit5_sol[:, :, 0], expected, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(rodas5P_sol[:, :, 0], expected, rtol=2e-5, atol=2e-7)


@pytest.mark.skipif(not _have_cuda(), reason="numba_cuda_mlir unavailable")
def test_solver_vmap_return_stats_shapes():
    from modax import solve

    decay = _build_numba_callbacks()

    y0 = jnp.array([1.0])
    t_span = jnp.array([0.0, 0.5, 1.0])
    params = jnp.array([[0.5], [1.0], [2.0], [4.0]])

    _, stats = jax.vmap(
        lambda p: solve(
            decay,
            y0,
            t_span,
            p,
            rtol=1e-5,
            atol=1e-7,
            first_step=0.1,
            max_steps=256,
            return_stats=True,
        )
    )(params)

    assert stats["accepted_steps"].shape == (params.shape[0], 1)
    assert stats["rejected_steps"].shape == (params.shape[0], 1)
    assert stats["loop_steps"].shape == (params.shape[0], 1)


def _robertson(y, t, p):
    return (
        -p[0] * y[0] + p[1] * y[1] * y[2],
        p[0] * y[0] - p[1] * y[1] * y[2] - p[2] * y[1] ** 2,
        p[2] * y[1] ** 2,
    )


@pytest.mark.skipif(not _have_cuda(), reason="numba_cuda_mlir unavailable")
def test_per_trajectory_error_weights_repeat_under_vmap():
    """A mapped launch holds ``B`` ensembles of ``N`` and the weights ``N`` rows.

    The kernel reads a weights row per trajectory and checks no bound, so
    the rows of one ensemble repeat for each mapped one, ensemble ``b``'s
    trajectory ``i`` at row ``b N + i``. The weights differ from row to row,
    so any other order would change the steps: each mapped row then takes
    exactly the steps, and gives the derivative, of its own unmapped call.
    """
    from modax import Rodas5P, solve

    n, b = 4, 3
    rng = np.random.default_rng(7)
    base = np.array([0.04, 1.0e4, 3.0e7]) * (1.0 + 0.2 * rng.random((n, 3)))
    y0 = np.tile([1.0, 0.0, 0.0], (n, 1))
    times = np.array([0.0, 1.0e-2, 1.0, 1.0e2])
    weights = np.array(
        [[1.0, 1.0, 1.0], [0.1, 1.0, 1.0], [1.0, 0.01, 1.0], [1.0, 1.0, 0.0]]
    )
    scales = jnp.asarray(1.0 + 0.05 * np.arange(b))[:, None] * jnp.ones((b, 3))

    def final(scale):
        hist, stats = solve(
            _robertson,
            y0,
            times,
            base * scale,
            error_weights=weights,
            return_stats=True,
            rtol=1e-6,
            atol=1e-10,
            method=Rodas5P(lu_precision="fp64"),
        )
        return hist[:, -1], stats["accepted_steps"]

    jac = jax.jacfwd(final, has_aux=True)
    mapped, mapped_steps = jax.vmap(jac)(scales)
    for row in range(b):
        alone, alone_steps = jac(scales[row])
        np.testing.assert_array_equal(
            np.asarray(mapped_steps[row]), np.asarray(alone_steps)
        )
        np.testing.assert_array_equal(np.asarray(mapped[row]), np.asarray(alone))
    # the weights do set the steps: without them the trajectories step alike
    assert len(set(np.asarray(mapped_steps[0]).tolist())) > 1


@pytest.mark.skipif(not _have_cuda(), reason="numba_cuda_mlir unavailable")
@pytest.mark.parametrize(
    "weights, message",
    [
        (np.ones((3, 3)), "3 rows, the launch 4 trajectories"),
        (np.ones((4, 2)), r"must be \(3,\) or \(N, 3\)"),
        (np.ones(2), r"must be \(3,\) or \(N, 3\)"),
    ],
)
def test_error_weights_of_another_shape_are_refused(weights, message):
    from modax import solve

    y0 = np.tile([1.0, 0.0, 0.0], (4, 1))
    params = np.tile([0.04, 1.0e4, 3.0e7], (4, 1))
    with pytest.raises(ValueError, match=message):
        solve(_robertson, y0, np.array([0.0, 1.0]), params, error_weights=weights)
