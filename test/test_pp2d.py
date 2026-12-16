"""PP2D reconstruction bounds and parity with SuperFV (without SED)."""

from itertools import product

import numpy as np
import pytest
from superfv import HydroSolver
from superfv.slope_limiting.muscl import compute_MUSCL_slopes

from spd.finite_volume.fv_simulator import FV_Simulator
from spd.finite_volume.muscl import Slope_limiter
from spd.numerics.slicing import crop_fv
from spd.sdfb_simulator import SPD_Simulator


@pytest.fixture(params=["numpy", "cupy"])
def xp(request):
    return np if request.param == "numpy" else pytest.importorskip("cupy")


def asnumpy(a, xp):
    return a if xp is np else xp.asnumpy(a)


@pytest.mark.parametrize("dims", ["xy", "xz", "yz"])
def test_pp2d_matches_reference_and_superfv(dims, xp):
    rng = np.random.default_rng(42)
    values = rng.uniform(0.1, 2, (6, 9, 11))
    values[0] = 1  # Constant: no divide-by-zero or NaNs.
    y, x = np.indices(values.shape[-2:])
    values[1] = 1 + 0.2 * x - 0.1 * y  # Affine: retain centered slopes.
    values[2] *= 1e-22  # Exercise SuperFV's absolute epsilon tolerance.
    values[3, 4, 5] = 0  # Local extremum with unequal one-sided slopes.
    values[4] = -values[4]
    center = values[:, 1:-1, 1:-1]
    windows = np.lib.stride_tricks.sliding_window_view(values, (3, 3), axis=(-2, -1))
    radius = np.minimum(
        np.maximum(center - windows.min(axis=(-2, -1)), 1e-20),
        np.maximum(windows.max(axis=(-2, -1)) - center, 1e-20),
    )
    centered = np.stack([
        0.5 * (values[:, 1:-1, 2:] - values[:, 1:-1, :-2]),
        0.5 * (values[:, 2:, 1:-1] - values[:, :-2, 1:-1]),
    ])
    excursion = 0.5 * np.abs(centered).sum(axis=0)
    theta = np.ones_like(center)
    np.divide(radius, excursion, out=theta, where=excursion > 0)
    expected = centered * np.minimum(theta, 1)

    # SuperFV uses (variable, x, y, z); SPD uses (variable, y, x).
    shape = (6,) + tuple(11 if d == dims[0] else 9 if d == dims[1] else 1 for d in "xyz")
    u = xp.asarray(values.transpose(0, 2, 1).reshape(shape))
    valid = (slice(None),) + tuple(slice(1, -1) if d in dims else slice(None) for d in "xyz")
    widths = (0.2, 0.3)
    h_cv = (xp.full((1, 10), widths[0]), xp.full((8, 1), widths[1]))
    h_fp = (xp.full((1, 11), widths[0]), xp.full((9, 1), widths[1]))
    for axis, dim in enumerate(dims):
        slopes = xp.zeros_like(u)
        # SuperFV evaluates undefined outer ghost layers; only `valid` is used.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            compute_MUSCL_slopes(u, None, slopes, dim, tuple(dims), "pp2d")
        actual = asnumpy(slopes[valid], xp).reshape(6, 9, 7).transpose(0, 2, 1)
        np.testing.assert_allclose(actual, expected[axis], rtol=2e-14, atol=1e-36)

        slope = Slope_limiter("pp2d").compute_slopes(xp.asarray(values), h_cv, h_fp, axis)
        actual = 2 * asnumpy(slope[crop_fv(None, None, axis, 2, 1)], xp)
        np.testing.assert_allclose(actual, expected[axis], rtol=2e-14, atol=1e-36)

    for sx, sy in product([-1, 1], repeat=2):
        corner = center + 0.5 * (sx * expected[0] + sy * expected[1])
        tol = 1.01e-20 + 2e-15 * np.abs(center)
        assert np.all(corner >= windows.min(axis=(-2, -1)) - tol)
        assert np.all(corner <= windows.max(axis=(-2, -1)) + tol)


@pytest.mark.parametrize("scheme", ["MUSCL", "MUSCL-Hancock"])
def test_pp2d_updates_match_superfv(scheme, xp):
    sd = FV_Simulator(
        N=(8, 6), scheme=scheme, time_integrator="rk1", slope_limiter="pp2d",
        riemann_solver_fv="hllc", use_cupy=xp is not np,
    )
    fv = HydroSolver(
        nx=8, ny=6, p=1, use_MUSCL=True, use_SED=False, MUSCL_limiter="pp2d",
        riemann_solver="hllc", cupy=xp is not np,
    )
    sd.init_sim()
    W = xp.asarray(np.random.default_rng(42).uniform(0.8, 1.2, sd.dm.W_cv.shape))
    W[1:4] -= 1
    sd.compute_conservatives(W, U=sd.dm.U_cv)
    sd.compute_primitives(sd.dm.U_cv, W=sd.dm.W_cv)
    layout = lambda a: a.transpose(0, 2, 1)[..., None]
    fv.arrays["u"][...] = layout(sd.dm.U_cv)
    dt = 1e-3
    for _ in range(3):
        fv.arrays["u"][...] += dt * fv.f(fv.t, fv.arrays["u"], dt, hancock=scheme == "MUSCL-Hancock")
        fv.t += dt
        sd.dt = sd.scheme.dt = dt
        sd.perform_update()
        np.testing.assert_allclose(
            asnumpy(layout(sd.dm.U_cv), xp), asnumpy(fv.arrays["u"], xp),
            rtol=2e-14, atol=2e-14,
        )


@pytest.mark.parametrize("fallback", ["MUSCL", "MUSCL-Hancock"])
def test_pp2d_on_unequal_sd_subcells(fallback, xp):
    sd = SPD_Simulator(
        N=(3, 2), p=3, time_integrator="rk2", fallback=fallback,
        slope_limiter="pp2d", SED=False, use_cupy=xp is not np,
    )
    sd.init_sim()
    fv = sd.lo_scheme
    x, y = fv.centers["x"], fv.centers["y"]
    assert np.ptp(asnumpy(fv.h_fp["x"], xp)) > 0
    M = 4 + 0.2 * x[None, None, :] - 0.3 * y[None, :, None]
    for axis, slope in enumerate([0.2, -0.3]):
        gradient = fv.compute_gradients(M, axis)
        actual = asnumpy(gradient[crop_fv(None, None, axis, 2, 1)], xp)
        np.testing.assert_allclose(actual, slope, atol=1e-13)

    values = np.random.default_rng(4).uniform(0.01, 2, fv.dm.M.shape)
    half_slopes = [
        asnumpy(fv.compute_slopes(xp.asarray(values), axis)[crop_fv(None, None, axis, 2, 1)], xp)
        for axis in range(2)
    ]
    windows = np.lib.stride_tricks.sliding_window_view(values, (3, 3), axis=(-2, -1))
    for sx, sy in product([-1, 1], repeat=2):
        corner = values[..., 1:-1, 1:-1] + sx * half_slopes[0] + sy * half_slopes[1]
        assert np.all(corner >= windows.min(axis=(-2, -1)) - 1e-15)
        assert np.all(corner <= windows.max(axis=(-2, -1)) + 1e-15)
    if fallback == "MUSCL":
        fv.dm.M[...] = xp.asarray(values)
        fv.fluxes(fv, fv.F_fp_FB, sd.dt)
        for dim, axis in fv.dims.items():
            slopes = fv.compute_slopes(fv.dm.M, axis)
            xp.testing.assert_array_equal(fv.ML_fp[dim], fv.interpolate_L(fv.dm.M, slopes, axis))
            xp.testing.assert_array_equal(fv.MR_fp[dim], fv.interpolate_R(fv.dm.M, slopes, axis))

    # Exercise the nonuniform fallback through a complete update.
    sd.perform_update()
    assert np.isfinite(asnumpy(sd.dm.U_cv, xp)).all()


@pytest.mark.parametrize("N", [(4,), (4, 3, 2)])
@pytest.mark.parametrize("driver", [FV_Simulator, SPD_Simulator])
def test_pp2d_requires_two_dimensions(N, driver):
    with pytest.raises(ValueError, match="PP2D.*two dimensions"):
        driver(N=N, slope_limiter="pp2d", time_integrator="rk1", use_cupy=False)
