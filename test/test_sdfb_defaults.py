"""SD fallback uses the same numerical defaults as SuperFV's MOOD setup."""

import numpy as np
import pytest
from superfv import HydroSolver

from spd.fallback.trouble_detection import check_admissibility, neighborhood_extrema, pad_check
from spd.sdfb_simulator import SPD_Simulator


@pytest.mark.parametrize("thermal", [False, True])
def test_rk3_defaults_match_superfv(thermal):
    fv = HydroSolver(p=3, use_MOOD=True, positivity_guard=False, nx=8)
    sd = SPD_Simulator(
        N=(2,), p=3, time_integrator="rk3", passives=["dye"],
        thdiffusion=thermal, init=False, use_cupy=False,
    )
    mood = fv.params.fv_scheme.mood_params
    fallback = sd.lo_scheme
    assert fallback.slope_limiter.limiter == mood.fallback_cascade[0].muscl_params.MUSCL_limiter
    assert fallback.blending == mood.blend_troubles
    assert fallback.tolerance == mood.NAD_params.rtol
    assert fallback.SED == mood.NAD_params.SED_params.use_SED
    assert fallback.NAD_cfl == mood.NAD_params.scale_by_cfl
    assert fallback.min_rho == fv.params.hydro.rho_min
    assert fallback.min_P == fv.params.hydro.P_min
    assert np.isinf(fallback.max_rho)
    assert sd.nu == fv.params.hydro.nu
    assert sd.chi == fv.params.hydro.Chi
    assert fallback.limiting_variables == list(range(6))
    # PAD accepts states above SuperFV's floors without an arbitrary density cap.
    flags = pad_check(
        np.zeros(2), np.array([1e11, 1.]), np.array([1e-11, 1.]),
        fallback.min_rho, fallback.max_rho, fallback.min_P,
    )
    np.testing.assert_array_equal(flags, 0)


def constant(mesh, var):
    return np.full_like(mesh[0], 1. if var in (0, 4) else 0.)


@pytest.mark.parametrize("variable", [1, 2, 3, 5])
def test_default_nad_detects_velocity_and_passive_overshoots(variable):
    sd = SPD_Simulator(
        N=(2,), p=3, time_integrator="rk3", init_fct=constant,
        passives=["dye"], SED=False, use_cupy=False,
    )
    sd.ho_scheme.switch_to_finite_volume(integrate_faces=False)
    fallback = sd.lo_scheme
    fallback.working_arrays()
    candidate = fallback.W_cv.copy()
    candidate[variable, 3] = 0.1
    fallback.dm.U_new[...] = sd.compute_conservatives(candidate)
    fallback.detect_troubles(sd.dt)
    assert fallback.dm.troubles[0, 3] == 1
    assert fallback.dm.troubles.sum() == 1
    assert fallback.dm.theta.max() == 1
    assert np.count_nonzero(fallback.dm.theta) == 1


@pytest.mark.parametrize("shape", [(9,), (7, 9), (5, 7, 9)])
@pytest.mark.parametrize("neighbors", ["1st", "2nd"])
def test_gpu_neighborhood_extrema(shape, neighbors):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device")
    values = np.random.default_rng(42).normal(size=(5, *shape))
    ndim = len(shape)
    interior = (slice(None),) + (slice(1, -1),) * ndim
    expected = neighborhood_extrema(values, ndim, neighbors)
    actual = neighborhood_extrema(cp.asarray(values), ndim, neighbors)
    for gpu, cpu in zip(actual, expected):
        np.testing.assert_array_equal(cp.asnumpy(gpu[interior]), cpu[interior])


@pytest.mark.parametrize("use_cupy", [False, True])
@pytest.mark.parametrize("pad", [False, True])
def test_admissibility_mask(use_cupy, pad):
    xp = pytest.importorskip("cupy") if use_cupy else np
    if use_cupy and not xp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device")
    sd = SPD_Simulator(N=(3, 2), p=3, time_integrator="rk3", PAD=pad, use_cupy=use_cupy)
    sd.init_sim()
    fv = sd.lo_scheme
    W = xp.ones_like(fv.dm.U_new)
    W[1, 0, 0] = W[2, 1, 2] = W[2, 3, 4] = 3.0
    W[0, 2, 1] = W[4, -1, -1] = -1.0
    # Only velocities participate in NAD. PAD must still see density and pressure.
    selected = W[1:3]
    alpha = xp.zeros_like(selected)
    alpha[1, 3, 4] = 1.0
    bounds = xp.zeros_like(fv.dm.M[:2])
    lo = fv.crop(bounds, ngh=fv.Nghc)
    hi = fv.crop(bounds + 2, ngh=fv.Nghc)
    check_admissibility(fv, W, selected, lo, hi, alpha, 0.0)
    expected = xp.zeros_like(fv.dm.troubles)
    expected[0, 0, 0] = expected[0, 1, 2] = 1
    if pad:
        expected[0, 2, 1] = expected[0, -1, -1] = 1
    xp.testing.assert_array_equal(fv.dm.troubles, expected)
