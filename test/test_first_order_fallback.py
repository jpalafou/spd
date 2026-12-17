import numpy as np
import pytest

from spd.sdfb_simulator import SPD_Simulator


@pytest.mark.parametrize("integrator, default", [("rk3", "MUSCL"), ("ader", "MUSCL-Hancock")])
def test_first_order_fallback(integrator, default):
    options = dict(N=(3, 2), p=2, time_integrator=integrator, use_cupy=False)
    assert SPD_Simulator(init=False, **options).lo_scheme.scheme == default
    sim = SPD_Simulator(fallback="first-order", godunov=True, **options)
    sim.init_sim()
    fv = sim.lo_scheme
    M = fv.dm.M
    M[...] = np.random.default_rng(42).uniform(1, 2, M.shape)
    fv.compute_fluxes_from_ghosts(fv.F_fp_FB, sim.dt)
    g = fv.Nghc
    np.testing.assert_array_equal(fv.ML_fp["x"], M[:, g:-g, g-1:-g])
    np.testing.assert_array_equal(fv.MR_fp["x"], M[:, g:-g, g:1-g])
    np.testing.assert_array_equal(fv.ML_fp["y"], M[:, g-1:-g, g:-g])
    np.testing.assert_array_equal(fv.MR_fp["y"], M[:, g:1-g, g:-g])
    sim.perform_update()
    assert np.isfinite(sim.dm.U_cv).all()
