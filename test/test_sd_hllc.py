"""Compare fused SD interface fluxes with the staged SuperFV solve."""

import pytest

from spd.sdfb_simulator import SPD_Simulator


@pytest.mark.parametrize("N", [(5,), (4, 3), (4, 3, 2)])
@pytest.mark.parametrize("passives, diffusion", [
    ([], False), (["a", "b"], False), ([], True), (["dye"], True),
])
def test_fused_hllc(N, passives, diffusion):
    cp = pytest.importorskip("cupy")
    sim = SPD_Simulator(
        N=N, p=3, time_integrator="rk3", scheme="SD", riemann_solver_sd="hllc",
        passives=passives, viscosity=diffusion, thdiffusion=diffusion, nu=2e-5, chi=2e-5,
        use_cupy=True, profile=True, verbose=False,
    )
    sim.init_sim()
    sd = sim.ho_scheme
    U = sd.get_solution().copy()
    rng = cp.random.RandomState(42)
    U[...] = rng.uniform(-0.1, 0.1, U.shape)
    U[0] += 1
    U[4] += 3
    for d in sim.dims:
        sd.F_fp[d].fill(0)
    sd.solve_faces(U, ader=False)
    assert sim.timer["interfaces"].n_calls == 0
    assert sim.timer["riemann_solver"].n_calls == len(N)
    fused = {d: sd.F_fp[d].copy() for d in sim.dims}

    sd._fused_hllc = False
    sd.solve_faces(U, ader=False)
    for d in sim.dims:
        cp.testing.assert_allclose(fused[d], sd.F_fp[d], rtol=1e-12, atol=1e-12)
