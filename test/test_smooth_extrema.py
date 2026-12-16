"""Fused SED must preserve the directional minima, including boundary cells."""

import numpy as np
import pytest

from spd.fallback.trouble_detection import smooth_extrema
from spd.sdfb_simulator import SPD_Simulator


@pytest.mark.parametrize("N", [(4,), (4, 3), (4, 3, 2)])
@pytest.mark.parametrize("p", [3, 7])
def test_gpu_smooth_extrema(N, p):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device")

    sim = SPD_Simulator(N=N, p=p, time_integrator="rk3", use_cupy=True)
    fv = sim.lo_scheme
    values = np.random.default_rng(7).normal(size=fv.dm.M.shape)
    values[0] = 1.0
    values[1] = sum(x**2 for x in np.indices(values.shape[1:]))
    expected = smooth_extrema(fv, values)
    sim.init_sim()
    actual = cp.asnumpy(smooth_extrema(fv, cp.asarray(values)))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(actual >= 1, expected >= 1)
