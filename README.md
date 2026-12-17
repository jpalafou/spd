# spd
Spectral Difference method with a-posteriori limiting.

Hydrodynamic HLLC and LLF fluxes use SuperFV's NumPy/CuPy kernels. For a
local checkout of SuperFV alongside this repository, install both with:

```bash
python -m pip install -e ../superfv -e .
```

These kernels use SuperFV's sound-speed treatment rather than SPD's `min_c2` floor.

Set `wave_speed_capping=True` on `SPD_Simulator` to cap LLF wave speeds at
`cfl_coeff * (h[dim] / n[dim]) / dt` in SD and FV fluxes, including fallback.
It defaults to `False`. Select `riemann_solver_sd="llf"` and/or
`riemann_solver_fv="llf"` for the fluxes you want capped. Capped hydro LLF
uses SPD's solver and `min_c2` floor; other Riemann solvers are unaffected.

Set `fallback="first-order"` on `SPD_Simulator` to pass adjacent subcell
averages to the FV Riemann solver at fallback faces. Omitting `fallback`
selects MUSCL for Runge-Kutta and MUSCL-Hancock for ADER.

Set `slope_limiter="pp2d"` for the positivity-preserving 2D MUSCL limiter
on `FV_Simulator` or `SPD_Simulator` (including SD fallback). It requires two
dimensions and works with MUSCL and MUSCL-Hancock on NumPy and CuPy.
Both directional slopes share a factor from the full 3x3 stencil, with cell
widths accounting for unequal SD subcells. On uniform meshes this matches
SuperFV's `MUSCL_limiter="pp2d", use_SED=False`, including its `1e-20`
tolerance. The spatial reconstruction preserves the stencil bounds to that
tolerance; this alone does not guarantee positivity after the Hancock
predictor or a full time update.

For viscous MUSCL-Hancock comparisons on a uniform FV mesh, opt in to
SuperFV's second-order diffusion fluxes:

```python
from spd.sdfb_simulator import SPD_Simulator

sim = SPD_Simulator(
    scheme="FV", time_integrator="rk1", superfv_viscosity=True,
    viscosity=True, nu=1e-3, slope_limiter="moncen", riemann_solver_fv="hllc",
)
```

The option is also available on `FV_Simulator` with `scheme="MUSCL-Hancock"`
and `time_integrator="rk1"`. It is disabled by default and rejects SD,
fallback blending, and multistage time integration. Diffusion uses the
cell-centered state before the Hancock predictor. Match initial cell averages,
boundary conditions, limiter, Riemann solver, and timesteps when comparing codes.
Enabled thermal diffusion follows the same path; passive diffusivity remains `nu`.

## Documentation

Build Sphinx docs from repository root:

```bash
python -m pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
