"""Fused HLLC fluxes at SD element interfaces on the GPU."""

from functools import lru_cache
from math import prod

from superfv.riemann_solvers import get_riemann_solver

from spd.runtime.gpu import cp


@lru_cache(maxsize=64)
def _kernel(shape, dim, npassive):
    # Flux-point layout: (variable, ..., normal element, ..., normal point, ...).
    # The interface grid adds one normal element and removes the normal point axis.
    ndim = (len(shape) - 1) // 2
    axis = ndim - "xyz".index(dim)
    point = axis + ndim
    ne = shape[axis]
    nf = shape[point]
    stride = prod(shape[point + 1:])
    inner = prod(shape[axis + 1:point]) * stride
    volume = prod(shape[1:])
    boundary = volume // (ne * nf)
    count = boundary * (ne + 1)
    normal = "xyz".index(dim) + 1
    t1, t2 = (k for k in (1, 2, 3) if k != normal)
    nvar = shape[0]
    # Temperature is diagnostic. Only hydro and passive densities enter HLLC.
    advected = 5 + npassive
    passives = "\n".join(
        f"const double passl{i} = w[0][{5+i}] / rhol, passr{i} = w[1][{5+i}] / rhor; "
        f"double& Fpass{i} = flux[{5+i}];"
        for i in range(npassive)
    )
    hllc = get_riemann_solver("hllc", npassive).cuda_elementwise_kernel_body(npassive)
    source = f"""
    extern "C" __global__ void sd_hllc(
        const double* U, const double* bc, double* F, double gamma
    ) {{
        const long long i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {count}) return;
        const int outer = i / {inner * (ne + 1)};
        const int face = i / {inner} % {ne + 1};
        const int b = outer * {inner} + i % {inner};
        // Insert the normal point axis at its left endpoint.
        const long long cell = (outer * {ne} + face) * {inner} + i % {inner};
        const long long right = cell / {stride} * {stride * nf} + cell % {stride};
        const long long left = right - {inner * nf} + {stride * (nf - 1)};

        double w[2][{advected}];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {{
            const bool exterior = s ? face == {ne} : face == 0;
            const long long offset = s ? right : left;
            #pragma unroll
            for (int k = 0; k < {advected}; ++k)
                w[s][k] = exterior ? bc[({nvar}*s+k)*{boundary}LL + b]
                                   : U[k*{volume}LL + offset];
            double* q = w[s];
            q[1] /= q[0];
            q[2] /= q[0];
            q[3] /= q[0];
            q[4] = (gamma-1) * (q[4] - 0.5*q[0]*(q[1]*q[1]+q[2]*q[2]+q[3]*q[3]));
        }}
        const double rhol = w[0][0], rhor = w[1][0], Pl = w[0][4], Pr = w[1][4];
        const double v1l = w[0][{normal}], v1r = w[1][{normal}];
        const double v2l = w[0][{t1}], v2r = w[1][{t1}];
        const double v3l = w[0][{t2}], v3r = w[1][{t2}];
        const bool isothermal = false;
        const double iso_cs = 0.0;
        double Frho, Fm1, Fm2, Fm3, FE;
        double flux[{nvar}] = {{}};
        {passives}
        {hllc}

        flux[0] = Frho;
        flux[{normal}] = Fm1;
        flux[{t1}] = Fm2;
        flux[{t2}] = Fm3;
        flux[4] = FE;
        #pragma unroll
        for (int k = 0; k < {nvar}; ++k) {{
            if (face > 0) F[k*{volume}LL + left] = flux[k];
            if (face < {ne}) F[k*{volume}LL + right] = flux[k];
        }}
    }}
    """
    return cp.RawKernel(source, "sd_hllc"), ((count + 255) // 256,)


def solve_hllc(U, boundary, F, dim, gamma, npassive):
    """Write only element endpoints, leaving interior physical fluxes intact."""
    kernel, grid = _kernel(U.shape, dim, npassive)
    kernel(grid, (256,), (U, boundary, F, float(gamma)))
