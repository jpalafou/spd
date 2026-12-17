import numpy as np
from spd.simulator import Simulator

from spd.numerics.slicing import cut
from spd.numerics.slicing import crop_fv
from spd.runtime.gpu import CUPY_AVAILABLE, is_gpu_array

if CUPY_AVAILABLE:
    import cupy as cp

    # One thread per cell, including the first ghost layer. Each thread
    # writes its own side of the adjacent faces, sharing theta across x and y.
    _pp2d_faces = cp.ElementwiseKernel(
        "raw T M, raw T dx, raw T dy, raw T hx, raw T hy, int32 nx, int32 ny",
        "raw T Lx, raw T Rx, raw T Ly, raw T Ry",
        """
        const int x = i % (nx + 2);
        const int y = (i / (nx + 2)) % (ny + 2);
        const int v = i / ((nx + 2) * (ny + 2));
        const int stride = nx + 4;
        const int c = (v * (ny + 4) + y + 1) * stride + x + 1;
        const T m = M[c];
        T lo = -1e-20, hi = 1e-20;
        #pragma unroll
        for (int j = -1; j <= 1; ++j) {
            #pragma unroll
            for (int k = -1; k <= 1; ++k) {
                const T delta = M[c + j * stride + k] - m;
                lo = min(lo, delta);
                hi = max(hi, delta);
            }
        }
        const T gx = (M[c + 1] - M[c - 1]) / (dx[x] + dx[x + 1]);
        const T gy = (M[c + stride] - M[c - stride]) / (dy[y] + dy[y + 1]);
        const T span = 0.5 * fabs(gx) * hx[x + 1] + 0.5 * fabs(gy) * hy[y + 1];
        const T theta = min((T)1, min(-lo, hi) / max(span, (T)1e-20));

        // Physical cells are 1..nx, 1..ny. Ghosts supply only the inward face.
        if (y >= 1 && y <= ny) {
            const int f = (v * ny + y - 1) * (nx + 1) + x;
            const T sx = 0.5 * (theta * gx) * hx[x + 1];
            if (x <= nx) Lx[f] = m + sx;
            if (x >= 1) Rx[f - 1] = m - sx;
        }
        if (x >= 1 && x <= nx) {
            const int f = (v * (ny + 1) + y) * nx + x - 1;
            const T sy = 0.5 * (theta * gy) * hy[y + 1];
            if (y <= ny) Ly[f] = m + sy;
            if (y >= 1) Ry[f - nx] = m - sy;
        }
        """,
        "fv_muscl_faces_pp2d",
        options=("--fmad=false",),
    )

    # Slope limiters as device functions.  Each entry provides
    # ``limited_slope(dL, dR, hL, hR, hM)`` used by the fused face
    # reconstruction kernel below; adding a limiter only requires a new
    # device-function string here (the CPU path keeps the numpy methods).
    _LIMITER_DEVICE = {
        "none": """
        template<typename T>
        __device__ T limited_slope(T dL, T dR, T hL, T hR, T hM) {
            return (hL * dL + hR * dR) / (hL + hR);
        }
        """,
        "minmod": """
        template<typename T>
        __device__ T limited_slope(T dL, T dR, T hL, T hR, T hM) {
            // Mirrors the numpy version: r=dR/dL clipped to [0,1]; the
            // NaN from dL==0 compares false and falls through to 0*dL=0.
            T r = dR / dL;
            r = r < 1 ? r : (T)1;
            r = r > 0 ? r : (T)0;
            return r * dL;
        }
        """,
        "moncen": """
        template<typename T>
        __device__ T limited_slope(T dL, T dR, T hL, T hR, T hM) {
            T dC = (hL * dL + hR * dR) / (hL + hR);
            T s = min(fabs(2 * dL * hL / hM), fabs(2 * dR * hR / hM));
            s = min(s, fabs(dC));
            s = dC >= 0 ? s : -s;
            return (dL * dR >= 0) ? s : (T)0;
        }
        """,
    }

    _muscl_face_kernels = {}

    def _muscl_face_kernel(limiter: str):
        """Fused MUSCL face reconstruction (slopes + L/R interpolation).

        Elementwise over faces: face k sits between cells k+1 and k+2 of the
        ghosted array; the kernel receives the four cells of the stencil as
        shifted views and computes both limited cell slopes inline.  Replaces
        the slope/interpolation kernel chain and all its temporaries with a
        single launch per dimension.
        """
        if limiter not in _muscl_face_kernels:
            if limiter not in _LIMITER_DEVICE:
                raise NotImplementedError(
                    f"No device function for slope limiter '{limiter}'"
                )
            _muscl_face_kernels[limiter] = cp.ElementwiseKernel(
                "T M0, T M1, T M2, T M3, "
                "T hcv0, T hcv1, T hcv2, T hfp1, T hfp2",
                "T ML, T MR",
                """
                T dM0 = (M1 - M0) / hcv0;
                T dM1 = (M2 - M1) / hcv1;
                T dM2 = (M3 - M2) / hcv2;
                ML = M1 + 0.5 * hfp1 * limited_slope(dM0, dM1, hcv0, hcv1, hfp1);
                MR = M2 - 0.5 * hfp2 * limited_slope(dM1, dM2, hcv1, hcv2, hfp2);
                """,
                f"fv_muscl_faces_{limiter}",
                preamble=_LIMITER_DEVICE[limiter],
            )
        return _muscl_face_kernels[limiter]


def reconstruct_faces(self, dim: str, idim: int) -> None:
    """Fill ML_fp/MR_fp for *dim* with the MUSCL reconstruction (dispatcher).

    On the GPU (for limiters with a device function) this is a single fused
    kernel; otherwise slopes and interpolations run as separate numpy ops.
    is_gpu_array is False whenever CuPy is unavailable, so _LIMITER_DEVICE
    (only defined under CUPY_AVAILABLE) is never referenced in that case.
    """
    if is_gpu_array(self.dm.M) and self.slope_limiter.limiter in _LIMITER_DEVICE:
        return reconstruct_faces_gpu(self, dim, idim)
    S = self.compute_slopes(self.dm.M, idim)
    self.MR_fp[dim][...] = self.interpolate_R(self.dm.M, S, idim)
    self.ML_fp[dim][...] = self.interpolate_L(self.dm.M, S, idim)


def reconstruct_faces_gpu(self, dim: str, idim: int) -> None:
    """Fill ML_fp/MR_fp for *dim* with the fused GPU reconstruction."""
    ngh = self.Nghc
    M = self.dm.M
    crop = lambda start, end: crop_fv(start, end, idim, self.ndim, ngh)
    h_cv = self.h_cv[dim]
    h_fp = self.h_fp[dim]
    kernel = _muscl_face_kernel(self.slope_limiter.limiter)
    kernel(
        M[crop(None, -3)],
        M[crop(1, -2)],
        M[crop(2, -1)],
        M[crop(3, None)],
        h_cv[cut(None, -2, idim)],
        h_cv[cut(1, -1, idim)],
        h_cv[cut(2, None, idim)],
        h_fp[cut(1, -2, idim)],
        h_fp[cut(2, -1, idim)],
        self.ML_fp[dim],
        self.MR_fp[dim],
    )


class Slope_limiter:
    def __init__(self,limiter):
        self.limiter = limiter
        self.compute_gradients = (
            self.pp2d if limiter == "pp2d"
            else self.gradient_limiter(self.__getattribute__(limiter))
        )

    def pp2d(self, M, h_cv, h_fp, idim):
        """Couple both gradients using the 3x3 stencil's extrema.

        ``h_cv`` and ``h_fp`` contain spacings in x, y order. Limiting the
        sum of the absolute half-cell increments bounds every reconstructed
        corner (and hence every face) by the stencil range, up to SuperFV's
        1e-20 tolerance. Cell widths also account for unequal SD subcells.
        The unused outer transverse layer is returned with zero gradient.
        """
        xp = cp if is_gpu_array(M) else np
        center = M[..., 1:-1, 1:-1]
        lower = xp.full_like(center, -1e-20)
        upper = xp.full_like(center, 1e-20)
        ny, nx = center.shape[-2:]
        for j in range(3):
            for i in range(3):
                if i == j == 1:
                    continue
                delta = M[..., j:j + ny, i:i + nx] - center
                lower = xp.minimum(lower, delta)
                upper = xp.maximum(upper, delta)

        gradients = []
        for axis in range(2):
            left = crop_fv(None, -2, axis, 2, 1)
            right = crop_fv(2, None, axis, 2, 1)
            distance = h_cv[axis][cut(None, -1, axis)] + h_cv[axis][cut(1, None, axis)]
            gradients.append((M[right] - M[left]) / distance)
        span = sum(
            0.5 * xp.abs(gradients[axis]) * h_fp[axis][cut(1, -1, axis)]
            for axis in range(2)
        )
        bound = xp.minimum(-lower, upper)
        # The floor only affects zero/tiny spans, where theta is already one.
        theta = xp.minimum(1, bound / xp.maximum(span, 1e-20))
        out = xp.zeros_like(M[cut(1, -1, idim)])
        out[crop_fv(None, None, idim, 2, 1)] = theta * gradients[idim]
        return out

    def none(self, dU_L, dU_R, dx_L, dx_R, dx_M):
        """Centered slope across the two neighboring cell centers."""
        return (dx_L * dU_L + dx_R * dU_R) / (dx_L + dx_R)

    def minmod(self,
               SlopeL: np.ndarray,
               SlopeR: np.ndarray,
               **kwargs)->np.ndarray:
        """
        Returns the minmod limited slopes

        Parameters
        ----------
            SlopeL/R: Solution vector with Left/Right slopes

        Returns
        -------
            Slopes: Limited slopes
        """
        #First compute ratio between slopes SlopeR/SlopeL
        #Then limit the ratio to be lower than 1
        #Finally, limit the ratio to be positive and multiply
        #  by SlopeL to get the limited slope at the cell center
        #We use "where" instead of "maximum/minimum" as it doesn't
        # propagte the NaNs caused when SlopeL=0
        ratio = SlopeR/SlopeL
        ratio = np.where(ratio<1,ratio,1)
        return np.where(ratio>0,ratio,0)*SlopeL

    def moncen(self,
               dU_L: np.ndarray,
               dU_R: np.ndarray,
               dx_L: np.ndarray,
               dx_R: np.ndarray,
               dx_M: np.ndarray)->np.ndarray:
        """
        Returns the moncen limited slopes

        Parameters
        ----------
            dU_L/R: Solution vector with Left/Right slopes
            dx_L/R: vector of cell sizes (distance between cell centers)
            dx_M:   vector of cell sizes (distance between flux points)

        Returns
        -------
            Slopes: Limited slopes
        """
        dU_C = self.none(dU_L, dU_R, dx_L, dx_R, dx_M)
        slope = np.minimum(np.abs(2*dU_L*dx_L/dx_M),np.abs(2*dU_R*dx_R/dx_M))
        slope = np.sign(dU_C)*np.minimum(slope,np.abs(dU_C))
        return np.where(dU_L*dU_R>=0,slope,0)     

    def gradient_limiter(self,limiter):
        def limit_gradients(
            M: np.ndarray,
            h_cv: np.ndarray,
            h_fp: np.ndarray,
            idim: int,)->np.ndarray:
            dM = (M[cut(1,None,idim)] - M[cut(None,-1,idim)])/h_cv
            dMh = limiter(dM[cut(None,-1,idim)],
                          dM[cut(1,None,idim)],
                          dx_L = h_cv[cut(None,-1,idim)],
                          dx_R = h_cv[cut(1,None,idim)],
                          dx_M = h_fp[cut(1,-1,idim)])
            return dMh
        return limit_gradients 

    def compute_slopes(
            self,
            M: np.ndarray,
            h_cv: np.ndarray,
            h_fp: np.ndarray,
            idim: int,)->np.ndarray:
        """
        Returns array of limited slopes

        Parameters
        ---------- 
            M:          Solution vector (conservatives/primitives)
            h_cv:       vector of cell sizes (distance between cell centers)
            h_fp:       vector of cell sizes (distance between flux points)
            idim:       index of dimension

        Returns
        -------
            S:          Slopes of M
        """
        dMh = self.compute_gradients(M,h_cv,h_fp,idim)
        if self.limiter == "pp2d":
            h_fp = h_fp[idim]
        return 0.5*dMh*h_fp[cut(1,-1,idim)] 
    
def first_order_fluxes(self, F, dt, prims=True, call_timer=True):
    for dim, idim in self.dims.items():
        left, right = self.face_states(self.dm.M, idim)
        self.ML_fp[dim][...] = left
        self.MR_fp[dim][...] = right
        self.solve_riemann_problem(dim, F[dim], prims, call_timer=call_timer, dt=dt)


def MUSCL_fluxes(self: Simulator,
                 F: dict,
                 dt: float,
                 prims=True,
                 call_timer: bool = True)->None:
    """
    Returns the MUSCL scheme fluxes for conserved variales

    Parameters
    ---------- 
        self:   Simulator object
        F:      Dictionary with references to Flux array
                F = {x: Fx, y: Fy, z: Fz}
        dt:     timestep
        prims:  Wheter values at faces are primitives
                or conservatives
    
    Overwrites
    ----------
        F:      Fluxes given by the Riemann solver
    """
    fused_pp2d = self.slope_limiter.limiter == "pp2d" and is_gpu_array(self.dm.M) and self.Nghc == 2
    if fused_pp2d:
        M = self.dm.M
        ny, nx = M.shape[-2:]
        _pp2d_faces(
            M, self.h_cv["x"], self.h_cv["y"], self.h_fp["x"], self.h_fp["y"],
            nx - 4, ny - 4,
            self.ML_fp["x"], self.MR_fp["x"], self.ML_fp["y"], self.MR_fp["y"],
            size=M[..., 1:-1, 1:-1].size,
        )
    for dim, idim in self.dims.items():
        if not fused_pp2d:
            reconstruct_faces(self, dim, idim)
        self.solve_riemann_problem(dim, F[dim], prims, call_timer=call_timer, dt=dt)
    
def compute_prediction(W: np.ndarray,
                       dWs: np.ndarray,
                       dtW: np.ndarray,
                       vels: np.array,
                       ndim: int,
                       gamma: float,
                       _d_: int,
                       _p_: int,
                       WB: bool,
                       npassive: int = 0,
                       )->None:
    """
    Returns the prediction for conserved variales

    Parameters
    ---------- 
        W:      Solution vector with primitive variables
        dWs:    Solution vector with slopes 
        vels:   vels:   array containing the indices of velocity components [vx,vy,vz]
                in the Solution array. The size of this array has to match the
                number of dimensions
        ndim:   Number of dimensions
        gamma:  Adiabatic index (ratio of specific heats)
        _d_:    Index of density in the Solution array
        _p_:    Index of pressure/energy in the Solution array
        WB:     Wheter to use Well-balanced scheme or not
    Overwrites
    ----------
        dtW:  Solution vector with predictions 
    """
    dtW[...] = 0
    for idim in range(ndim):
        vel = vels[idim]
        dW = dWs[idim]
        dtW[_d_] -= (W[vel]*dW[_d_] +       W[_d_]*dW[vel])
        dtW[_p_] -= (W[vel]*dW[_p_] + gamma*W[_p_]*dW[vel])
        dtW[vel] -= (W[vel]*dW[vel] + dW[_p_]/W[_d_])
        for vel2 in np.roll(vels,-idim)[1:]:
            dtW[vel2] -= W[vel]*dW[vel2]
        if npassive>0:
            _ps_ = _p_+1
            dtW[_ps_:_ps_+npassive] -= W[vel]*dW[_ps_:_ps_+npassive]
        if WB:
            dW = dWs[idim+ndim]
            dtW[_d_] -= (W[vel]*dW[_d_]) 
            dtW[_p_] -= (W[vel]*dW[_p_])

def MUSCL_Hancock_fluxes(self: Simulator,
                         F: dict,
                         dt: float,
                         prims=True,
                         call_timer: bool = True)->None:
    """
    Parameters
    ---------- 
        self:   Simulator object
        F:      Dictionary with references to Flux array
                F = {x: Fx, y: Fy, z: Fz}
        dt:     timestep
        prims:  Wheter values at faces are primitives
                or conservatives
    
    Overwrites
    ----------
        F:      Fluxes given by the Riemann solver
    """
    dMhs={}
    S={}
    # Predictor arrays (dtM and directional gradients) live on the one-cell
    # stripped stencil used by MUSCL-Hancock, independent of simulator Nghc.
    # Using Nghc here over-crops transverse axes (e.g. 2D: 64x66 vs 66x66).
    crop = lambda start, end, idim: crop_fv(start, end, idim, self.ndim, 1)
    for dim in self.dims:
        idim=self.dims[dim]
        dMh = self.compute_gradients(self.dm.M,idim)
        #Compute and store slopes in a dictionary
        S[idim] = 0.5*dMh*self.h_fp[dim][cut(1,-1,idim)]
        #Store gradients in a dictionary
        dMhs[idim] = dMh[crop(None,None,idim)]
        if self.WB:
            dMhs[idim+self.ndim] = self.compute_gradients(self.dm.M_eq,idim)[crop(None,None,idim)]
    if self.WB:
        self.dm.M += self.dm.M_eq                    
    self.compute_prediction(self.dm.M[crop(1,-1,0)],dMhs)
    if self.WB:
        if self.potential:
            drho = ((self.dm.M[0]-self.dm.M_eq[0])/self.dm.M[0])[crop(1,-1,0)]
            for vel in self.vels[:self.ndim]:
                self.dm.dtM[vel][crop(1,-1,0)] += drho[crop(1,-1,0)]*self.dm.grad_phi[vel-1]
        #We move back to the perturbation
        self.dm.M -= self.dm.M_eq
    self.dm.M[crop(1,-1,0)] += 0.5*self.dm.dtM*dt
    
    for dim in self.dims:
        idim=self.dims[dim]
        self.MR_fp[dim][...] = self.interpolate_R(self.dm.M,S[idim],idim)
        self.ML_fp[dim][...] = self.interpolate_L(self.dm.M,S[idim],idim)
        self.solve_riemann_problem(dim, F[dim], prims, call_timer=call_timer, dt=dt)
