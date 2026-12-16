import numpy as np
from spd.simulator import Simulator
from spd.numerics.slicing import cut, crop_fv
from spd.runtime.gpu import CUPY_AVAILABLE, is_gpu_array

if CUPY_AVAILABLE:
    import cupy as cp

    # One thread per field and physical cell. Recompute adjacent indicators
    # locally so the stencil and directional minima need no temporary arrays.
    smooth_extrema_k = cp.ElementwiseKernel(
        "raw T U, raw T xc, raw T yc, raw T zc, raw T hx, raw T hy, raw T hz, "
        "int32 ndim, int32 nx, int32 ny, int32 nz",
        "T alpha",
        """
        const int sizes[] = {nx, ny, nz};
        int pos[3];
        long long stride[3], center = 0, pitch = 1, index = i;
        for (int d = 0; d < ndim; ++d) {
            pos[d] = index % sizes[d];
            index /= sizes[d];
            stride[d] = pitch;
            center += (pos[d] + 2) * pitch;
            pitch *= sizes[d] + 4;
        }
        center += index * pitch;  // field offset in the two-layer ghosted array

        alpha = 1;
        for (int d = 0; d < ndim && alpha > 0; ++d) {
            const auto& x = d == 0 ? xc : (d == 1 ? yc : zc);
            const auto& h = d == 0 ? hx : (d == 1 ? hy : hz);
            const long long s = stride[d];
            for (int off = -1; off <= 1; ++off) {
                const int j = pos[d] + off;
                if (j < 0 || j >= sizes[d]) continue;
                const int k = j + 2;
                const long long c = center + off * s;
                const T dUm = (U[c] - U[c-2*s]) / (x[k] - x[k-2]);
                const T dU0 = (U[c+s] - U[c-s]) / (x[k+1] - x[k-1]);
                const T dUp = (U[c+2*s] - U[c]) / (x[k+2] - x[k]);
                const T dv = 0.5 * h[k] * ((dUp - dUm) / (x[k+1] - x[k-1]));
                if (dv == 0) {
                    alpha = 0;
                    break;
                }
                const T vL = dUm - dU0, vR = dUp - dU0;
                const T aL = -((dv < 0) ? max(vL, (T)0) : min(vL, (T)0)) / dv;
                const T aR = ((dv > 0) ? max(vR, (T)0) : min(vR, (T)0)) / dv;
                alpha = min(alpha, aL);
                // compute_min leaves the last cell's own right slope unused.
                if (off != 0 || j != sizes[d] - 1) alpha = min(alpha, aR);
            }
        }
        """,
        "sd_smooth_extrema_k",
    )

    # One thread per cell. Raw CuPy arrays preserve the strides of the
    # cropped DMP bounds while indexing the selected fields in logical order.
    detect_troubles_k = cp.ElementwiseKernel(
        "raw T W, raw T Wmin, raw T Wmax, raw T alpha, int32 nvars, int64 ncells, "
        "float64 tol, float64 atol, bool delta_mode, bool use_sed, "
        "bool use_pad, T rho, T pressure, float64 min_rho, float64 max_rho, float64 min_P",
        "T out",
        """
        bool flagged = use_pad && (rho < min_rho || rho > max_rho || pressure < min_P);
        for (int v = 0; v < nvars && !flagged; ++v) {
            const long long j = v * ncells + i;
            const T lower = Wmin[j], upper = Wmax[j];
            T lo, hi;
            if (delta_mode) {
                const T eps = tol * (upper - lower);
                lo = lower - eps - atol;
                hi = upper + eps + atol;
            } else {
                lo = lower - fabs(lower) * tol - atol;
                hi = upper + fabs(upper) * tol + atol;
            }
            const T value = W[j];
            flagged = (value < lo || value > hi) && !(use_sed && alpha[j] >= 1);
        }
        out = flagged ? (T)1 : (T)0;
        """,
        "sd_detect_troubles",
    )

    # Neighbor-class offsets for the filter-based apply_blending path,
    # replicating the slicing loops of the CPU implementation *exactly*.
    # Note: the CPU 3D loops for the 0.5/0.375 classes are asymmetric
    # (they cover only 6 of 12 edge-diagonals and 4 of 8 corners); those
    # offsets were extracted from the CPU code's impulse response.
    _blending_offsets = {
        1: [],
        2: [(0.5, [(-1, -1), (-1, 1), (1, -1), (1, 1)])],
        3: [
            (0.5, [(-1, -1, 0), (-1, 0, -1), (-1, 0, 1),
                   (0, -1, -1), (0, 1, -1), (1, -1, 0)]),
            (0.375, [(-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1)]),
        ],
    }

    _blending_fps_cache = {}

    def _blending_footprints(ndim):
        if ndim not in _blending_fps_cache:
            center = np.ones(ndim, dtype=int)
            fps = []
            face_offsets = [
                tuple(s * e for e in row)
                for row in np.eye(ndim, dtype=int)
                for s in (-1, 1)
            ]
            classes = [(0.75, face_offsets)] + _blending_offsets[ndim]
            for w, offsets in classes:
                fp = np.zeros((3,) * ndim, dtype=bool)
                for o in offsets:
                    # maximum_filter footprints are mirrored: reading
                    # offset o corresponds to footprint index center - o.
                    fp[tuple(center - np.array(o))] = True
                fps.append((w, cp.asarray(fp)))
            _blending_fps_cache[ndim] = fps
        return _blending_fps_cache[ndim]


def detect_troubles_induction(
    scheme,
    tolerance: float = 0.05,
    blending: bool = True,
) -> None:
    """
    Mark troubled CVs from |B^2| variation (induction / MHD fallback).
    Fills ``scheme.dm.troubles`` and optional ``theta`` / ``affected_faces_*``.
    """
    if getattr(scheme, "godunov", False):
        return
    ngh = scheme.Nghc
    crop = lambda start, end, idim: crop_fv(start, end, idim, scheme.ndim, ngh)
    B2 = scheme.compute_B2()
    trouble = np.zeros_like(B2, dtype=np.int32)
    for idim in scheme.idims:
        jump = np.abs(B2[crop(2, -1, idim)] - B2[crop(None, -2, idim)])
        mx = np.maximum(
            np.abs(B2[crop(2, -1, idim)]), np.abs(B2[crop(1, -2, idim)])
        )
        local = jump / (mx + 1e-20) > tolerance
        trouble[crop(1, -1, idim)] = np.maximum(
            trouble[crop(1, -1, idim)], local.astype(np.int32)
        )
    scheme.dm.troubles[...] = trouble
    th0 = scheme.dm.theta[0]
    th0[...] = trouble.astype(th0.dtype)
    if blending:
        tr = trouble.astype(np.float64)
        for idim in scheme.idims:
            th0[crop(None, -1, idim)] = np.maximum(
                th0[crop(None, -1, idim)], 0.75 * tr[crop(1, None, idim)]
            )
            th0[crop(1, None, idim)] = np.maximum(
                th0[crop(1, None, idim)], 0.75 * tr[crop(None, -1, idim)]
            )
    for dim in scheme.dims:
        idim = scheme.dims[dim]
        affected = scheme.dm.__getattribute__(f"affected_faces_{dim}")
        affected[...] = 0
        affected[...] = np.maximum(
            scheme.dm.theta[0][crop(ngh - 1, -ngh, idim)],
            scheme.dm.theta[0][crop(ngh, -(ngh - 1), idim)],
        )

def nad_check(W_new, W_min, W_max, alpha, tolerance, delta_mode, atol=0.0):
    """Numerical-admissibility check.

    Flags cells whose new solution leaves the tolerance-relaxed DMP bounds
    [W_min, W_max], except at smooth extrema (alpha >= 1, when given).
    Relative tolerance may be a scalar or a broadcastable per-cell array.
    The scalar absolute tolerance expands both bounds independently.
    """
    if delta_mode:
        epsilon = tolerance * (W_max - W_min)
        W_min = W_min - epsilon - atol
        W_max = W_max + epsilon + atol
    else:
        W_min = W_min - np.abs(W_min) * tolerance - atol
        W_max = W_max + np.abs(W_max) * tolerance + atol
    trouble = np.where(W_new >= W_min, 0, 1)
    trouble = np.where(W_new <= W_max, trouble, 1)
    if alpha is not None:
        trouble *= np.where(alpha < 1, 1, 0)
    return trouble


def pad_check(troubles, rho, P, min_rho, max_rho, min_P):
    """Physical-admissibility check.

    Flags cells with non-physical density or pressure on top of the
    existing trouble markers and returns the updated array.
    """
    troubles = np.where(rho >= min_rho, troubles, 1)
    troubles = np.where(rho <= max_rho, troubles, 1)
    return np.where(P >= min_P, troubles, 1)


def check_admissibility(self, W_new, W_new_lv, W_min, W_max, alpha, tolerance):
    """Reduce NAD over the selected fields and apply PAD to the full state."""
    physical = W_new
    if self.PAD and self.WB:
        physical = W_new + self.compute_primitives(self.dm.U_eq_cv, call_timer=False)
    rho, pressure = physical[self._d_, None], physical[self._p_, None]
    delta_mode = self.NAD == "delta"
    if is_gpu_array(W_new):
        detect_troubles_k(
            W_new_lv, W_min, W_max, alpha if alpha is not None else W_min,
            W_new_lv.shape[0], self.dm.troubles.size,
            tolerance, self.atol, delta_mode, alpha is not None,
            self.PAD, rho, pressure, self.min_rho, self.max_rho, self.min_P,
            self.dm.troubles,
        )
        return

    flags = nad_check(W_new_lv, W_min, W_max, alpha, tolerance, delta_mode, atol=self.atol)
    self.dm.troubles[...] = np.amax(flags, axis=0)
    if self.PAD:
        self.dm.troubles = pad_check(
            self.dm.troubles, rho, pressure, self.min_rho, self.max_rho, self.min_P,
        )


def troubled_volume_fraction(scheme) -> float:
    """Return the global fraction of active volume flagged before blending."""
    troubled_volume = scheme.dm.troubles
    for dim, idim in scheme.dims.items():
        widths = scheme.h_fp[dim][cut(scheme.Nghc, -scheme.Nghc, idim)]
        troubled_volume = troubled_volume * widths
    domain_volume = np.prod(list(scheme.len.values())) * scheme.comms.size
    return scheme.comms.reduce_sum(troubled_volume.sum().item()) / domain_volume


def detect_troubles(self: Simulator, dt, W_new=None):
    if self.godunov:
        return 0

    ngh = self.Nghc
    # Use views for the usual leading block of evolved variables. A list
    # index would gather the entire field three times per stage.
    lv = list(self.limiting_variables)
    if lv == list(range(len(lv))):
        lv = slice(len(lv))
    if W_new is None:
        W_new = self.candidate_primitives()
    W_new_lv = W_new[lv]

    # Read the candidate stencil before reusing dm.M for the old state.
    alpha = None
    if self.p > 1 and self.SED:
        alpha = smooth_extrema(self, self.dm.M[lv])

    # Keep the old state in dm.M for the subsequent MUSCL reconstruction.
    self.fill_active_region(self.W_cv)
    self.Boundaries(self.dm.M, call_timer=False)
    W_max, W_min = neighborhood_extrema(self.dm.M[lv], self.ndim, self.NAD_neighbors)
    W_max = self.crop(W_max, ngh=ngh)
    W_min = self.crop(W_min, ngh=ngh)

    tolerance = self.tolerance if self.p > 0 else 0.0
    if self.NAD_cfl and self.p > 0:
        W = self.W_cv
        speed = np.abs(W[self.vels[0]])
        for vel in self.vels[1:]:
            speed = np.maximum(speed, np.abs(W[vel]))
        speed += self.equations.compute_cs(
            W[self._p_], W[self._d_], self.gamma, self.min_c2
        )
        # The largest local width gives the tightest NAD tolerance.
        h = 0.0
        for dim, idim in self.dims.items():
            h = np.maximum(h, self.h_fp[dim][cut(ngh, -ngh, idim)])
        tolerance = tolerance * np.minimum(1.0, speed * dt / h)
    check_admissibility(self, W_new, W_new_lv, W_min, W_max, alpha, tolerance)

    n_troubles = self.comms.reduce_sum(int(self.dm.troubles.sum().item()))
    self._sim.trouble_counts.append(n_troubles)
    self._sim._stage_limiting_fractions.append(troubled_volume_fraction(self))

    # Exchange only the scalar flags, not a copy in each hydro variable.
    self.crop(self.dm.theta, ngh=ngh)[...] = self.dm.troubles
    self.Boundaries_scalar(self.dm.theta, call_timer=False)
    return n_troubles


def update_face_masks(self):
    """Build the face weights as part of flux assignment."""
    theta = self.dm.theta[0]
    if self.blending:
        apply_blending(self, theta.copy(), theta)

    ngh = self.Nghc
    for dim, idim in self.dims.items():
        left = crop_fv(ngh - 1, -ngh, idim, self.ndim, ngh)
        right = crop_fv(ngh, 1 - ngh, idim, self.ndim, ngh)
        faces = getattr(self.dm, f"affected_faces_{dim}")
        np.maximum(theta[left], theta[right], out=faces[0])


def neighborhood_extrema(M, ndim, neighbors):
    """Return local maxima and minima, valid outside the outer ghost layer."""
    if is_gpu_array(M):
        from superfv.slope_limiting import compute_dmp

        # The stencil is symmetric under axis reversal. Pad inactive axes
        # with singleton dimensions to use SuperFV's fused kernel without a transpose.
        shape = M.shape + (1,) * (3 - ndim)
        W_max, W_min = cp.empty_like(M), cp.empty_like(M)
        compute_dmp(
            M.reshape(shape), W_max.reshape(shape), W_min.reshape(shape),
            ("x", "y", "z")[:ndim], include_corners=neighbors == "2nd",
        )
        return W_max, W_min

    W_max = M.copy()
    W_min = M.copy()
    if neighbors == "2nd":
        # Chain the extrema so each successive dimension operates on the
        # already-extended array, pulling in the diagonal neighbors too.
        for idim in range(ndim):
            W_max = compute_W_max(W_max, idim)
            W_min = compute_W_min(W_min, idim)
    else:
        # Per-dimension extrema combined: only the face-adjacent neighbors.
        for idim in range(ndim):
            W_max = np.maximum(compute_W_max(M, idim), W_max)
            W_min = np.minimum(compute_W_min(M, idim), W_min)
    return W_max, W_min

def compute_W_ex(W, idim, f):
    W_f = W.copy()
    # W_f(i) = f(W(i-1),W(i),W(i+1))
    # First comparing W(i) and W(i+1)
    W_f[cut(None,-1,idim)] = f(  W[cut(None,-1,idim)],W[cut(1, None,idim)])
    # Now comparing W_f(i) and W_(i-1)
    W_f[cut( 1,None,idim)] = f(W_f[cut( 1,None,idim)],W_f[cut(None,-1,idim)])
    return W_f

def compute_W_max(W, idim):
    return compute_W_ex(W, idim, np.maximum)

def compute_W_min(W, idim):
    return compute_W_ex(W, idim, np.minimum)

def first_order_derivative(U, h, idim):
    dU = (U[cut(2,None,idim)] - U[cut(None,-2,idim)])/(h[cut(2,None,idim)] - h[cut(None,-2,idim)])
    return dU

def compute_min(A, Amin, idim):
    Amin[cut(None,-1,idim)] = np.minimum(A[cut(None,-1,idim)],   A[cut(1,None,idim)])
    Amin[cut( 1,None,idim)] = np.minimum(A[cut(None,-1,idim)],Amin[cut(1,None,idim)])


def smooth_extrema(self, U):
    """Combine the directional indicators on the physical cells."""
    if is_gpu_array(U) and self.Nghc == 2:
        alpha = cp.empty_like(self.crop(U, ngh=self.Nghc))
        sizes = tuple(reversed(alpha.shape[1:])) + (1,) * (3 - self.ndim)
        # Inactive axes are never read. Use the x arrays as placeholders.
        axes = [self.idims.get(d, "x") for d in range(3)]
        smooth_extrema_k(
            U, *(self.centers[d].ravel() for d in axes),
            *(self.h_fp[d].ravel() for d in axes),
            self.ndim, *sizes, alpha,
        )
        return alpha

    alpha = np.ones_like(self.crop(U, ngh=self.Nghc))
    for dim, idim in self.dims.items():
        interior = crop_fv(None, None, idim, self.ndim, self.Nghc)
        np.fmin(alpha, compute_smooth_extrema(self, U, dim)[interior], out=alpha)
    return alpha


def compute_smooth_extrema(self, U, dim):
    idim = self.dims[dim]
    centers = self.centers[dim][self.shape(idim)]
    # First derivative dUdx(i) = [U(i+1)-U(i-1)]/[x_cv(i+1)-x_cv(i-1)]
    dU  = first_order_derivative( U, centers, idim)
    # Second derivative d2Udx2(i) = [dU(i+1)-dU(i-1)]/[x_cv(i+1)-x_cv(i-1)]
    d2U = first_order_derivative(dU, centers[cut(1,-1,idim)], idim)
    dv = 0.5 * self.h_fp[dim][cut(2,-2,idim)] * d2U
    zero_curvature = dv == 0
    dv[zero_curvature] = 1.0  # Avoid division by zero before masking both detectors.
    # vL = dU(i-1)-dU(i)
    vL = dU[cut(None,-2,idim)] - dU[cut(1,-1,idim)]
    # alphaL = min(1,max(vL,0)/(-dv)),0,min(1,min(vL,0)/(-dv)) for dv<0,dv=0,dv>0
    alphaL = (
        -np.where(dv < 0, np.where(vL > 0, vL, 0), np.where(vL < 0, vL, 0)) / dv
    )
    alphaL[zero_curvature] = 0.0
    alphaL = np.where(alphaL < 1, alphaL, 1)
    # vR = dU(i+1)-dU(i)
    vR = dU[cut( 2,None,idim)] - dU[cut(1,-1,idim)]
    # alphaR = min(1,max(vR,0)/(dv)),0,min(1,min(vR,0)/(dv)) for dv>0,dv=0,dv<0
    alphaR = np.where(dv > 0, np.where(vR > 0, vR, 0), np.where(vR < 0, vR, 0)) / dv
    alphaR[zero_curvature] = 0.0
    alphaR = np.where(alphaR < 1, alphaR, 1)
    alphaR = np.where(alphaR < alphaL, alphaR, alphaL)
    compute_min(alphaR, alphaL, idim)
    return alphaL

def apply_blending(self,trouble,theta):
    if is_gpu_array(theta):
        return apply_blending_gpu(self, trouble, theta)
    a = slice(None,-1)
    b = slice( 1,None)
    cuts = [(a,a),(a,b),(b,a),(b,b)]
    #First neighbors
    for idim in self.idims:
        theta[cut(None,-1,idim)] = np.maximum(.75*trouble[cut( 1,None,idim)],theta[cut(None,-1,idim)])
        theta[cut( 1,None,idim)] = np.maximum(.75*trouble[cut(None,-1,idim)],theta[cut( 1,None,idim)])
          
    if self.ndim==2:
        #Second neighbors
        for i in range(len(cuts)):
            theta[cuts[i]] = np.maximum(.5*trouble[cuts[::-1][i]],theta[cuts[i]])
                
    elif self.ndim==3:
        #Second neighbors
        for i in range(len(cuts)):
            for idim in self.idims:
                shape1 = tuple(np.roll(np.array((slice(None),)+cuts[ i]),-idim))
                shape2 = tuple(np.roll(np.array((slice(None),)+cuts[::-1][-i]),-idim))
                theta[shape1] = np.maximum(.5*trouble[shape2],theta[shape1])
        #Third neighbors
        cuts1 = [(x,y,z) for x in (a,b) for y in (a,b) for z in (a,b)]
        cuts2 = [(x,y,z) for x in (b,a) for y in (b,a) for z in (b,a)]
        for i in range(len(cuts)):
            theta[cuts1[i]] = np.maximum(.375*trouble[cuts2[i]],theta[cuts1[i]])
    
    #Last layer
    for idim in self.idims:
        theta[cut(None,-1,idim)] = np.maximum(.25*(theta[cut( 1,None,idim)]>0),theta[cut(None,-1,idim)])
        theta[cut( 1,None,idim)] = np.maximum(.25*(theta[cut(None,-1,idim)]>0),theta[cut( 1,None,idim)])


def apply_blending_gpu(self, trouble, theta):
    """Filter-based equivalent of apply_blending for device arrays.

    The CPU version spreads trouble to neighbors through ~15 sliced
    ``np.maximum`` updates.  All of those read only ``trouble`` (the
    neighbor classes) or amount to a binary dilation of the positive
    region (the sequential 0.25 "last layer" adds exactly one box-shaped
    ring, since every positive theta is already >= 0.375 > 0.25), so the
    whole operation reduces to a few maximum_filter calls.  Out-of-range
    neighbors never contribute in the sliced version, hence
    ``mode='constant', cval=0``.
    """
    from cupyx.scipy import ndimage as cundi

    for w, fp in _blending_footprints(self.ndim):
        f = cundi.maximum_filter(trouble, footprint=fp, mode="constant", cval=0.0)
        cp.maximum(theta, w * f, out=theta)
    ring = cundi.maximum_filter(theta, size=3, mode="constant", cval=0.0)
    cp.maximum(theta, 0.25 * (ring > 0), out=theta)
     
        
