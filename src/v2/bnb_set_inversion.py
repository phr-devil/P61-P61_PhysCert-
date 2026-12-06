"""
Adaptive Branch-and-Bound Set Inversion Engine — R2 Audit Hardened
(P61_PhysCert/src/v2/bnb_set_inversion.py).

R2 Upgrades:
  - Q01: Explicit per-sample inversion resolution status `inv_status` in:
         {PROVABLY_EMPTY, RESOLVED_FEASIBLE, BUDGET_UNRESOLVED, INVALID_INPUT},
         plus `budget_unresolved` boolean mask and `budget_unresolved_rate`.
  - R01: Supports joint force-box x position-box matrix intervals
         (A_min, A_max, b_min, b_max) via `bilinear_joint_box_output_bounds`
         instead of single-point F_ref heuristic margin inflation.
  - R06: Unified FP_TOL=1e-9 boundary cushion across all interval pruning tests.
"""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from physcert_v2 import (
    FP_TOL,
    PhysicalDomainConfig,
    bilinear_box_output_bounds,
    bilinear_joint_box_output_bounds,
    cell_depth_interval_intersect,
    compute_box_worst_radii,
)

INV_PROVABLY_EMPTY = "PROVABLY_EMPTY"
INV_RESOLVED_FEASIBLE = "RESOLVED_FEASIBLE"
INV_BUDGET_UNRESOLVED = "BUDGET_UNRESOLVED"
INV_INVALID_INPUT = "INVALID_INPUT"


@dataclass
class SetInversionResult:
    empty: np.ndarray               # (N,) bool (True iff PROVABLY_EMPTY or INVALID_INPUT)
    inv_status: np.ndarray          # (N,) U20 in {PROVABLY_EMPTY, RESOLVED_FEASIBLE, BUDGET_UNRESOLVED, INVALID_INPUT}
    budget_unresolved: np.ndarray   # (N,) bool (True iff BUDGET_UNRESOLVED)
    x_min: np.ndarray               # (N, 3) float64
    x_max: np.ndarray               # (N, 3) float64
    r_linf: np.ndarray              # (N,) float64
    r_l2: np.ndarray                # (N,) float64
    diam_linf: np.ndarray           # (N,) float64
    diam_l2: np.ndarray             # (N,) float64
    volume: np.ndarray              # (N,) float64
    d_min: np.ndarray               # (N,) float64
    nodes_eval: np.ndarray          # (N,) int64
    total_sec: float
    ms_per_frame: float
    enclosure_mode: str = "exact_surrogate_box"


def _split_boxes_longest_axis(lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    spans = hi - lo
    axis = np.argmax(spans, axis=1)
    mid = 0.5 * (lo + hi)
    lo1, hi1 = lo.copy(), hi.copy()
    lo2, hi2 = lo.copy(), hi.copy()
    idx = np.arange(len(lo))
    hi1[idx, axis] = mid[idx, axis]
    lo2[idx, axis] = mid[idx, axis]
    return np.vstack([lo1, lo2]), np.vstack([hi1, hi2])


def _select_envelope_boundary_boxes(
    lo: np.ndarray,
    hi: np.ndarray,
    full_split_until_boxes: int = 32,
) -> np.ndarray:
    m = len(lo)
    if m <= full_split_until_boxes:
        return np.ones(m, dtype=bool)
    env_lo = lo.min(axis=0)
    env_hi = hi.max(axis=0)
    tol = 0.05 * np.maximum(np.max(hi - lo, axis=0), FP_TOL)
    on_lo = np.any(lo <= env_lo[None, :] + tol[None, :], axis=1)
    on_hi = np.any(hi >= env_hi[None, :] - tol[None, :], axis=1)
    return on_lo | on_hi


def _pack_results(
    empty: np.ndarray,
    inv_status: np.ndarray,
    x_min: np.ndarray,
    x_max: np.ndarray,
    x_hat: np.ndarray,
    d_min: np.ndarray,
    nodes: np.ndarray,
    elapsed: float,
    enclosure_mode: str = "exact_surrogate_box",
) -> SetInversionResult:
    r_linf, r_l2 = compute_box_worst_radii(x_hat, x_min, x_max, empty)
    span = np.where(empty[:, None], np.nan, np.maximum(0.0, x_max - x_min))
    diam_linf = np.where(empty, np.nan, np.max(span, axis=1))
    diam_l2 = np.where(empty, np.nan, np.linalg.norm(span, axis=1))
    vol = np.where(empty, np.nan, np.prod(span, axis=1))
    n = max(1, len(empty))
    return SetInversionResult(
        empty=empty,
        inv_status=inv_status,
        budget_unresolved=(inv_status == INV_BUDGET_UNRESOLVED),
        x_min=x_min,
        x_max=x_max,
        r_linf=r_linf,
        r_l2=r_l2,
        diam_linf=diam_linf,
        diam_l2=diam_l2,
        volume=vol,
        d_min=d_min,
        nodes_eval=nodes,
        total_sec=float(elapsed),
        ms_per_frame=float(1000.0 * elapsed / n),
        enclosure_mode=enclosure_mode,
    )


# ==============================================================================
# 1. EXACT 3-CHANNEL NONLINEAR SATURATION + FRICTION CONE BNB & UNIFORM GRID
# ==============================================================================
class Exact3ChBnBInverter:
    """Sound interval-arithmetic BnB inverter for 3-channel nonlinear saturation sensor."""

    def __init__(self, cfg, domain: PhysicalDomainConfig):
        self.cfg = cfg
        self.dom_lo, self.dom_hi = domain.as_bounds()
        self.mu_max = float(domain.mu_max if domain.mu_max is not None else cfg.mu)

    def _box_feasible_mask(self, lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        b_cross = c.beta_max * (
            np.maximum(np.abs(lo[:, 1]), np.abs(hi[:, 1]))
            + np.maximum(np.abs(lo[:, 2]), np.abs(hi[:, 2]))
        )
        yn_lo = np.minimum(c.S_n, c.alpha_min * lo[:, 0] - b_cross) - c.delta
        yn_hi = np.minimum(c.S_n, c.alpha_max * hi[:, 0] + b_cross) + c.delta
        v0 = np.maximum(0.0, np.maximum(yn_lo - y[0], y[0] - yn_hi)) / max(c.delta, 1e-6)

        yt1_lo = np.clip(np.minimum(c.kappa_min * lo[:, 1], c.kappa_max * lo[:, 1]), -c.S_t, c.S_t) - c.delta
        yt1_hi = np.clip(np.maximum(c.kappa_min * hi[:, 1], c.kappa_max * hi[:, 1]), -c.S_t, c.S_t) + c.delta
        v1 = np.maximum(0.0, np.maximum(yt1_lo - y[1], y[1] - yt1_hi)) / max(c.delta, 1e-6)

        yt2_lo = np.clip(np.minimum(c.kappa_min * lo[:, 2], c.kappa_max * lo[:, 2]), -c.S_t, c.S_t) - c.delta
        yt2_hi = np.clip(np.maximum(c.kappa_min * hi[:, 2], c.kappa_max * hi[:, 2]), -c.S_t, c.S_t) + c.delta
        v2 = np.maximum(0.0, np.maximum(yt2_lo - y[2], y[2] - yt2_hi)) / max(c.delta, 1e-6)

        m1 = np.where((lo[:, 1] <= 0.0) & (hi[:, 1] >= 0.0), 0.0, np.minimum(np.abs(lo[:, 1]), np.abs(hi[:, 1])))
        m2 = np.where((lo[:, 2] <= 0.0) & (hi[:, 2] >= 0.0), 0.0, np.minimum(np.abs(lo[:, 2]), np.abs(hi[:, 2])))
        vf = np.maximum(0.0, np.hypot(m1, m2) - self.mu_max * hi[:, 0])

        viol = np.maximum.reduce([v0, v1, v2, vf])
        feas = viol <= FP_TOL
        return feas, viol

    def solve_bnb(
        self,
        Y: np.ndarray,
        X_hat: np.ndarray,
        max_depth: int = 24,
        tol_width: float = 0.04,
        max_active: int = 256,
    ) -> SetInversionResult:
        t0 = time.perf_counter()
        n = len(Y)
        empty = np.ones(n, dtype=bool)
        inv_status = np.full(n, INV_INVALID_INPUT, dtype="U20")
        x_min = np.full((n, 3), np.inf, dtype=np.float64)
        x_max = np.full((n, 3), -np.inf, dtype=np.float64)
        d_min = np.full(n, np.inf, dtype=np.float64)
        nodes = np.zeros(n, dtype=np.int64)

        root_lo = self.dom_lo[None, :].copy()
        root_hi = self.dom_hi[None, :].copy()

        for i in range(n):
            y_i = np.asarray(Y[i], dtype=np.float64)
            if not np.all(np.isfinite(y_i)):
                inv_status[i] = INV_INVALID_INPUT
                continue
            lo, hi = root_lo, root_hi
            n_eval = 0
            best_v = float("inf")
            converged = False

            for _ in range(max_depth):
                feas, viol = self._box_feasible_mask(lo, hi, y_i)
                n_eval += len(lo)
                best_v = min(best_v, float(np.min(viol)))
                if not np.any(feas):
                    lo = lo[:0]
                    converged = True
                    break
                lo, hi = lo[feas], hi[feas]

                bnd = _select_envelope_boundary_boxes(lo, hi, full_split_until_boxes=24)
                wide = np.max(hi - lo, axis=1) > tol_width
                split_mask = bnd & wide
                if not np.any(split_mask):
                    converged = True
                    break
                keep_lo, keep_hi = lo[~split_mask], hi[~split_mask]
                sp_lo, sp_hi = _split_boxes_longest_axis(lo[split_mask], hi[split_mask])
                if len(keep_lo) + len(sp_lo) > max_active:
                    cf, cv = self._box_feasible_mask(sp_lo, sp_hi, y_i)
                    n_eval += len(sp_lo)
                    best_v = min(best_v, float(np.min(cv)))
                    sp_lo, sp_hi = sp_lo[cf], sp_hi[cf]
                    lo = np.vstack([keep_lo, sp_lo]) if len(sp_lo) else keep_lo
                    hi = np.vstack([keep_hi, sp_hi]) if len(sp_hi) else keep_hi
                    if len(lo) == 0:
                        converged = True
                        break
                    if len(lo) > max_active:
                        converged = False
                        break
                else:
                    lo = np.vstack([keep_lo, sp_lo])
                    hi = np.vstack([keep_hi, sp_hi])

            nodes[i] = n_eval
            d_min[i] = best_v
            if len(lo) == 0:
                empty[i] = True
                inv_status[i] = INV_PROVABLY_EMPTY
            else:
                empty[i] = False
                x_min[i] = lo.min(axis=0)
                x_max[i] = hi.max(axis=0)
                # Final convergence check on outer boundary faces
                bnd_f = _select_envelope_boundary_boxes(lo, hi, full_split_until_boxes=24)
                still_wide = np.any(np.max(hi[bnd_f] - lo[bnd_f], axis=1) > tol_width)
                inv_status[i] = INV_RESOLVED_FEASIBLE if (converged and not still_wide) else INV_BUDGET_UNRESOLVED

        return _pack_results(empty, inv_status, x_min, x_max, X_hat, d_min, nodes, time.perf_counter() - t0, "exact_3ch_interval")

    def solve_uniform_grid(
        self,
        Y: np.ndarray,
        X_hat: np.ndarray,
        grid_shape: Tuple[int, int, int] = (31, 31, 31),
    ) -> SetInversionResult:
        t0 = time.perf_counter()
        edges = [np.linspace(self.dom_lo[d], self.dom_hi[d], grid_shape[d] + 1) for d in range(3)]
        mesh_lo = np.meshgrid(edges[0][:-1], edges[1][:-1], edges[2][:-1], indexing="ij")
        mesh_hi = np.meshgrid(edges[0][1:], edges[1][1:], edges[2][1:], indexing="ij")
        lo = np.stack([m.ravel() for m in mesh_lo], axis=1)
        hi = np.stack([m.ravel() for m in mesh_hi], axis=1)
        m_cells = len(lo)

        n = len(Y)
        empty = np.ones(n, dtype=bool)
        inv_status = np.full(n, INV_INVALID_INPUT, dtype="U20")
        x_min = np.full((n, 3), np.inf, dtype=np.float64)
        x_max = np.full((n, 3), -np.inf, dtype=np.float64)
        d_min = np.full(n, np.inf, dtype=np.float64)
        nodes = np.full(n, m_cells, dtype=np.int64)

        for i in range(n):
            y_i = np.asarray(Y[i], dtype=np.float64)
            if not np.all(np.isfinite(y_i)):
                nodes[i] = 0
                inv_status[i] = INV_INVALID_INPUT
                continue
            feas, viol = self._box_feasible_mask(lo, hi, y_i)
            d_min[i] = float(np.min(viol))
            if np.any(feas):
                empty[i] = False
                inv_status[i] = INV_RESOLVED_FEASIBLE
                x_min[i] = lo[feas].min(axis=0)
                x_max[i] = hi[feas].max(axis=0)
            else:
                empty[i] = True
                inv_status[i] = INV_PROVABLY_EMPTY

        return _pack_results(empty, inv_status, x_min, x_max, X_hat, d_min, nodes, time.perf_counter() - t0, "exact_3ch_grid")


# ==============================================================================
# 2. 16-CHANNEL BILINEAR ELASTIC ARRAY BNB & COMPENSATED UNIFORM GRID
# ==============================================================================
class Elastic16ChBnBInverter:
    """
    R2-Hardened Branch-and-Bound & Uniform Grid inverter for the 16-channel clipped
    bilinear surrogate, supporting BOTH:
      - Exact fixed-position box-image enclosure: H(x) = clip(A x + b, -S, S)
      - R01 Joint force-box x position-box matrix-interval enclosure:
        A(p) in [A_min, A_max], b(p) in [b_min, b_max] (stencil-bounded joint enclosure)
      - Q01 Explicit {PROVABLY_EMPTY, RESOLVED_FEASIBLE, BUDGET_UNRESOLVED, INVALID_INPUT} status.
    """

    def __init__(self, domain: PhysicalDomainConfig, delta_cal: np.ndarray, sat_bound: float):
        self.dom_lo, self.dom_hi = domain.as_bounds()
        self.delta_cal = np.asarray(delta_cal, dtype=np.float64)
        self.sat_bound = float(sat_bound)

    def _eval_boxes(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        A: np.ndarray,
        b: np.ndarray,
        y: np.ndarray,
        delta_z: Optional[float] = None,
        k_bounds: Optional[Tuple[float, float]] = None,
        depth_margin: float = 0.0,
        A_box_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
        extra_fz_bounds: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c_lo = lo.copy()
        c_hi = hi.copy()
        m = len(c_lo)
        depth_ok = np.ones(m, dtype=bool)

        if delta_z is not None and k_bounds is not None:
            ok_d, nz_lo, nz_hi = cell_depth_interval_intersect(
                c_lo[:, 2], c_hi[:, 2], delta_z, k_bounds[0], k_bounds[1], depth_margin=depth_margin
            )
            depth_ok &= ok_d
            c_lo[:, 2] = np.where(ok_d, nz_lo, c_lo[:, 2])
            c_hi[:, 2] = np.where(ok_d, nz_hi, c_hi[:, 2])

        if extra_fz_bounds is not None:
            e_lo, e_hi = extra_fz_bounds
            if (not np.isfinite(e_lo)) or (not np.isfinite(e_hi)) or (e_lo > e_hi + FP_TOL):
                depth_ok[:] = False
            else:
                nz_lo = np.maximum(c_lo[:, 2], e_lo)
                nz_hi = np.minimum(c_hi[:, 2], e_hi)
                ok_e = nz_lo <= nz_hi + FP_TOL
                depth_ok &= ok_e
                tiny = ok_e & (nz_lo > nz_hi)
                if np.any(tiny):
                    mid = 0.5 * (nz_lo + nz_hi)
                    nz_lo = np.where(tiny, mid, nz_lo)
                    nz_hi = np.where(tiny, mid, nz_hi)
                c_lo[:, 2] = np.where(ok_e, nz_lo, c_lo[:, 2])
                c_hi[:, 2] = np.where(ok_e, nz_hi, c_hi[:, 2])

        # R01: Joint matrix-interval box propagation when position box bounds are provided
        if A_box_bounds is not None:
            A_min, A_max, b_min, b_max = A_box_bounds
            h_lo, h_hi = bilinear_joint_box_output_bounds(A_min, A_max, b_min, b_max, c_lo, c_hi, self.sat_bound)
        else:
            h_lo, h_hi = bilinear_box_output_bounds(A, b, c_lo, c_hi, self.sat_bound)

        tol = self.delta_cal[None, :]
        v_lo = (h_lo - tol) - y[None, :]
        v_hi = y[None, :] - (h_hi + tol)
        v_ch = np.maximum(0.0, np.maximum(v_lo, v_hi)) / (tol + FP_TOL)
        viol = np.max(v_ch, axis=1)
        viol = np.where(depth_ok, viol, np.inf)
        feas = depth_ok & (viol <= FP_TOL)
        return feas, c_lo, c_hi, viol

    def solve_bnb(
        self,
        A_all: np.ndarray,
        b_all: np.ndarray,
        Y: np.ndarray,
        X_hat: np.ndarray,
        delta_z: Optional[np.ndarray] = None,
        k_bounds: Optional[Tuple[float, float]] = None,
        depth_margin: float = 0.0,
        pos_matrix_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
        extra_fz_bounds_all: Optional[np.ndarray] = None,
        max_depth: int = 20,
        tol_width: float = 0.08,
        max_active: int = 256,
    ) -> SetInversionResult:
        t0 = time.perf_counter()
        n = len(Y)
        empty = np.ones(n, dtype=bool)
        inv_status = np.full(n, INV_INVALID_INPUT, dtype="U20")
        x_min = np.full((n, 3), np.inf, dtype=np.float64)
        x_max = np.full((n, 3), -np.inf, dtype=np.float64)
        d_min = np.full(n, np.inf, dtype=np.float64)
        nodes = np.zeros(n, dtype=np.int64)

        root_lo = self.dom_lo[None, :].copy()
        root_hi = self.dom_hi[None, :].copy()
        enc_mode = "joint_stencil_enclosure" if pos_matrix_bounds is not None else "exact_surrogate_box"

        for i in range(n):
            y_i = np.asarray(Y[i], dtype=np.float64)
            A_i = np.asarray(A_all[i], dtype=np.float64)
            b_i = np.asarray(b_all[i], dtype=np.float64)
            dz_i = float(delta_z[i]) if delta_z is not None else None
            efz_i = (float(extra_fz_bounds_all[i, 0]), float(extra_fz_bounds_all[i, 1])) if extra_fz_bounds_all is not None else None
            pmb_i = None
            if pos_matrix_bounds is not None:
                pmb_i = (
                    np.asarray(pos_matrix_bounds[0][i], dtype=np.float64),
                    np.asarray(pos_matrix_bounds[1][i], dtype=np.float64),
                    np.asarray(pos_matrix_bounds[2][i], dtype=np.float64),
                    np.asarray(pos_matrix_bounds[3][i], dtype=np.float64),
                )

            if (not np.all(np.isfinite(y_i))) or (not np.all(np.isfinite(A_i))) or (not np.all(np.isfinite(b_i))):
                inv_status[i] = INV_INVALID_INPUT
                continue
            if dz_i is not None and ((not np.isfinite(dz_i)) or (dz_i <= 0.0)):
                inv_status[i] = INV_INVALID_INPUT
                continue

            lo, hi = root_lo, root_hi
            n_eval = 0
            best_v = float("inf")
            converged = False

            for _ in range(max_depth):
                feas, c_lo, c_hi, viol = self._eval_boxes(
                    lo, hi, A_i, b_i, y_i,
                    delta_z=dz_i, k_bounds=k_bounds, depth_margin=depth_margin,
                    A_box_bounds=pmb_i, extra_fz_bounds=efz_i,
                )
                n_eval += len(lo)
                finite_v = viol[np.isfinite(viol)]
                if len(finite_v) > 0:
                    best_v = min(best_v, float(np.min(finite_v)))
                if not np.any(feas):
                    lo = lo[:0]
                    converged = True
                    break
                lo, hi = c_lo[feas], c_hi[feas]

                bnd = _select_envelope_boundary_boxes(lo, hi, full_split_until_boxes=24)
                wide = np.max(hi - lo, axis=1) > tol_width
                split_mask = bnd & wide
                if not np.any(split_mask):
                    converged = True
                    break
                keep_lo, keep_hi = lo[~split_mask], hi[~split_mask]
                sp_lo, sp_hi = _split_boxes_longest_axis(lo[split_mask], hi[split_mask])
                if len(keep_lo) + len(sp_lo) > max_active:
                    cf, sp_clo, sp_chi, cv = self._eval_boxes(
                        sp_lo, sp_hi, A_i, b_i, y_i,
                        delta_z=dz_i, k_bounds=k_bounds, depth_margin=depth_margin,
                        A_box_bounds=pmb_i, extra_fz_bounds=efz_i,
                    )
                    n_eval += len(sp_lo)
                    fv = cv[np.isfinite(cv)]
                    if len(fv) > 0:
                        best_v = min(best_v, float(np.min(fv)))
                    sp_lo, sp_hi = sp_clo[cf], sp_chi[cf]
                    lo = np.vstack([keep_lo, sp_lo]) if len(sp_lo) else keep_lo
                    hi = np.vstack([keep_hi, sp_hi]) if len(sp_hi) else keep_hi
                    if len(lo) == 0:
                        converged = True
                        break
                    if len(lo) > max_active:
                        converged = False
                        break
                else:
                    lo = np.vstack([keep_lo, sp_lo])
                    hi = np.vstack([keep_hi, sp_hi])

            nodes[i] = n_eval
            d_min[i] = best_v
            if len(lo) == 0:
                empty[i] = True
                inv_status[i] = INV_PROVABLY_EMPTY
            else:
                empty[i] = False
                x_min[i] = lo.min(axis=0)
                x_max[i] = hi.max(axis=0)
                bnd_f = _select_envelope_boundary_boxes(lo, hi, full_split_until_boxes=24)
                still_wide = np.any(np.max(hi[bnd_f] - lo[bnd_f], axis=1) > tol_width)
                inv_status[i] = INV_RESOLVED_FEASIBLE if (converged and not still_wide) else INV_BUDGET_UNRESOLVED

        return _pack_results(empty, inv_status, x_min, x_max, X_hat, d_min, nodes, time.perf_counter() - t0, enc_mode)

    def solve_uniform_grid(
        self,
        A_all: np.ndarray,
        b_all: np.ndarray,
        Y: np.ndarray,
        X_hat: np.ndarray,
        delta_z: Optional[np.ndarray] = None,
        k_bounds: Optional[Tuple[float, float]] = None,
        depth_margin: float = 0.0,
        pos_matrix_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
        grid_shape: Tuple[int, int, int] = (31, 31, 31),
    ) -> SetInversionResult:
        t0 = time.perf_counter()
        edges = [np.linspace(self.dom_lo[d], self.dom_hi[d], grid_shape[d] + 1) for d in range(3)]
        mesh_lo = np.meshgrid(edges[0][:-1], edges[1][:-1], edges[2][:-1], indexing="ij")
        mesh_hi = np.meshgrid(edges[0][1:], edges[1][1:], edges[2][1:], indexing="ij")
        lo = np.stack([m.ravel() for m in mesh_lo], axis=1)
        hi = np.stack([m.ravel() for m in mesh_hi], axis=1)
        m_cells = len(lo)

        n = len(Y)
        empty = np.ones(n, dtype=bool)
        inv_status = np.full(n, INV_INVALID_INPUT, dtype="U20")
        x_min = np.full((n, 3), np.inf, dtype=np.float64)
        x_max = np.full((n, 3), -np.inf, dtype=np.float64)
        d_min = np.full(n, np.inf, dtype=np.float64)
        nodes = np.full(n, m_cells, dtype=np.int64)
        enc_mode = "joint_stencil_enclosure" if pos_matrix_bounds is not None else "exact_surrogate_grid"

        for i in range(n):
            y_i = np.asarray(Y[i], dtype=np.float64)
            A_i = np.asarray(A_all[i], dtype=np.float64)
            b_i = np.asarray(b_all[i], dtype=np.float64)
            dz_i = float(delta_z[i]) if delta_z is not None else None
            pmb_i = None
            if pos_matrix_bounds is not None:
                pmb_i = (
                    np.asarray(pos_matrix_bounds[0][i], dtype=np.float64),
                    np.asarray(pos_matrix_bounds[1][i], dtype=np.float64),
                    np.asarray(pos_matrix_bounds[2][i], dtype=np.float64),
                    np.asarray(pos_matrix_bounds[3][i], dtype=np.float64),
                )

            if (not np.all(np.isfinite(y_i))) or (not np.all(np.isfinite(A_i))) or (not np.all(np.isfinite(b_i))):
                nodes[i] = 0
                inv_status[i] = INV_INVALID_INPUT
                continue
            if dz_i is not None and ((not np.isfinite(dz_i)) or (dz_i <= 0.0)):
                nodes[i] = 0
                inv_status[i] = INV_INVALID_INPUT
                continue

            feas, c_lo, c_hi, viol = self._eval_boxes(
                lo, hi, A_i, b_i, y_i,
                delta_z=dz_i, k_bounds=k_bounds, depth_margin=depth_margin, A_box_bounds=pmb_i,
            )
            fv = viol[np.isfinite(viol)]
            d_min[i] = float(np.min(fv)) if len(fv) > 0 else float("inf")
            if np.any(feas):
                empty[i] = False
                inv_status[i] = INV_RESOLVED_FEASIBLE
                x_min[i] = c_lo[feas].min(axis=0)
                x_max[i] = c_hi[feas].max(axis=0)
            else:
                empty[i] = True
                inv_status[i] = INV_PROVABLY_EMPTY

        return _pack_results(empty, inv_status, x_min, x_max, X_hat, d_min, nodes, time.perf_counter() - t0, enc_mode)
