"""
Unified Conformal-Physical Certification Wrapper (UnifiedCPW Framework)
(P61_PhysCert/src/unified_cpw.py).

Consolidates all P61 certification regimes under a single modular API with unified
3-state output {CERTIFIED, ABSTAIN_AMBIGUOUS, ABSTAIN_OOD_PHYSICS}:

  1. ExactAnalytical3ChBackend:
     Closed-form float64 interval arithmetic with friction-cone Cauchy-Schwarz
     tightening and strict NaN/Inf guards (zero false certification guarantee).

  2. GridPreimageBackend:
     GPU-vectorized Theorem 2 3D force preimage search via fused L_inf cdist
     (or factorized bilinear matrix evaluation for spatially varying arrays),
     supporting:
       - Per-channel calibration envelopes Delta_cal
       - Theorem 2 discrete grid Lipschitz compensation (eps_grid, r_grid)
       - Theorem 6 auxiliary physical constraints (e.g., proprioceptive depth slab
         k_min * delta_z <= F_z <= k_max * delta_z)

  3. UnifiedCPWDecision:
     Combines the three orthogonal certification axes via a single calibrated score:
       - Axis 1 (Set-Valued Physical Ambiguity / Non-Injectivity): R_cert / tau_phys
       - Axis 2 (Point Forward Residual — subsumes 2026 PR-CP):    s_PR / tau_pr
       - Axis 3 (Epistemic Uncertainty — Ensembles / Mahalanobis): U_epi / tau_epi
     With strict lexicographic priority for empty physical preimages:
       F_phys(y; C_aux) == empty  ==>  ABSTAIN_OOD_PHYSICS (score = 1000 + d_min/tau_d)
       S_unified > tau_safe       ==>  ABSTAIN_AMBIGUOUS
       otherwise                  ==>  CERTIFIED
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from cpw_exact_3ch import (
    CPW3ChConfig,
    STATUS_ABSTAIN_AMBIGUOUS,
    STATUS_ABSTAIN_OOD_PHYSICS,
    STATUS_CERTIFIED,
    cpw_certify as _exact_3ch_certify,
)


EPS_SAFE = 1e-6


@dataclass
class UnifiedCalibScales:
    """Reference normalization scales fitted STRICTLY on ID_Calib."""
    tau_phys: float = 1.0
    tau_pr: float = 1.0
    tau_epi: float = 1.0
    tau_dmin: float = 1.0
    tau_safe: float = 1.0
    k_min_proprio: Optional[float] = None
    k_max_proprio: Optional[float] = None


@dataclass
class UnifiedCertResult:
    """Standardized certification output across all sensor backends."""
    status: np.ndarray          # (N,) U20 in {CERTIFIED, ABSTAIN_AMBIGUOUS, ABSTAIN_OOD_PHYSICS}
    empty_phys: np.ndarray      # (N,) bool: True iff F_phys == empty
    r_cert: np.ndarray          # (N,) float64: worst-case L_inf preimage radius (+inf if empty)
    d_min: np.ndarray           # (N,) float64: min normalized physical residual over X_phys
    score_unified: np.ndarray   # (N,) float64: monotone certification risk score (lower = safer)
    x_min: Optional[np.ndarray] = None  # (N, 3) lower preimage envelope
    x_max: Optional[np.ndarray] = None  # (N, 3) upper preimage envelope


class ExactAnalytical3ChBackend:
    """Backend 1: Closed-form exact 3-channel physical interval envelope."""

    def __init__(self, cfg: CPW3ChConfig):
        self.cfg = cfg

    def certify(self, y: np.ndarray, x_hat: np.ndarray, tau_safe: float) -> UnifiedCertResult:
        raw = _exact_3ch_certify(y, x_hat, tau_safe, self.cfg)
        status = np.asarray(raw["status"])
        x_min = np.asarray(raw["x_min"], dtype=np.float64)
        x_max = np.asarray(raw["x_max"], dtype=np.float64)
        r_cert = np.asarray(raw["r_cert"], dtype=np.float64)
        empty_phys = status == STATUS_ABSTAIN_OOD_PHYSICS
        d_min = np.where(empty_phys, np.inf, 0.0)
        score = np.where(empty_phys, np.inf, r_cert)
        return UnifiedCertResult(
            status=status,
            empty_phys=empty_phys,
            r_cert=r_cert,
            d_min=d_min,
            score_unified=score,
            x_min=x_min,
            x_max=x_max,
        )


class GridPreimageBackend:
    """
    Backend 2: GPU-vectorized Theorem 2 3D force preimage retrieval supporting:
      - Precomputed H_C = g_fwd(C) via fused L_inf torch.cdist (BioTac 20-ch / 44-ch)
      - Factorized spatially-varying forward surrogate A(u,v) @ C^T + b(u,v) (16-ch elastic array)
      - Optional Theorem 6 proprioceptive depth slab intersection k_min * dz <= F_z <= k_max * dz
      - Optional Theorem 2 discrete grid compensation (eps_grid_c, r_grid)
    """

    def __init__(
        self,
        C_grid: np.ndarray,
        delta_cal: np.ndarray,
        device: torch.device,
        eps_grid: Optional[np.ndarray] = None,
        r_grid: float = 0.0,
        rho_shift: float = 0.0,
    ):
        self.device = device
        self.C_gpu = torch.as_tensor(C_grid, dtype=torch.float32, device=device)
        tol = np.asarray(delta_cal, dtype=np.float64)
        if eps_grid is not None:
            tol = tol + np.asarray(eps_grid, dtype=np.float64)
        self.tol_gpu = torch.as_tensor(tol, dtype=torch.float32, device=device)
        self.r_grid = float(r_grid)
        self.rho_shift = float(rho_shift)

    @torch.no_grad()
    def retrieve_static(
        self,
        Y_obs: np.ndarray,
        H_C: np.ndarray,
        x_hat: np.ndarray,
        chunk_size: int = 256,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fused L_inf cdist retrieval when forward image H_C is shared across samples."""
        inv_tol = 1.0 / (self.tol_gpu + EPS_SAFE)
        Y_gpu = torch.as_tensor(Y_obs, dtype=torch.float32, device=self.device) * inv_tol[None, :]
        H_gpu = torch.as_tensor(H_C, dtype=torch.float32, device=self.device) * inv_tol[None, :]
        xh_gpu = torch.as_tensor(x_hat, dtype=torch.float32, device=self.device)

        n = len(Y_obs)
        c0, c1, c2 = self.C_gpu[:, 0], self.C_gpu[:, 1], self.C_gpu[:, 2]
        big_pos = torch.tensor(1e9, dtype=torch.float32, device=self.device)
        big_neg = torch.tensor(-1e9, dtype=torch.float32, device=self.device)
        thresh = 1.0 + self.rho_shift

        empty_all = np.empty(n, dtype=bool)
        dmin_all = np.empty(n, dtype=np.float64)
        rcert_all = np.empty(n, dtype=np.float64)
        xmin_all = np.empty((n, 3), dtype=np.float64)
        xmax_all = np.empty((n, 3), dtype=np.float64)

        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            D = torch.cdist(Y_gpu[s:e], H_gpu, p=float("inf"))
            dm = D.min(dim=1).values
            feas = D <= thresh
            emp = feas.sum(dim=1) == 0

            xmin = torch.stack([
                torch.where(feas, c0[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c1[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c2[None, :], big_pos).min(dim=1).values,
            ], dim=1) - self.r_grid
            xmax = torch.stack([
                torch.where(feas, c0[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c1[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c2[None, :], big_neg).max(dim=1).values,
            ], dim=1) + self.r_grid

            xh = xh_gpu[s:e]
            rc = torch.maximum(torch.abs(xh - xmin), torch.abs(xmax - xh)).max(dim=1).values
            rc = torch.where(emp, torch.tensor(float("inf"), device=self.device), rc)

            empty_all[s:e] = emp.cpu().numpy()
            dmin_all[s:e] = dm.cpu().numpy()
            rcert_all[s:e] = rc.cpu().numpy()
            xmin_all[s:e] = xmin.cpu().numpy()
            xmax_all[s:e] = xmax.cpu().numpy()

        return empty_all, dmin_all, rcert_all, xmin_all, xmax_all

    @torch.no_grad()
    def retrieve_bilinear(
        self,
        g_fwd: torch.nn.Module,
        Y_obs: np.ndarray,
        UV: np.ndarray,
        x_hat: np.ndarray,
        delta_z: Optional[np.ndarray] = None,
        k_bounds: Optional[Tuple[float, float]] = None,
        chunk_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Spatially-varying bilinear clipped retrieval + optional Theorem 6 proprioceptive slab."""
        g_fwd.eval()
        Y_gpu = torch.as_tensor(Y_obs, dtype=torch.float32, device=self.device)
        UV_gpu = torch.as_tensor(UV, dtype=torch.float32, device=self.device)
        xh_gpu = torch.as_tensor(x_hat, dtype=torch.float32, device=self.device)
        dz_gpu = torch.as_tensor(delta_z, dtype=torch.float32, device=self.device) if delta_z is not None else None

        n = len(Y_obs)
        CT = self.C_gpu.T.contiguous()
        c0, c1, c2 = self.C_gpu[:, 0], self.C_gpu[:, 1], self.C_gpu[:, 2]
        inv_tol = 1.0 / (self.tol_gpu + EPS_SAFE)
        big_pos = torch.tensor(1e9, dtype=torch.float32, device=self.device)
        big_neg = torch.tensor(-1e9, dtype=torch.float32, device=self.device)
        thresh = 1.0 + self.rho_shift

        empty_all = np.empty(n, dtype=bool)
        dmin_all = np.empty(n, dtype=np.float64)
        rcert_all = np.empty(n, dtype=np.float64)
        xmin_all = np.empty((n, 3), dtype=np.float64)
        xmax_all = np.empty((n, 3), dtype=np.float64)

        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            A_b, b_b = g_fwd.get_ab(UV_gpu[s:e])
            H_b = torch.clamp(torch.matmul(A_b, CT) + b_b.unsqueeze(-1), -g_fwd.sat_bound, g_fwd.sat_bound)
            D_b = (torch.abs(Y_gpu[s:e].unsqueeze(-1) - H_b) * inv_tol[None, :, None]).max(dim=1).values

            feas = D_b <= thresh
            if dz_gpu is not None and k_bounds is not None:
                k_min, k_max = k_bounds
                dz_b = dz_gpu[s:e]
                slab = (c2[None, :] >= (k_min * dz_b)[:, None]) & (c2[None, :] <= (k_max * dz_b)[:, None])
                feas = feas & slab
                dm = torch.where(slab, D_b, big_pos).min(dim=1).values
            else:
                dm = D_b.min(dim=1).values

            emp = feas.sum(dim=1) == 0
            xmin = torch.stack([
                torch.where(feas, c0[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c1[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c2[None, :], big_pos).min(dim=1).values,
            ], dim=1) - self.r_grid
            xmax = torch.stack([
                torch.where(feas, c0[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c1[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c2[None, :], big_neg).max(dim=1).values,
            ], dim=1) + self.r_grid

            xh = xh_gpu[s:e]
            rc = torch.maximum(torch.abs(xh - xmin), torch.abs(xmax - xh)).max(dim=1).values
            rc = torch.where(emp, torch.tensor(float("inf"), device=self.device), rc)

            empty_all[s:e] = emp.cpu().numpy()
            dmin_all[s:e] = dm.cpu().numpy()
            rcert_all[s:e] = rc.cpu().numpy()
            xmin_all[s:e] = xmin.cpu().numpy()
            xmax_all[s:e] = xmax.cpu().numpy()

        return empty_all, dmin_all, rcert_all, xmin_all, xmax_all


class UnifiedCPW:
    """
    Single canonical certification wrapper (Unified_CPW) with unified 3-state output:
      1. ABSTAIN_OOD_PHYSICS:
         If the calibrated physical preimage F_phys(y; C_aux) is empty, emit
         ABSTAIN_OOD_PHYSICS with lexicographic score
           S_CPW = 1000 + d_min/tau_d + 0.1*(s_PR/tau_pr) + 0.1*(U_epi/tau_epi).
      2. ABSTAIN_AMBIGUOUS:
         If F_phys != empty and the normalized 3-axis score
           S_CPW = max(R_cert/tau_phys, s_PR/tau_pr, U_epi/tau_epi) > tau_safe
         (omitting any axis not supplied by the sensor/model setup), emit
         ABSTAIN_AMBIGUOUS.
      3. CERTIFIED:
         Otherwise, certify the calibrated envelope/radius.

    All reference scales (tau_phys, tau_pr, tau_epi, tau_dmin) and operating
    threshold tau_safe are fitted strictly on ID_Calib.
    """

    @classmethod
    def canonical(cls) -> "UnifiedCPW":
        """Return the single canonical Unified_CPW configuration (all axes active + empty gate)."""
        return cls(w_preimage=1.0, w_pr=1.0, w_epi=1.0, use_empty_gate=True)

    def __init__(
        self,
        w_preimage: float = 1.0,
        w_pr: float = 1.0,
        w_epi: float = 1.0,
        use_empty_gate: bool = True,
    ):
        self.w_preimage = float(w_preimage)
        self.w_pr = float(w_pr)
        self.w_epi = float(w_epi)
        self.use_empty_gate = bool(use_empty_gate)
        self.scales: Optional[UnifiedCalibScales] = None

    def fit_calibration(
        self,
        r_cert_cal: Optional[np.ndarray],
        empty_cal: Optional[np.ndarray],
        d_min_cal: Optional[np.ndarray],
        s_pr_cal: Optional[np.ndarray],
        u_epi_cal: Optional[np.ndarray],
        alpha: float = 0.05,
        quantile_pct: float = 95.0,
    ) -> UnifiedCalibScales:
        """Fit all normalization scales and operating threshold tau_safe STRICTLY on ID_Calib."""
        tau_phys = 1.0
        if r_cert_cal is not None and empty_cal is not None:
            fin = r_cert_cal[~empty_cal]
            if len(fin) > 0:
                tau_phys = float(np.percentile(fin, quantile_pct))
        tau_pr = float(np.percentile(s_pr_cal, quantile_pct)) if s_pr_cal is not None else 1.0
        tau_epi = float(np.percentile(u_epi_cal, quantile_pct)) if u_epi_cal is not None else 1.0
        tau_dmin = float(np.percentile(d_min_cal, quantile_pct)) if d_min_cal is not None else 1.0

        self.scales = UnifiedCalibScales(
            tau_phys=max(tau_phys, EPS_SAFE),
            tau_pr=max(tau_pr, EPS_SAFE),
            tau_epi=max(tau_epi, EPS_SAFE),
            tau_dmin=max(tau_dmin, EPS_SAFE),
            tau_safe=1.0,
        )
        # Compute exact finite-sample (1 - alpha) calibration threshold on ID_Calib
        cal_res = self.score(r_cert_cal, empty_cal, d_min_cal, s_pr_cal, u_epi_cal)
        sc_sorted = np.sort(cal_res.score_unified.astype(np.float64))
        k = int(np.ceil((len(sc_sorted) + 1) * (1.0 - alpha)))
        self.scales.tau_safe = float(sc_sorted[min(k - 1, len(sc_sorted) - 1)])
        return self.scales

    def score(
        self,
        r_cert: Optional[np.ndarray],
        empty_phys: Optional[np.ndarray],
        d_min: Optional[np.ndarray],
        s_pr: Optional[np.ndarray],
        u_epi: Optional[np.ndarray],
        x_min: Optional[np.ndarray] = None,
        x_max: Optional[np.ndarray] = None,
    ) -> UnifiedCertResult:
        assert self.scales is not None, "Call fit_calibration on ID_Calib first!"
        # Infer N
        ref_arr = next(a for a in (r_cert, s_pr, u_epi, d_min) if a is not None)
        n = len(ref_arr)

        emp = np.asarray(empty_phys, dtype=bool) if empty_phys is not None else np.zeros(n, dtype=bool)
        rc = np.asarray(r_cert, dtype=np.float64) if r_cert is not None else np.zeros(n, dtype=np.float64)
        dm = np.asarray(d_min, dtype=np.float64) if d_min is not None else np.zeros(n, dtype=np.float64)

        terms = []
        if self.w_preimage > 0.0 and r_cert is not None:
            rc_safe = np.where(emp, 0.0, rc)
            terms.append(self.w_preimage * (rc_safe / self.scales.tau_phys))
        if self.w_pr > 0.0 and s_pr is not None:
            terms.append(self.w_pr * (np.asarray(s_pr, dtype=np.float64) / self.scales.tau_pr))
        if self.w_epi > 0.0 and u_epi is not None:
            terms.append(self.w_epi * (np.asarray(u_epi, dtype=np.float64) / self.scales.tau_epi))

        if len(terms) == 0:
            base_score = np.zeros(n, dtype=np.float64)
        else:
            base_score = np.maximum.reduce(terms)

        # Lexicographic empty-set physical gate priority
        if self.use_empty_gate:
            empty_score = 1000.0 + (dm / self.scales.tau_dmin)
            if self.w_pr > 0.0 and s_pr is not None:
                empty_score = empty_score + 0.1 * (np.asarray(s_pr, dtype=np.float64) / self.scales.tau_pr)
            if self.w_epi > 0.0 and u_epi is not None:
                empty_score = empty_score + 0.1 * (np.asarray(u_epi, dtype=np.float64) / self.scales.tau_epi)
            unified_score = np.where(emp, empty_score, base_score)
        else:
            unified_score = base_score

        status = np.full(n, STATUS_CERTIFIED, dtype="U20")
        if self.use_empty_gate:
            status[emp] = STATUS_ABSTAIN_OOD_PHYSICS
            status[(~emp) & (unified_score > self.scales.tau_safe)] = STATUS_ABSTAIN_AMBIGUOUS
        else:
            status[unified_score > self.scales.tau_safe] = STATUS_ABSTAIN_AMBIGUOUS

        return UnifiedCertResult(
            status=status,
            empty_phys=emp,
            r_cert=rc,
            d_min=dm,
            score_unified=unified_score,
            x_min=x_min,
            x_max=x_max,
        )
