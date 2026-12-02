"""
PhysCert V2 Core Certification Engine (P61_PhysCert/src/v2/physcert_v2.py).

Fixes all 8 V1 code-logic and statistical-discipline defects:
  (a) Fail-closed NaN / Inf guard: status initializes to ABSTAIN_OOD_PHYSICS;
      any non-finite observation, prediction, residual, or score forces abstention.
  (b) Cell-level interval intersection for proprioceptive depth delta_z:
      tests [l_z, u_z] intersect [F_z_lo(delta_z), F_z_hi(delta_z)] != empty
      and tightens z-bounds instead of testing cell centers only.
  (c) Explicit error compensation on 16-ch bilinear backend via exact interval
      box bounds [A c + b - |A| r, A c + b + |A| r] + optional position margin.
  (d) Explicit lexicographic state priority (tier, score) — no magic constant 1000 —
      and explicitly declared PhysicalDomainConfig bounds (no train-minmax clipping).
  (e) Explicit L2 vs Linf norm bookkeeping across errors, radii, and safety budgets.
  (f) Zero-acceptance statistical hygiene: conditional metrics return NaN ("N/A")
      whenever n_accepted == 0 (never reporting 0.00% risk on zero accepted points).
  (g) Trial-level (group_id) block bootstrap 95% CI alongside frame-level Wilson CI,
      plus strict disjoint Calib_Fit vs Calib_Risk split support.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


STATUS_CERTIFIED = "CERTIFIED"
STATUS_ABSTAIN_AMBIGUOUS = "ABSTAIN_AMBIGUOUS"
STATUS_ABSTAIN_OOD_PHYSICS = "ABSTAIN_OOD_PHYSICS"

# Explicit lexicographic tiers (higher tier = higher risk / stricter abstention)
TIER_CERTIFIED = 0
TIER_AMBIGUOUS = 1
TIER_OOD_OR_INVALID = 2

EPS_SAFE = 1e-9


@dataclass(frozen=True)
class PhysicalDomainConfig:
    """Explicitly declared physical operating domain (independent of training min/max)."""
    name: str
    f_min: Tuple[float, float, float]
    f_max: Tuple[float, float, float]
    mu_max: Optional[float] = None

    def as_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(self.f_min, dtype=np.float64)
        hi = np.asarray(self.f_max, dtype=np.float64)
        assert lo.shape == (3,) and hi.shape == (3,) and np.all(hi > lo), "Invalid physical domain bounds"
        return lo, hi


@dataclass
class V2CalibScales:
    """Normalization scales fitted STRICTLY on ID_Calib_Fit (never on Calib_Risk or test)."""
    tau_phys: float = 1.0
    tau_pr: float = 1.0
    tau_epi: float = 1.0
    tau_dmin: float = 1.0
    norm_type: str = "L2"  # "L2" or "Linf"


@dataclass
class V2CertOutput:
    """Structured V2 certification output with explicit tier and norm bookkeeping."""
    status: np.ndarray           # (N,) U24
    tier: np.ndarray             # (N,) int8 in {0, 1, 2}
    accepted: np.ndarray         # (N,) bool (True iff status == CERTIFIED)
    invalid_input: np.ndarray    # (N,) bool (True iff NaN/Inf detected)
    empty_phys: np.ndarray       # (N,) bool (True iff F_phys == empty or invalid)
    rank_score: np.ndarray       # (N,) float64 within-tier score (finite for valid rows, +inf for invalid)
    radius_linf: np.ndarray      # (N,) float64 worst-case L_inf preimage radius (+inf if empty/invalid)
    radius_l2: np.ndarray        # (N,) float64 worst-case L_2 corner radius (+inf if empty/invalid)
    norm_type: str               # "L2" or "Linf"


def compute_box_worst_radii(
    x_hat: np.ndarray,
    x_min: np.ndarray,
    x_max: np.ndarray,
    empty_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute both worst-case L_inf and exact worst-case box-corner L_2 radius from x_hat."""
    xh = np.asarray(x_hat, dtype=np.float64)
    lo = np.asarray(x_min, dtype=np.float64)
    hi = np.asarray(x_max, dtype=np.float64)
    emp = np.asarray(empty_mask, dtype=bool)

    dx = np.maximum(np.abs(xh - lo), np.abs(hi - xh))  # (N, 3) worst coordinate deviation per axis
    bad = emp | (~np.all(np.isfinite(dx), axis=1)) | np.any(lo > hi + 1e-12, axis=1)
    r_linf = np.where(bad, np.inf, np.max(dx, axis=1))
    r_l2 = np.where(bad, np.inf, np.linalg.norm(dx, axis=1))
    return r_linf, r_l2


def cell_depth_interval_intersect(
    cell_lo_z: np.ndarray,
    cell_hi_z: np.ndarray,
    delta_z: float,
    k_min: float,
    k_max: float,
    depth_margin: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact cell-level interval intersection between cell z-intervals [cell_lo_z, cell_hi_z]
    and the calibrated proprioceptive force slab:
        F_z in [k_min * max(0, delta_z - depth_margin), k_max * (delta_z + depth_margin)].
    Returns (intersects_mask, clipped_lo_z, clipped_hi_z).
    Fail-closed: non-finite or negative delta_z returns all-False (forces abstention).
    """
    lo = np.asarray(cell_lo_z, dtype=np.float64)
    hi = np.asarray(cell_hi_z, dtype=np.float64)
    if (not np.isfinite(delta_z)) or (delta_z <= 0.0) or (not np.isfinite(k_min)) or (not np.isfinite(k_max)) or (k_min > k_max):
        return np.zeros(lo.shape, dtype=bool), np.full_like(lo, np.inf), np.full_like(hi, -np.inf)

    fz_lo = k_min * max(0.0, float(delta_z) - float(depth_margin))
    fz_hi = k_max * (float(delta_z) + float(depth_margin))
    new_lo = np.maximum(lo, fz_lo)
    new_hi = np.minimum(hi, fz_hi)
    ok = (new_lo <= new_hi + 1e-12) & np.isfinite(lo) & np.isfinite(hi)
    return ok, new_lo, new_hi


def bilinear_box_output_bounds(
    A: np.ndarray,
    b: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    sat_bound: float,
    extra_channel_margin: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact interval-arithmetic output enclosure for clipped bilinear forward model:
        H(x) = clip(A @ x + b, -sat_bound, sat_bound),  x in [box_lo, box_hi].
    Because each channel is affine in x and clip is monotone, this bound is EXACT
    (zero linearization error on the surrogate, zero false pruning).
    Shapes:
      A: (C, 3), b: (C,)
      box_lo, box_hi: (M, 3)
    Returns:
      h_lo, h_hi: (M, C)
    """
    center = 0.5 * (box_lo + box_hi)         # (M, 3)
    half = 0.5 * np.maximum(0.0, box_hi - box_lo)  # (M, 3)
    mid = center @ A.T + b[None, :]          # (M, C)
    rad = half @ np.abs(A).T                 # (M, C)
    h_lo = np.clip(mid - rad, -sat_bound, sat_bound)
    h_hi = np.clip(mid + rad, -sat_bound, sat_bound)
    if extra_channel_margin is not None:
        m = np.asarray(extra_channel_margin, dtype=np.float64)
        h_lo = h_lo - m[None, :]
        h_hi = h_hi + m[None, :]
    return h_lo, h_hi


class UnifiedCPWV2:
    """
    Hardened PhysCert V2 certification wrapper.
      - Fail-closed initialization (defaults to ABSTAIN_OOD_PHYSICS).
      - Strict NaN / Inf guard on every input array.
      - Explicit lexicographic priority (tier, score) — no 1000+ magic numbers.
      - Separate fit_scales (on Calib_Fit) and decide (with threshold lambda_safe
        calibrated on disjoint Calib_Risk via Selective CRC).
    """

    def __init__(
        self,
        w_preimage: float = 1.0,
        w_pr: float = 1.0,
        w_epi: float = 1.0,
        use_empty_gate: bool = True,
        norm_type: str = "L2",
    ):
        assert norm_type in ("L2", "Linf"), f"Unsupported norm_type: {norm_type}"
        self.w_preimage = float(w_preimage)
        self.w_pr = float(w_pr)
        self.w_epi = float(w_epi)
        self.use_empty_gate = bool(use_empty_gate)
        self.norm_type = norm_type
        self.scales: Optional[V2CalibScales] = None

    def fit_scales(
        self,
        r_cert_fit: Optional[np.ndarray],
        empty_fit: Optional[np.ndarray],
        d_min_fit: Optional[np.ndarray],
        s_pr_fit: Optional[np.ndarray],
        u_epi_fit: Optional[np.ndarray],
        quantile_pct: float = 95.0,
    ) -> V2CalibScales:
        """Fit normalization scales STRICTLY on Calib_Fit (finite values only)."""
        def _safe_q(arr: Optional[np.ndarray], mask: Optional[np.ndarray] = None) -> float:
            if arr is None:
                return 1.0
            a = np.asarray(arr, dtype=np.float64)
            valid = np.isfinite(a)
            if mask is not None:
                valid = valid & (~np.asarray(mask, dtype=bool))
            if not np.any(valid):
                return 1.0
            return max(float(np.percentile(a[valid], quantile_pct)), EPS_SAFE)

        self.scales = V2CalibScales(
            tau_phys=_safe_q(r_cert_fit, empty_fit),
            tau_pr=_safe_q(s_pr_fit),
            tau_epi=_safe_q(u_epi_fit),
            tau_dmin=_safe_q(d_min_fit),
            norm_type=self.norm_type,
        )
        return self.scales

    def score_and_decide(
        self,
        lambda_safe: float,
        r_cert: Optional[np.ndarray] = None,
        empty_phys: Optional[np.ndarray] = None,
        d_min: Optional[np.ndarray] = None,
        s_pr: Optional[np.ndarray] = None,
        u_epi: Optional[np.ndarray] = None,
        r_cert_l2: Optional[np.ndarray] = None,
        extra_valid_mask: Optional[np.ndarray] = None,
    ) -> V2CertOutput:
        assert self.scales is not None, "Call fit_scales on Calib_Fit first!"
        ref = next(a for a in (r_cert, s_pr, u_epi, d_min, empty_phys) if a is not None)
        n = len(ref)

        # Fail-closed defaults: every row starts as OOD/INVALID unless explicitly certified!
        status = np.full(n, STATUS_ABSTAIN_OOD_PHYSICS, dtype="U24")
        tier = np.full(n, TIER_OOD_OR_INVALID, dtype=np.int8)

        invalid = np.zeros(n, dtype=bool)
        if not np.isfinite(lambda_safe):
            invalid[:] = True
        if extra_valid_mask is not None:
            invalid |= ~np.asarray(extra_valid_mask, dtype=bool)

        emp = np.asarray(empty_phys, dtype=bool) if empty_phys is not None else np.zeros(n, dtype=bool)

        # Check finiteness on every active axis (for non-empty rows on r_cert, and all rows on s_pr / u_epi / d_min)
        if r_cert is not None:
            rc = np.asarray(r_cert, dtype=np.float64)
            if self.w_preimage > 0.0:
                invalid |= (~emp) & (~np.isfinite(rc))
        else:
            rc = np.zeros(n, dtype=np.float64)

        rc_l2 = np.asarray(r_cert_l2, dtype=np.float64) if r_cert_l2 is not None else (rc * np.sqrt(3.0))

        if d_min is not None:
            dm = np.asarray(d_min, dtype=np.float64)
            invalid |= (~emp) & (~np.isfinite(dm))
        else:
            dm = np.zeros(n, dtype=np.float64)

        if s_pr is not None:
            spr = np.asarray(s_pr, dtype=np.float64)
            if self.w_pr > 0.0:
                invalid |= ~np.isfinite(spr)
        else:
            spr = None

        if u_epi is not None:
            uepi = np.asarray(u_epi, dtype=np.float64)
            if self.w_epi > 0.0:
                invalid |= ~np.isfinite(uepi)
        else:
            uepi = None

        # Compute base multi-axis risk score safely on valid non-empty entries
        terms = []
        if self.w_preimage > 0.0 and r_cert is not None:
            rc_safe = np.where(emp | invalid, np.inf, rc)
            terms.append(self.w_preimage * (rc_safe / self.scales.tau_phys))
        if self.w_pr > 0.0 and spr is not None:
            terms.append(self.w_pr * (np.where(invalid, np.inf, spr) / self.scales.tau_pr))
        if self.w_epi > 0.0 and uepi is not None:
            terms.append(self.w_epi * (np.where(invalid, np.inf, uepi) / self.scales.tau_epi))

        if len(terms) == 0:
            base_score = np.where(invalid, np.inf, 0.0)
        else:
            base_score = np.maximum.reduce(terms)
        invalid |= (~emp) & (~np.isfinite(base_score))

        # Explicit lexicographic tier assignment (NO magic 1000 constant!)
        ood_mask = invalid | (emp if self.use_empty_gate else np.zeros(n, dtype=bool))
        amb_mask = (~ood_mask) & (base_score > lambda_safe)
        cert_mask = (~ood_mask) & (base_score <= lambda_safe)

        tier[cert_mask] = TIER_CERTIFIED
        tier[amb_mask] = TIER_AMBIGUOUS
        tier[ood_mask] = TIER_OOD_OR_INVALID

        status[cert_mask] = STATUS_CERTIFIED
        status[amb_mask] = STATUS_ABSTAIN_AMBIGUOUS
        status[ood_mask] = STATUS_ABSTAIN_OOD_PHYSICS

        # Within-tier ranking score (always finite for valid OOD rows using normalized d_min; +inf for NaN/Inf)
        ood_rank = np.where(
            invalid | (~np.isfinite(dm)),
            np.inf,
            dm / self.scales.tau_dmin,
        )
        rank_score = np.where(ood_mask, ood_rank, base_score)

        return V2CertOutput(
            status=status,
            tier=tier,
            accepted=cert_mask,
            invalid_input=invalid,
            empty_phys=emp | invalid,
            rank_score=rank_score,
            radius_linf=np.where(ood_mask, np.inf, rc),
            radius_l2=np.where(ood_mask, np.inf, rc_l2),
            norm_type=self.norm_type,
        )

    @staticmethod
    def lexicographic_argsort(out: V2CertOutput) -> np.ndarray:
        """
        Rank samples from safest to riskiest using explicit lexicographic key:
          1. tier (0=CERTIFIED < 1=ABSTAIN_AMBIGUOUS < 2=ABSTAIN_OOD_PHYSICS)
          2. rank_score within tier (NaN/Inf placed strictly last)
        Zero magic constants needed!
        """
        is_nonfinite = (~np.isfinite(out.rank_score)).astype(np.int8)
        safe_val = np.where(np.isfinite(out.rank_score), out.rank_score, 0.0)
        return np.lexsort((safe_val, is_nonfinite, out.tier))


# ==============================================================================
# STATISTICAL HYGIENE: ZERO-ACCEPTANCE N/A + WILSON CI + TRIAL BLOCK BOOTSTRAP
# ==============================================================================
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z ** 2) / (4.0 * n * n))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def trial_block_bootstrap_risk_ci(
    fail_indicator: np.ndarray,
    accepted_mask: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Cluster/trial-level block bootstrap 95% CI for conditional risk Pr(fail | accepted=1).
    Resamples whole independent trials (group_id) with replacement to account for
    intra-trial temporal correlation. Returns (nan, nan) if n_accepted == 0.
    """
    acc = np.asarray(accepted_mask, dtype=bool)
    if int(acc.sum()) == 0:
        return float("nan"), float("nan")

    fail = np.asarray(fail_indicator, dtype=np.float64)
    gids = np.asarray(group_ids)
    uniq_g, inv = np.unique(gids, return_inverse=True)
    G = len(uniq_g)
    if G < 2:
        return float("nan"), float("nan")

    # Pre-aggregate per-trial accepted counts and failure counts (O(N), then O(B*G) fast!)
    n_acc_g = np.bincount(inv, weights=acc.astype(np.float64), minlength=G)
    n_fail_g = np.bincount(inv, weights=(acc & (fail > 0.5)).astype(np.float64), minlength=G)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    tot_acc = n_acc_g[idx].sum(axis=1)
    tot_fail = n_fail_g[idx].sum(axis=1)
    valid = tot_acc > 0
    if not np.any(valid):
        return float("nan"), float("nan")
    boot_risk = tot_fail[valid] / tot_acc[valid]
    return float(np.percentile(boot_risk, 2.5)), float(np.percentile(boot_risk, 97.5))


def evaluate_selective_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    accepted_mask: np.ndarray,
    eps_safe: float,
    norm_type: str = "L2",
    group_ids: Optional[np.ndarray] = None,
    n_boot: int = 500,
    boot_seed: int = 42,
) -> Dict[str, object]:
    """
    Honest V2 evaluation with strict zero-acceptance hygiene:
      - When n_accepted == 0, ALL conditional metrics (cond_risk, cond_cov, CIs,
        max_err_acc) are NaN (display as 'N/A', NEVER 0.00%!).
      - Records both L2 and Linf errors explicitly.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    acc = np.asarray(accepted_mask, dtype=bool)
    n = len(yt)
    n_acc = int(acc.sum())
    acc_rate = float(n_acc / n) if n > 0 else float("nan")
    abst_rate = float(1.0 - acc_rate) if n > 0 else float("nan")

    diff = yp - yt
    err_l2 = np.linalg.norm(diff, axis=1)
    err_linf = np.max(np.abs(diff), axis=1)
    err_eval = err_linf if norm_type == "Linf" else err_l2
    fail_all = (~np.isfinite(err_eval)) | (err_eval > float(eps_safe) + 1e-12)

    if n_acc == 0:
        return {
            "n_samples": n,
            "n_accepted": 0,
            "acceptance_rate": 0.0,
            "abstain_rate": 1.0,
            "norm_type": norm_type,
            "eps_safe": float(eps_safe),
            "cond_coverage": float("nan"),
            "cond_risk": float("nan"),
            "cond_risk_display": "N/A",
            "wilson_risk_ci_low": float("nan"),
            "wilson_risk_ci_high": float("nan"),
            "block_boot_risk_ci_low": float("nan"),
            "block_boot_risk_ci_high": float("nan"),
            "false_cert_count": 0,
            "max_err_l2_acc": float("nan"),
            "max_err_linf_acc": float("nan"),
        }

    k_fail = int(fail_all[acc].sum())
    cond_risk = float(k_fail / n_acc)
    cond_cov = float(1.0 - cond_risk)
    w_lo, w_hi = wilson_ci(k_fail, n_acc)
    if group_ids is not None:
        b_lo, b_hi = trial_block_bootstrap_risk_ci(fail_all, acc, group_ids, n_boot=n_boot, seed=boot_seed)
    else:
        b_lo, b_hi = float("nan"), float("nan")

    return {
        "n_samples": n,
        "n_accepted": n_acc,
        "acceptance_rate": acc_rate,
        "abstain_rate": abst_rate,
        "norm_type": norm_type,
        "eps_safe": float(eps_safe),
        "cond_coverage": cond_cov,
        "cond_risk": cond_risk,
        "cond_risk_display": f"{cond_risk * 100.0:.2f}%",
        "wilson_risk_ci_low": w_lo,
        "wilson_risk_ci_high": w_hi,
        "block_boot_risk_ci_low": b_lo,
        "block_boot_risk_ci_high": b_hi,
        "false_cert_count": k_fail,
        "max_err_l2_acc": float(np.max(err_l2[acc])),
        "max_err_linf_acc": float(np.max(err_linf[acc])),
    }


def fmt_risk(val: float) -> str:
    """Format conditional risk strictly as 'N/A' when NaN (zero accepted samples)."""
    return "N/A" if (val is None or not np.isfinite(val)) else f"{val * 100.0:.2f}%"
