"""
PhysCert V2.2 Core Certification Engine — R2 Audit Hardened
(P61_PhysCert/src/v2/physcert_v2.py).

Incorporates all V2 fixes plus R2 source-audit fixes (R01, R06, R07, R08, Q01):
  - R01: Joint force-box x position-box matrix-interval enclosure
         `bilinear_joint_box_output_bounds` (eliminates single-point F_ref fallacy;
         explicitly labeled as stencil-bounded joint enclosure over position box).
  - R06: Strict finite-value & norm contract across BOTH r_cert_linf and r_cert_l2:
         non-finite r_cert_l2 forces ABSTAIN_OOD_PHYSICS; Axis 1 uses r_cert_l2
         when norm_type=='L2' and r_cert_linf when norm_type=='Linf'; explicit
         floating-point cushion FP_TOL=1e-9 prevents boundary false pruning.
  - R07: Hardened `exact_3ch_v2_certify` wrapper around frozen V1 `cpw_exact_3ch.py`
         fixing non-finite/negative tau_safe default-certification & zero-tol pruning
         without modifying V1 SHA-256 frozen `src/cpw_exact_3ch.py`.
  - R08: Strict `verify_v1_baseline_strict` guard requiring all 9 committed V1 files
         to exist and match SHA256SUMS.txt (never passes with 0 verified files).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from cpw_exact_3ch import CPW3ChConfig, cpw_certify as _legacy_exact_3ch_certify


STATUS_CERTIFIED = "CERTIFIED"
STATUS_ABSTAIN_AMBIGUOUS = "ABSTAIN_AMBIGUOUS"
STATUS_ABSTAIN_OOD_PHYSICS = "ABSTAIN_OOD_PHYSICS"

# Explicit lexicographic tiers (higher tier = stricter abstention)
TIER_CERTIFIED = 0
TIER_AMBIGUOUS = 1
TIER_OOD_OR_INVALID = 2

EPS_SAFE = 1e-9
FP_TOL = 1e-9  # R06: Explicit floating-point cushion preventing false boundary pruning

# R08: Mandatory committed V1 files that MUST exist and match SHA256SUMS.txt
REQUIRED_V1_COMMITTED_FILES = (
    "runs/final_manuscript_frozen/final_table1_biotac.csv",
    "runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv",
    "runs/final_manuscript_frozen/final_table3_ablations.csv",
    "runs/final_manuscript_frozen/meta_4a_refined.json",
    "src/unified_cpw.py",
    "src/cpw_exact_3ch.py",
    "src/run_unified_benchmarks.py",
    "src/study_4a_biotac_closure.py",
    "src/verify_final_manuscript.py",
)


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
    """Structured V2.2 certification output with explicit tier and norm bookkeeping."""
    status: np.ndarray           # (N,) U24
    tier: np.ndarray             # (N,) int8 in {0, 1, 2}
    accepted: np.ndarray         # (N,) bool (True iff status == CERTIFIED)
    invalid_input: np.ndarray    # (N,) bool (True iff NaN/Inf detected)
    empty_phys: np.ndarray       # (N,) bool (True iff F_phys == empty or invalid)
    rank_score: np.ndarray       # (N,) float64 within-tier score
    radius_linf: np.ndarray      # (N,) float64 worst-case L_inf preimage radius (+inf if empty/invalid)
    radius_l2: np.ndarray        # (N,) float64 worst-case L_2 corner radius (+inf if empty/invalid)
    active_radius: np.ndarray    # (N,) float64 radius matching norm_type
    norm_type: str               # "L2" or "Linf"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v1_baseline_strict(root: Path) -> Tuple[int, list]:
    """
    R08-hardened V1 baseline guard.
    Raises FileNotFoundError / AssertionError if SHA256SUMS.txt or ANY of the 9
    required committed V1 artifacts is missing or modified (NEVER passes with 0 checks).
    Returns (verified_count, skipped_optional_untracked_files).
    """
    sha_path = root / "runs" / "final_manuscript_frozen" / "SHA256SUMS.txt"
    if not sha_path.exists():
        raise FileNotFoundError(f"V1 SHA256SUMS.txt missing: {sha_path}")

    manifest = {}
    for line in sha_path.read_text(encoding="utf-8").strip().splitlines():
        expected, rel = line.split("  ", 1)
        manifest[rel] = expected

    # Verify all mandatory committed V1 files are both listed and present on disk
    for req in REQUIRED_V1_COMMITTED_FILES:
        if req not in manifest:
            raise AssertionError(f"Mandatory V1 artifact absent from SHA256SUMS.txt: {req}")
        target = root / req
        if not target.exists():
            raise FileNotFoundError(f"Mandatory V1 artifact missing on disk: {target}")

    verified = 0
    skipped_optional = []
    for rel, expected in manifest.items():
        target = root / rel
        if not target.exists():
            # Only optional untracked intermediates (e.g. *.npz / runs/stage*) may be absent on clean clone
            assert rel not in REQUIRED_V1_COMMITTED_FILES
            skipped_optional.append(rel)
            continue
        actual = sha256_file(target)
        if actual != expected:
            raise AssertionError(f"V1 SHA-256 mismatch on {rel}: expected {expected}, got {actual}")
        verified += 1

    if verified < len(REQUIRED_V1_COMMITTED_FILES):
        raise AssertionError(
            f"V1 guard verified only {verified} files (< {len(REQUIRED_V1_COMMITTED_FILES)} required)"
        )
    return verified, skipped_optional


def exact_3ch_v2_certify(
    y: np.ndarray,
    x_hat: np.ndarray,
    tau_safe: float,
    cfg: CPW3ChConfig,
    norm_type: str = "Linf",
) -> Dict[str, np.ndarray]:
    """
    R07-hardened V2 entrypoint for the 3-channel analytical model (wraps frozen V1
    src/cpw_exact_3ch.py without altering V1 SHA-256 checksums):
      - Fail-closed default status = STATUS_ABSTAIN_OOD_PHYSICS.
      - Non-finite or negative tau_safe forces 100% ABSTAIN_OOD_PHYSICS (never default CERTIFIED).
      - Non-finite y or x_hat forces ABSTAIN_OOD_PHYSICS.
      - Applies FP_TOL=1e-9 cushion on x_min <= x_max + FP_TOL to prevent boundary false pruning.
      - Explicit norm_type ('Linf' or 'L2') bookkeeping.
    """
    assert norm_type in ("Linf", "L2")
    y_arr = np.atleast_2d(np.asarray(y, dtype=np.float64))
    xh_arr = np.atleast_2d(np.asarray(x_hat, dtype=np.float64))
    n = len(y_arr)

    status = np.full(n, STATUS_ABSTAIN_OOD_PHYSICS, dtype="U24")
    x_min = np.full((n, 3), np.inf, dtype=np.float64)
    x_max = np.full((n, 3), -np.inf, dtype=np.float64)
    r_linf = np.full(n, np.inf, dtype=np.float64)
    r_l2 = np.full(n, np.inf, dtype=np.float64)

    tau_ok = isinstance(tau_safe, (int, float, np.number)) and np.isfinite(float(tau_safe)) and (float(tau_safe) >= 0.0)
    if not tau_ok:
        return {
            "status": status, "x_min": x_min, "x_max": x_max,
            "r_linf": r_linf, "r_l2": r_l2, "accepted": np.zeros(n, dtype=bool),
            "norm_type": norm_type,
        }

    row_finite = np.all(np.isfinite(y_arr), axis=1) & np.all(np.isfinite(xh_arr), axis=1)
    if not np.any(row_finite):
        return {
            "status": status, "x_min": x_min, "x_max": x_max,
            "r_linf": r_linf, "r_l2": r_l2, "accepted": np.zeros(n, dtype=bool),
            "norm_type": norm_type,
        }

    # Evaluate frozen V1 analytical interval bounds strictly on finite rows
    idx_fin = np.flatnonzero(row_finite)
    raw = _legacy_exact_3ch_certify(y_arr[idx_fin], xh_arr[idx_fin], float(tau_safe), cfg)
    xm = np.atleast_2d(np.asarray(raw["x_min"], dtype=np.float64))
    xx = np.atleast_2d(np.asarray(raw["x_max"], dtype=np.float64))
    raw_st = np.atleast_1d(np.asarray(raw["status"]))

    # R06: Guard against zero-tolerance floating-point false pruning on boundary-tight intervals
    tiny_inv = (xm > xx) & (xm <= xx + FP_TOL)
    if np.any(tiny_inv):
        mid = 0.5 * (xm + xx)
        xm = np.where(tiny_inv, mid, xm)
        xx = np.where(tiny_inv, mid, xx)

    infeasible = (raw_st == STATUS_ABSTAIN_OOD_PHYSICS) & np.any(xm > xx + FP_TOL, axis=1)
    # Also respect observation out-of-bounds from legacy status when y is physically impossible
    obs_ood = (
        (y_arr[idx_fin, 0] > cfg.S_n + cfg.delta + FP_TOL)
        | (np.abs(y_arr[idx_fin, 1]) > cfg.S_t + cfg.delta + FP_TOL)
        | (np.abs(y_arr[idx_fin, 2]) > cfg.S_t + cfg.delta + FP_TOL)
    )
    emp = infeasible | obs_ood | np.any(xm > xx + FP_TOL, axis=1) | np.any(np.isnan(xm), axis=1) | np.any(np.isnan(xx), axis=1)

    rl_i, r2_i = compute_box_worst_radii(xh_arr[idx_fin], xm, xx, emp)
    r_act = r2_i if norm_type == "L2" else rl_i

    st_sub = np.full(len(idx_fin), STATUS_ABSTAIN_OOD_PHYSICS, dtype="U24")
    amb = (~emp) & ((~np.isfinite(r_act)) | (r_act > float(tau_safe) + FP_TOL))
    cert = (~emp) & np.isfinite(r_act) & (r_act <= float(tau_safe) + FP_TOL)
    st_sub[amb] = STATUS_ABSTAIN_AMBIGUOUS
    st_sub[cert] = STATUS_CERTIFIED

    status[idx_fin] = st_sub
    x_min[idx_fin] = xm
    x_max[idx_fin] = xx
    r_linf[idx_fin] = rl_i
    r_l2[idx_fin] = r2_i

    return {
        "status": status, "x_min": x_min, "x_max": x_max,
        "r_linf": r_linf, "r_l2": r_l2, "accepted": status == STATUS_CERTIFIED,
        "norm_type": norm_type,
    }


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

    xh_ok = np.all(np.isfinite(xh), axis=1)
    # Note: lo/hi may legitimately contain +/-inf on saturated unbounded axes -> dx becomes +inf (not NaN)
    lo_nan = np.any(np.isnan(lo), axis=1)
    hi_nan = np.any(np.isnan(hi), axis=1)
    inv_box = np.any(lo > hi + FP_TOL, axis=1)
    bad = emp | (~xh_ok) | lo_nan | hi_nan | inv_box

    xh_safe = np.where(bad[:, None], 0.0, xh)
    lo_safe = np.where(bad[:, None], 0.0, lo)
    hi_safe = np.where(bad[:, None], 0.0, hi)

    dx = np.maximum(np.abs(xh_safe - lo_safe), np.abs(hi_safe - xh_safe))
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
    Fail-closed on non-finite or non-positive delta_z; uses FP_TOL=1e-9 boundary cushion.
    """
    lo = np.asarray(cell_lo_z, dtype=np.float64)
    hi = np.asarray(cell_hi_z, dtype=np.float64)
    if (
        (not np.isfinite(delta_z))
        or (delta_z <= 0.0)
        or (not np.isfinite(k_min))
        or (not np.isfinite(k_max))
        or (k_min > k_max + FP_TOL)
    ):
        return np.zeros(lo.shape, dtype=bool), np.full_like(lo, np.inf), np.full_like(hi, -np.inf)

    fz_lo = k_min * max(0.0, float(delta_z) - float(depth_margin))
    fz_hi = k_max * (float(delta_z) + float(depth_margin))
    new_lo = np.maximum(lo, fz_lo)
    new_hi = np.minimum(hi, fz_hi)
    ok = (new_lo <= new_hi + FP_TOL) & np.isfinite(lo) & np.isfinite(hi)
    # Collapse microscopic fp inversion [a, a-1e-12] safely to midpoint when ok
    tiny = ok & (new_lo > new_hi)
    if np.any(tiny):
        mid = 0.5 * (new_lo + new_hi)
        new_lo = np.where(tiny, mid, new_lo)
        new_hi = np.where(tiny, mid, new_hi)
    return ok, new_lo, new_hi


def bilinear_box_output_bounds(
    A: np.ndarray,
    b: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    sat_bound: float,
    extra_channel_margin: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact interval-arithmetic output enclosure for fixed-position clipped bilinear model."""
    center = 0.5 * (box_lo + box_hi)
    half = 0.5 * np.maximum(0.0, box_hi - box_lo)
    mid = center @ A.T + b[None, :]
    rad = half @ np.abs(A).T
    h_lo = np.clip(mid - rad, -sat_bound, sat_bound)
    h_hi = np.clip(mid + rad, -sat_bound, sat_bound)
    if extra_channel_margin is not None:
        m = np.asarray(extra_channel_margin, dtype=np.float64)
        h_lo = h_lo - m[None, :]
        h_hi = h_hi + m[None, :]
    return h_lo, h_hi


def bilinear_joint_box_output_bounds(
    A_min: np.ndarray,
    A_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    sat_bound: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    R01 fix: Joint force-box x position-box matrix-interval enclosure:
      H(x, p) = clip(A(p) x + b(p), -sat_bound, sat_bound),
      with x in [box_lo, box_hi] and A(p) in [A_min, A_max], b(p) in [b_min, b_max].
    Eliminates V2.1's single-point F_ref fallacy by propagating exact interval
    multiplication over ALL x in every candidate BnB hyperrectangle B=[box_lo, box_hi].
    Note: When [A_min, A_max] is constructed from a dense 5x5 position stencil +
    stencil-Lipschitz inflation over [p_obs - dp, p_obs + dp], this provides a
    stencil-bounded joint force-position enclosure (explicitly documented as
    `joint_stencil_enclosure`, not a global analytical NN verifier over continuous p).
    Shapes:
      A_min, A_max: (C, 3), b_min, b_max: (C,)
      box_lo, box_hi: (M, 3)
    Returns:
      h_lo, h_hi: (M, C)
    """
    # Exact interval product [a_lo, a_hi] * [x_lo, x_hi] per (m, c, d)
    p1 = box_lo[:, None, :] * A_min[None, :, :]
    p2 = box_lo[:, None, :] * A_max[None, :, :]
    p3 = box_hi[:, None, :] * A_min[None, :, :]
    p4 = box_hi[:, None, :] * A_max[None, :, :]
    prod_lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    prod_hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))

    raw_lo = np.sum(prod_lo, axis=2) + b_min[None, :]
    raw_hi = np.sum(prod_hi, axis=2) + b_max[None, :]
    return np.clip(raw_lo, -sat_bound, sat_bound), np.clip(raw_hi, -sat_bound, sat_bound)


class UnifiedCPWV2:
    """
    R2-Hardened PhysCert V2.2 certification wrapper.
      - Fail-closed initialization (defaults to ABSTAIN_OOD_PHYSICS).
      - Strict NaN / Inf guard on EVERY input array including BOTH r_cert_linf and r_cert_l2 (R06).
      - Strict norm_type contract: Axis 1 uses r_cert_l2 when norm_type=='L2' and r_cert_linf
        when norm_type=='Linf' (never silently mixing norms).
      - Explicit lexicographic priority (tier, score) — no 1000+ magic constants.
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
        r_cert_l2_fit: Optional[np.ndarray] = None,
        quantile_pct: float = 95.0,
    ) -> V2CalibScales:
        """Fit normalization scales STRICTLY on Calib_Fit using norm-matched preimage radius."""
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

        if self.norm_type == "L2" and r_cert_l2_fit is not None:
            r_active_fit = r_cert_l2_fit
        elif self.norm_type == "L2" and r_cert_fit is not None:
            r_active_fit = np.asarray(r_cert_fit, dtype=np.float64) * np.sqrt(3.0)
        else:
            r_active_fit = r_cert_fit

        self.scales = V2CalibScales(
            tau_phys=_safe_q(r_active_fit, empty_fit),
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
        ref = next(a for a in (r_cert, r_cert_l2, s_pr, u_epi, d_min, empty_phys) if a is not None)
        n = len(ref)

        status = np.full(n, STATUS_ABSTAIN_OOD_PHYSICS, dtype="U24")
        tier = np.full(n, TIER_OOD_OR_INVALID, dtype=np.int8)

        invalid = np.zeros(n, dtype=bool)
        if (not np.isfinite(lambda_safe)) or (lambda_safe < 0.0):
            invalid[:] = True
        if extra_valid_mask is not None:
            invalid |= ~np.asarray(extra_valid_mask, dtype=bool)

        emp = np.asarray(empty_phys, dtype=bool) if empty_phys is not None else np.zeros(n, dtype=bool)

        # R06: Validate finiteness on BOTH r_cert (Linf) and r_cert_l2 (L2) whenever supplied!
        if r_cert is not None:
            rc_linf = np.asarray(r_cert, dtype=np.float64)
            if self.w_preimage > 0.0:
                invalid |= (~emp) & (~np.isfinite(rc_linf))
        else:
            rc_linf = np.zeros(n, dtype=np.float64)

        if r_cert_l2 is not None:
            rc_l2 = np.asarray(r_cert_l2, dtype=np.float64)
            if self.w_preimage > 0.0:
                invalid |= (~emp) & (~np.isfinite(rc_l2))
        else:
            rc_l2 = rc_linf * np.sqrt(3.0)

        # Strict norm contract: Axis 1 uses L2 radius iff norm_type=='L2', else Linf radius
        r_active = rc_l2 if self.norm_type == "L2" else rc_linf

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

        terms = []
        if self.w_preimage > 0.0 and (r_cert is not None or r_cert_l2 is not None):
            ra_safe = np.where(emp | invalid, np.inf, r_active)
            terms.append(self.w_preimage * (ra_safe / self.scales.tau_phys))
        if self.w_pr > 0.0 and spr is not None:
            terms.append(self.w_pr * (np.where(invalid, np.inf, spr) / self.scales.tau_pr))
        if self.w_epi > 0.0 and uepi is not None:
            terms.append(self.w_epi * (np.where(invalid, np.inf, uepi) / self.scales.tau_epi))

        if len(terms) == 0:
            base_score = np.where(invalid, np.inf, 0.0)
        else:
            base_score = np.maximum.reduce(terms)
        invalid |= (~emp) & (~np.isfinite(base_score))

        ood_mask = invalid | (emp if self.use_empty_gate else np.zeros(n, dtype=bool))
        amb_mask = (~ood_mask) & (base_score > lambda_safe)
        cert_mask = (~ood_mask) & (base_score <= lambda_safe)

        tier[cert_mask] = TIER_CERTIFIED
        tier[amb_mask] = TIER_AMBIGUOUS
        tier[ood_mask] = TIER_OOD_OR_INVALID

        status[cert_mask] = STATUS_CERTIFIED
        status[amb_mask] = STATUS_ABSTAIN_AMBIGUOUS
        status[ood_mask] = STATUS_ABSTAIN_OOD_PHYSICS

        ood_rank = np.where(invalid | (~np.isfinite(dm)), np.inf, dm / self.scales.tau_dmin)
        rank_score = np.where(ood_mask, ood_rank, base_score)

        return V2CertOutput(
            status=status,
            tier=tier,
            accepted=cert_mask,
            invalid_input=invalid,
            empty_phys=emp | invalid,
            rank_score=rank_score,
            radius_linf=np.where(ood_mask, np.inf, rc_linf),
            radius_l2=np.where(ood_mask, np.inf, rc_l2),
            active_radius=np.where(ood_mask, np.inf, r_active),
            norm_type=self.norm_type,
        )

    @staticmethod
    def lexicographic_argsort(out: V2CertOutput) -> np.ndarray:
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
    """Cluster/trial-level block bootstrap 95% CI for Pr(fail | accepted=1)."""
    acc = np.asarray(accepted_mask, dtype=bool)
    if int(acc.sum()) == 0:
        return float("nan"), float("nan")

    fail = np.asarray(fail_indicator, dtype=np.float64)
    gids = np.asarray(group_ids)
    uniq_g, inv = np.unique(gids, return_inverse=True)
    G = len(uniq_g)
    if G < 2:
        return float("nan"), float("nan")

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
    """Honest evaluation with strict zero-acceptance N/A hygiene and explicit L2/Linf errors."""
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
    fail_all = (~np.isfinite(err_eval)) | (err_eval > float(eps_safe) + FP_TOL)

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
    return "N/A" if (val is None or not np.isfinite(val)) else f"{val * 100.0:.2f}%"
