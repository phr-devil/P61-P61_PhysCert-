"""
Selective Conformal Risk Control (Selective CRC) Calibrator
(P61_PhysCert/src/v2/selective_crc.py).

Implements strictly leakage-free two-stage calibration:
  - Calib_Fit  (disjoint groups): fit normalization scales & forward tolerances
  - Calib_Risk (disjoint groups): calibrate selection threshold lambda_hat
    for a declared safety tolerance eps_safe (with explicit norm L2 / Linf)
    and target conditional risk upper bound delta:
        Pr(||x_hat - x|| > eps_safe | A(y) = 1) <= delta.

Supports BOTH:
  1. Finite-sample exact Clopper-Pearson UCB Selective Risk Control (SGR / binomial tail):
     Selects the largest acceptance threshold lambda_hat (maximizing acceptance rate)
     such that the (1 - gamma) Clopper-Pearson upper confidence bound on conditional
     failure rate among accepted Calib_Risk points is <= delta.
  2. Empirical Selective CRC (CRC-style +1 finite-sample correction):
     Selects the largest lambda_hat such that (k_fail + 1) / (n_acc + 1) <= delta.

Never modifies or touches V1 frozen artifacts.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass
class SelectiveCRCResult:
    lambda_hat: float
    calib_acc_rate: float
    calib_n_acc: int
    calib_cond_risk: float
    calib_ucb_risk: float
    delta_target: float
    eps_safe: float
    norm_type: str
    mode: str
    feasible: bool


def clopper_pearson_ucb(k_fail: int, n_acc: int, gamma: float = 0.05) -> float:
    """Exact (1 - gamma) one-sided Clopper-Pearson upper confidence bound for Binomial(n, p)."""
    if n_acc <= 0:
        return 1.0
    if k_fail >= n_acc:
        return 1.0
    return float(beta_dist.ppf(1.0 - gamma, k_fail + 1, n_acc - k_fail))


def split_calib_groups_disjoint(
    group_ids: np.ndarray,
    fit_fraction: float = 0.5,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly partition calibration indices into two GROUP-DISJOINT subsets:
      (idx_fit, idx_risk), guaranteeing zero trial/indenter overlap.
    """
    gids = np.asarray(group_ids)
    uniq = np.unique(gids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_fit = max(1, min(len(uniq) - 1, int(round(fit_fraction * len(uniq)))))
    fit_set = set(perm[:n_fit].tolist())
    is_fit = np.array([g in fit_set for g in gids], dtype=bool)
    return np.flatnonzero(is_fit), np.flatnonzero(~is_fit)


def calibrate_selective_crc(
    scores_risk: np.ndarray,
    y_true_risk: np.ndarray,
    y_pred_risk: np.ndarray,
    eps_safe: float,
    delta_target: float = 0.05,
    norm_type: str = "L2",
    hard_reject_mask: Optional[np.ndarray] = None,
    mode: str = "ucb",
    gamma: float = 0.05,
    min_acc_count: int = 20,
) -> SelectiveCRCResult:
    """
    Calibrate the maximum acceptance threshold lambda_hat strictly on Calib_Risk.
    Samples with hard_reject_mask==True or non-finite scores are ALWAYS rejected.
    """
    assert norm_type in ("L2", "Linf")
    assert mode in ("ucb", "crc_plus1")

    sc = np.asarray(scores_risk, dtype=np.float64)
    diff = np.asarray(y_pred_risk, dtype=np.float64) - np.asarray(y_true_risk, dtype=np.float64)
    err = np.max(np.abs(diff), axis=1) if norm_type == "Linf" else np.linalg.norm(diff, axis=1)
    fail = (~np.isfinite(err)) | (err > float(eps_safe) + 1e-12)

    elig = np.isfinite(sc)
    if hard_reject_mask is not None:
        elig = elig & (~np.asarray(hard_reject_mask, dtype=bool))

    n_total = len(sc)
    elig_idx = np.flatnonzero(elig)
    if len(elig_idx) == 0:
        return SelectiveCRCResult(
            lambda_hat=-np.inf, calib_acc_rate=0.0, calib_n_acc=0,
            calib_cond_risk=float("nan"), calib_ucb_risk=1.0,
            delta_target=delta_target, eps_safe=eps_safe, norm_type=norm_type,
            mode=mode, feasible=False,
        )

    order = np.argsort(sc[elig_idx], kind="mergesort")
    sc_s = sc[elig_idx][order]
    fail_s = fail[elig_idx][order].astype(np.int64)
    cum_fail = np.cumsum(fail_s)

    # Evaluate unique threshold cutpoints (at the end of tied score blocks)
    n_elig = len(sc_s)
    is_block_end = np.empty(n_elig, dtype=bool)
    is_block_end[:-1] = sc_s[:-1] != sc_s[1:]
    is_block_end[-1] = True
    cut_positions = np.flatnonzero(is_block_end)

    # Scan from LARGEST accepted set downward to find maximum acceptance satisfying risk bound
    chosen = None
    for pos in cut_positions[::-1]:
        n_acc = int(pos + 1)
        if n_acc < min_acc_count:
            break
        k_fail = int(cum_fail[pos])
        if mode == "ucb":
            bound = clopper_pearson_ucb(k_fail, n_acc, gamma=gamma)
        else:
            bound = float((k_fail + 1) / (n_acc + 1))
        if bound <= delta_target + 1e-12:
            chosen = (float(sc_s[pos]), n_acc, float(k_fail / n_acc), float(bound))
            break

    if chosen is None:
        return SelectiveCRCResult(
            lambda_hat=-np.inf, calib_acc_rate=0.0, calib_n_acc=0,
            calib_cond_risk=float("nan"), calib_ucb_risk=1.0,
            delta_target=delta_target, eps_safe=eps_safe, norm_type=norm_type,
            mode=mode, feasible=False,
        )

    lam, n_acc, emp_r, ucb_r = chosen
    return SelectiveCRCResult(
        lambda_hat=lam,
        calib_acc_rate=float(n_acc / n_total),
        calib_n_acc=n_acc,
        calib_cond_risk=emp_r,
        calib_ucb_risk=ucb_r,
        delta_target=delta_target,
        eps_safe=eps_safe,
        norm_type=norm_type,
        mode=mode,
        feasible=True,
    )
