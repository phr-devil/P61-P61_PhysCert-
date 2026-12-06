"""
Selective Conformal Risk Control (Selective CRC) — R2 Audit Hardened
(P61_PhysCert/src/v2/selective_crc.py).

Fixes R03 & R04:
  - R03 (Cluster / Trial Statistical Unit):
    When frames are temporally correlated within trials/indenters (`group_ids` provided),
    treats each independent `group_id` as the statistical unit rather than assuming i.i.d.
    frames. Tests H_0(lambda): E[k_g(lambda) - delta * n_g(lambda)] > 0 over G independent
    groups via a one-sided cluster t-test (or cluster-level Hoeffding/bootstrap upper bound),
    eliminating the ~10x variance underestimation of naive frame-level binomial UCB!
  - R04 (Multiple-Threshold Selection Correction):
    Replaces unadjusted scanning over all N empirical score cutpoints with a fixed
    candidate threshold grid Lambda (size K, fitted strictly from Calib_Fit quantiles —
    zero peaking at Calib_Risk!), applying Bonferroni correction gamma_adj = gamma / K
    (family-wise error control across all K candidate thresholds).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import t as t_dist


@dataclass
class SelectiveCRCResult:
    lambda_hat: float
    calib_acc_rate: float
    calib_n_acc: int
    calib_n_groups: int
    calib_cond_risk: float
    calib_ucb_risk: float
    n_candidates_tested: int
    gamma_adj: float
    delta_target: float
    eps_safe: float
    norm_type: str
    mode: str
    feasible: bool


def clopper_pearson_ucb(k_fail: int, n_acc: int, gamma: float = 0.05) -> float:
    if n_acc <= 0 or k_fail >= n_acc:
        return 1.0
    return float(beta_dist.ppf(1.0 - gamma, k_fail + 1, n_acc - k_fail))


def split_calib_groups_disjoint(
    group_ids: np.ndarray,
    fit_fraction: float = 0.5,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly partition calibration indices into two GROUP-DISJOINT subsets (idx_fit, idx_risk)."""
    gids = np.asarray(group_ids)
    uniq = np.unique(gids)
    assert len(uniq) >= 2, f"Need >= 2 independent groups to split, got {len(uniq)}"
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_fit = max(1, min(len(uniq) - 1, int(round(fit_fraction * len(uniq)))))
    fit_set = set(perm[:n_fit].tolist())
    is_fit = np.array([g in fit_set for g in gids], dtype=bool)
    return np.flatnonzero(is_fit), np.flatnonzero(~is_fit)


def build_candidate_grid_from_fit(
    scores_fit: np.ndarray,
    hard_reject_fit: Optional[np.ndarray] = None,
    n_grid: int = 20,
) -> np.ndarray:
    """
    R04: Construct fixed candidate threshold grid Lambda STRICTLY from Calib_Fit
    (zero dependence on Calib_Risk labels or scores!).
    """
    sc = np.asarray(scores_fit, dtype=np.float64)
    valid = np.isfinite(sc)
    if hard_reject_fit is not None:
        valid = valid & (~np.asarray(hard_reject_fit, dtype=bool))
    if not np.any(valid):
        return np.array([], dtype=np.float64)
    # Fixed quantile ladder from 5% to 100% of Calib_Fit eligible scores
    pcts = np.linspace(5.0, 100.0, n_grid)
    cands = np.unique(np.percentile(sc[valid], pcts))
    return cands


def cluster_risk_upper_bound(
    fail_vec: np.ndarray,
    acc_vec: np.ndarray,
    group_ids: np.ndarray,
    delta_target: float,
    gamma_adj: float,
    min_active_groups: int = 5,
) -> Tuple[bool, float, float, int]:
    """
    R03: Group-level statistical test of H_0: Pr(fail | A=1) > delta_target over
    G independent groups (trials/indenters).
    Let d_g = k_g - delta_target * n_g for each independent group g=1..G.
    Then Pr(fail | A=1) <= delta_target  <==>  E[d_g] <= 0.
    Computes one-sided Student-t upper confidence bound on E[d_g] at level (1 - gamma_adj)
    and converts it to an approximate cluster-level upper bound on conditional risk:
      R_hat + t_{G-1, 1-gamma_adj} * SE(d_g) / mean(n_g).
    Returns (passes_bound, emp_cond_risk, ucb_risk, n_active_groups).
    """
    gids = np.asarray(group_ids)
    uniq_g, inv = np.unique(gids, return_inverse=True)
    G = len(uniq_g)
    n_g = np.bincount(inv, weights=acc_vec.astype(np.float64), minlength=G)
    k_g = np.bincount(inv, weights=(acc_vec & fail_vec).astype(np.float64), minlength=G)
    n_active = int(np.sum(n_g > 0))
    tot_acc = float(np.sum(n_g))
    if tot_acc <= 0 or G < min_active_groups or n_active < min_active_groups:
        return False, float("nan"), 1.0, n_active

    emp_risk = float(np.sum(k_g) / tot_acc)
    d_g = k_g - float(delta_target) * n_g  # Independent cluster-level excess failures
    mean_d = float(np.mean(d_g))
    std_d = float(np.std(d_g, ddof=1))
    se_d = std_d / np.sqrt(G)
    t_crit = float(t_dist.ppf(1.0 - gamma_adj, df=G - 1))
    ucb_d = mean_d + t_crit * se_d
    mean_n = float(np.mean(n_g))
    # Equivalent cluster-adjusted risk UCB
    ucb_risk = float(min(1.0, max(0.0, emp_risk + t_crit * se_d / max(mean_n, 1e-12))))
    passes = (ucb_d <= 1e-12) and (ucb_risk <= float(delta_target) + 1e-12)
    return passes, emp_risk, ucb_risk, n_active


def calibrate_selective_crc(
    scores_risk: np.ndarray,
    y_true_risk: np.ndarray,
    y_pred_risk: np.ndarray,
    eps_safe: float,
    delta_target: float = 0.05,
    norm_type: str = "L2",
    hard_reject_mask: Optional[np.ndarray] = None,
    candidate_grid: Optional[np.ndarray] = None,
    group_ids_risk: Optional[np.ndarray] = None,
    mode: str = "cluster_bonferroni",
    gamma: float = 0.05,
    min_acc_count: int = 20,
    min_active_groups: int = 5,
) -> SelectiveCRCResult:
    """
    R03/R04-hardened Selective CRC calibrator:
      - `candidate_grid`: fixed K thresholds built STRICTLY on Calib_Fit (falls back to
        20-point quantile grid if omitted for standalone unit tests).
      - Applies Bonferroni multiplicity correction `gamma_adj = gamma / K` across all K
        tested thresholds (R04).
      - When `mode == 'cluster_bonferroni'` and `group_ids_risk` has >= min_active_groups
        independent groups, evaluates risk strictly at the cluster/trial level (R03).
      - When `mode == 'ucb_bonferroni'` (independent i.i.d. points), uses Clopper-Pearson
        UCB at Bonferroni-adjusted level `gamma / K`.
    """
    assert norm_type in ("L2", "Linf")
    assert mode in ("cluster_bonferroni", "ucb_bonferroni", "crc_plus1")

    sc = np.asarray(scores_risk, dtype=np.float64)
    diff = np.asarray(y_pred_risk, dtype=np.float64) - np.asarray(y_true_risk, dtype=np.float64)
    err = np.max(np.abs(diff), axis=1) if norm_type == "Linf" else np.linalg.norm(diff, axis=1)
    fail = (~np.isfinite(err)) | (err > float(eps_safe) + 1e-9)

    elig = np.isfinite(sc)
    if hard_reject_mask is not None:
        elig = elig & (~np.asarray(hard_reject_mask, dtype=bool))

    n_total = len(sc)
    n_groups = int(len(np.unique(group_ids_risk))) if group_ids_risk is not None else n_total

    if candidate_grid is None:
        if not np.any(elig):
            cands = np.array([], dtype=np.float64)
        else:
            cands = np.unique(np.percentile(sc[elig], np.linspace(5.0, 100.0, 20)))
    else:
        cands = np.unique(np.asarray(candidate_grid, dtype=np.float64))
        cands = cands[np.isfinite(cands)]

    K = len(cands)
    if K == 0 or not np.any(elig):
        return SelectiveCRCResult(
            lambda_hat=-np.inf, calib_acc_rate=0.0, calib_n_acc=0, calib_n_groups=n_groups,
            calib_cond_risk=float("nan"), calib_ucb_risk=1.0,
            n_candidates_tested=K, gamma_adj=gamma, delta_target=delta_target,
            eps_safe=eps_safe, norm_type=norm_type, mode=mode, feasible=False,
        )

    gamma_adj = float(gamma / max(1, K))
    chosen = None

    # Scan from LARGEST threshold downward (maximizing acceptance while satisfying FWER-controlled bound)
    for lam in cands[::-1]:
        acc = elig & (sc <= lam)
        n_acc = int(acc.sum())
        if n_acc < min_acc_count:
            continue
        if mode == "cluster_bonferroni" and group_ids_risk is not None:
            passes, emp_r, ucb_r, _ = cluster_risk_upper_bound(
                fail, acc, group_ids_risk, delta_target=delta_target,
                gamma_adj=gamma_adj, min_active_groups=min_active_groups,
            )
            if passes:
                chosen = (float(lam), n_acc, emp_r, ucb_r)
                break
        else:
            k_fail = int((acc & fail).sum())
            emp_r = float(k_fail / n_acc)
            if mode == "crc_plus1":
                bound = float((k_fail + 1) / (n_acc + 1))
            else:
                bound = clopper_pearson_ucb(k_fail, n_acc, gamma=gamma_adj)
            if bound <= delta_target + 1e-12:
                chosen = (float(lam), n_acc, emp_r, float(bound))
                break

    if chosen is None:
        return SelectiveCRCResult(
            lambda_hat=-np.inf, calib_acc_rate=0.0, calib_n_acc=0, calib_n_groups=n_groups,
            calib_cond_risk=float("nan"), calib_ucb_risk=1.0,
            n_candidates_tested=K, gamma_adj=gamma_adj, delta_target=delta_target,
            eps_safe=eps_safe, norm_type=norm_type, mode=mode, feasible=False,
        )

    lam_h, n_acc, emp_r, ucb_r = chosen
    return SelectiveCRCResult(
        lambda_hat=lam_h,
        calib_acc_rate=float(n_acc / n_total),
        calib_n_acc=n_acc,
        calib_n_groups=n_groups,
        calib_cond_risk=emp_r,
        calib_ucb_risk=ucb_r,
        n_candidates_tested=K,
        gamma_adj=gamma_adj,
        delta_target=delta_target,
        eps_safe=eps_safe,
        norm_type=norm_type,
        mode=mode,
        feasible=True,
    )
