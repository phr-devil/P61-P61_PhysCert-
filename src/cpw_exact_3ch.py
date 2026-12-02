"""
Exact 3-Channel Conformal/Physical Certification Wrapper (CPW) Core (src/cpw_exact_3ch.py).

Forward physical sensor model:
    y1   = min(S_n, alpha * F_n + beta_1 * F_t1 + beta_2 * F_t2) + eps_1
    y1+j = clip_{[-S_t, S_t]}(kappa_j * F_tj) + eps_{1+j},   j in {1, 2}

Physical admissibility constraints:
    sqrt(F_t1^2 + F_t2^2) <= mu * F_n,   F_n >= 0,   ||eps||_inf <= delta
    alpha in [alpha_min, alpha_max], |beta_j| <= beta_max, kappa_j in [kappa_min, kappa_max] (kappa_min > 0).

All interval computations run in float64 with strict NaN/Inf guards
(avoiding 0 * inf or inf - inf anywhere).
"""

from dataclasses import dataclass
from typing import Dict, Union

import numpy as np


STATUS_CERTIFIED = "CERTIFIED"
STATUS_ABSTAIN_AMBIGUOUS = "ABSTAIN_AMBIGUOUS"
STATUS_ABSTAIN_OOD_PHYSICS = "ABSTAIN_OOD_PHYSICS"


@dataclass(frozen=True)
class CPW3ChConfig:
    S_n: float = 5.0
    S_t: float = 3.0
    alpha_min: float = 0.95
    alpha_max: float = 1.05
    beta_max: float = 0.08
    kappa_min: float = 0.95
    kappa_max: float = 1.05
    mu: float = 0.60
    delta: float = 0.05

    def __post_init__(self) -> None:
        assert self.S_n > 0.0 and self.S_t > 0.0
        assert 0.0 < self.alpha_min <= self.alpha_max
        assert self.beta_max >= 0.0
        assert 0.0 < self.kappa_min <= self.kappa_max
        assert self.mu > 0.0 and self.delta >= 0.0


def forward_3ch(
    x: np.ndarray,
    alpha: Union[float, np.ndarray],
    beta1: Union[float, np.ndarray],
    beta2: Union[float, np.ndarray],
    kappa1: Union[float, np.ndarray],
    kappa2: Union[float, np.ndarray],
    eps: np.ndarray,
    cfg: CPW3ChConfig,
) -> np.ndarray:
    """
    Evaluate the exact 3-channel forward physical sensor model.
    x: shape (..., 3) with columns [F_n, F_t1, F_t2].
    eps: shape (..., 3) with ||eps||_inf <= cfg.delta.
    Returns y of shape (..., 3).
    """
    x = np.asarray(x, dtype=np.float64)
    eps = np.asarray(eps, dtype=np.float64)
    fn = x[..., 0]
    ft1 = x[..., 1]
    ft2 = x[..., 2]

    y1 = np.minimum(cfg.S_n, alpha * fn + beta1 * ft1 + beta2 * ft2) + eps[..., 0]
    y2 = np.clip(kappa1 * ft1, -cfg.S_t, cfg.S_t) + eps[..., 1]
    y3 = np.clip(kappa2 * ft2, -cfg.S_t, cfg.S_t) + eps[..., 2]
    return np.stack([y1, y2, y3], axis=-1)


def _exact_tangential_bounds(
    y_j: np.ndarray, cfg: CPW3ChConfig
) -> tuple:
    """
    Exact piecewise-by-sign inverse interval for a clipped tangential channel:
        y_j = clip_{[-S_t, S_t]}(kappa_j * F_tj) + eps_j,   |eps_j| <= delta
    Returns (ft_min, ft_max, m_t, M_t), all NaN-free float64 arrays.
    """
    low_raw = y_j - cfg.delta
    high_raw = y_j + cfg.delta

    z_min = np.where(low_raw <= -cfg.S_t, -np.inf, low_raw)
    z_max = np.where(high_raw >= cfg.S_t, np.inf, high_raw)

    # Piecewise division by kappa in [kappa_min, kappa_max] (kappa_min > 0)
    ft_min = np.where(z_min < 0.0, z_min / cfg.kappa_min, z_min / cfg.kappa_max)
    ft_max = np.where(z_max < 0.0, z_max / cfg.kappa_max, z_max / cfg.kappa_min)

    # Minimum tangential magnitude m_t: 0 if 0 in [ft_min, ft_max], else min(|ft_min|, |ft_max|)
    # Safe against +/-inf because if ft_min == -inf and ft_max < 0, min(inf, |ft_max|) == |ft_max|
    zero_in = (ft_min <= 0.0) & (ft_max >= 0.0)
    m_t = np.where(
        zero_in,
        0.0,
        np.maximum(0.0, np.minimum(np.abs(ft_min), np.abs(ft_max))),
    )
    M_t = np.maximum(np.abs(ft_min), np.abs(ft_max))
    return ft_min, ft_max, m_t, M_t


def cpw_certify(
    y: np.ndarray,
    x_hat: np.ndarray,
    tau_safe: float,
    cfg: CPW3ChConfig,
) -> Dict[str, np.ndarray]:
    """
    Vectorized exact 3-channel CPW certification envelope.

    Args:
        y: array of shape (3,) or (N, 3) -> [y1, y2, y3]
        x_hat: array of shape (3,) or (N, 3) -> predicted [F_n, F_t1, F_t2]
        tau_safe: maximum certified L_inf radius threshold
        cfg: CPW3ChConfig

    Returns dict with:
        status: np.ndarray of strings (shape (N,) or scalar if 1D input)
        x_min:  np.ndarray of shape (N, 3) or (3,) -> [Fn_min, Ft1_min, Ft2_min]
        x_max:  np.ndarray of shape (N, 3) or (3,) -> [Fn_max, Ft1_max, Ft2_max]
        r_cert: np.ndarray of shape (N,) or scalar float
    """
    y_arr = np.asarray(y, dtype=np.float64)
    xh_arr = np.asarray(x_hat, dtype=np.float64)
    single = y_arr.ndim == 1
    if single:
        y_arr = y_arr[None, :]
        xh_arr = xh_arr[None, :]

    assert y_arr.ndim == 2 and y_arr.shape[1] == 3
    assert xh_arr.shape == y_arr.shape
    N = y_arr.shape[0]

    y1 = y_arr[:, 0]
    y2 = y_arr[:, 1]
    y3 = y_arr[:, 2]

    # Step 1: Observation out-of-bounds physics check
    obs_ood = (
        (~np.isfinite(y1))
        | (~np.isfinite(y2))
        | (~np.isfinite(y3))
        | (y1 > cfg.S_n + cfg.delta)
        | (np.maximum(np.abs(y2), np.abs(y3)) > cfg.S_t + cfg.delta)
    )

    # Step 2: Exact tangential intervals (piecewise by sign)
    ft1_min, ft1_max, m_t1, M_t1 = _exact_tangential_bounds(y2, cfg)
    ft2_min, ft2_max, m_t2, M_t2 = _exact_tangential_bounds(y3, cfg)

    # Step 3: Exact normal force interval (Box + 2D friction cone Cauchy-Schwarz)
    both_mt_finite = np.isfinite(M_t1) & np.isfinite(M_t2)
    M1_safe = np.where(both_mt_finite, M_t1, 0.0)
    M2_safe = np.where(both_mt_finite, M_t2, 0.0)
    sum_M_safe = M1_safe + M2_safe

    sqrt2 = np.sqrt(2.0)

    # Lower bound L_box
    L_box_finite = (y1 - cfg.delta - cfg.beta_max * sum_M_safe) / cfg.alpha_max
    L_box_cone = (y1 - cfg.delta) / (cfg.alpha_max + sqrt2 * cfg.beta_max * cfg.mu)
    L_box = np.where(both_mt_finite, L_box_finite, L_box_cone)

    # Friction cone minimum normal force (m_t1, m_t2 are always finite for finite y)
    m_t1_safe = np.where(np.isfinite(m_t1), m_t1, 0.0)
    m_t2_safe = np.where(np.isfinite(m_t2), m_t2, 0.0)
    L_fric = np.hypot(m_t1_safe, m_t2_safe) / cfg.mu
    fn_min = np.maximum(0.0, np.maximum(L_fric, L_box))

    # Upper bound fn_max
    sat_normal = (y1 + cfg.delta) >= cfg.S_n
    U_box_finite = (y1 + cfg.delta + cfg.beta_max * sum_M_safe) / cfg.alpha_min
    U_box = np.where(both_mt_finite, U_box_finite, np.inf)

    cone_denom = cfg.alpha_min - sqrt2 * cfg.beta_max * cfg.mu
    if cone_denom > 0.0:
        U_cone = (y1 + cfg.delta) / cone_denom
    else:
        U_cone = np.full(N, np.inf, dtype=np.float64)

    fn_max = np.where(sat_normal, np.inf, np.minimum(U_box, U_cone))

    # Friction-cone re-tightening of tangential intervals:
    # [F_tj_min, F_tj_max] <- [F_tj_min, F_tj_max] n [-mu * F_n_max, +mu * F_n_max]
    # Guard against mu * inf and negative fn_max
    fn_max_fin_nonneg = np.isfinite(fn_max) & (fn_max >= 0.0)
    fn_max_safe = np.where(fn_max_fin_nonneg, fn_max, 0.0)
    cone_lim = np.where(fn_max_fin_nonneg, cfg.mu * fn_max_safe, np.inf)

    ft1_min = np.maximum(ft1_min, -cone_lim)
    ft1_max = np.minimum(ft1_max, cone_lim)
    ft2_min = np.maximum(ft2_min, -cone_lim)
    ft2_max = np.minimum(ft2_max, cone_lim)

    x_min = np.stack([fn_min, ft1_min, ft2_min], axis=1)
    x_max = np.stack([fn_max, ft1_max, ft2_max], axis=1)

    # Step 4: Three-state certification output
    infeasible = obs_ood | np.any(x_min > x_max, axis=1)

    # Compute R_cert safely without inf - inf or nan
    xh_finite = np.all(np.isfinite(xh_arr), axis=1)
    # Replace infeasible or non-finite entries before subtraction
    valid_for_r = (~infeasible) & xh_finite
    xh_safe = np.where(valid_for_r[:, None], xh_arr, 0.0)
    xmin_safe = np.where(valid_for_r[:, None], x_min, 0.0)
    xmax_safe = np.where(valid_for_r[:, None], x_max, 0.0)

    # Since xh_safe is finite, abs(xh_safe - (-inf)) == +inf and abs(+inf - xh_safe) == +inf (no NaN)
    dist_low = np.abs(xh_safe - xmin_safe)
    dist_high = np.abs(xmax_safe - xh_safe)
    r_raw = np.max(np.maximum(dist_low, dist_high), axis=1)
    r_cert = np.where(valid_for_r, r_raw, np.inf)

    # Strict NaN guard assertions
    assert not np.isnan(x_min).any(), "NaN detected in x_min!"
    assert not np.isnan(x_max).any(), "NaN detected in x_max!"
    assert not np.isnan(r_cert).any(), "NaN detected in r_cert!"

    status = np.full(N, STATUS_CERTIFIED, dtype="U20")
    status[infeasible] = STATUS_ABSTAIN_OOD_PHYSICS
    status[(~infeasible) & (r_cert > tau_safe)] = STATUS_ABSTAIN_AMBIGUOUS

    if single:
        return {
            "status": str(status[0]),
            "x_min": x_min[0],
            "x_max": x_max[0],
            "r_cert": float(r_cert[0]),
        }
    return {
        "status": status,
        "x_min": x_min,
        "x_max": x_max,
        "r_cert": r_cert,
    }
