"""
Task 4B: Decisive Closure Experiments (src/study_4b_closure_benchmarks.py).

Exp B1 (Non-Injective Saturation Collision):
  Reuses exact Track 2A 3-channel physical sensor model & 20,000 adversarial test suite
  (incl. 61-T minimal collision pair x0=(5,1.5,2) vs x1=(8,1.5,2), Normal_Saturation,
  HighShear_Saturation, Param_Boundary_Extreme, ID_Nominal), adding the 2026
  Physics_Residual_CP (PR-CP) baseline using true nominal forward model h(x_hat)
  calibrated at 95% on ID_Calib.

Exp B2 (Global Stiffness Scaling Passive Blindness vs. Theorem 6 Proprioceptive Depth):
  Reuses exact Track 3B 16-channel 3D half-space Boussinesq-Cerruti elastic tactile array
  (25 indenter groups split 15/5/5), adding Fault_UniformScale30 (global E' = 0.70 E_0)
  and realistic noisy proprioceptive indentation depth delta_z, calibrating nominal
  stiffness envelope [k_min, k_max] strictly on ID_Calib, and evaluating:
    Standard_SCP, Deep_Ensembles_5x, PR-CP, passive CPW_Preimage, and CPW + Proprioceptive Depth
  across ID_Test and all 4 physical faults (Fault_Delam, Fault_HighShear, Fault_EdgeSat,
  Fault_UniformScale30).

Outputs saved to runs/stage4_final/outputs_4b.npz, meta_4b.json, study_4b.log.
"""

import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cpw_exact_3ch import (
    CPW3ChConfig,
    STATUS_ABSTAIN_AMBIGUOUS,
    STATUS_ABSTAIN_OOD_PHYSICS,
    STATUS_CERTIFIED,
    cpw_certify,
    forward_3ch,
)


SEED = 42
ALPHA_CP = 0.05
TAU_SAFE_B1 = 1.0

# Track 3B / Exp B2 physical array constants (exact match with study_3b_fem_faults.py)
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
EPOCHS_INV = 40
EPOCHS_FWD = 80
BATCH_SIZE = 2048
LR = 3e-3
WEIGHT_DECAY = 1e-4
GRID_N = 31
CHUNK_SIZE = 64
EPS_NORM = 1e-6

Z0_MM = 3.0
GAIN_G = 80.0
SAT_V = 10.0
NOISE_STD = 0.05
K0_STIFFNESS = 2.0  # Nominal elastomer normal stiffness (N/mm)
DEPTH_NOISE_STD = 0.03  # Proprioceptive indentation depth noise (mm)
TAXEL_COORDS = np.array(
    [(x, y) for x in (-6.0, -2.0, 2.0, 6.0) for y in (-6.0, -2.0, 2.0, 6.0)],
    dtype=np.float64,
)
EDGE_TAXEL_MASK = (np.abs(TAXEL_COORDS[:, 0]) > 4.0) | (np.abs(TAXEL_COORDS[:, 1]) > 4.0)
INNER_TAXEL_MASK = ~EDGE_TAXEL_MASK
DELAM_QUAD_MASK = (TAXEL_COORDS[:, 0] > 0.0) & (TAXEL_COORDS[:, 1] > 0.0)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage4b_study")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def compute_scalar_cp_qhat(scores: np.ndarray, alpha: float) -> float:
    sc = np.sort(scores.astype(np.float64))
    k = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
    return float(sc[k - 1]) if k <= len(sc) else float("inf")


# ==============================================================================
# EXPERIMENT B1: 3-CH NON-INJECTIVE COLLISION (PR-CP vs CPW)
# ==============================================================================
class SynthMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def b1_sample_params_uniform(n: int, cfg: CPW3ChConfig, rng: np.random.Generator):
    return (
        rng.uniform(cfg.alpha_min, cfg.alpha_max, size=n),
        rng.uniform(-cfg.beta_max, cfg.beta_max, size=n),
        rng.uniform(-cfg.beta_max, cfg.beta_max, size=n),
        rng.uniform(cfg.kappa_min, cfg.kappa_max, size=n),
        rng.uniform(cfg.kappa_min, cfg.kappa_max, size=n),
        rng.uniform(-cfg.delta, cfg.delta, size=(n, 3)),
    )


def b1_sample_params_extreme(n: int, cfg: CPW3ChConfig, rng: np.random.Generator):
    return (
        rng.choice([cfg.alpha_min, cfg.alpha_max], size=n),
        rng.choice([-cfg.beta_max, cfg.beta_max], size=n),
        rng.choice([-cfg.beta_max, cfg.beta_max], size=n),
        rng.choice([cfg.kappa_min, cfg.kappa_max], size=n),
        rng.choice([cfg.kappa_min, cfg.kappa_max], size=n),
        rng.choice([-cfg.delta, cfg.delta], size=(n, 3)),
    )


def b1_sample_nominal_id(n: int, cfg: CPW3ChConfig, rng: np.random.Generator, fn_max: float = 4.2):
    fn = rng.uniform(0.5, fn_max, size=n)
    r = cfg.mu * fn * np.sqrt(rng.uniform(0.0, 1.0, size=n))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    x = np.stack([fn, r * np.cos(theta), r * np.sin(theta)], axis=1)
    y = forward_3ch(x, *b1_sample_params_uniform(n, cfg, rng), cfg)
    return x, y


def b1_build_suite(cfg: CPW3ChConfig, rng: np.random.Generator) -> dict:
    suites = {}
    # 1. Collision_Pair (2,000)
    n_coll = 2000
    x_coll = np.zeros((n_coll, 3), dtype=np.float64)
    x_coll[: n_coll // 2] = np.array([5.0, 1.5, 2.0])
    x_coll[n_coll // 2 :] = np.array([8.0, 1.5, 2.0])
    alpha, b1, b2, k1, k2, eps = b1_sample_params_uniform(n_coll, cfg, rng)
    for idx in [0, n_coll // 2]:
        alpha[idx], b1[idx], b2[idx], k1[idx], k2[idx] = 1.0, 0.0, 0.0, 1.0, 1.0
        eps[idx] = 0.0
    sat_mask = np.arange(n_coll) % 2 == 1
    alpha[sat_mask] = rng.uniform(1.0, cfg.alpha_max, size=sat_mask.sum())
    b1[sat_mask] = rng.uniform(0.0, cfg.beta_max, size=sat_mask.sum())
    b2[sat_mask] = rng.uniform(0.0, cfg.beta_max, size=sat_mask.sum())
    suites["Collision_Pair"] = (x_coll, forward_3ch(x_coll, alpha, b1, b2, k1, k2, eps, cfg))

    # 2. Normal_Saturation (4,500)
    n_nsat = 4500
    fn = rng.uniform(5.0, 12.0, size=n_nsat)
    r = cfg.mu * fn * np.sqrt(rng.uniform(0.0, 1.0, size=n_nsat))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_nsat)
    x_nsat = np.stack([fn, r * np.cos(theta), r * np.sin(theta)], axis=1)
    suites["Normal_Saturation"] = (x_nsat, forward_3ch(x_nsat, *b1_sample_params_uniform(n_nsat, cfg, rng), cfg))

    # 3. HighShear_Saturation (4,500)
    n_hsat = 4500
    ft1 = rng.choice([-1.0, 1.0], size=n_hsat) * rng.uniform(2.8, 5.5, size=n_hsat)
    ft2 = rng.uniform(-5.5, 5.5, size=n_hsat)
    swap = rng.random(n_hsat) < 0.5
    ft1_s, ft2_s = np.where(swap, ft2, ft1), np.where(swap, ft1, ft2)
    fn = (np.hypot(ft1_s, ft2_s) / cfg.mu) * rng.uniform(1.0, 1.4, size=n_hsat)
    x_hsat = np.stack([fn, ft1_s, ft2_s], axis=1)
    suites["HighShear_Saturation"] = (x_hsat, forward_3ch(x_hsat, *b1_sample_params_extreme(n_hsat, cfg, rng), cfg))

    # 4. Param_Boundary_Extreme (5,000)
    n_ext = 5000
    fn = rng.uniform(0.05, 8.0, size=n_ext)
    on_cone = np.arange(n_ext) < (n_ext // 2)
    r = np.where(on_cone, cfg.mu * fn, cfg.mu * fn * rng.uniform(0.0, 1.0, size=n_ext))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_ext)
    x_ext = np.stack([fn, r * np.cos(theta), r * np.sin(theta)], axis=1)
    suites["Param_Boundary_Extreme"] = (x_ext, forward_3ch(x_ext, *b1_sample_params_extreme(n_ext, cfg, rng), cfg))

    # 5. ID_Nominal (4,000)
    suites["ID_Nominal"] = b1_sample_nominal_id(4000, cfg, rng)
    return suites


def h_nominal_3ch(x_hat: np.ndarray, cfg: CPW3ChConfig) -> np.ndarray:
    """True nominal physical forward model h(x_hat) (alpha=1, beta=0, kappa=1, eps=0)."""
    return forward_3ch(x_hat, 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros_like(x_hat), cfg)


def run_exp_b1(device: torch.device, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    set_deterministic(SEED)
    cfg = CPW3ChConfig()
    rng_tr = np.random.default_rng(SEED + 1000)
    # Train SynthMLP across full operating range including saturation boundary (F_n in [0.5, 5.5])
    # while calibrating Split CP & PR-CP on unsaturated nominal ID_Calib (F_n in [0.5, 4.2])
    x_tr, y_tr = b1_sample_nominal_id(30000, cfg, rng_tr, fn_max=5.5)
    x_cal, y_cal = b1_sample_nominal_id(10000, cfg, rng_tr, fn_max=4.2)

    y_mean = y_tr.mean(axis=0)
    y_std = np.where(y_tr.std(axis=0) < 1e-6, 1.0, y_tr.std(axis=0))
    Y_tr_t = torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32, device=device)
    X_tr_t = torch.tensor(x_tr, dtype=torch.float32, device=device)

    model = SynthMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    for _ in range(80):
        model.train()
        perm = torch.randperm(len(Y_tr_t), device=device)
        Ys, Xs = Y_tr_t[perm], X_tr_t[perm]
        for s in range(0, len(Ys), 1024):
            opt.zero_grad(set_to_none=True)
            loss_fn(model(Ys[s : s + 1024]), Xs[s : s + 1024]).backward()
            opt.step()
        sched.step()

    def pred(y_np):
        model.eval()
        with torch.no_grad():
            yt = torch.tensor((y_np - y_mean) / y_std, dtype=torch.float32, device=device)
            return model(yt).cpu().numpy().astype(np.float64)

    xh_cal = pred(y_cal)
    q_linf_scp = compute_scalar_cp_qhat(np.max(np.abs(xh_cal - x_cal), axis=1), ALPHA_CP)
    q_l2_scp = compute_scalar_cp_qhat(np.linalg.norm(xh_cal - x_cal, axis=1), ALPHA_CP)
    s_pr_cal = np.linalg.norm(y_cal - h_nominal_3ch(xh_cal, cfg), axis=1)
    q_pr_b1 = compute_scalar_cp_qhat(s_pr_cal, ALPHA_CP)

    logger.info(
        f"[Exp B1] Trained SynthMLP in {time.perf_counter() - t0:.2f}s | "
        f"ID_Calib(n=10k): q_linf={q_linf_scp:.4f} N, q_l2={q_l2_scp:.4f} N, q_pr_cp={q_pr_b1:.4f}"
    )

    suites = b1_build_suite(cfg, np.random.default_rng(SEED + 2026))
    b1_payload = {
        "b1_q_linf_scp": np.array(q_linf_scp),
        "b1_q_l2_scp": np.array(q_l2_scp),
        "b1_q_pr_cp": np.array(q_pr_b1),
        "b1_tau_safe": np.array(TAU_SAFE_B1),
    }

    # Explicit 61-T collision pair x0=(5,1.5,2) vs x1=(8,1.5,2)
    x_pair = np.array([[5.0, 1.5, 2.0], [8.0, 1.5, 2.0]], dtype=np.float64)
    y_pair = h_nominal_3ch(x_pair, cfg)
    xh_pair = pred(y_pair)
    spr_pair = np.linalg.norm(y_pair - h_nominal_3ch(xh_pair, cfg), axis=1)
    cert_pair = cpw_certify(y_pair, xh_pair, TAU_SAFE_B1, cfg)
    logger.info(
        f"  [61-T Collision Pair] x0=(5,1.5,2) & x1=(8,1.5,2) -> y={y_pair[0].tolist()} | "
        f"x_hat={np.round(xh_pair[0], 4).tolist()} | s_PR={spr_pair[0]:.4f} (<= q_PR={q_pr_b1:.4f} -> PR-CP ACCEPTS={bool(spr_pair[0]<=q_pr_b1)}!) | "
        f"CPW={cert_pair['status'].tolist()} (R_cert={cert_pair['r_cert'].tolist()})"
    )

    b1_payload["b1_pair_x_true"] = x_pair
    b1_payload["b1_pair_x_hat"] = xh_pair
    b1_payload["b1_pair_s_pr"] = spr_pair
    b1_payload["b1_pair_cpw_status"] = cert_pair["status"]

    for name, (xs, ys) in suites.items():
        xh = pred(ys)
        spr = np.linalg.norm(ys - h_nominal_3ch(xh, cfg), axis=1)
        cert = cpw_certify(ys, xh, TAU_SAFE_B1, cfg)
        b1_payload[f"b1_{name}_x_true"] = xs
        b1_payload[f"b1_{name}_x_hat"] = xh
        b1_payload[f"b1_{name}_s_pr"] = spr
        b1_payload[f"b1_{name}_cpw_status"] = cert["status"]
        b1_payload[f"b1_{name}_cpw_xmin"] = cert["x_min"]
        b1_payload[f"b1_{name}_cpw_xmax"] = cert["x_max"]
        b1_payload[f"b1_{name}_cpw_rcert"] = cert["r_cert"]
        logger.info(
            f"  [B1 {name:22s}] PR-CP Abst={(spr > q_pr_b1).mean():.4f} | "
            f"CPW Abst={(cert['status'] != STATUS_CERTIFIED).mean():.4f}"
        )

    b1_meta = {
        "q_linf_scp": q_linf_scp,
        "q_l2_scp": q_l2_scp,
        "q_pr_cp": q_pr_b1,
        "tau_safe": TAU_SAFE_B1,
        "pair_s_pr": float(spr_pair[0]),
        "pair_pr_cp_accepted": bool(spr_pair[0] <= q_pr_b1),
        "pair_cpw_status": cert_pair["status"].tolist(),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    return b1_payload, b1_meta


# ==============================================================================
# EXPERIMENT B2: 16-CH 3D ELASTIC ARRAY + Fault_UniformScale30 + PROPRIOCEPTIVE DEPTH
# ==============================================================================
def b2_forward(F: np.ndarray, uv: np.ndarray, group_gain: np.ndarray, rng: np.random.Generator, fault_mode: str) -> tuple:
    dx = TAXEL_COORDS[None, :, 0] - uv[:, 0:1]
    dy = TAXEL_COORDS[None, :, 1] - uv[:, 1:2]
    R2 = dx ** 2 + dy ** 2 + Z0_MM ** 2
    kernel = (3.0 * (Z0_MM ** 2)) / (2.0 * np.pi * (R2 ** 2.5))
    sigma_zz = kernel * (Z0_MM * F[:, 2:3] + dx * F[:, 0:1] + dy * F[:, 1:2])

    K_taxel = np.ones((len(F), 16), dtype=np.float64)
    k_eff_depth = K0_STIFFNESS * group_gain.copy()  # Effective normal stiffness N/mm

    if fault_mode == "Fault_Delam":
        K_taxel[:, DELAM_QUAD_MASK] = rng.uniform(0.50, 0.70, size=(len(F), int(DELAM_QUAD_MASK.sum())))
        in_quad = (uv[:, 0] > 0.0) & (uv[:, 1] > 0.0)
        k_eff_depth = np.where(in_quad, 0.85 * k_eff_depth, k_eff_depth)
    elif fault_mode == "Fault_UniformScale30":
        # Global Young's modulus degradation E' = 0.70 E_0
        K_taxel[:, :] = 0.70
        k_eff_depth = 0.70 * k_eff_depth

    raw_v = GAIN_G * group_gain[:, None] * K_taxel * sigma_zz

    if fault_mode == "Fault_HighShear":
        raw_v[:, INNER_TAXEL_MASK] += 0.25 * (F[:, 0] ** 2 + F[:, 1] ** 2)[:, None]
    if fault_mode == "Fault_EdgeSat":
        S_edge = 1.8
        raw_v[:, EDGE_TAXEL_MASK] = S_edge * np.tanh(raw_v[:, EDGE_TAXEL_MASK] / S_edge)

    y_noisy = np.clip(raw_v, -SAT_V, SAT_V) + rng.normal(0.0, NOISE_STD, size=raw_v.shape)
    # Proprioceptive indentation depth delta_z = F_z / k_eff + measurement noise
    delta_z_true = F[:, 2] / k_eff_depth
    delta_z_obs = np.maximum(0.05, delta_z_true + rng.normal(0.0, DEPTH_NOISE_STD, size=len(F)))
    return y_noisy.astype(np.float32), delta_z_obs.astype(np.float32)


def b2_generate_groups(group_ids_list: list, group_gains: dict, n_per_group: int, rng: np.random.Generator, fault_mode: str) -> dict:
    ys, dzs, uvs, fs, gids = [], [], [], [], []
    for gid in group_ids_list:
        gg = np.full(n_per_group, group_gains[gid], dtype=np.float64)
        if fault_mode == "Fault_Delam":
            u = rng.uniform(-1.0, 4.5, size=n_per_group)
            v = rng.uniform(-1.0, 4.5, size=n_per_group)
        elif fault_mode == "Fault_EdgeSat":
            u = rng.uniform(-4.5, 4.5, size=n_per_group)
            v = rng.uniform(-4.5, 4.5, size=n_per_group)
            interior = np.maximum(np.abs(u), np.abs(v)) < 2.8
            n_int = int(interior.sum())
            if n_int > 0:
                axis_pick = rng.random(n_int) < 0.5
                edge_val = rng.choice([-1.0, 1.0], size=n_int) * rng.uniform(2.8, 4.5, size=n_int)
                u_i, v_i = u[interior], v[interior]
                u[interior] = np.where(axis_pick, edge_val, u_i)
                v[interior] = np.where(axis_pick, v_i, edge_val)
        else:
            u = rng.uniform(-4.5, 4.5, size=n_per_group)
            v = rng.uniform(-4.5, 4.5, size=n_per_group)
        uv = np.stack([u, v], axis=1)

        if fault_mode == "Fault_HighShear":
            fz = rng.uniform(1.5, 4.5, size=n_per_group)
            r = rng.uniform(0.55, 0.85, size=n_per_group) * fz
        else:
            fz = rng.uniform(1.0, 4.0, size=n_per_group)
            r = 0.50 * fz * np.sqrt(rng.uniform(0.0, 1.0, size=n_per_group))
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n_per_group)
        F = np.stack([r * np.cos(theta), r * np.sin(theta), fz], axis=1)

        y, dz = b2_forward(F, uv, gg, rng, fault_mode)
        ys.append(y)
        dzs.append(dz)
        uvs.append(uv.astype(np.float32))
        fs.append(F.astype(np.float32))
        gids.append(np.full(n_per_group, gid, dtype="U12"))

    return {
        "Y_sensor": np.vstack(ys),
        "delta_z": np.concatenate(dzs),
        "UV": np.vstack(uvs),
        "F_true": np.vstack(fs),
        "group_id": np.concatenate(gids),
    }


class InverseMLP18(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


class LearnedFourierBilinearForward16(nn.Module):
    def __init__(self, uv_mean: torch.Tensor, uv_std: torch.Tensor, sat_bound: float):
        super().__init__()
        self.register_buffer("uv_mean", uv_mean.clone())
        self.register_buffer("uv_std", uv_std.clone())
        self.sat_bound = float(sat_bound)
        self.net = nn.Sequential(
            nn.Linear(14, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 64),
        )

    def _enc(self, uv):
        z = (uv - self.uv_mean) / self.uv_std
        feats = [z]
        for f in (1.0, 2.0, 4.0):
            feats.extend([torch.sin(f * z), torch.cos(f * z)])
        return torch.cat(feats, dim=-1)

    def get_ab(self, uv):
        out = self.net(self._enc(uv))
        return out[:, :48].view(-1, 16, 3), out[:, 48:]

    def forward(self, F, uv):
        A, b = self.get_ab(uv)
        return torch.clamp(torch.bmm(A, F.unsqueeze(-1)).squeeze(-1) + b, -self.sat_bound, self.sat_bound)


def train_loop_gpu(model, inputs, targets, epochs, lr, wd, seed, device, is_fwd=False):
    set_deterministic(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    n = len(targets)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        if is_fwd:
            F_s, UV_s, Y_s = inputs[0][perm], inputs[1][perm], targets[perm]
            for s in range(0, n, BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                loss_fn(model(F_s[s : s + BATCH_SIZE], UV_s[s : s + BATCH_SIZE]), Y_s[s : s + BATCH_SIZE]).backward()
                opt.step()
        else:
            X_s, Y_s = inputs[perm], targets[perm]
            for s in range(0, n, BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                loss_fn(model(X_s[s : s + BATCH_SIZE]), Y_s[s : s + BATCH_SIZE]).backward()
                opt.step()
        sched.step()


@torch.no_grad()
def retrieve_preimage_with_proprio(
    g_fwd: LearnedFourierBilinearForward16,
    Y_gpu: torch.Tensor,
    UV_gpu: torch.Tensor,
    dz_gpu: torch.Tensor,
    f_hat_gpu: torch.Tensor,
    C_gpu: torch.Tensor,
    delta_joint_gpu: torch.Tensor,
    k_min: float,
    k_max: float,
) -> dict:
    """Simultaneously evaluates passive CPW_Preimage AND Theorem 6 CPW + Proprioceptive Depth."""
    g_fwd.eval()
    n = len(Y_gpu)
    CT = C_gpu.T.contiguous()
    c0, c1, c2 = C_gpu[:, 0], C_gpu[:, 1], C_gpu[:, 2]
    inv_d = 1.0 / (delta_joint_gpu + EPS_NORM)
    big_pos = torch.tensor(1e9, dtype=torch.float32, device=Y_gpu.device)
    big_neg = torch.tensor(-1e9, dtype=torch.float32, device=Y_gpu.device)

    p_empty = np.empty(n, dtype=bool)
    p_score = np.empty(n, dtype=np.float32)
    d_empty = np.empty(n, dtype=bool)
    d_score = np.empty(n, dtype=np.float32)

    for s in range(0, n, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, n)
        A_b, b_b = g_fwd.get_ab(UV_gpu[s:e])
        H_b = torch.clamp(torch.matmul(A_b, CT) + b_b.unsqueeze(-1), -g_fwd.sat_bound, g_fwd.sat_bound)
        D_b = (torch.abs(Y_gpu[s:e].unsqueeze(-1) - H_b) * inv_d[None, :, None]).max(dim=1).values
        dm_b = D_b.min(dim=1).values

        # 1) Passive preimage F_phys(y)
        feas_p = D_b <= 1.0
        emp_p = feas_p.sum(dim=1) == 0

        # 2) Theorem 6 Proprioceptive intersection: F_phys(y) n {k_min * dz <= F_z <= k_max * dz}
        dz_b = dz_gpu[s:e]  # (B,)
        fz_lo = (k_min * dz_b)[:, None]
        fz_hi = (k_max * dz_b)[:, None]
        depth_slab = (c2[None, :] >= fz_lo) & (c2[None, :] <= fz_hi)
        feas_d = feas_p & depth_slab
        emp_d = feas_d.sum(dim=1) == 0
        # Minimum normalized distance inside the proprioceptive depth slab (for monotone ranking)
        D_in_slab = torch.where(depth_slab, D_b, big_pos)
        dm_d = D_in_slab.min(dim=1).values

        fh = f_hat_gpu[s:e]
        for feas, emp, dm, out_e, out_s in [
            (feas_p, emp_p, dm_b, p_empty, p_score),
            (feas_d, emp_d, dm_d, d_empty, d_score),
        ]:
            xmin = torch.stack([
                torch.where(feas, c0[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c1[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c2[None, :], big_pos).min(dim=1).values,
            ], dim=1)
            xmax = torch.stack([
                torch.where(feas, c0[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c1[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c2[None, :], big_neg).max(dim=1).values,
            ], dim=1)
            rc = torch.maximum(torch.abs(fh - xmin), torch.abs(xmax - fh)).max(dim=1).values
            sc = torch.where(emp, 1000.0 + dm, rc)
            out_e[s:e] = emp.cpu().numpy()
            out_s[s:e] = sc.cpu().numpy()

    return {
        "passive_empty": p_empty,
        "passive_score": p_score,
        "proprio_empty": d_empty,
        "proprio_score": d_score,
    }


def run_exp_b2(device: torch.device, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    all_groups = [f"indenter_{i:02d}" for i in range(25)]
    group_gains = {gid: float(rng.uniform(0.99, 1.01)) for gid in all_groups}
    perm_g = rng.permutation(all_groups).tolist()
    train_g, calib_g, test_g = perm_g[:15], perm_g[15:20], perm_g[20:25]

    ds_train = b2_generate_groups(train_g, group_gains, 2000, rng, "none")
    ds_calib = b2_generate_groups(calib_g, group_gains, 2000, rng, "none")
    ds_test = b2_generate_groups(test_g, group_gains, 2000, rng, "none")
    ds_delam = b2_generate_groups(test_g, group_gains, 2000, rng, "Fault_Delam")
    ds_shear = b2_generate_groups(test_g, group_gains, 2000, rng, "Fault_HighShear")
    ds_edgesat = b2_generate_groups(test_g, group_gains, 2000, rng, "Fault_EdgeSat")
    ds_scale30 = b2_generate_groups(test_g, group_gains, 2000, rng, "Fault_UniformScale30")

    def make_in(ds):
        return np.hstack([ds["Y_sensor"], ds["UV"]]).astype(np.float32)

    X_tr_raw = make_in(ds_train)
    X_mean = X_tr_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_tr_raw.std(axis=0, dtype=np.float64) < 1e-6, 1.0, X_tr_raw.std(axis=0, dtype=np.float64)).astype(np.float32)
    norm_in = lambda ds: ((make_in(ds) - X_mean) / X_std).astype(np.float32)

    X_tr_gpu = torch.from_numpy(norm_in(ds_train)).to(device)
    F_tr_gpu = torch.from_numpy(ds_train["F_true"]).to(device)
    Y_tr_gpu = torch.from_numpy(ds_train["Y_sensor"]).to(device)
    UV_tr_gpu = torch.from_numpy(ds_train["UV"]).to(device)

    base_mlp = InverseMLP18().to(device)
    train_loop_gpu(base_mlp, X_tr_gpu, F_tr_gpu, EPOCHS_INV, LR, WEIGHT_DECAY, SEED, device)
    ens_models = []
    for sd in ENSEMBLE_SEEDS:
        m = InverseMLP18().to(device)
        train_loop_gpu(m, X_tr_gpu, F_tr_gpu, EPOCHS_INV, LR, WEIGHT_DECAY, sd, device)
        ens_models.append(m)

    uv_mean = torch.from_numpy(ds_train["UV"].mean(axis=0)).to(device)
    uv_std = torch.from_numpy(np.maximum(ds_train["UV"].std(axis=0), 1e-6)).to(device)
    g_fwd = LearnedFourierBilinearForward16(uv_mean, uv_std, sat_bound=float(np.max(np.abs(ds_train["Y_sensor"])))).to(device)
    train_loop_gpu(g_fwd, (F_tr_gpu, UV_tr_gpu), Y_tr_gpu, EPOCHS_FWD, 3e-3, 1e-5, SEED_FWD, device, is_fwd=True)

    @torch.no_grad()
    def infer(ds):
        x_g = torch.from_numpy(norm_in(ds)).to(device)
        base_mlp.eval()
        pb = base_mlp(x_g).cpu().numpy().astype(np.float32)
        ep = np.stack([m.eval()(x_g).cpu().numpy() for m in ens_models], axis=0)
        pe = ep.mean(axis=0).astype(np.float32)
        se = np.sqrt(np.sum(np.var(ep, axis=0, ddof=1), axis=1)).astype(np.float32)
        g_fwd.eval()
        y_hat = g_fwd(torch.from_numpy(pb).to(device), torch.from_numpy(ds["UV"]).to(device)).cpu().numpy()
        spr = np.linalg.norm(ds["Y_sensor"].astype(np.float64) - y_hat.astype(np.float64), axis=1).astype(np.float32)
        return pb, pe, se, spr

    pb_cal, pe_cal, se_cal, spr_cal = infer(ds_calib)
    q_scp = compute_scalar_cp_qhat(np.linalg.norm(pb_cal - ds_calib["F_true"], axis=1), ALPHA_CP)
    q_ens = compute_scalar_cp_qhat(np.linalg.norm(pe_cal - ds_calib["F_true"], axis=1), ALPHA_CP)
    q_pr = compute_scalar_cp_qhat(spr_cal, ALPHA_CP)

    # Calibrate channel-normalized joint tolerance & proprioceptive stiffness [k_min, k_max] STRICTLY on ID_Calib
    g_fwd.eval()
    with torch.no_grad():
        y_cal_hat = g_fwd(torch.from_numpy(ds_calib["F_true"]).to(device), torch.from_numpy(ds_calib["UV"]).to(device)).cpu().numpy()
    cal_abs = np.abs(ds_calib["Y_sensor"] - y_cal_hat)
    delta_c95 = np.percentile(cal_abs, 95.0, axis=0).astype(np.float32)
    gamma_j95 = compute_scalar_cp_qhat(np.max(cal_abs / (delta_c95[None, :] + EPS_NORM), axis=1), ALPHA_CP)
    delta_joint = (gamma_j95 * delta_c95).astype(np.float32)

    k_cal_ratios = ds_calib["F_true"][:, 2] / ds_calib["delta_z"]
    k_min = float(np.percentile(k_cal_ratios, 0.5))
    k_max = float(np.percentile(k_cal_ratios, 99.5))
    logger.info(
        f"[Exp B2] Models trained & calibrated in {time.perf_counter() - t0:.2f}s | "
        f"q_scp={q_scp:.4f}N, q_ens={q_ens:.4f}N, q_pr={q_pr:.4f}V | "
        f"Proprio stiffness [k_min, k_max]=[{k_min:.3f}, {k_max:.3f}] N/mm (nom={K0_STIFFNESS})"
    )

    f_min, f_max = ds_train["F_true"].min(axis=0).astype(np.float64), ds_train["F_true"].max(axis=0).astype(np.float64)
    f_span = f_max - f_min
    g_lo, g_hi = f_min - 0.25 * f_span, f_max + 0.25 * f_span
    g_lo[2] = max(0.0, g_lo[2])
    mesh = np.meshgrid(
        np.linspace(g_lo[0], g_hi[0], GRID_N, dtype=np.float32),
        np.linspace(g_lo[1], g_hi[1], GRID_N, dtype=np.float32),
        np.linspace(g_lo[2], g_hi[2], GRID_N, dtype=np.float32),
        indexing="ij",
    )
    C_gpu = torch.from_numpy(np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)).to(device)
    delta_joint_gpu = torch.from_numpy(delta_joint).to(device)

    eval_sets = {
        "ID_Calib": ds_calib,
        "ID_Test": ds_test,
        "Fault_Delam": ds_delam,
        "Fault_HighShear": ds_shear,
        "Fault_EdgeSat": ds_edgesat,
        "Fault_UniformScale30": ds_scale30,
    }
    b2_payload = {
        "b2_train_group_ids": ds_train["group_id"],
        "b2_calib_group_ids": ds_calib["group_id"],
        "b2_test_group_ids": ds_test["group_id"],
        "b2_q_scp": np.array(q_scp),
        "b2_q_ens": np.array(q_ens),
        "b2_q_pr_cp": np.array(q_pr),
        "b2_k_min": np.array(k_min),
        "b2_k_max": np.array(k_max),
    }

    for name, ds in eval_sets.items():
        pb, pe, se, spr = infer(ds)
        ret = retrieve_preimage_with_proprio(
            g_fwd,
            torch.from_numpy(ds["Y_sensor"]).to(device),
            torch.from_numpy(ds["UV"]).to(device),
            torch.from_numpy(ds["delta_z"]).to(device),
            torch.from_numpy(pb).to(device),
            C_gpu, delta_joint_gpu, k_min, k_max,
        )
        b2_payload[f"b2_{name}_F_true"] = ds["F_true"]
        b2_payload[f"b2_{name}_group_id"] = ds["group_id"]
        b2_payload[f"b2_{name}_pred_base"] = pb
        b2_payload[f"b2_{name}_pred_ens"] = pe
        b2_payload[f"b2_{name}_score_ens"] = se
        b2_payload[f"b2_{name}_score_pr_cp"] = spr
        b2_payload[f"b2_{name}_passive_empty"] = ret["passive_empty"]
        b2_payload[f"b2_{name}_passive_score"] = ret["passive_score"]
        b2_payload[f"b2_{name}_proprio_empty"] = ret["proprio_empty"]
        b2_payload[f"b2_{name}_proprio_score"] = ret["proprio_score"]
        logger.info(
            f"  [B2 {name:20s}] PassiveCPW_empty={ret['passive_empty'].mean():.4f} | "
            f"ProprioCPW_empty={ret['proprio_empty'].mean():.4f} | "
            f"PR-CP_rej95={(spr > q_pr).mean():.4f}"
        )

    b2_meta = {
        "q_scp": q_scp, "q_ens": q_ens, "q_pr_cp": q_pr,
        "k_min": k_min, "k_max": k_max, "k0_true": K0_STIFFNESS,
        "depth_noise_std_mm": DEPTH_NOISE_STD,
        "delta_joint_median_V": float(np.median(delta_joint)),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    return b2_payload, b2_meta


def main() -> None:
    t0 = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "runs" / "stage4_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "study_4b.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== P61 Task 4B: Exp B1 (Collision) + Exp B2 (Proprioceptive Depth) on {device} ===")

    b1_payload, b1_meta = run_exp_b1(device, logger)
    b2_payload, b2_meta = run_exp_b2(device, logger)

    np.savez_compressed(out_dir / "outputs_4b.npz", **b1_payload, **b2_payload)
    with open(out_dir / "meta_4b.json", "w", encoding="utf-8") as f:
        json.dump({"exp_b1": b1_meta, "exp_b2": b2_meta, "total_sec": float(time.perf_counter() - t0)}, f, indent=2)
    logger.info(f"Saved Task 4B outputs to {out_dir / 'outputs_4b.npz'} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
