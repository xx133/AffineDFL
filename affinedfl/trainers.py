"""
Unified Contextual Linear Optimization (CLO) trainers & evaluators supporting Linear and Neural MLP policies:
  Baselines (Hu, Kallus, Mao, & Wu NeurIPS 2024 + Elmachtoub & Grigas 2022 + Berthet 2020 + Huang & Gupta 2024):
    - ETO (Estimate-then-Optimize / Ridge OLS on score)
    - SPO+ (Smart Predict-then-Optimize plugged with score theta)
    - PFYL (Perturbed Fenchel-Young Loss plugged with score theta)
    - PGC  (Perturbation Gradient Central plugged with score theta)
    - PGB  (Perturbation Gradient Backward plugged with score theta)
  Ours (Affine-in-Score Double-Robustness-Preserving Surrogates, Theorems 2-4):
    - Affine-Entropic (exact differentiable soft-min DP / Sinkhorn / Subset-K DP + subspace projection + annealed eps)
    - Affine-Perturb  (universal black-box MILP Antithetic Control-Variate Stein gradient + subspace projection)
    - Pess-Affine-Entropic / Pess-Affine-Perturb (Theorem 3c: Empirical-Bernstein variance pessimism on subspace-projected residual!)
"""
from __future__ import annotations
import math, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from .oracles import BaseOracle
from .scores import project_to_subspace


def _make_model(p_in: int, d_out: int, arch: str = "linear", hidden: int = 32, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    if arch == "linear":
        return nn.Linear(p_in, d_out)
    if arch == "mlp":
        return nn.Sequential(
            nn.Linear(p_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_out),
        )
    raise ValueError(f"Unknown arch: {arch}")


def evaluate_clo_policy(
    oracle: BaseOracle,
    C_hat_te: np.ndarray,
    C_true_te: np.ndarray,
    Z_opt_te: np.ndarray | None = None,
) -> dict:
    """Compute exact test decision regret (absolute & relative %) and decision accuracy."""
    if Z_opt_te is None:
        Z_opt_te = oracle.solve_batch(C_true_te)
    Z_pred = oracle.solve_batch(C_hat_te)
    opt_vals = np.sum(C_true_te * Z_opt_te, axis=1)
    pred_vals = np.sum(C_true_te * Z_pred, axis=1)
    regrets = pred_vals - opt_vals
    mean_reg = float(np.mean(regrets))
    denom = float(np.mean(np.abs(opt_vals)))
    rel_pct = 100.0 * mean_reg / max(denom, 1e-12)
    exact_match = 100.0 * float(np.mean(np.all(np.abs(Z_pred - Z_opt_te) < 1e-6, axis=1)))
    return {
        "mean_regret": mean_reg,
        "rel_regret_pct": rel_pct,
        "exact_match_pct": exact_match,
    }


def train_clo_policy(
    oracle: BaseOracle,
    X_tr: np.ndarray,
    scores_tr: np.ndarray,
    method: str,
    arch: str = "linear",
    hidden: int = 32,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 0.05,
    weight_decay: float = 1e-3,
    eps_start: float = 1.5,
    eps_end: float = 0.25,
    h_pg: float = 0.20,
    S_mc: int = 8,
    use_subspace_proj: bool = True,
    f_base_tr: np.ndarray | None = None,
    beta_pess: float = 0.0,
    warm_start_epochs: int = 0,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[nn.Module, dict]:
    """
    Train a Linear or Neural MLP contextual predictor f_theta: R^p -> R^d using `method`.
    Returns (trained PyTorch model, training metadata dict including wall-clock time).
    """
    t0 = time.perf_counter()
    N, p_in = X_tr.shape
    d = oracle.d
    rng = np.random.default_rng(seed)

    # 1. Closed-form / MSE ETO baseline
    if method == "ETO":
        model = _make_model(p_in, d, arch=arch, hidden=hidden, seed=seed).to(device)
        if arch == "linear":
            Xa = np.hstack([X_tr, np.ones((N, 1), dtype=np.float64)])
            reg = Ridge(alpha=max(weight_decay * N, 1e-4), fit_intercept=False)
            reg.fit(Xa, scores_tr)
            W = reg.coef_  # (d, p_in + 1)
            with torch.no_grad():
                model.weight.copy_(torch.tensor(W[:, :-1], dtype=torch.float32, device=device))
                model.bias.copy_(torch.tensor(W[:, -1], dtype=torch.float32, device=device))
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            Xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
            St = torch.tensor(scores_tr, dtype=torch.float32, device=device)
            for ep in range(epochs):
                perm = rng.permutation(N)
                for s in range(0, N, batch_size):
                    ib = perm[s:s + batch_size]
                    loss = torch.mean((model(Xt[ib]) - St[ib]) ** 2)
                    opt.zero_grad(); loss.backward(); opt.step()
        return model, {"elapsed_sec": time.perf_counter() - t0, "method": method}

    # Prepare subspace-projected scores for our Affine-in-Score methods (Theorem 3b: ZERO bias!)
    if method in ("Affine-Entropic", "Affine-Perturb", "Pess-Affine-Entropic", "Pess-Affine-Perturb") and use_subspace_proj:
        sc_train = project_to_subspace(scores_tr, oracle.P_subspace)
        if f_base_tr is not None:
            res_train = project_to_subspace(scores_tr - f_base_tr, oracle.P_subspace)
        else:
            res_train = sc_train.copy()
    else:
        sc_train = scores_tr
        res_train = scores_tr - f_base_tr if f_base_tr is not None else scores_tr.copy()

    model = _make_model(p_in, d, arch=arch, hidden=hidden, seed=seed).to(device)
    # Initialize linear bias cleanly at clipped empirical score mean for stable first epoch,
    # or run unbiased Bregman MSE warm-start for non-convex neural policies (Theorem 2 -> Algorithm 1)!
    if arch == "linear":
        with torch.no_grad():
            model.weight.zero_()
            b_init = np.clip(np.mean(scores_tr, axis=0), -20.0, 20.0)
            model.bias.copy_(torch.tensor(b_init, dtype=torch.float32, device=device))
    elif warm_start_epochs > 0:
        opt_w = torch.optim.AdamW(model.parameters(), lr=max(lr, 0.01), weight_decay=weight_decay)
        Xt_w = torch.tensor(X_tr, dtype=torch.float32, device=device)
        St_w = torch.tensor(scores_tr, dtype=torch.float32, device=device)
        for _ in range(warm_start_epochs):
            perm_w = rng.permutation(N)
            for sw in range(0, N, batch_size):
                ibw = perm_w[sw:sw + batch_size]
                loss_w = torch.mean((model(Xt_w[ibw]) - St_w[ibw]) ** 2)
                opt_w.zero_grad(); loss_w.backward(); opt_w.step()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.15)
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
    St = torch.tensor(sc_train, dtype=torch.float32, device=device)
    Rt = torch.tensor(res_train, dtype=torch.float32, device=device)

    # Precompute z*(score_i) once for SPO+ / PFYL (tiny jitter 1e-8 prevents artificial index-0 tie-break bias!)
    Z_sc = None
    if method in ("SPO+", "PFYL"):
        sc_jit = scores_tr + rng.normal(0.0, 1e-8, size=scores_tr.shape)
        Z_sc = oracle.solve_batch(sc_jit)

    for ep in range(epochs):
        eps_t = eps_start * ((eps_end / max(eps_start, 1e-9)) ** (ep / max(1, epochs - 1)))
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            ib = perm[s:s + batch_size]
            B_sz = len(ib)
            xb = Xt[ib]
            ch_t = model(xb)

            if method in ("Affine-Entropic", "Pess-Affine-Entropic"):
                assert oracle.has_exact_entropic, f"Oracle {type(oracle).__name__} lacks exact entropic DP; use Affine-Perturb."
                pi_e = oracle.entropic_marginals(ch_t, eps=eps_t)
                mean_cost = torch.mean(torch.sum(St[ib] * pi_e, dim=1))
                if method == "Pess-Affine-Entropic" and beta_pess > 0.0:
                    # Theorem 3(c): Empirical-Bernstein variance pessimism on subspace-projected residual!
                    res_val = torch.sum(Rt[ib] * pi_e, dim=1)
                    # Center within batch to penalize true variance, normalized by sqrt(N) so asymptotically unbiased!
                    sd_pen = torch.sqrt(torch.mean((res_val - torch.mean(res_val)) ** 2) + 1e-6) / math.sqrt(float(N))
                    loss = mean_cost + float(beta_pess) * sd_pen
                else:
                    loss = mean_cost
                opt.zero_grad(); loss.backward(); opt.step()
            else:
                ch_np = ch_t.detach().cpu().numpy().astype(np.float64)
                th_np = sc_train[ib]
                if method == "SPO+":
                    Xm = oracle.solve_batch(2.0 * ch_np - scores_tr[ib])
                    G = 2.0 * (Z_sc[ib] - Xm)
                elif method == "PFYL":
                    Xm_acc = np.zeros_like(ch_np)
                    for _ in range(S_mc):
                        Xm_acc += oracle.solve_batch(ch_np + eps_end * rng.normal(0.0, 1.0, size=ch_np.shape))
                    G = Z_sc[ib] - Xm_acc / float(S_mc)
                elif method == "PGC":
                    Xp = oracle.solve_batch(ch_np + h_pg * scores_tr[ib])
                    Xm = oracle.solve_batch(ch_np - h_pg * scores_tr[ib])
                    G = (Xp - Xm) / (2.0 * h_pg)
                elif method == "PGB":
                    X0 = oracle.solve_batch(ch_np)
                    Xm = oracle.solve_batch(ch_np - h_pg * scores_tr[ib])
                    G = (X0 - Xm) / float(h_pg)
                elif method in ("Affine-Perturb", "Pess-Affine-Perturb"):
                    # OURS: Universal Black-Box Antithetic Control-Variate Stein Gradient!
                    # Exact unbiased gradient of E_xi[theta^T z*(c_hat + eps*xi)]:
                    #   g_i = (1 / (2 * eps * S)) * sum_s [theta_i^T (z*(c_hat + eps*xi_s) - z*(c_hat - eps*xi_s))] * xi_s
                    G = np.zeros_like(ch_np)
                    if method == "Pess-Affine-Perturb" and beta_pess > 0.0:
                        # Estimate pi_eps via antithetic average for variance penalty gradient!
                        res_np = res_train[ib]
                        pi_acc = np.zeros_like(ch_np)
                        xi_list, dp_list = [], []
                        for _ in range(S_mc):
                            xi = rng.normal(0.0, 1.0, size=ch_np.shape)
                            Xp = oracle.solve_batch(ch_np + eps_t * xi)
                            Xm = oracle.solve_batch(ch_np - eps_t * xi)
                            pi_acc += 0.5 * (Xp + Xm)
                            xi_list.append(xi); dp_list.append(Xp - Xm)
                        pi_bar = pi_acc / float(S_mc)
                        r_vals = np.sum(res_np * pi_bar, axis=1)
                        r_centered = r_vals - float(np.mean(r_vals))
                        sd_val = math.sqrt(float(np.mean(r_centered ** 2)) + 1e-6)
                        # Effective score = theta_i + (beta / (sqrt(N) * sd_val)) * r_centered_i * res_i!
                        w_pess = (float(beta_pess) / (math.sqrt(float(N)) * sd_val)) * r_centered[:, None]
                        eff_score = th_np + w_pess * res_np
                        for xi, dp in zip(xi_list, dp_list):
                            diff_v = np.sum(eff_score * dp, axis=1, keepdims=True)
                            G += (diff_v * xi) / (2.0 * eps_t)
                        G /= float(S_mc)
                    else:
                        for _ in range(S_mc):
                            xi = rng.normal(0.0, 1.0, size=ch_np.shape)
                            Xp = oracle.solve_batch(ch_np + eps_t * xi)
                            Xm = oracle.solve_batch(ch_np - eps_t * xi)
                            diff_v = np.sum(th_np * (Xp - Xm), axis=1, keepdims=True)
                            G += (diff_v * xi) / (2.0 * eps_t)
                        G /= float(S_mc)
                else:
                    raise ValueError(f"Unknown method: {method}")

                G_t = torch.tensor(G / float(B_sz), dtype=torch.float32, device=device)
                opt.zero_grad()
                torch.sum(ch_t * G_t).backward()
                opt.step()
        sched.step()

    return model, {"elapsed_sec": time.perf_counter() - t0, "method": method}
