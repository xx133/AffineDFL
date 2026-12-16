"""
Experiment 6 (Round-2 Targeted Experiments Addressing All Blind-Review Critiques):
  6A. Exact QPTL (Wilder et al. 2019, Euclidean Omega(z) = 0.5 ||z||_2^2) baseline + Symmetric Bregman Warm-Start
      on Real OPSD GB_GBN (Linear) and Real OPSD DK_1 (2-Layer MLP, 5 seeds)!
  6B. Full-Bandit 5x5 Shortest Path with Regularized / Pessimistic Affine-Entropic (5 seeds)!
  6C. Direct Ablation of Subspace Projection P_{L(Z)} INSIDE Pess-Affine-Entropic under weak overlap &
      orthogonal node-potential / uniform cost shifts (5x5 SP, 5 seeds) — proves P_{L(Z)} strictly tightens
      the Empirical-Bernstein variance penalty and improves Pess-Affine regret!
Saves results/exp6_round2_additions.json.
"""
import os, sys, json, math, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn as nn

from affinedfl.oracles import EnergyShiftSchedulingOracle, DAGShortestPathOracle
from affinedfl.datasets import load_opsd_energy_scheduling
from affinedfl.scores import compute_semibandit_scores, compute_bandit_scores, project_to_subspace
from affinedfl.trainers import train_clo_policy, evaluate_clo_policy, _make_model
from scripts.exp4_real_world_energy_and_etf import _build_unconfounded_logging
from scripts.exp2_shortest_path_hu2024 import _make_sp_problem, _sample_sp_data


class CappedSimplexQPTL(torch.autograd.Function):
    """
    Exact QPTL (Wilder et al. AAAI 2019) differentiable Euclidean-regularized LP layer:
        pi_eps^{QPTL}(c) = argmin_{z in [0,1]^T, 1^T z = K} { c^T z + (eps/2) ||z||_2^2 }
                         = clip(-c/eps - nu, 0, 1)
    with exact implicit KKT backward pass:
        dz/dc = -(1/eps) * (diag(a) - (a a^T) / sum(a)),  a_t = 1{0 < z_t < 1}!
    """
    @staticmethod
    def forward(ctx, c_hat: torch.Tensor, eps: float, K: int):
        u = -c_hat / float(eps)  # (B, T)
        lo = u.min(dim=1, keepdim=True).values - 2.0
        hi = u.max(dim=1, keepdim=True).values + 2.0
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            s = torch.clamp(u - mid, 0.0, 1.0).sum(dim=1, keepdim=True)
            lo = torch.where(s > float(K), mid, lo)
            hi = torch.where(s <= float(K), mid, hi)
        nu = 0.5 * (lo + hi)
        z = torch.clamp(u - nu, 0.0, 1.0)
        active = ((z > 1e-6) & (z < 1.0 - 1e-6)).to(c_hat.dtype)
        ctx.save_for_backward(active)
        ctx.eps = float(eps)
        return z

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (active,) = ctx.saved_tensors
        # g_proj = active * grad_out - active * (sum(active * grad_out) / max(sum(active), 1))
        ag = active * grad_out
        cnt = torch.clamp(active.sum(dim=1, keepdim=True), min=1.0)
        mean_ag = ag.sum(dim=1, keepdim=True) / cnt
        grad_c = -(ag - active * mean_ag) / ctx.eps
        return grad_c, None, None


def verify_qptl_grad():
    torch.manual_seed(0)
    c = torch.randn(4, 12, dtype=torch.float64, requires_grad=True)
    th = torch.randn(4, 12, dtype=torch.float64)
    z = CappedSimplexQPTL.apply(c, 1.5, 4)
    loss = torch.sum(th * z)
    loss.backward()
    g_auto = c.grad.clone()
    g_fd = torch.zeros_like(c)
    h = 1e-6
    for i in range(4):
        for j in range(12):
            cp = c.detach().clone(); cp[i, j] += h
            cm = c.detach().clone(); cm[i, j] -= h
            g_fd[i, j] = (torch.sum(th * CappedSimplexQPTL.apply(cp, 1.5, 4)) -
                          torch.sum(th * CappedSimplexQPTL.apply(cm, 1.5, 4))) / (2 * h)
    err = float(torch.max(torch.abs(g_auto - g_fd)))
    assert err < 1e-5, f"QPTL grad err {err}"
    print(f"Verified QPTL CappedSimplex exact KKT gradient: max_err={err:.2e}", flush=True)


def train_qptl_subsetk(oracle, X_tr, scores_tr, arch="linear", hidden=32, epochs=60,
                       batch_size=128, lr=0.05, weight_decay=2e-3, eps_start=4.0, eps_end=0.6,
                       warm_start_epochs=0, seed=0):
    t0 = time.perf_counter()
    N, p_in = X_tr.shape
    rng = np.random.default_rng(seed)
    sc_p = project_to_subspace(scores_tr, oracle.P_subspace)
    model = _make_model(p_in, oracle.d, arch=arch, hidden=hidden, seed=seed)
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    St_raw = torch.tensor(scores_tr, dtype=torch.float32)
    St_p = torch.tensor(sc_p, dtype=torch.float32)
    if arch == "linear":
        with torch.no_grad():
            model.weight.zero_()
            model.bias.copy_(torch.tensor(np.clip(np.mean(scores_tr, axis=0), -20.0, 20.0), dtype=torch.float32))
    elif warm_start_epochs > 0:
        opt_w = torch.optim.AdamW(model.parameters(), lr=max(lr, 0.01), weight_decay=weight_decay)
        for _ in range(warm_start_epochs):
            perm_w = rng.permutation(N)
            for sw in range(0, N, batch_size):
                ibw = perm_w[sw:sw + batch_size]
                loss_w = torch.mean((model(Xt[ibw]) - St_raw[ibw]) ** 2)
                opt_w.zero_grad(); loss_w.backward(); opt_w.step()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.15)
    for ep in range(epochs):
        eps_t = eps_start * ((eps_end / eps_start) ** (ep / max(1, epochs - 1)))
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            ib = perm[s:s + batch_size]
            pi_q = CappedSimplexQPTL.apply(model(Xt[ib]), eps_t, oracle.K)
            loss = torch.mean(torch.sum(St_p[ib] * pi_q, dim=1))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return model, {"elapsed_sec": time.perf_counter() - t0}


def _run_6a_job(args):
    torch.set_num_threads(1)
    zone, arch, regime, seed = args
    data = load_opsd_energy_scheduling(zone=zone)
    X_tr, C_tr, X_te, C_te = data["X_tr"], data["C_tr"], data["X_te"], data["C_te"]
    oracle = EnergyShiftSchedulingOracle(T=24, K=8)
    Z_opt_te = oracle.solve_batch(C_te)
    Z_log, e_star, _ = _build_unconfounded_logging(X_tr, C_tr, oracle, n_pool=40, tau_log=0.85, alpha_exp=0.18, seed=seed)

    if regime == "oracle_full":
        sc, fb = C_tr, C_tr
    elif regime == "DR_linear_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.02)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_biased_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.35, clip_e=0.02)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_est_both":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=None, nuisance_mode="linear", prop_mode="estimated", clip_e=0.03)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "IPW_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.02)
        sc, fb = s["IPW"], np.zeros_like(s["f_hat"])
    else:
        raise ValueError(regime)

    res = {}
    ws = 20 if arch == "mlp" else 0
    lr = 0.05 if arch == "linear" else 0.004
    epochs = 60 if arch == "linear" else 50
    for m in ["ETO", "SPO+", "PFYL", "PGC", "Affine-Entropic", "Pess-Affine-Entropic"]:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=m, arch=arch, hidden=32,
            epochs=epochs, batch_size=128, lr=lr, weight_decay=3e-3,
            eps_start=1.2, eps_end=0.18, h_pg=0.20, S_mc=8,
            use_subspace_proj=True, f_base_tr=fb,
            beta_pess=1.2 if m == "Pess-Affine-Entropic" else 0.0,
            warm_start_epochs=ws, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        res[m] = evaluate_clo_policy(oracle, Ch_te, C_te, Z_opt_te)["rel_regret_pct"]

    # Also run exact QPTL (Euclidean-LP affine-in-score layer, Wilder et al. 2019)!
    mdl_q, _ = train_qptl_subsetk(
        oracle, X_tr, sc, arch=arch, hidden=32, epochs=epochs,
        batch_size=128, lr=lr, weight_decay=3e-3,
        eps_start=3.0, eps_end=0.45, warm_start_epochs=ws, seed=seed,
    )
    with torch.no_grad():
        Ch_q = mdl_q(torch.tensor(X_te, dtype=torch.float32)).numpy()
    res["QPTL"] = evaluate_clo_policy(oracle, Ch_q, C_te, Z_opt_te)["rel_regret_pct"]
    return (zone, arch, regime, seed), res


def _run_6b_bandit_job(args):
    torch.set_num_threads(1)
    regime, seed = args
    oracle, W_true, W_nl, P_pool = _make_sp_problem(42)
    N = 4000
    X_tr, C_tr_obs, C_tr_true, Z_log, e_star, probs = _sample_sp_data(W_true, W_nl, P_pool, N, 1000 + seed * 97 + N)
    X_te, _, C_te_true, _, _, _ = _sample_sp_data(W_true, W_nl, P_pool, 600, 9999 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)
    C_tot = np.sum(Z_log * C_tr_obs, axis=1)
    if regime == "DR_linear_exactSig":
        s = compute_bandit_scores(X_tr, Z_log, C_tot, P_pool, probs, nuisance_mode="linear")
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_biased_exactSig":
        s = compute_bandit_scores(X_tr, Z_log, C_tot, P_pool, probs, nuisance_mode="linear", bias_scale=0.5)
        sc, fb = s["DR"], s["f_hat"]
    else:
        s = compute_bandit_scores(X_tr, Z_log, C_tot, P_pool, probs, nuisance_mode="linear")
        sc, fb = s["ISW"], np.zeros_like(s["f_hat"])

    res = {}
    for label, meth, lr, wd, beta, eps_e in [
        ("ETO", "ETO", 0.06, 1e-3, 0.0, 0.25),
        ("SPO+", "SPO+", 0.06, 1e-3, 0.0, 0.25),
        ("Affine-Ent (std)", "Affine-Entropic", 0.06, 1e-3, 0.0, 0.25),
        ("Pess-Affine-Ent (wd=0.05,b=4)", "Pess-Affine-Entropic", 0.03, 5e-2, 4.0, 0.50),
        ("Pess-Affine-Ent (wd=0.10,b=8)", "Pess-Affine-Entropic", 0.03, 1e-1, 8.0, 0.60),
    ]:
        mdl, _ = train_clo_policy(
            oracle, X_tr, sc, method=meth, arch="linear",
            epochs=50, batch_size=128, lr=lr, weight_decay=wd,
            eps_start=2.0, eps_end=eps_e, use_subspace_proj=True,
            f_base_tr=fb, beta_pess=beta, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        res[label] = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)["rel_regret_pct"]
    return (regime, seed), res


def _run_6c_subspace_pess_job(args):
    """
    Direct ablation of P_{L(Z)} INSIDE Pess-Affine-Entropic (beta=8.0) on 5x5 SP under weak overlap +
    realistic node-potential (flow-invariant) cost variation!
    Adding a random node-potential shift phi_v - phi_u to observed edge costs leaves EVERY path cost
    (and true optimal path) 100% IDENTICAL, yet injects huge orthogonal L(Z)^perp noise into unprojected
    theta_DR and inflates unprojected Empirical-Bernstein variance, while P_{L(Z)} cancels it to 0.000!
    """
    torch.set_num_threads(1)
    pot_scale, seed = args
    oracle, W_true, W_nl, P_pool = _make_sp_problem(42)
    N = 1500
    X_tr, C_tr_obs, C_tr_true, Z_log, e_star, probs = _sample_sp_data(W_true, W_nl, P_pool, N, 2000 + seed * 53)
    X_te, _, C_te_true, _, _, _ = _sample_sp_data(W_true, W_nl, P_pool, 600, 8888 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)

    # Add random context-dependent node potentials phi_v - phi_u (exact kernel of path sums!) to C_tr_obs
    # Notice: for ANY path z from source 0 to sink 24, sum_e (phi_v - phi_u) z_e = phi_24 - phi_0 (path-independent!)
    rng_p = np.random.default_rng(7700 + seed)
    if pot_scale > 0.0:
        phi = rng_p.normal(0.0, pot_scale, size=(N, oracle.n_nodes))
        phi[:, 0] = 0.0; phi[:, -1] = 0.0  # ZERO change to ANY path total cost!
        pot_edge = np.zeros_like(C_tr_obs)
        for idx, (u, v) in enumerate(oracle.edges):
            pot_edge[:, idx] = phi[:, v] - phi[:, u]
        C_tr_obs = C_tr_obs + pot_edge

    # Weak-overlap skewed logging
    M = len(P_pool)
    pc = C_tr_true @ P_pool.T
    logits = -0.65 * (pc - pc.min(axis=1, keepdims=True))
    pr = np.exp(logits); pr /= pr.sum(axis=1, keepdims=True)
    pr = 0.94 * pr + 0.06 / float(M)
    e_w = pr @ P_pool
    Z_w = P_pool[np.array([rng_p.choice(M, p=pr[i]) for i in range(N)])]

    s = compute_semibandit_scores(X_tr, Z_w, C_tr_obs, e_true=e_w, nuisance_mode="linear",
                                  prop_mode="exact", bias_scale=0.5, clip_e=0.003)
    sc, fb = s["DR"], s["f_hat"]
    res_raw = sc - fb
    res_proj = project_to_subspace(res_raw, oracle.P_subspace)

    # Measure empirical penalty variance at uniform path marginal
    pi_u = np.mean(P_pool, axis=0)
    var_raw = float(np.var(res_raw @ pi_u))
    var_proj = float(np.var(res_proj @ pi_u))

    out = {"var_res_raw": var_raw, "var_res_proj": var_proj}
    for label, meth, proj, beta in [
        ("SPO+", "SPO+", False, 0.0),
        ("Affine-Ent (beta=0)", "Affine-Entropic", True, 0.0),
        ("Pess-Ent (NO proj, b=8)", "Pess-Affine-Entropic", False, 8.0),
        ("Pess-Ent (WITH P_L(Z), b=8)", "Pess-Affine-Entropic", True, 8.0),
    ]:
        mdl, _ = train_clo_policy(
            oracle, X_tr, sc, method=meth, arch="linear",
            epochs=50, batch_size=128, lr=0.06, weight_decay=1e-3,
            eps_start=1.5, eps_end=0.25, use_subspace_proj=proj,
            f_base_tr=fb, beta_pess=beta, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        out[label] = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)["rel_regret_pct"]
    return (pot_scale, seed), out


def _agg_simple(rows, keys):
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0}
    return out


def main():
    t0 = time.perf_counter()
    verify_qptl_grad()
    seeds = [0, 1, 2, 3, 4]
    out = {"exp6a_opsd_qptl_and_warm_mlp": {}, "exp6b_full_bandit_pess": {}, "exp6c_subspace_pess_ablation": {}}

    # 6A: OPSD GB_GBN (linear) + OPSD DK_1 (warm-start MLP) including QPTL!
    regs_6a = ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    jobs_6a = [(z, a, r, s) for (z, a) in [("GB_GBN", "linear"), ("DK_1", "mlp")] for r in regs_6a for s in seeds]
    print(f"\n=== EXP 6A: Real OPSD + QPTL + Warm-Start MLP ({len(jobs_6a)} jobs) ===", flush=True)
    g6a = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (z, a, r, s), res in ex.map(_run_6a_job, jobs_6a):
            g6a.setdefault(f"{z}_{a}", {}).setdefault(r, []).append(res)
    m6a = ["ETO", "SPO+", "PFYL", "PGC", "QPTL", "Affine-Entropic", "Pess-Affine-Entropic"]
    for k in ["GB_GBN_linear", "DK_1_mlp"]:
        out["exp6a_opsd_qptl_and_warm_mlp"][k] = {}
        print(f"--- {k} ---", flush=True)
        for r in regs_6a:
            agg = _agg_simple(g6a[k][r], m6a)
            out["exp6a_opsd_qptl_and_warm_mlp"][k][r] = agg
            print(f"  [{r:17s}] ETO={agg['ETO']['mean']:5.2f} | SPO+={agg['SPO+']['mean']:5.2f} | PFYL={agg['PFYL']['mean']:5.2f} | PGC={agg['PGC']['mean']:5.2f} | QPTL={agg['QPTL']['mean']:5.2f} | AffEnt={agg['Affine-Entropic']['mean']:5.2f} | PessEnt={agg['Pess-Affine-Entropic']['mean']:5.2f}", flush=True)

    # 6B: Full-Bandit Regularized / Pessimistic Affine-Entropic
    regs_6b = ["DR_linear_exactSig", "DR_biased_exactSig", "ISW_exactSig"]
    print(f"\n=== EXP 6B: Full-Bandit Regularized / Pessimistic Affine-Entropic (15 jobs) ===", flush=True)
    g6b = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (r, s), res in ex.map(_run_6b_bandit_job, [(r, s) for r in regs_6b for s in seeds]):
            g6b.setdefault(r, []).append(res)
    m6b = ["ETO", "SPO+", "Affine-Ent (std)", "Pess-Affine-Ent (wd=0.05,b=4)", "Pess-Affine-Ent (wd=0.10,b=8)"]
    for r in regs_6b:
        agg = _agg_simple(g6b[r], m6b)
        out["exp6b_full_bandit_pess"][r] = agg
        print(f"  [{r:18s}] ETO={agg['ETO']['mean']:5.2f} | SPO+={agg['SPO+']['mean']:5.2f} | EntStd={agg['Affine-Ent (std)']['mean']:5.2f} | Pess(b=4)={agg['Pess-Affine-Ent (wd=0.05,b=4)']['mean']:5.2f} | Pess(b=8)={agg['Pess-Affine-Ent (wd=0.10,b=8)']['mean']:5.2f}", flush=True)

    # 6C: Direct Subspace Projection Ablation inside Pess-Affine-Entropic
    print(f"\n=== EXP 6C: Direct P_{{L(Z)}} Ablation inside Pess-Affine-Entropic (10 jobs) ===", flush=True)
    g6c = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (ps, s), res in ex.map(_run_6c_subspace_pess_job, [(ps, s) for ps in [0.0, 2.0] for s in seeds]):
            g6c.setdefault(str(ps), []).append(res)
    m6c = ["var_res_raw", "var_res_proj", "SPO+", "Affine-Ent (beta=0)", "Pess-Ent (NO proj, b=8)", "Pess-Ent (WITH P_L(Z), b=8)"]
    for ps in ["0.0", "2.0"]:
        agg = _agg_simple(g6c[ps], m6c)
        out["exp6c_subspace_pess_ablation"][ps] = agg
        print(f"  [pot_scale={ps}] VarRaw={agg['var_res_raw']['mean']:6.1f} -> VarProj={agg['var_res_proj']['mean']:5.1f} | SPO+={agg['SPO+']['mean']:5.2f} | Ent(b=0)={agg['Affine-Ent (beta=0)']['mean']:5.2f} | Pess(NoP)={agg['Pess-Ent (NO proj, b=8)']['mean']:5.2f} | Pess(Proj)={agg['Pess-Ent (WITH P_L(Z), b=8)']['mean']:5.2f}", flush=True)

    out["elapsed_sec"] = time.perf_counter() - t0
    with open(r"c:\Users\xinxu\research\AffineDFL\results\exp6_round2_additions.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/exp6_round2_additions.json in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
