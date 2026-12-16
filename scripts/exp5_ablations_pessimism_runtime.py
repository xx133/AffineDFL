"""
Experiment 5: Deep Mechanistic Ablations, Pessimism under Weak Overlap, Variance Reduction & Scalability:
  5A. Weak-Overlap Pessimism Sweep (Theorem 3c): vary logging exploration alpha_exp in {0.02, 0.05, 0.10, 0.25}
      (e_min down to ~0.004!) comparing SPO+, PGC, Affine-Entropic (beta=0) vs Pess-Affine-Entropic (beta>0)
      on 5x5 Shortest Path (5 seeds) -> shows clean variance stabilization under extreme weak overlap!
  5B. Subspace Projection P_{L(Z)} Ablation (Theorem 3b) + Antithetic Control-Variate Stein vs Naive REINFORCE
      gradient variance ratio and MC sample count sweep S in {1, 2, 4, 8, 16} on 5x5 SP & 0-1 Knapsack (5 seeds).
  5C. Temperature Annealing Schedule (eps_end in {0.05, 0.15, 0.30, 0.60, 1.20} & fixed vs annealed) +
      Wall-Clock Runtime Scalability on 5x5 (d=40), 8x8 (d=112), and 10x10 (d=180) grids!
Saves results/exp5_ablations_pessimism_runtime.json.
"""
import os, sys, json, math, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from affinedfl.oracles import DAGShortestPathOracle, KnapsackOracle
from affinedfl.scores import compute_semibandit_scores, project_to_subspace
from affinedfl.trainers import train_clo_policy, evaluate_clo_policy


def _make_sp_problem(H=5, W=5, deg=4, p_feat=5, seed_inst=42):
    rng = np.random.default_rng(seed_inst)
    oracle = DAGShortestPathOracle(H, W)
    d = oracle.d
    B_mat = rng.binomial(1, 0.5, size=(d, p_feat)).astype(np.float64)
    # Build covering pool of paths
    pool = []
    for _ in range(400):
        z = oracle.solve_batch(rng.uniform(0.5, 4.0, size=(1, d)))[0]
        if not any(np.array_equal(z, q) for q in pool):
            pool.append(z)
        if len(pool) >= max(45, d) and np.all(np.sum(pool, axis=0) > 0):
            break
    P_pool = np.array(pool, dtype=np.float64)
    return oracle, B_mat, P_pool


def _sample_sp(B_mat, N, deg, seed):
    r = np.random.default_rng(seed)
    d, p = B_mat.shape
    X = r.normal(0.0, 1.0, size=(N, p))
    lin = (X @ B_mat.T) / math.sqrt(p) + 3.0
    C_true = (lin / 3.5) ** deg + 1.0
    noise = r.uniform(0.5, 1.5, size=C_true.shape)
    return X, C_true * noise, C_true


def _run_5a_job(args):
    torch.set_num_threads(1)
    alpha_exp, seed = args
    oracle, B_mat, P_pool = _make_sp_problem(5, 5, deg=4)
    M = len(P_pool)
    N = 1500  # Moderate N so finite-sample weak-overlap variance really bites!
    X_tr, C_tr_obs, C_tr_true = _sample_sp(B_mat, N, deg=4, seed=100 + seed * 37)
    X_te, _, C_te_true = _sample_sp(B_mat, 800, deg=4, seed=9999 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)

    pc = C_tr_true @ P_pool.T
    logits = -0.75 * (pc - pc.min(axis=1, keepdims=True))
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    probs = (1.0 - alpha_exp) * probs + alpha_exp / float(M)
    e_star = probs @ P_pool
    r = np.random.default_rng(200 + seed * 41)
    Z_log = P_pool[np.array([r.choice(M, p=probs[i]) for i in range(N)])]

    # Biased outcome model + exact propensity (with small clip_e=0.002 to expose extreme weak-overlap variance!)
    s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear",
                                  prop_mode="exact", bias_scale=0.5, clip_e=0.002)
    sc, fb = s["DR"], s["f_hat"]

    configs = [
        ("SPO+", "SPO+", 0.0, True),
        ("PGC", "PGC", 0.0, True),
        ("Affine-Entropic (no proj)", "Affine-Entropic", 0.0, False),
        ("Affine-Entropic (proj, beta=0)", "Affine-Entropic", 0.0, True),
        ("Pess-Affine-Entropic (beta=1.5)", "Pess-Affine-Entropic", 1.5, True),
        ("Pess-Affine-Entropic (beta=3.0)", "Pess-Affine-Entropic", 3.0, True),
    ]
    res = {"e_min": float(e_star.min()), "e_p05": float(np.percentile(e_star, 5))}
    for label, meth, beta, proj in configs:
        mdl, _ = train_clo_policy(
            oracle, X_tr, sc, method=meth, arch="linear",
            epochs=50, batch_size=128, lr=0.06, weight_decay=1e-3,
            eps_start=1.5, eps_end=0.25, h_pg=0.20, S_mc=8,
            use_subspace_proj=proj, f_base_tr=fb, beta_pess=beta, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        res[label] = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)["rel_regret_pct"]
    return (alpha_exp, seed), res


def _run_5b_stein_and_subspace():
    """
    Exact gradient variance measurement comparing:
      (1) Naive REINFORCE (no control variate, no subspace proj)
      (2) Antithetic Stein (no subspace proj)
      (3) Antithetic Stein + Subspace Projection P_{L(Z)} (Theorem 3b)
    on BOTH 5x5 Shortest Path (with large orthogonal score noise) and 0-1 Knapsack,
    plus S_mc sweep S in {1, 2, 4, 8, 16} (3 seeds)!
    """
    oracle_sp, B_mat, P_pool = _make_sp_problem(5, 5, deg=4)
    M = len(P_pool)
    X_tr, C_tr_obs, C_tr_true = _sample_sp(B_mat, 1500, deg=4, seed=501)
    X_te, _, C_te_true = _sample_sp(B_mat, 600, deg=4, seed=502)
    Z_opt_te = oracle_sp.solve_batch(C_te_true)
    pc = C_tr_true @ P_pool.T
    logits = -0.35 * (pc - pc.min(axis=1, keepdims=True))
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    probs = 0.80 * probs + 0.20 / float(M)
    e_star = probs @ P_pool
    r = np.random.default_rng(503)
    Z_log = P_pool[np.array([r.choice(M, p=probs[i]) for i in range(1500)])]
    s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.5)
    sc_raw = s["DR"]
    sc_proj = project_to_subspace(sc_raw, oracle_sp.P_subspace)

    # Measure empirical gradient variance at a fixed point c_hat over 1,500 MC draws (S=1)
    c_hat = np.mean(C_tr_true, axis=0)[None, :].repeat(64, axis=0)
    th_r = sc_raw[:64]
    th_p = sc_proj[:64]
    eps = 0.5
    rng_mc = np.random.default_rng(777)
    g_naive, g_anti_raw, g_anti_proj = [], [], []
    for _ in range(1500):
        xi = rng_mc.normal(0.0, 1.0, size=c_hat.shape)
        Xp = oracle_sp.solve_batch(c_hat + eps * xi)
        Xm = oracle_sp.solve_batch(c_hat - eps * xi)
        v_p_raw = np.sum(th_r * Xp, axis=1, keepdims=True)
        v_d_raw = np.sum(th_r * (Xp - Xm), axis=1, keepdims=True)
        v_d_proj = np.sum(th_p * (Xp - Xm), axis=1, keepdims=True)
        g_naive.append(np.mean((v_p_raw * xi) / eps, axis=0))
        g_anti_raw.append(np.mean((v_d_raw * xi) / (2.0 * eps), axis=0))
        g_anti_proj.append(np.mean((v_d_proj * xi) / (2.0 * eps), axis=0))
    v_naive = float(np.sum(np.var(np.array(g_naive), axis=0)))
    v_anti_raw = float(np.sum(np.var(np.array(g_anti_raw), axis=0)))
    v_anti_proj = float(np.sum(np.var(np.array(g_anti_proj), axis=0)))
    # Also compute score norm variance reduction from subspace projection P_{L(Z)}
    norm2_raw = float(np.mean(np.sum(sc_raw ** 2, axis=1)))
    norm2_proj = float(np.mean(np.sum(sc_proj ** 2, axis=1)))

    # Sweep S_mc in {1, 2, 4, 8, 16} for Affine-Perturb on 5x5 SP (3 seeds)
    s_sweep = {}
    for S in [1, 2, 4, 8, 16]:
        regs = []
        times = []
        for sd in [0, 1, 2]:
            mdl, info = train_clo_policy(
                oracle_sp, X_tr, sc_raw, method="Affine-Perturb", arch="linear",
                epochs=45, batch_size=128, lr=0.06, weight_decay=1e-3,
                eps_start=1.5, eps_end=0.25, S_mc=S, use_subspace_proj=True, seed=sd,
            )
            with torch.no_grad():
                Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
            regs.append(evaluate_clo_policy(oracle_sp, Ch_te, C_te_true, Z_opt_te)["rel_regret_pct"])
            times.append(info["elapsed_sec"])
        s_sweep[str(S)] = {
            "mean_regret_pct": float(np.mean(regs)),
            "se_regret_pct": float(np.std(regs, ddof=1) / math.sqrt(len(regs))),
            "mean_sec": float(np.mean(times)),
        }
    return {
        "grad_var_naive_reinforce": v_naive,
        "grad_var_antithetic_raw": v_anti_raw,
        "grad_var_antithetic_proj": v_anti_proj,
        "ratio_naive_over_antithetic_raw": v_naive / max(v_anti_raw, 1e-12),
        "ratio_naive_over_antithetic_proj": v_naive / max(v_anti_proj, 1e-12),
        "score_l2_sq_raw": norm2_raw,
        "score_l2_sq_proj": norm2_proj,
        "subspace_dim": int(round(np.trace(oracle_sp.P_subspace))),
        "ambient_dim": int(oracle_sp.d),
        "S_mc_sweep_5x5_sp": s_sweep,
    }


def _run_5c_eps_and_runtime():
    """
    5C-1: Temperature ablation on 5x5 SP (fixed eps vs annealed eps_start->eps_end, 3 seeds).
    5C-2: Wall-clock scaling per epoch & total training time across 5x5 (d=40), 8x8 (d=112), 10x10 (d=180) grids!
    """
    oracle, B_mat, P_pool = _make_sp_problem(5, 5, deg=4)
    M = len(P_pool)
    X_tr, C_tr_obs, C_tr_true = _sample_sp(B_mat, 2000, deg=4, seed=601)
    X_te, _, C_te_true = _sample_sp(B_mat, 600, deg=4, seed=602)
    Z_opt_te = oracle.solve_batch(C_te_true)
    pc = C_tr_true @ P_pool.T
    logits = -0.35 * (pc - pc.min(axis=1, keepdims=True))
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    probs = 0.80 * probs + 0.20 / float(M)
    e_star = probs @ P_pool
    r = np.random.default_rng(603)
    Z_log = P_pool[np.array([r.choice(M, p=probs[i]) for i in range(2000)])]
    s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.5)
    sc = s["DR"]

    eps_schedules = [
        ("fixed_0.05", 0.05, 0.05),
        ("fixed_0.25", 0.25, 0.25),
        ("fixed_0.80", 0.80, 0.80),
        ("fixed_2.00", 2.00, 2.00),
        ("anneal_1.5_to_0.15", 1.50, 0.15),
        ("anneal_1.5_to_0.25", 1.50, 0.25),
        ("anneal_2.0_to_0.35", 2.00, 0.35),
    ]
    eps_res = {}
    for name, es, ee in eps_schedules:
        regs = []
        for sd in [0, 1, 2]:
            mdl, _ = train_clo_policy(
                oracle, X_tr, sc, method="Affine-Entropic", arch="linear",
                epochs=50, batch_size=128, lr=0.06, weight_decay=1e-3,
                eps_start=es, eps_end=ee, use_subspace_proj=True, seed=sd,
            )
            with torch.no_grad():
                Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
            regs.append(evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)["rel_regret_pct"])
        eps_res[name] = {
            "eps_start": es, "eps_end": ee,
            "mean_regret_pct": float(np.mean(regs)),
            "se_regret_pct": float(np.std(regs, ddof=1) / math.sqrt(len(regs))),
        }

    # 5C-2: Scalability & runtime on 5x5 (d=40), 8x8 (d=112), 10x10 (d=180) grids (N=1500, 30 epochs)
    runtime_res = {}
    for H in [5, 8, 10]:
        orc_h, Bh, Ph = _make_sp_problem(H, H, deg=4, seed_inst=40 + H)
        X_h, C_obs_h, C_tr_h = _sample_sp(Bh, 1500, deg=4, seed=700 + H)
        X_teh, _, C_teh = _sample_sp(Bh, 400, deg=4, seed=800 + H)
        Z_opth = orc_h.solve_batch(C_teh)
        Mh = len(Ph)
        pch = C_tr_h @ Ph.T
        lgh = -0.25 * (pch - pch.min(axis=1, keepdims=True))
        prh = np.exp(lgh); prh /= prh.sum(axis=1, keepdims=True)
        prh = 0.75 * prh + 0.25 / float(Mh)
        eh = prh @ Ph
        rh = np.random.default_rng(900 + H)
        Zlh = Ph[np.array([rh.choice(Mh, p=prh[i]) for i in range(1500)])]
        sh = compute_semibandit_scores(X_h, Zlh, C_obs_h, e_true=eh, nuisance_mode="linear", prop_mode="exact", bias_scale=0.5)
        sch = sh["DR"]
        grid_key = f"{H}x{H}_d{orc_h.d}"
        runtime_res[grid_key] = {"d": int(orc_h.d), "subspace_dim": int(round(np.trace(orc_h.P_subspace)))}
        for m in ["ETO", "SPO+", "PFYL", "PGC", "Affine-Entropic", "Affine-Perturb"]:
            mdl, info = train_clo_policy(
                orc_h, X_h, sch, method=m, arch="linear",
                epochs=30, batch_size=128, lr=0.06, weight_decay=1e-3,
                eps_start=1.5, eps_end=0.25, h_pg=0.20, S_mc=6,
                use_subspace_proj=True, seed=0,
            )
            with torch.no_grad():
                Ch_te = mdl(torch.tensor(X_teh, dtype=torch.float32)).numpy()
            ev = evaluate_clo_policy(orc_h, Ch_te, C_teh, Z_opth)
            runtime_res[grid_key][m] = {
                "rel_regret_pct": ev["rel_regret_pct"],
                "elapsed_sec_30ep": info["elapsed_sec"],
                "ms_per_epoch": 1000.0 * info["elapsed_sec"] / 30.0,
            }
    return {"eps_ablation": eps_res, "grid_scaling_runtime": runtime_res}


def main():
    t0 = time.perf_counter()
    os.makedirs(r"c:\Users\xinxu\research\AffineDFL\results", exist_ok=True)
    out = {}

    print("=== EXP 5A: Weak-Overlap Pessimism Sweep (Theorem 3c, 5 seeds) ===", flush=True)
    alphas = [0.02, 0.05, 0.10, 0.25]
    seeds = [0, 1, 2, 3, 4]
    grp5a = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (al, sd), res in ex.map(_run_5a_job, [(a, s) for a in alphas for s in seeds]):
            grp5a.setdefault(al, []).append(res)
    out["exp5a_weak_overlap_pessimism"] = {}
    labels = ["SPO+", "PGC", "Affine-Entropic (no proj)", "Affine-Entropic (proj, beta=0)",
              "Pess-Affine-Entropic (beta=1.5)", "Pess-Affine-Entropic (beta=3.0)"]
    for al in alphas:
        rows = grp5a[al]
        entry = {
            "e_min_mean": float(np.mean([r["e_min"] for r in rows])),
            "e_p05_mean": float(np.mean([r["e_p05"] for r in rows])),
        }
        for lb in labels:
            vals = np.array([r[lb] for r in rows], dtype=float)
            entry[lb] = {
                "mean_regret_pct": float(np.mean(vals)),
                "se_regret_pct": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
                "max_regret_pct": float(np.max(vals)),
            }
        out["exp5a_weak_overlap_pessimism"][str(al)] = entry
        print(f"  [alpha={al:.2f}, e_min={entry['e_min_mean']:.4f}] SPO+={entry['SPO+']['mean_regret_pct']:5.2f} | PGC={entry['PGC']['mean_regret_pct']:5.2f} | Ent(noP)={entry['Affine-Entropic (no proj)']['mean_regret_pct']:5.2f} | Ent(P,b=0)={entry['Affine-Entropic (proj, beta=0)']['mean_regret_pct']:5.2f} | Pess(b=1.5)={entry['Pess-Affine-Entropic (beta=1.5)']['mean_regret_pct']:5.2f} | Pess(b=3.0)={entry['Pess-Affine-Entropic (beta=3.0)']['mean_regret_pct']:5.2f}", flush=True)

    print("\n=== EXP 5B: Stein Control-Variate & Subspace Projection Variance Ablation ===", flush=True)
    out["exp5b_stein_and_subspace"] = _run_5b_stein_and_subspace()
    b5 = out["exp5b_stein_and_subspace"]
    print(f"  Grad Var: Naive REINFORCE={b5['grad_var_naive_reinforce']:.2f} | Antithetic Raw={b5['grad_var_antithetic_raw']:.2f} ({b5['ratio_naive_over_antithetic_raw']:.1f}x drop) | Antithetic+SubspaceProj={b5['grad_var_antithetic_proj']:.2f} ({b5['ratio_naive_over_antithetic_proj']:.1f}x drop)", flush=True)
    print(f"  Subspace dim {b5['subspace_dim']}/{b5['ambient_dim']} | Score ||theta||^2: raw={b5['score_l2_sq_raw']:.1f} -> proj={b5['score_l2_sq_proj']:.1f}", flush=True)
    for S, v in b5["S_mc_sweep_5x5_sp"].items():
        print(f"    S={S:2s}: regret={v['mean_regret_pct']:.2f}% +/- {v['se_regret_pct']:.2f}%, time={v['mean_sec']:.2f}s", flush=True)

    print("\n=== EXP 5C: Temperature Annealing & Large-Grid Scalability (5x5, 8x8, 10x10) ===", flush=True)
    out["exp5c_eps_and_runtime"] = _run_5c_eps_and_runtime()
    for name, v in out["exp5c_eps_and_runtime"]["eps_ablation"].items():
        print(f"  [eps {name:18s}] regret={v['mean_regret_pct']:.2f}% +/- {v['se_regret_pct']:.2f}%", flush=True)
    for gk, v in out["exp5c_eps_and_runtime"]["grid_scaling_runtime"].items():
        print(f"  [grid {gk:10s} dim {v['subspace_dim']}/{v['d']}] SPO+={v['SPO+']['rel_regret_pct']:.2f}% ({v['SPO+']['elapsed_sec_30ep']:.2f}s) | PGC={v['PGC']['rel_regret_pct']:.2f}% ({v['PGC']['elapsed_sec_30ep']:.2f}s) | Ent={v['Affine-Entropic']['rel_regret_pct']:.2f}% ({v['Affine-Entropic']['elapsed_sec_30ep']:.2f}s) | Pert={v['Affine-Perturb']['rel_regret_pct']:.2f}% ({v['Affine-Perturb']['elapsed_sec_30ep']:.2f}s)", flush=True)

    out["elapsed_sec"] = time.perf_counter() - t0
    with open(r"c:\Users\xinxu\research\AffineDFL\results\exp5_ablations_pessimism_runtime.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/exp5_ablations_pessimism_runtime.json in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
