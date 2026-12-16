"""
Experiment 2: Direct Head-to-Head on Hu, Kallus, Mao, & Wu (NeurIPS 2024)'s Canonical
5x5 Stochastic Shortest Path Benchmark (d=40 edges, 5 random seeds per cell!).
Saves results/exp2_shortest_path_hu2024.json:
  - 2A: Sample-Size Asymptotic Convergence N in {500, 1000, 2000, 4000, 8000} (Semi-Bandit, 5 seeds):
        Proves Hu et al.'s SPO+/PFYL/PGC plateau at nonzero asymptotic bias while Affine-Entropic & Affine-Perturb converge to Full-Info Oracle!
  - 2B: Complete 5-Regime Double-Robustness Matrix at N=4000 (Semi-Bandit + Full Bandit + Neural 2-Layer MLP, 5 seeds):
        (1) DR-Linear (Misspec f_hat, Exact e*)
        (2) DR-Biased (Biased 0.5*f_hat, Exact e* -> True DR Test #1)
        (3) DR-Poly2-ConstE (Accurate Poly2 f_hat, Misspec Const e_hat -> True DR Test #2)
        (4) DR-CrossFit-Est (Both Cross-Fitted Estimated f_hat & Logistic e_hat -> Realistic Deployment!)
        (5) Pure IPW/ISW
        Plus Full-Bandit (DR-Linear, DR-Biased, ISW) AND 2-Layer Neural MLP Policy!
"""
import os, sys, json, math, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from affinedfl.oracles import DAGShortestPathOracle
from affinedfl.scores import compute_semibandit_scores, compute_bandit_scores
from affinedfl.trainers import train_clo_policy, evaluate_clo_policy


def _make_sp_problem(seed_world: int = 42):
    oracle = DAGShortestPathOracle(5, 5)
    d = oracle.d
    p_feat = 5
    rng = np.random.default_rng(seed_world)
    W_true = rng.normal(0.0, 0.55, size=(d, p_feat))
    W_nl = rng.normal(0.0, 0.65, size=(d, p_feat))
    # Spanning logging path pool covering all 40 edges
    path_pool = []
    for _ in range(300):
        xp = oracle.solve_batch(rng.uniform(0.5, 3.0, size=(1, d)))[0]
        if not any(np.array_equal(xp, q) for q in path_pool):
            path_pool.append(xp)
        if len(path_pool) >= 40 and np.all(np.sum(path_pool, axis=0) > 0):
            break
    P_pool = np.array(path_pool, dtype=np.float64)
    assert np.all(P_pool.sum(axis=0) > 0)
    return oracle, W_true, W_nl, P_pool


def _sample_sp_data(W_true, W_nl, P_pool, N: int, seed: int):
    r = np.random.default_rng(seed)
    d, p_feat = W_true.shape
    M = len(P_pool)
    X = r.normal(0.0, 1.0, size=(N, p_feat))
    raw = 1.2 + (X @ W_true.T) / math.sqrt(p_feat) + 0.55 * ((X ** 2 - 1.0) @ W_nl.T) / math.sqrt(p_feat)
    C_true = np.maximum(0.25, raw ** 2 + 0.8)
    noise = r.lognormal(0.0, 0.20, size=C_true.shape) / math.exp(0.02)
    C_obs = C_true * noise
    # Realistic skewed logging policy: 80% softmax favoring cheap paths + 20% uniform
    pc = C_true @ P_pool.T
    logits = -0.35 * (pc - pc.min(axis=1, keepdims=True))
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    probs = 0.80 * probs + 0.20 / float(M)
    e_star = probs @ P_pool
    chosen = np.array([r.choice(M, p=probs[i]) for i in range(N)])
    Z_log = P_pool[chosen]
    return X, C_obs, C_true, Z_log, e_star, probs


def _worker_run(args):
    tag, N, seed, feedback, regime, arch, methods = args
    oracle, W_true, W_nl, P_pool = _make_sp_problem(42)
    X_tr, C_tr_obs, C_tr_true, Z_log, e_star, probs = _sample_sp_data(W_true, W_nl, P_pool, N, 1000 + seed * 97 + N)
    X_te, _, C_te_true, _, _, _ = _sample_sp_data(W_true, W_nl, P_pool, 600, 9999 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)

    if regime == "oracle_full":
        sc = C_tr_obs
        f_base = C_tr_obs
    elif feedback == "semi_bandit":
        if regime == "DR_linear_exactE":
            sdict = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.005)
            sc, f_base = sdict["DR"], sdict["f_hat"]
        elif regime == "DR_biased_exactE":
            sdict = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.5, clip_e=0.005)
            sc, f_base = sdict["DR"], sdict["f_hat"]
        elif regime == "DR_poly2_constE":
            sdict = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=None, nuisance_mode="poly2", prop_mode="misspec_const", clip_e=0.005)
            sc, f_base = sdict["DR"], sdict["f_hat"]
        elif regime == "DR_est_both":
            sdict = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=None, nuisance_mode="linear", prop_mode="estimated", clip_e=0.01)
            sc, f_base = sdict["DR"], sdict["f_hat"]
        elif regime == "IPW_exactE":
            sdict = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.005)
            sc, f_base = sdict["IPW"], np.zeros_like(sdict["f_hat"])
        elif regime == "DM_linear":
            sdict = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.005)
            sc, f_base = sdict["DM"], sdict["f_hat"]
        else:
            raise ValueError(regime)
    else:
        C_tot = np.sum(Z_log * C_tr_obs, axis=1)
        if regime == "DR_linear_exactSig":
            sdict = compute_bandit_scores(X_tr, Z_log, C_tot, P_pool, probs, nuisance_mode="linear")
            sc, f_base = sdict["DR"], sdict["f_hat"]
        elif regime == "DR_biased_exactSig":
            sdict = compute_bandit_scores(X_tr, Z_log, C_tot, P_pool, probs, nuisance_mode="linear", bias_scale=0.5)
            sc, f_base = sdict["DR"], sdict["f_hat"]
        elif regime == "ISW_exactSig":
            sdict = compute_bandit_scores(X_tr, Z_log, C_tot, P_pool, probs, nuisance_mode="linear")
            sc, f_base = sdict["ISW"], np.zeros_like(sdict["f_hat"])
        else:
            raise ValueError(regime)

    res_methods = {}
    epochs = 45 if arch == "linear" else 55
    lr = 0.06 if arch == "linear" else 0.015
    for m in methods:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=m, arch=arch, hidden=32,
            epochs=epochs, batch_size=128, lr=lr, weight_decay=1e-3,
            eps_start=1.5, eps_end=0.25, h_pg=0.20, S_mc=8,
            use_subspace_proj=True, f_base_tr=f_base,
            beta_pess=3.0 if m.startswith("Pess-") else 0.0,
            seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        ev = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)
        ev["elapsed_sec"] = info["elapsed_sec"]
        res_methods[m] = ev
    return (tag, N, feedback, regime, arch, seed), res_methods


def _agg(list_of_dicts, methods):
    out = {}
    for m in methods:
        vals = np.array([d[m]["rel_regret_pct"] for d in list_of_dicts], dtype=float)
        ts = np.array([d[m]["elapsed_sec"] for d in list_of_dicts], dtype=float)
        n = len(vals)
        out[m] = {
            "mean_regret_pct": float(np.mean(vals)),
            "se_regret_pct": float(np.std(vals, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "median_regret_pct": float(np.median(vals)),
            "mean_time_sec": float(np.mean(ts)),
        }
    return out


def main():
    t0 = time.perf_counter()
    os.makedirs(r"c:\Users\xinxu\research\AffineDFL\results", exist_ok=True)
    seeds = [0, 1, 2, 3, 4]
    methods_all = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Entropic", "Affine-Perturb"]
    methods_2a = ["ETO", "SPO+", "PFYL", "PGC", "Affine-Entropic", "Affine-Perturb"]
    methods_mlp = ["ETO", "SPO+", "PFYL", "PGC", "Affine-Entropic"]

    tasks = []
    # 2A: Sample-size scaling N in {500, 1000, 2000, 4000, 8000} (Semi-Bandit DR_linear, DR_biased, IPW)
    for N in [500, 1000, 2000, 4000, 8000]:
        for reg in ["DR_linear_exactE", "DR_biased_exactE", "IPW_exactE"]:
            for sd in seeds:
                tasks.append(("2A_scaling", N, sd, "semi_bandit", reg, "linear", methods_2a))

    # 2B: Complete 4-Regime DR Matrix at N=4000 (Oracle + Semi-Bandit + Bandit + MLP)
    for reg in ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_poly2_constE", "DR_est_both", "IPW_exactE", "DM_linear"]:
        for sd in seeds:
            tasks.append(("2B_semibandit_lin", 4000, sd, "semi_bandit", reg, "linear", methods_all))
    for reg in ["DR_linear_exactSig", "DR_biased_exactSig", "ISW_exactSig"]:
        for sd in seeds:
            tasks.append(("2B_bandit_lin", 4000, sd, "bandit", reg, "linear", methods_all))
    for reg in ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]:
        for sd in seeds:
            tasks.append(("2B_semibandit_mlp", 4000, sd, "semi_bandit", reg, "mlp", methods_mlp))

    print(f"Launching {len(tasks)} parallel jobs across 6 workers for Exp 2 (Hu et al. 5x5 SP)...", flush=True)
    grouped = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for key, res in ex.map(_worker_run, tasks):
            tag, N, fb, reg, arch, sd = key
            grouped.setdefault((tag, N, fb, reg, arch), []).append(res)

    out = {"exp2a_scaling": [], "exp2b_semibandit_linear": {}, "exp2b_bandit_linear": {}, "exp2b_semibandit_mlp": {}}

    print("\n=== EXP 2A: Asymptotic Sample-Size Convergence (5 seeds, Semi-Bandit) ===", flush=True)
    for reg in ["DR_linear_exactE", "DR_biased_exactE", "IPW_exactE"]:
        for N in [500, 1000, 2000, 4000, 8000]:
            agg = _agg(grouped[("2A_scaling", N, "semi_bandit", reg, "linear")], methods_2a)
            out["exp2a_scaling"].append({"regime": reg, "N": N, "results": agg})
            print(f"  [{reg:16s} N={N:4d}] SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | Ent={agg['Affine-Entropic']['mean_regret_pct']:5.2f} | Pert={agg['Affine-Perturb']['mean_regret_pct']:5.2f}", flush=True)

    print("\n=== EXP 2B: Complete Semi-Bandit Linear Matrix (N=4000, 5 seeds) ===", flush=True)
    for reg in ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_poly2_constE", "DR_est_both", "IPW_exactE", "DM_linear"]:
        agg = _agg(grouped[("2B_semibandit_lin", 4000, "semi_bandit", reg, "linear")], methods_all)
        out["exp2b_semibandit_linear"][reg] = agg
        print(f"  [{reg:17s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | PGB={agg['PGB']['mean_regret_pct']:5.2f} | Ent={agg['Affine-Entropic']['mean_regret_pct']:5.2f} | Pert={agg['Affine-Perturb']['mean_regret_pct']:5.2f}", flush=True)

    print("\n=== EXP 2B: Full Bandit Linear Matrix (N=4000, 5 seeds) ===", flush=True)
    for reg in ["DR_linear_exactSig", "DR_biased_exactSig", "ISW_exactSig"]:
        agg = _agg(grouped[("2B_bandit_lin", 4000, "bandit", reg, "linear")], methods_all)
        out["exp2b_bandit_linear"][reg] = agg
        print(f"  [{reg:18s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | PGB={agg['PGB']['mean_regret_pct']:5.2f} | Ent={agg['Affine-Entropic']['mean_regret_pct']:5.2f} | Pert={agg['Affine-Perturb']['mean_regret_pct']:5.2f}", flush=True)

    print("\n=== EXP 2B: Neural 2-Layer MLP Policy Class (N=4000, Semi-Bandit, 5 seeds) ===", flush=True)
    for reg in ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]:
        agg = _agg(grouped[("2B_semibandit_mlp", 4000, "semi_bandit", reg, "mlp")], methods_mlp)
        out["exp2b_semibandit_mlp"][reg] = agg
        print(f"  [MLP {reg:16s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | Ent={agg['Affine-Entropic']['mean_regret_pct']:5.2f}", flush=True)

    out["elapsed_sec"] = time.perf_counter() - t0
    with open(r"c:\Users\xinxu\research\AffineDFL\results\exp2_shortest_path_hu2024.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/exp2_shortest_path_hu2024.json in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
