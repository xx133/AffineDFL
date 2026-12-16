"""
Experiment 3: Generalizing Beyond Shortest Path — Black-Box 0-1 Knapsack (Affine-Perturb)
& Bipartite Matching on the Birkhoff Polytope (Affine-Sinkhorn / Entropic), 5 seeds each!
Saves results/exp3_combinatorial_knapsack_matching.json.
"""
import os, sys, json, math, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from affinedfl.oracles import KnapsackOracle, BipartiteMatchingOracle
from affinedfl.scores import compute_semibandit_scores
from affinedfl.trainers import train_clo_policy, evaluate_clo_policy


def _run_knapsack_seed(args):
    torch.set_num_threads(1)
    regime, seed = args
    rng_w = np.random.default_rng(77)
    d = 20; p_feat = 5
    weights = rng_w.integers(3, 9, size=d)
    oracle = KnapsackOracle(weights, capacity=24)
    W_lin = rng_w.normal(0.0, 0.7, size=(d, p_feat))
    W_nl = rng_w.normal(0.0, 0.8, size=(d, p_feat))

    def sample(N, sd):
        r = np.random.default_rng(sd)
        X = r.normal(0.0, 1.0, size=(N, p_feat))
        # Nonlinear positive values -> min cost = -value!
        raw = 2.0 + (X @ W_lin.T) / math.sqrt(p_feat) + 0.6 * ((X ** 2 - 1.0) @ W_nl.T) / math.sqrt(p_feat)
        V_true = np.maximum(0.3, raw ** 2 + 1.0)
        noise = r.lognormal(0.0, 0.20, size=V_true.shape) / math.exp(0.02)
        V_obs = V_true * noise
        return X, -V_obs, -V_true

    # Pool of 40 feasible knapsacks covering all 20 items
    pool = []
    for _ in range(200):
        z = oracle.solve_batch(-rng_w.uniform(1.0, 10.0, size=(1, d)))[0]
        if not any(np.array_equal(z, q) for q in pool):
            pool.append(z)
        if len(pool) >= 40 and np.all(np.sum(pool, axis=0) > 0):
            break
    P_pool = np.array(pool); M = len(P_pool)

    N = 2500
    X_tr, C_tr_obs, C_tr_true = sample(N, 2000 + seed * 53)
    X_te, _, C_te_true = sample(500, 8888 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)

    pc = C_tr_true @ P_pool.T
    logits = -0.18 * (pc - pc.min(axis=1, keepdims=True))
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    probs = 0.80 * probs + 0.20 / float(M)
    e_star = probs @ P_pool
    r = np.random.default_rng(3000 + seed)
    Z_log = P_pool[np.array([r.choice(M, p=probs[i]) for i in range(N)])]

    if regime == "oracle_full":
        sc, fb = C_tr_obs, C_tr_obs
    elif regime == "DR_linear_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.01)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_biased_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.4, clip_e=0.01)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_est_both":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=None, nuisance_mode="linear", prop_mode="estimated", clip_e=0.02)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "IPW_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.01)
        sc, fb = s["IPW"], np.zeros_like(s["f_hat"])
    else:
        raise ValueError(regime)

    methods = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Perturb"]
    res = {}
    for m in methods:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=m, arch="linear",
            epochs=40, batch_size=128, lr=0.08, weight_decay=1e-3,
            eps_start=2.5, eps_end=0.6, h_pg=0.20, S_mc=10,
            use_subspace_proj=False, f_base_tr=fb, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        ev = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)
        ev["elapsed_sec"] = info["elapsed_sec"]
        res[m] = ev
    return ("knapsack", regime, seed), res


def _run_matching_seed(args):
    torch.set_num_threads(1)
    regime, seed = args
    rng_w = np.random.default_rng(88)
    m_dim = 5
    oracle = BipartiteMatchingOracle(m_dim, sinkhorn_iters=25)
    d = oracle.d; p_feat = 5
    W_lin = rng_w.normal(0.0, 0.55, size=(d, p_feat))
    W_nl = rng_w.normal(0.0, 0.65, size=(d, p_feat))

    def sample(N, sd):
        r = np.random.default_rng(sd)
        X = r.normal(0.0, 1.0, size=(N, p_feat))
        raw = 1.2 + (X @ W_lin.T) / math.sqrt(p_feat) + 0.55 * ((X ** 2 - 1.0) @ W_nl.T) / math.sqrt(p_feat)
        C_true = np.maximum(0.2, raw ** 2 + 0.8)
        noise = r.lognormal(0.0, 0.20, size=C_true.shape) / math.exp(0.02)
        return X, C_true * noise, C_true

    pool = []
    for _ in range(250):
        z = oracle.solve_batch(rng_w.uniform(0.5, 4.0, size=(1, d)))[0]
        if not any(np.array_equal(z, q) for q in pool):
            pool.append(z)
        if len(pool) >= 45 and np.all(np.sum(pool, axis=0) > 0):
            break
    P_pool = np.array(pool); M = len(P_pool)

    N = 2500
    X_tr, C_tr_obs, C_tr_true = sample(N, 4000 + seed * 59)
    X_te, _, C_te_true = sample(500, 7777 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)

    pc = C_tr_true @ P_pool.T
    logits = -0.35 * (pc - pc.min(axis=1, keepdims=True))
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    probs = 0.80 * probs + 0.20 / float(M)
    e_star = probs @ P_pool
    r = np.random.default_rng(5000 + seed)
    Z_log = P_pool[np.array([r.choice(M, p=probs[i]) for i in range(N)])]

    if regime == "oracle_full":
        sc, fb = C_tr_obs, C_tr_obs
    elif regime == "DR_linear_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.01)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_biased_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.4, clip_e=0.01)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_est_both":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=None, nuisance_mode="linear", prop_mode="estimated", clip_e=0.02)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "IPW_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.01)
        sc, fb = s["IPW"], np.zeros_like(s["f_hat"])
    else:
        raise ValueError(regime)

    methods = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Entropic", "Affine-Perturb"]
    res = {}
    for m in methods:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=m, arch="linear",
            epochs=45, batch_size=128, lr=0.06, weight_decay=1e-3,
            eps_start=1.5, eps_end=0.25, h_pg=0.20, S_mc=8,
            use_subspace_proj=True, f_base_tr=fb, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        ev = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)
        ev["elapsed_sec"] = info["elapsed_sec"]
        res[m] = ev
    return ("matching", regime, seed), res


def _agg(list_of_dicts, methods):
    out = {}
    for m in methods:
        vals = np.array([d[m]["rel_regret_pct"] for d in list_of_dicts], dtype=float)
        n = len(vals)
        out[m] = {
            "mean_regret_pct": float(np.mean(vals)),
            "se_regret_pct": float(np.std(vals, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "median_regret_pct": float(np.median(vals)),
        }
    return out


def main():
    t0 = time.perf_counter()
    os.makedirs(r"c:\Users\xinxu\research\AffineDFL\results", exist_ok=True)
    regimes = ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    seeds = [0, 1, 2, 3, 4]
    out = {"knapsack_01": {}, "bipartite_matching_5x5": {}}

    print("=== EXP 3A: Black-Box 0-1 Knapsack (d=20, C=24, 5 seeds) ===", flush=True)
    gk = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (tag, reg, sd), res in ex.map(_run_knapsack_seed, [(r, s) for r in regimes for s in seeds]):
            gk.setdefault(reg, []).append(res)
    m_kp = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Perturb"]
    for reg in regimes:
        agg = _agg(gk[reg], m_kp)
        out["knapsack_01"][reg] = agg
        print(f"  [KP {reg:17s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | Pert(OURS)={agg['Affine-Perturb']['mean_regret_pct']:5.2f}", flush=True)

    print("\n=== EXP 3B: 5x5 Bipartite Matching on Birkhoff Polytope (d=25, Sinkhorn, 5 seeds) ===", flush=True)
    gm = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (tag, reg, sd), res in ex.map(_run_matching_seed, [(r, s) for r in regimes for s in seeds]):
            gm.setdefault(reg, []).append(res)
    m_bm = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Entropic", "Affine-Perturb"]
    for reg in regimes:
        agg = _agg(gm[reg], m_bm)
        out["bipartite_matching_5x5"][reg] = agg
        print(f"  [BM {reg:17s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | Sinkhorn(OURS)={agg['Affine-Entropic']['mean_regret_pct']:5.2f} | Pert={agg['Affine-Perturb']['mean_regret_pct']:5.2f}", flush=True)

    out["elapsed_sec"] = time.perf_counter() - t0
    with open(r"c:\Users\xinxu\research\AffineDFL\results\exp3_combinatorial_knapsack_matching.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/exp3_combinatorial_knapsack_matching.json in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
