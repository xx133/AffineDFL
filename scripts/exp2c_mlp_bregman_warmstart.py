"""
Experiment 2C: Two-Stage Bregman-to-Affine Warm-Start Evaluation for Neural 2-Layer MLP Policies
(5x5 Shortest Path, N=4000, 5 seeds, Semi-Bandit).
Symmetrically compares Cold & Bregman-MSE Warm-Started baselines (SPO+, PFYL, PGC) vs
Cold & Bregman-MSE Warm-Started Affine-Entropic and Pess-Affine-Entropic!
Saves results/exp2c_mlp_bregman_warmstart.json.
"""
import os, sys, json, math, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from scripts.exp2_shortest_path_hu2024 import _make_sp_problem, _sample_sp_data
from affinedfl.scores import compute_semibandit_scores
from affinedfl.trainers import train_clo_policy, evaluate_clo_policy


def _run_job(args):
    torch.set_num_threads(1)
    regime, seed = args
    oracle, W_true, W_nl, P_pool = _make_sp_problem(42)
    N = 4000
    X_tr, C_tr_obs, C_tr_true, Z_log, e_star, probs = _sample_sp_data(W_true, W_nl, P_pool, N, 1000 + seed * 97 + N)
    X_te, _, C_te_true, _, _, _ = _sample_sp_data(W_true, W_nl, P_pool, 600, 9999 + seed)
    Z_opt_te = oracle.solve_batch(C_te_true)

    if regime == "oracle_full":
        sc, fb = C_tr_obs, C_tr_obs
    elif regime == "DR_linear_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.005)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_biased_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.5, clip_e=0.005)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_est_both":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=None, nuisance_mode="linear", prop_mode="estimated", clip_e=0.01)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "IPW_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr_obs, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.005)
        sc, fb = s["IPW"], np.zeros_like(s["f_hat"])
    else:
        raise ValueError(regime)

    configs = [
        ("ETO", "ETO", 0, 0.01, 5e-3, 0.0),
        ("SPO+ (warm)", "SPO+", 20, 0.005, 5e-3, 0.0),
        ("PFYL (warm)", "PFYL", 20, 0.005, 5e-3, 0.0),
        ("PGC (warm)", "PGC", 20, 0.005, 5e-3, 0.0),
        ("Affine-Entropic (cold)", "Affine-Entropic", 0, 0.01, 5e-3, 0.0),
        ("Affine-Entropic (warm)", "Affine-Entropic", 20, 0.005, 5e-3, 0.0),
        ("Pess-Affine-Entropic (warm)", "Pess-Affine-Entropic", 20, 0.005, 5e-3, 3.0),
    ]
    res = {}
    for label, meth, ws, lr, wd, beta in configs:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=meth, arch="mlp", hidden=32,
            epochs=45, batch_size=128, lr=lr, weight_decay=wd,
            eps_start=1.0, eps_end=0.25, h_pg=0.20, S_mc=8,
            use_subspace_proj=True, f_base_tr=fb,
            beta_pess=beta, warm_start_epochs=ws, seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        ev = evaluate_clo_policy(oracle, Ch_te, C_te_true, Z_opt_te)
        ev["elapsed_sec"] = info["elapsed_sec"]
        res[label] = ev
    return (regime, seed), res


def main():
    t0 = time.perf_counter()
    regimes = ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    seeds = [0, 1, 2, 3, 4]
    labels = ["ETO", "SPO+ (warm)", "PFYL (warm)", "PGC (warm)",
              "Affine-Entropic (cold)", "Affine-Entropic (warm)", "Pess-Affine-Entropic (warm)"]
    grp = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (reg, sd), res in ex.map(_run_job, [(r, s) for r in regimes for s in seeds]):
            grp.setdefault(reg, []).append(res)
    out = {"exp2c_mlp_bregman_warmstart": {}}
    print("=== EXP 2C: Neural 2-Layer MLP with Symmetric Bregman MSE Warm-Start (N=4000, 5 seeds) ===", flush=True)
    for reg in regimes:
        agg = {}
        for lb in labels:
            vals = np.array([d[lb]["rel_regret_pct"] for d in grp[reg]], dtype=float)
            agg[lb] = {
                "mean_regret_pct": float(np.mean(vals)),
                "se_regret_pct": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
            }
        out["exp2c_mlp_bregman_warmstart"][reg] = agg
        print(f"  [{reg:17s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+w={agg['SPO+ (warm)']['mean_regret_pct']:5.2f} | PFYLw={agg['PFYL (warm)']['mean_regret_pct']:5.2f} | PGCw={agg['PGC (warm)']['mean_regret_pct']:5.2f} | EntCold={agg['Affine-Entropic (cold)']['mean_regret_pct']:5.2f} | EntWarm={agg['Affine-Entropic (warm)']['mean_regret_pct']:5.2f} | PessWarm={agg['Pess-Affine-Entropic (warm)']['mean_regret_pct']:5.2f}", flush=True)
    out["elapsed_sec"] = time.perf_counter() - t0
    with open(r"c:\Users\xinxu\research\AffineDFL\results\exp2c_mlp_bregman_warmstart.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/exp2c_mlp_bregman_warmstart.json in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
