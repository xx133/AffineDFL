"""
Experiment 4: Real-World Public Benchmarks (100% Real Data, Strictly Unconfounded Contextual Logging, 5 Seeds):
  4A. European OPSD / ENTSO-E 24-Hour Energy-Aware Scheduling (DK_1 & GB_GBN, 2016-2018 train -> 2019 test, K=8/24)
      Exact Subset-K Entropic DP (EnergyShiftSchedulingOracle(T=24, K=8)), Linear + Neural MLP policies.
  4B. US 11-ETF Signed-Return Top-3 Portfolio Selection (2016-2022 train -> 2023-2025 test, K=3/11)
      Tests SIGNED costs c_t in R^11 (both positive & negative) validating Theorem 2 on real financial data!
Saves results/exp4_real_world_energy_and_etf.json.
"""
import os, sys, json, math, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from sklearn.linear_model import Ridge

from affinedfl.oracles import EnergyShiftSchedulingOracle
from affinedfl.datasets import load_opsd_energy_scheduling, load_etf_portfolio
from affinedfl.scores import compute_semibandit_scores
from affinedfl.trainers import train_clo_policy, evaluate_clo_policy


def _build_unconfounded_logging(X_tr: np.ndarray, C_tr: np.ndarray, oracle: EnergyShiftSchedulingOracle,
                                n_pool: int, tau_log: float, alpha_exp: float, seed: int):
    """
    Build a 100% STRICTLY UNCONFOUNDED contextual logging policy pi_log(z | X_t):
    First fit a frozen legacy contextual forecast c_leg(X_t) strictly as a function of observable X_t
    (using cross-fitted Ridge on X_tr so it NEVER peeks at day-t realized noise!), then form a skewed
    contextual softmax over a covering pool of K-subsets. Because pi_log depends ONLY on X_t,
    Z_t perp C_t | X_t holds with zero confounding!
    """
    N, d = C_tr.shape
    rng_pool = np.random.default_rng(1000 + d)
    # Construct a realistic covering pool of feasible K-subsets around historical mean costs + random perturbations
    c_mean = np.mean(C_tr, axis=0)
    c_sd = np.std(C_tr, axis=0) + 1e-6
    pool = [oracle.solve_batch(c_mean[None, :])[0]]
    for _ in range(500):
        z = oracle.solve_batch((c_mean + rng_pool.normal(0.0, 1.5 * c_sd))[None, :])[0]
        if not any(np.array_equal(z, q) for q in pool):
            pool.append(z)
        if len(pool) >= n_pool and np.all(np.sum(pool, axis=0) >= 2):
            break
    P_pool = np.array(pool, dtype=np.float64)
    M = len(P_pool)

    # Out-of-fold legacy score purely as a function of X_tr (strictly observable before C_t realizes!)
    C_leg = np.zeros_like(C_tr)
    for fold in range(2):
        val = (np.arange(N) % 2) == fold
        reg = Ridge(alpha=5.0)
        reg.fit(X_tr[~val], C_tr[~val])
        C_leg[val] = reg.predict(X_tr[val])

    pc = C_leg @ P_pool.T
    logits = -tau_log * (pc - pc.min(axis=1, keepdims=True))
    logits = np.clip(logits, -40.0, 0.0)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs = (1.0 - alpha_exp) * probs + alpha_exp / float(M)
    e_star = probs @ P_pool  # exact marginal inclusion probabilities E[Z_t | X_t]

    r = np.random.default_rng(7000 + seed * 97)
    idx = np.array([r.choice(M, p=probs[i]) for i in range(N)], dtype=np.int32)
    Z_log = P_pool[idx]
    return Z_log, e_star, P_pool


def _run_opsd_job(args):
    torch.set_num_threads(1)
    zone, arch, regime, seed = args
    data = load_opsd_energy_scheduling(zone=zone)
    X_tr, C_tr, X_te, C_te = data["X_tr"], data["C_tr"], data["X_te"], data["C_te"]
    oracle = EnergyShiftSchedulingOracle(T=24, K=8)
    Z_opt_te = oracle.solve_batch(C_te)

    # Realistic skewed historical dispatch: off-peak hours observed ~70-85%, peak hours ~6-15%
    Z_log, e_star, _ = _build_unconfounded_logging(
        X_tr, C_tr, oracle, n_pool=40, tau_log=0.85, alpha_exp=0.18, seed=seed
    )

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

    methods = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Entropic", "Pess-Affine-Entropic"]
    res = {}
    epochs = 60 if arch == "linear" else 70
    lr = 0.05 if arch == "linear" else 0.008
    for m in methods:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=m, arch=arch, hidden=32,
            epochs=epochs, batch_size=128, lr=lr, weight_decay=2e-3,
            eps_start=1.2, eps_end=0.18, h_pg=0.20, S_mc=8,
            use_subspace_proj=True, f_base_tr=fb,
            beta_pess=1.2 if m == "Pess-Affine-Entropic" else 0.0,
            seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        ev = evaluate_clo_policy(oracle, Ch_te, C_te, Z_opt_te)
        ev["mean_cost_eur_mwh"] = float(np.mean(np.sum(C_te * oracle.solve_batch(Ch_te), axis=1)) * data["scale_eur_per_mwh"] / 8.0)
        ev["opt_cost_eur_mwh"] = float(np.mean(np.sum(C_te * Z_opt_te, axis=1)) * data["scale_eur_per_mwh"] / 8.0)
        ev["elapsed_sec"] = info["elapsed_sec"]
        res[m] = ev
    return ("opsd", zone, arch, regime, seed, float(e_star.min()), float(e_star.max())), res


def _run_etf_job(args):
    torch.set_num_threads(1)
    arch, regime, seed = args
    data = load_etf_portfolio(horizon_days=5)
    X_tr, C_tr, X_te, C_te = data["X_tr"], data["C_tr"], data["X_te"], data["C_te"]
    oracle = EnergyShiftSchedulingOracle(T=data["d"], K=3)
    Z_opt_te = oracle.solve_batch(C_te)

    # Skewed legacy sector allocator based strictly on observable lagged market features X_tr
    Z_log, e_star, _ = _build_unconfounded_logging(
        X_tr, C_tr, oracle, n_pool=35, tau_log=1.4, alpha_exp=0.20, seed=seed
    )

    if regime == "oracle_full":
        sc, fb = C_tr, C_tr
    elif regime == "DR_linear_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.02)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_biased_exactE":
        # Biased stale return forecast (opposite sign/scaled)
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=e_star, nuisance_mode="linear", prop_mode="exact", bias_scale=0.25, clip_e=0.02)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "DR_est_both":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=None, nuisance_mode="linear", prop_mode="estimated", clip_e=0.03)
        sc, fb = s["DR"], s["f_hat"]
    elif regime == "IPW_exactE":
        s = compute_semibandit_scores(X_tr, Z_log, C_tr, e_true=e_star, nuisance_mode="linear", prop_mode="exact", clip_e=0.02)
        sc, fb = s["IPW"], np.zeros_like(s["f_hat"])
    else:
        raise ValueError(regime)

    methods = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Entropic", "Pess-Affine-Entropic"]
    res = {}
    epochs = 55 if arch == "linear" else 60
    lr = 0.03 if arch == "linear" else 0.005
    for m in methods:
        mdl, info = train_clo_policy(
            oracle, X_tr, sc, method=m, arch=arch, hidden=32,
            epochs=epochs, batch_size=128, lr=lr, weight_decay=5e-3,
            eps_start=1.5, eps_end=0.25, h_pg=0.20, S_mc=8,
            use_subspace_proj=True, f_base_tr=fb,
            beta_pess=1.5 if m == "Pess-Affine-Entropic" else 0.0,
            seed=seed,
        )
        with torch.no_grad():
            Ch_te = mdl(torch.tensor(X_te, dtype=torch.float32)).numpy()
        Z_pred = oracle.solve_batch(Ch_te)
        ev = evaluate_clo_policy(oracle, Ch_te, C_te, Z_opt_te)
        # Also record realized mean 5-day portfolio return (% per 5 trading days)
        ev["mean_5d_return_pct"] = float(np.mean(-np.sum(C_te * Z_pred, axis=1) / 3.0))
        ev["opt_5d_return_pct"] = float(np.mean(-np.sum(C_te * Z_opt_te, axis=1) / 3.0))
        ev["eqweight_5d_return_pct"] = float(np.mean(-np.mean(C_te, axis=1)))
        ev["elapsed_sec"] = info["elapsed_sec"]
        res[m] = ev
    return ("etf", arch, regime, seed, float(e_star.min()), float(e_star.max())), res


def _agg(list_of_dicts, methods, extra_keys=()):
    out = {}
    for m in methods:
        vals = np.array([d[m]["rel_regret_pct"] for d in list_of_dicts], dtype=float)
        regs = np.array([d[m]["mean_regret"] for d in list_of_dicts], dtype=float)
        n = len(vals)
        entry = {
            "mean_regret_pct": float(np.mean(vals)),
            "se_regret_pct": float(np.std(vals, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "mean_abs_regret": float(np.mean(regs)),
            "se_abs_regret": float(np.std(regs, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        }
        for ek in extra_keys:
            ev = np.array([d[m][ek] for d in list_of_dicts], dtype=float)
            entry[f"mean_{ek}"] = float(np.mean(ev))
            entry[f"se_{ek}"] = float(np.std(ev, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        out[m] = entry
    return out


def main():
    t0 = time.perf_counter()
    os.makedirs(r"c:\Users\xinxu\research\AffineDFL\results", exist_ok=True)
    regimes = ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    seeds = [0, 1, 2, 3, 4]
    methods = ["ETO", "SPO+", "PFYL", "PGC", "PGB", "Affine-Entropic", "Pess-Affine-Entropic"]

    # 4A: OPSD Energy Scheduling (DK_1 linear+mlp, GB_GBN linear)
    opsd_jobs = []
    for zone, arch in [("DK_1", "linear"), ("DK_1", "mlp"), ("GB_GBN", "linear")]:
        for reg in regimes:
            for sd in seeds:
                opsd_jobs.append((zone, arch, reg, sd))

    print(f"=== EXP 4A: Real OPSD 24h Energy-Aware Scheduling ({len(opsd_jobs)} jobs) ===", flush=True)
    opsd_grp = {}
    opsd_prop = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (tag, zone, arch, reg, sd, emin, emax), res in ex.map(_run_opsd_job, opsd_jobs):
            k = f"{zone}_{arch}"
            opsd_grp.setdefault(k, {}).setdefault(reg, []).append(res)
            opsd_prop[k] = {"e_min": emin, "e_max": emax}

    out = {"opsd_energy": {}, "etf_portfolio": {}, "meta": {"opsd_propensities": opsd_prop}}
    for k in ["DK_1_linear", "DK_1_mlp", "GB_GBN_linear"]:
        out["opsd_energy"][k] = {}
        print(f"\n--- OPSD {k} (e_min={opsd_prop[k]['e_min']:.3f}, e_max={opsd_prop[k]['e_max']:.3f}) ---", flush=True)
        for reg in regimes:
            agg = _agg(opsd_grp[k][reg], methods, extra_keys=("mean_cost_eur_mwh",))
            out["opsd_energy"][k][reg] = agg
            print(f"  [{reg:17s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | PGB={agg['PGB']['mean_regret_pct']:5.2f} | Ent(OURS)={agg['Affine-Entropic']['mean_regret_pct']:5.2f} | PessEnt={agg['Pess-Affine-Entropic']['mean_regret_pct']:5.2f}", flush=True)

    # 4B: 11-ETF Signed-Return Top-3 Portfolio (linear + mlp)
    etf_jobs = [(arch, reg, sd) for arch in ["linear", "mlp"] for reg in regimes for sd in seeds]
    print(f"\n=== EXP 4B: Real 11-ETF Signed-Return Top-3 Portfolio ({len(etf_jobs)} jobs) ===", flush=True)
    etf_grp = {}
    etf_prop = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (tag, arch, reg, sd, emin, emax), res in ex.map(_run_etf_job, etf_jobs):
            etf_grp.setdefault(arch, {}).setdefault(reg, []).append(res)
            etf_prop[arch] = {"e_min": emin, "e_max": emax}
    out["meta"]["etf_propensities"] = etf_prop
    for arch in ["linear", "mlp"]:
        out["etf_portfolio"][arch] = {}
        print(f"\n--- ETF {arch} (e_min={etf_prop[arch]['e_min']:.3f}, e_max={etf_prop[arch]['e_max']:.3f}) ---", flush=True)
        for reg in regimes:
            agg = _agg(etf_grp[arch][reg], methods, extra_keys=("mean_5d_return_pct",))
            out["etf_portfolio"][arch][reg] = agg
            print(f"  [{reg:17s}] ETO={agg['ETO']['mean_regret_pct']:5.2f} (ret {agg['ETO']['mean_mean_5d_return_pct']:+.2f}%) | SPO+={agg['SPO+']['mean_regret_pct']:5.2f} | PFYL={agg['PFYL']['mean_regret_pct']:5.2f} | PGC={agg['PGC']['mean_regret_pct']:5.2f} | Ent={agg['Affine-Entropic']['mean_regret_pct']:5.2f} (ret {agg['Affine-Entropic']['mean_mean_5d_return_pct']:+.2f}%) | PessEnt={agg['Pess-Affine-Entropic']['mean_regret_pct']:5.2f} (ret {agg['Pess-Affine-Entropic']['mean_mean_5d_return_pct']:+.2f}%)", flush=True)

    out["elapsed_sec"] = time.perf_counter() - t0
    with open(r"c:\Users\xinxu\research\AffineDFL\results\exp4_real_world_energy_and_etf.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/exp4_real_world_energy_and_etf.json in {out['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
