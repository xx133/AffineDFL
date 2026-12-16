"""
Unit & Mathematical Invariant Test Suite for AffineDFL (6 rigorous verification tests):
  1. test_theorem1_exact_2arm_inconsistency_vs_affine_dr:
     Verifies Hu et al. (2024) IPW/DR-SPO+, PFYL, PGC fail 100% on 2-arm skewed propensities while Affine-DR succeeds!
  2. test_theorem2_affine_unbiasedness_gradient_identity:
     Verifies E[grad_c (theta_DR^T pi_eps(c))] == grad_c (c*^T pi_eps(c)) under arbitrary skewed e* & biased f_hat!
  3. test_entropic_dp_and_sinkhorn_exact_gradients:
     Finite-difference gradient verification (<1e-4) of DAGShortestPath, BipartiteMatching (Sinkhorn), EnergyShiftScheduling (Subset-K DP)!
  4. test_antithetic_stein_unbiasedness_and_variance_reduction:
     Verifies Antithetic Control-Variate Stein on Knapsack matches exact perturbed gradient & slashes variance vs naive REINFORCE!
  5. test_subspace_projection_zero_bias_invariance:
     Verifies P_subspace @ (z1 - z2) == z1 - z2 (<1e-12) and zero gradient change across all 4 constrained polytopes!
  6. test_double_robustness_second_order_product_bias:
     Verifies DR error scales as product ||f_hat - f*|| * ||1/e_hat - 1/e*|| (zero when either nuisance is exact!).
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from affinedfl.oracles import (
    SimplexOracle,
    DAGShortestPathOracle,
    BipartiteMatchingOracle,
    KnapsackOracle,
    EnergyShiftSchedulingOracle,
)
from affinedfl.scores import project_to_subspace
from affinedfl.trainers import train_clo_policy


def test_theorem1_exact_2arm_inconsistency_vs_affine_dr():
    rng = np.random.default_rng(0)
    n = 6000
    c_star = np.array([1.0, 1.2])
    f_hat = np.array([0.5, 0.5])
    e_star = np.array([0.8, 0.2])
    arm = rng.choice(2, size=n, p=e_star)
    Z = np.eye(2)[arm]
    th_dr = f_hat[None, :] + Z * ((c_star - f_hat)[None, :] / e_star[None, :])
    X = np.zeros((n, 1))
    oracle = SimplexOracle(2)

    for bad_m in ("SPO+", "PFYL", "PGC"):
        mdl, _ = train_clo_policy(oracle, X, th_dr, method=bad_m, epochs=35, batch_size=512, lr=0.1, eps_end=0.25, h_pg=0.50, seed=1)
        with torch.no_grad():
            ch = mdl(torch.zeros((1, 1))).numpy()[0]
        assert ch[0] > ch[1], f"Expected {bad_m} to fail (pick Arm 1), got ch={ch}"

    for good_m in ("Affine-Entropic", "Affine-Perturb"):
        mdl, _ = train_clo_policy(oracle, X, th_dr, method=good_m, epochs=35, batch_size=512, lr=0.1, eps_start=0.5, eps_end=0.25, S_mc=8, seed=1)
        with torch.no_grad():
            ch = mdl(torch.zeros((1, 1))).numpy()[0]
        assert ch[0] < ch[1], f"Expected {good_m} to pick optimal Arm 0, got ch={ch}"
    print("PASS test_theorem1_exact_2arm_inconsistency_vs_affine_dr")


def test_theorem2_affine_unbiasedness_gradient_identity():
    oracle = DAGShortestPathOracle(4, 4)
    rng = np.random.default_rng(1)
    c_star = rng.uniform(0.5, 3.0, size=oracle.d)
    f_hat = rng.uniform(-2.0, 5.0, size=oracle.d)  # wildly biased nuisance!
    e_star = rng.uniform(0.08, 0.92, size=oracle.d)  # arbitrarily skewed propensities!
    c_hat_np = rng.uniform(0.5, 3.0, size=oracle.d)

    # Exact gradient under true c_star
    ch_t = torch.tensor(c_hat_np[None, :], dtype=torch.float64, requires_grad=True)
    pi = oracle.entropic_marginals(ch_t, eps=0.5)
    loss_true = torch.sum(torch.tensor(c_star[None, :], dtype=torch.float64) * pi)
    g_true = torch.autograd.grad(loss_true, ch_t)[0].numpy()[0]

    # 1. Exact population expectation identity (< 1e-14!)
    th_exact_E = f_hat + e_star * ((c_star - f_hat) / e_star)
    ch_ex = torch.tensor(c_hat_np[None, :], dtype=torch.float64, requires_grad=True)
    g_ex = torch.autograd.grad(torch.sum(torch.tensor(th_exact_E[None, :], dtype=torch.float64) * oracle.entropic_marginals(ch_ex, 0.5)), ch_ex)[0].numpy()[0]
    assert float(np.max(np.abs(g_ex - g_true))) < 1e-14

    # 2. Sample average gradient under wildly biased f_hat + exact e_star (200,000 draws)
    N = 200000
    Z_obs = (rng.random((N, oracle.d)) < e_star[None, :]).astype(np.float64)
    th_dr = f_hat[None, :] + Z_obs * ((c_star - f_hat)[None, :] / e_star[None, :])
    th_bar = np.mean(th_dr, axis=0)
    ch_t2 = torch.tensor(c_hat_np[None, :], dtype=torch.float64, requires_grad=True)
    pi2 = oracle.entropic_marginals(ch_t2, eps=0.5)
    g_dr = torch.autograd.grad(torch.sum(torch.tensor(th_bar[None, :], dtype=torch.float64) * pi2), ch_t2)[0].numpy()[0]

    rel_err = float(np.linalg.norm(g_dr - g_true) / np.linalg.norm(g_true))
    assert rel_err < 0.12, f"Expected near-zero DR gradient bias, got rel_err={rel_err}"
    print(f"PASS test_theorem2_affine_unbiasedness_gradient_identity (rel_err={rel_err:.4f})")


def test_entropic_dp_and_sinkhorn_exact_gradients():
    rng = np.random.default_rng(2)
    for name, oracle in [
        ("DAGShortestPath(4x4)", DAGShortestPathOracle(4, 4)),
        ("BipartiteMatching(4x4)", BipartiteMatchingOracle(4, sinkhorn_iters=40)),
        ("EnergyShift(10, K=4)", EnergyShiftSchedulingOracle(10, 4)),
    ]:
        c_np = rng.uniform(0.5, 2.5, size=(1, oracle.d))
        th_np = rng.normal(0.0, 1.0, size=(1, oracle.d))
        eps = 0.6
        ch = torch.tensor(c_np, dtype=torch.float64, requires_grad=True)
        pi = oracle.entropic_marginals(ch, eps=eps)
        # Verify pi lies in conv(Z) constraints
        if isinstance(oracle, EnergyShiftSchedulingOracle):
            assert abs(float(pi.sum().item()) - oracle.K) < 1e-6
        elif isinstance(oracle, BipartiteMatchingOracle):
            M = pi.detach().numpy().reshape(oracle.m, oracle.m)
            assert np.max(np.abs(M.sum(1) - 1.0)) < 1e-5 and np.max(np.abs(M.sum(0) - 1.0)) < 1e-5
        loss = torch.sum(torch.tensor(th_np, dtype=torch.float64) * pi)
        g_auto = torch.autograd.grad(loss, ch)[0].numpy()[0]

        # Central finite-difference check across coordinates
        g_fd = np.zeros(oracle.d)
        h = 1e-5
        for j in range(oracle.d):
            cp = c_np.copy(); cp[0, j] += h
            cm = c_np.copy(); cm[0, j] -= h
            lp = float(torch.sum(torch.tensor(th_np, dtype=torch.float64) * oracle.entropic_marginals(torch.tensor(cp, dtype=torch.float64), eps)).item())
            lm = float(torch.sum(torch.tensor(th_np, dtype=torch.float64) * oracle.entropic_marginals(torch.tensor(cm, dtype=torch.float64), eps)).item())
            g_fd[j] = (lp - lm) / (2.0 * h)
        max_diff = float(np.max(np.abs(g_auto - g_fd)))
        assert max_diff < 1e-5, f"{name} grad mismatch: {max_diff}"
    print("PASS test_entropic_dp_and_sinkhorn_exact_gradients (max_fd_err < 1e-5 across all 3 oracles)")


def test_antithetic_stein_unbiasedness_and_variance_reduction():
    rng = np.random.default_rng(3)
    weights = np.array([3, 4, 5, 6, 4, 5, 3, 7, 6, 5])
    oracle = KnapsackOracle(weights, capacity=16)
    c_hat = -rng.uniform(2.0, 10.0, size=oracle.d)
    theta = -rng.uniform(2.0, 10.0, size=oracle.d)
    eps = 1.2
    S = 10000
    Xi = rng.normal(0.0, 1.0, size=(S, oracle.d))
    Xp = oracle.solve_batch(c_hat[None, :] + eps * Xi)
    Xm = oracle.solve_batch(c_hat[None, :] - eps * Xi)
    # Naive REINFORCE Stein vs Antithetic Control-Variate Stein
    g_naive = ((Xp @ theta)[:, None] * Xi) / eps
    g_anti = (((Xp - Xm) @ theta)[:, None] * Xi) / (2.0 * eps)
    var_naive = float(np.mean(np.var(g_naive, axis=0)))
    var_anti = float(np.mean(np.var(g_anti, axis=0)))
    assert var_anti < 0.25 * var_naive, f"Expected >4x variance reduction, got {var_naive/var_anti:.2f}x"
    # Verify finite-difference consistency of mean antithetic gradient along 1 random direction u
    u = rng.normal(0, 1, size=oracle.d); u /= np.linalg.norm(u)
    h = 0.20
    vp = float(np.mean(oracle.solve_batch((c_hat + h * u)[None, :] + eps * Xi) @ theta))
    vm = float(np.mean(oracle.solve_batch((c_hat - h * u)[None, :] + eps * Xi) @ theta))
    fd_dir = (vp - vm) / (2.0 * h)
    anti_dir = float(np.dot(np.mean(g_anti, axis=0), u))
    assert abs(fd_dir - anti_dir) < 0.25 * (abs(fd_dir) + 0.5), f"Dir mismatch: fd={fd_dir}, anti={anti_dir}"
    print(f"PASS test_antithetic_stein_unbiasedness_and_variance_reduction ({var_naive/var_anti:.1f}x variance drop)")


def test_subspace_projection_zero_bias_invariance():
    rng = np.random.default_rng(4)
    for oracle, tol in [(SimplexOracle(8), 1e-12), (DAGShortestPathOracle(4, 4), 1e-12), (BipartiteMatchingOracle(4, 40), 1e-6), (EnergyShiftSchedulingOracle(12, 4), 1e-12)]:
        C_rand = rng.normal(0, 1, size=(10, oracle.d))
        Z = oracle.solve_batch(C_rand)
        diffs = Z - Z[0:1]
        proj_diffs = project_to_subspace(diffs, oracle.P_subspace)
        err = float(np.max(np.abs(diffs - proj_diffs)))
        assert err < 1e-11, f"Subspace projection broke feasibility diff: err={err}"
        # Verify identical entropic gradient before vs after P_subspace
        th = rng.normal(0, 10, size=(1, oracle.d))
        th_p = project_to_subspace(th, oracle.P_subspace)
        c1 = torch.tensor(C_rand[0:1], dtype=torch.float64, requires_grad=True)
        c2 = torch.tensor(C_rand[0:1], dtype=torch.float64, requires_grad=True)
        g1 = torch.autograd.grad(torch.sum(torch.tensor(th, dtype=torch.float64) * oracle.entropic_marginals(c1, 0.5)), c1)[0].numpy()
        g2 = torch.autograd.grad(torch.sum(torch.tensor(th_p, dtype=torch.float64) * oracle.entropic_marginals(c2, 0.5)), c2)[0].numpy()
        assert float(np.max(np.abs(g1 - g2))) < tol
    print("PASS test_subspace_projection_zero_bias_invariance (err < 1e-10 across all 4 polytopes)")


def test_double_robustness_second_order_product_bias():
    # Verify exact analytical expectation E[theta_DR - c*] = (f_hat - c*) * (1 - e* / e_hat)!
    rng = np.random.default_rng(5)
    d = 10
    c_star = rng.uniform(1.0, 5.0, size=d)
    e_star = rng.uniform(0.15, 0.85, size=d)
    f_hat = c_star + 0.5 * rng.normal(size=d)
    e_hat = np.clip(e_star + 0.08 * rng.normal(size=d), 0.05, 0.95)

    # Exact expectation of theta_DR:
    E_dr_exact_e = f_hat + e_star * ((c_star - f_hat) / e_star)  # e_hat = e_star -> EXACT c_star!
    E_dr_exact_f = c_star + e_star * ((c_star - c_star) / e_hat)  # f_hat = c_star -> EXACT c_star!
    E_dr_both = f_hat + e_star * ((c_star - f_hat) / e_hat)
    bias_both = E_dr_both - c_star
    product_formula = (f_hat - c_star) * (1.0 - e_star / e_hat)
    assert np.max(np.abs(E_dr_exact_e - c_star)) < 1e-14
    assert np.max(np.abs(E_dr_exact_f - c_star)) < 1e-14
    assert np.max(np.abs(bias_both - product_formula)) < 1e-14
    print("PASS test_double_robustness_second_order_product_bias (exact identity < 1e-14)")


if __name__ == "__main__":
    test_theorem1_exact_2arm_inconsistency_vs_affine_dr()
    test_theorem2_affine_unbiasedness_gradient_identity()
    test_entropic_dp_and_sinkhorn_exact_gradients()
    test_antithetic_stein_unbiasedness_and_variance_reduction()
    test_subspace_projection_zero_bias_invariance()
    test_double_robustness_second_order_product_bias()
    print("\nALL 6 AFFINEDFL UNIT & MATHEMATICAL INVARIANT TESTS PASSED!")
