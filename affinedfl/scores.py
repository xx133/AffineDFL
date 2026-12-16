"""
Cross-fitted offline partial-feedback score estimators (Semi-Bandit & Full Bandit)
following Hu, Kallus, Mao, & Wu (NeurIPS 2024), plus exact affine-subspace projection (Theorem 3b).
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge


def _build_design(X: np.ndarray, mode: str = "linear") -> np.ndarray:
    N = X.shape[0]
    if mode == "constant":
        return np.ones((N, 1), dtype=np.float64)
    if mode == "linear":
        return np.hstack([X, np.ones((N, 1), dtype=np.float64)])
    if mode == "poly2":
        # Linear + squared + pairwise products (for low-dim X <= 12)
        cols = [X, X ** 2, np.ones((N, 1), dtype=np.float64)]
        if X.shape[1] <= 10:
            p = X.shape[1]
            prods = [X[:, i:i + 1] * X[:, j:j + 1] for i in range(p) for j in range(i + 1, p)]
            if prods:
                cols.append(np.hstack(prods))
        return np.hstack(cols)
    raise ValueError(f"Unknown feature mode: {mode}")


def crossfit_outcome_nuisance(
    X: np.ndarray,
    Z_log: np.ndarray,
    Y_obs: np.ndarray,
    n_folds: int = 2,
    nuisance_mode: str = "linear",
    alpha_ridge: float = 1e-2,
) -> np.ndarray:
    """
    K-fold cross-fitted component-wise outcome regression f_hat_j(X) = E[Y_j | Z_j = 1, X]
    trained strictly on observed semi-bandit entries (Z_ij == 1).
    """
    N, d = Y_obs.shape
    Phi = _build_design(X, nuisance_mode)
    f_hat = np.zeros((N, d), dtype=np.float64)
    for fold in range(n_folds):
        val = (np.arange(N) % n_folds) == fold
        trn = ~val
        for j in range(d):
            obs = trn & (Z_log[:, j] > 0.5)
            n_obs = int(np.sum(obs))
            if n_obs >= 5:
                reg = Ridge(alpha=alpha_ridge, fit_intercept=False)
                reg.fit(Phi[obs], Y_obs[obs, j])
                f_hat[val, j] = reg.predict(Phi[val])
            elif n_obs > 0:
                f_hat[val, j] = float(np.mean(Y_obs[obs, j]))
            else:
                f_hat[val, j] = 0.0
    return f_hat


def crossfit_propensities(
    X: np.ndarray,
    Z_log: np.ndarray,
    n_folds: int = 2,
    prop_mode: str = "linear",
    clip_min: float = 0.01,
) -> np.ndarray:
    """K-fold cross-fitted marginal inclusion propensities e_hat_j(X) = P(Z_j = 1 | X)."""
    N, d = Z_log.shape
    Phi = _build_design(X, prop_mode)[:, :-1]  # LogisticRegression fits intercept
    e_hat = np.zeros((N, d), dtype=np.float64)
    for fold in range(n_folds):
        val = (np.arange(N) % n_folds) == fold
        trn = ~val
        for j in range(d):
            yj = (Z_log[trn, j] > 0.5).astype(np.int32)
            p_bar = float(np.mean(yj))
            if p_bar <= 0.002 or p_bar >= 0.998:
                e_hat[val, j] = np.clip(p_bar, clip_min, 1.0)
            else:
                clf = LogisticRegression(C=1.0, max_iter=200)
                clf.fit(Phi[trn], yj)
                e_hat[val, j] = np.clip(clf.predict_proba(Phi[val])[:, 1], clip_min, 1.0)
    return e_hat


def compute_semibandit_scores(
    X: np.ndarray,
    Z_log: np.ndarray,
    Y_obs: np.ndarray,
    e_true: np.ndarray | None = None,
    n_folds: int = 2,
    nuisance_mode: str = "linear",
    prop_mode: str = "exact",
    bias_scale: float = 1.0,
    bias_shift: np.ndarray | None = None,
    clip_e: float = 0.01,
) -> dict:
    """
    Compute cross-fitted Semi-Bandit scores (DM-S, IPW-S, DR-S) per Hu et al. (2024) Prop. 4:
      theta_DM = f_hat
      theta_IPW = Z * Y / e_hat
      theta_DR = f_hat + Z * (Y - f_hat) / e_hat
    """
    f_hat = crossfit_outcome_nuisance(X, Z_log, Y_obs, n_folds=n_folds, nuisance_mode=nuisance_mode)
    if bias_scale != 1.0:
        f_hat = bias_scale * f_hat
    if bias_shift is not None:
        f_hat = f_hat + bias_shift[None, :]

    if prop_mode == "exact":
        assert e_true is not None
        e_hat = np.clip(e_true, clip_e, 1.0)
    elif prop_mode == "estimated":
        e_hat = crossfit_propensities(X, Z_log, n_folds=n_folds, prop_mode="linear", clip_min=clip_e)
    elif prop_mode == "misspec_const":
        # Constant marginal propensity (misspecified contextual propensity -> tests DR when f_hat is accurate!)
        e_bar = np.clip(np.mean(Z_log, axis=0, keepdims=True), clip_e, 1.0)
        e_hat = np.repeat(e_bar, len(X), axis=0)
    else:
        raise ValueError(f"Unknown prop_mode: {prop_mode}")

    th_dm = f_hat.copy()
    th_ipw = Z_log * (Y_obs / e_hat)
    th_dr = f_hat + Z_log * ((Y_obs - f_hat) / e_hat)
    return {
        "DM": th_dm,
        "IPW": th_ipw,
        "DR": th_dr,
        "f_hat": f_hat,
        "e_hat": e_hat,
    }


def compute_bandit_scores(
    X: np.ndarray,
    Z_log: np.ndarray,
    C_tot: np.ndarray,
    P_pool: np.ndarray,
    probs_true: np.ndarray,
    n_folds: int = 2,
    nuisance_mode: str = "linear",
    bias_scale: float = 1.0,
    rcond: float = 1e-4,
) -> dict:
    """
    Compute Full-Bandit scores (DM-B, ISW-B, DR-B) per Hu et al. (2024) Lemma 1:
      theta_ISW = Sigma(X)^+ Z * C_tot
      theta_DR  = f_hat + Sigma(X)^+ Z * (C_tot - Z^T f_hat)
    where ONLY scalar total cost C_tot_i = Z_i^T Y_i is observed!
    """
    N, d = Z_log.shape
    Phi = _build_design(X, nuisance_mode)
    p_dim = Phi.shape[1]
    # Fit bandit outcome regression C_tot ~ (Z_i otimes Phi_i)^T w via Ridge (exact Hu et al. Sec 4.2!)
    # Kronecker feature vector of dim d * p_dim
    K_feat = (Z_log[:, :, None] * Phi[:, None, :]).reshape(N, d * p_dim)
    f_hat = np.zeros((N, d), dtype=np.float64)
    for fold in range(n_folds):
        val = (np.arange(N) % n_folds) == fold
        trn = ~val
        reg = Ridge(alpha=1.0, fit_intercept=False)
        reg.fit(K_feat[trn], C_tot[trn])
        W = reg.coef_.reshape(d, p_dim)
        f_hat[val] = Phi[val] @ W.T

    if bias_scale != 1.0:
        f_hat = bias_scale * f_hat

    th_isw = np.zeros((N, d), dtype=np.float64)
    th_dr = np.zeros((N, d), dtype=np.float64)
    for i in range(N):
        Sig = (P_pool.T * probs_true[i][None, :]) @ P_pool
        sz = np.linalg.pinv(Sig, rcond=rcond) @ Z_log[i]
        th_isw[i] = sz * C_tot[i]
        th_dr[i] = f_hat[i] + sz * (C_tot[i] - float(np.dot(Z_log[i], f_hat[i])))

    return {
        "DM": f_hat.copy(),
        "ISW": th_isw,
        "DR": th_dr,
        "f_hat": f_hat,
    }


def project_to_subspace(scores: np.ndarray, P_subspace: np.ndarray) -> np.ndarray:
    """Exact zero-bias projection onto the affine decision subspace L(Z) (Theorem 3b)."""
    return scores @ P_subspace.T
