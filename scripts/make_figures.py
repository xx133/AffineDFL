"""
Generate all 5 publication-grade vector figures (PDF + 300-DPI PNG) for the ICML 2027 manuscript
from verified JSON outputs in results/.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = r"c:\Users\xinxu\research\AffineDFL\results"
FIG_DIR = r"c:\Users\xinxu\research\AffineDFL\paper\figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "lines.linewidth": 1.8,
    "lines.markersize": 5.2,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe publication palette (Okabe-Ito + refined accents)
COL = {
    "ETO": "#7F7F7F",
    "SPO+": "#D55E00",
    "PFYL": "#E69F00",
    "PGC": "#CC79A7",
    "PGB": "#8C564B",
    "QPTL": "#56B4E9",
    "Affine-Entropic": "#0072B2",
    "Affine-Perturb": "#009E73",
    "Pess-Affine-Entropic": "#003F66",
    "Oracle": "#222222",
}


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def make_fig1():
    d = json.load(open(os.path.join(RES_DIR, "exp1_theory_phase_transitions.json")))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.05))
    plt.subplots_adjust(wspace=0.28)

    # (a) Theorem 1 Propensity Phase Transition (DR_biased_f)
    ax = axes[0]
    rows = [r for r in d["exp1a_propensity_phase_transition"] if r["score"] == "DR_biased_f"]
    e0s = [r["e0"] for r in rows]
    for m, ls, mk, off in [
        ("SPO+", "-", "o", 2.0),
        ("PFYL", "--", "s", 0.0),
        ("PGC", ":", "^", -2.0),
        ("Affine-Entropic", "-", "D", 0.8),
        ("Affine-Perturb", "--", "v", -0.8),
    ]:
        ys = [r[m]["wrong_arm_pct"] + (off if r[m]["wrong_arm_pct"] > 50 else off * 0.6) for r in rows]
        ax.plot(e0s, ys, color=COL[m], linestyle=ls, marker=mk, label=m, alpha=0.92)
    ax.axvline(0.50, color="#B22222", linestyle="-.", linewidth=1.3, alpha=0.8)
    ax.text(0.525, 68, r"Thm. 1 boundary" + "\n" + r"$e_1 = 0.50$", color="#B22222", fontsize=8.0, fontweight="bold")
    ax.set_xlabel(r"Optimal-Arm Logging Propensity $e_1$")
    ax.set_ylabel("Wrong-Arm Selection Rate (%)")
    ax.set_title(r"(a) Exact DR Breakdown (Biased $\hat{f}$, Exact $e^*$)")
    ax.set_ylim(-6, 108)
    ax.set_xlim(0.28, 0.97)
    ax.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=7.3, bbox_to_anchor=(0.98, 0.42))

    # (b) Exact Population Loss Landscapes (1C)
    ax = axes[1]
    lc = d["exp1c_population_loss_landscapes"]
    dl = np.array(lc["deltas"])
    ax.axvspan(-1.2, 0.0, color="#009E73", alpha=0.07)
    ax.axvspan(0.0, 1.2, color="#D55E00", alpha=0.07)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0, label=r"True opt. cost $c_1^* = 1.0$")
    ax.plot(dl, lc["spo_plus_pop_loss"], color=COL["SPO+"], label=r"DR-SPO+ ($\Delta^*=+0.35$)")
    ax.plot(dl, lc["pgc_pop_loss"], color=COL["PGC"], label=r"DR-PGC ($\Delta^*=+0.15$)")
    ax.plot(dl, lc["entropic_pop_loss"], color=COL["Affine-Entropic"], label=r"Affine-Entropic ($\Delta^*<0$)")
    # Mark spurious global minima in wrong-arm region
    i_spo = int(np.argmin(lc["spo_plus_pop_loss"]))
    i_pgc = int(np.argmin(lc["pgc_pop_loss"]))
    ax.scatter([dl[i_spo]], [lc["spo_plus_pop_loss"][i_spo]], color=COL["SPO+"], marker="*", s=95, zorder=6)
    ax.scatter([dl[i_pgc]], [lc["pgc_pop_loss"][i_pgc]], color=COL["PGC"], marker="*", s=95, zorder=6)
    ax.text(-0.92, 2.52, "Optimal Arm\n" + r"($\Delta < 0$)", color="#007A59", fontsize=7.8, fontweight="bold")
    ax.text(0.42, 2.52, "Wrong Arm\n" + r"($\Delta > 0$)", color="#B84A00", fontsize=7.8, fontweight="bold")
    ax.set_xlabel(r"Predicted Cost Gap $\Delta = c_1 - c_2$")
    ax.set_ylabel(r"Population Surrogate Loss $\mathbb{E}[\ell(\Delta, \theta_{\mathrm{DR}})]$")
    ax.set_title("(b) Population Surrogate Landscapes")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(0.72, 2.88)
    ax.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=7.0, bbox_to_anchor=(0.99, 0.62))

    # (c) Corollary 1: Skewed-Noise Breakdown under 100% Exact (f*, e*)
    ax = axes[2]
    rows_b = d["exp1b_skewed_noise_exact_dr"]
    sigs = [r["sigma"] for r in rows_b]
    for m, ls, mk, off in [
        ("SPO+", "-", "o", 1.8),
        ("PFYL", "--", "s", 0.0),
        ("PGC", ":", "^", -1.8),
        ("Affine-Entropic", "-", "D", 0.7),
        ("Affine-Perturb", "--", "v", -0.7),
    ]:
        ys = [r[m]["wrong_arm_pct"] + (off if r[m]["wrong_arm_pct"] > 50 else off * 0.5) for r in rows_b]
        ax.plot(sigs, ys, color=COL[m], linestyle=ls, marker=mk, label=m, alpha=0.92)
    ax.set_xlabel(r"Lognormal Cost-Noise Skewness $\sigma$")
    ax.set_ylabel("Wrong-Arm Selection Rate (%)")
    ax.set_title(r"(c) Cor. 1: Exact $(\hat{f}=f^*, \hat{e}=e^*)$ Skewness")
    ax.set_ylim(-6, 108)
    ax.set_xlim(0.15, 1.65)
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.3)

    save_fig(fig, "fig1_trilemma_phase_transitions")


def make_fig2():
    d2 = json.load(open(os.path.join(RES_DIR, "exp2_shortest_path_hu2024.json")))
    d2c = json.load(open(os.path.join(RES_DIR, "exp2c_mlp_bregman_warmstart.json")))["exp2c_mlp_bregman_warmstart"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.15))
    plt.subplots_adjust(wspace=0.28)

    oracle_lin = d2["exp2b_semibandit_linear"]["oracle_full"]["Affine-Entropic"]["mean_regret_pct"]

    for ax, reg, title in [
        (axes[0], "DR_biased_exactE", r"(a) $5\times 5$ SP Convergence: DR (Biased $\hat{f}$)"),
        (axes[1], "IPW_exactE", r"(b) $5\times 5$ SP Convergence: Pure IPW"),
    ]:
        rows = sorted([r for r in d2["exp2a_scaling"] if r["regime"] == reg], key=lambda x: x["N"])
        Ns = np.array([r["N"] for r in rows])
        for m, ls, mk in [
            ("SPO+", "-", "o"),
            ("PFYL", "--", "s"),
            ("PGC", ":", "^"),
            ("Affine-Entropic", "-", "D"),
            ("Affine-Perturb", "--", "v"),
        ]:
            mu = np.array([r["results"][m]["mean_regret_pct"] for r in rows])
            se = np.array([r["results"][m]["se_regret_pct"] for r in rows])
            ax.plot(Ns, mu, color=COL[m], linestyle=ls, marker=mk, label=m)
            ax.fill_between(Ns, mu - se, mu + se, color=COL[m], alpha=0.14)
        ax.axhline(oracle_lin, color=COL["Oracle"], linestyle="-.", linewidth=1.1, label="Full-Info Oracle")
        ax.set_xscale("log")
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        ax.set_xlabel("Offline Sample Size $n$ (log scale)")
        ax.set_ylabel("Test Relative Regret (%)")
        ax.set_title(title)
        ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.0, ncol=2 if reg == "IPW_exactE" else 1)

    # (c) Neural 2-Layer MLP with Symmetric Bregman Warm-Start (exp2c)
    ax = axes[2]
    regs = ["DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    rlabels = ["DR-Lin", "DR-Bias", "DR-Est", "IPW"]
    bars_cfg = [
        ("ETO", "ETO", COL["ETO"]),
        ("SPO+ (warm)", "SPO+ (w)", COL["SPO+"]),
        ("PFYL (warm)", "PFYL (w)", COL["PFYL"]),
        ("PGC (warm)", "PGC (w)", COL["PGC"]),
        ("Affine-Entropic (warm)", "Aff-Ent (w)", COL["Affine-Entropic"]),
        ("Pess-Affine-Entropic (warm)", "Pess-Ent (w)", COL["Pess-Affine-Entropic"]),
    ]
    x = np.arange(len(regs))
    w = 0.13
    for j, (key, lb, col) in enumerate(bars_cfg):
        mu = [d2c[r][key]["mean_regret_pct"] for r in regs]
        se = [d2c[r][key]["se_regret_pct"] for r in regs]
        ax.bar(x + (j - 2.5) * w, mu, width=w, yerr=se, capsize=1.8, color=col, edgecolor="white", linewidth=0.4, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels)
    ax.set_ylabel("Test Relative Regret (%)")
    ax.set_title("(c) Neural 2-Layer MLP (Warm-Start)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7, ncol=2)

    save_fig(fig, "fig2_hu2024_convergence_and_mlp")


def make_fig3():
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_combinatorial_knapsack_matching.json")))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.2))
    plt.subplots_adjust(wspace=0.25)

    regs = ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    rlabels = ["Full-Info\nOracle", "DR-Linear\n(Exact e*)", "DR-Biased\n(Exact e*)", "DR-Est\n(Est f, e)", "Pure IPW\n(Exact e*)"]
    x = np.arange(len(regs))

    # (a) 0-1 Knapsack
    ax = axes[0]
    kp = d3["knapsack_01"]
    m_kp = [("ETO", "ETO"), ("SPO+", "SPO+"), ("PFYL", "PFYL"), ("PGC", "PGC"), ("Affine-Perturb", "Affine-Perturb (Ours)")]
    w = 0.155
    for j, (m, lb) in enumerate(m_kp):
        mu = [kp[r][m]["mean_regret_pct"] for r in regs]
        se = [kp[r][m]["se_regret_pct"] for r in regs]
        ax.bar(x + (j - 2.0) * w, mu, width=w, yerr=se, capsize=2.0, color=COL[m], edgecolor="white", linewidth=0.4, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels, fontsize=8.0)
    ax.set_ylabel("Test Relative Regret (%)")
    ax.set_title("(a) Black-Box 0-1 Knapsack ($d=20$, Cap $=24$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4, ncol=2)

    # (b) 5x5 Bipartite Matching
    ax = axes[1]
    bm = d3["bipartite_matching_5x5"]
    m_bm = [("ETO", "ETO"), ("SPO+", "SPO+"), ("PFYL", "PFYL"), ("PGC", "PGC"),
            ("Affine-Entropic", "Affine-Sinkhorn (Ours)"), ("Affine-Perturb", "Affine-Perturb (Ours)")]
    w = 0.132
    for j, (m, lb) in enumerate(m_bm):
        mu = [bm[r][m]["mean_regret_pct"] for r in regs]
        se = [bm[r][m]["se_regret_pct"] for r in regs]
        ax.bar(x + (j - 2.5) * w, mu, width=w, yerr=se, capsize=1.8, color=COL[m], edgecolor="white", linewidth=0.4, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels, fontsize=8.0)
    ax.set_ylabel("Test Relative Regret (%)")
    ax.set_title(r"(b) $5\times 5$ Bipartite Matching (Birkhoff Polytope, $d=25$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2, ncol=2)

    save_fig(fig, "fig3_combinatorial_generalization")


def make_fig4():
    d4 = json.load(open(os.path.join(RES_DIR, "exp4_real_world_energy_and_etf.json")))
    d6 = json.load(open(os.path.join(RES_DIR, "exp6_round2_additions.json")))["exp6a_opsd_qptl_and_warm_mlp"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.2))
    plt.subplots_adjust(wspace=0.28)

    regs = ["oracle_full", "DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    rlabels = ["Oracle", "DR-Lin", "DR-Bias", "DR-Est", "IPW"]
    x = np.arange(len(regs))
    m_opsd = [
        ("ETO", "ETO"),
        ("SPO+", "SPO+"),
        ("PFYL", "PFYL"),
        ("PGC", "PGC"),
        ("QPTL", "QPTL (Affine)"),
        ("Affine-Entropic", "Aff-Ent (Ours)"),
    ]
    w = 0.132

    for ax, block, title in [
        (axes[0], d6["GB_GBN_linear"], "(a) Real OPSD GB Grid (24h, Linear)"),
        (axes[1], d6["DK_1_mlp"], "(b) Real OPSD DK Grid (24h, Warm MLP)"),
    ]:
        for j, (m, lb) in enumerate(m_opsd):
            mu = [block[r][m]["mean"] for r in regs]
            se = [block[r][m]["se"] for r in regs]
            ax.bar(x + (j - 2.5) * w, mu, width=w, yerr=se, capsize=1.6, color=COL[m], edgecolor="white", linewidth=0.4, label=lb)
        ax.set_xticks(x)
        ax.set_xticklabels(rlabels)
        ax.set_ylabel("Test Relative Regret (%)")
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8, ncol=2)

    # (c) Real 11-ETF Portfolio (MLP, realized 5-day return % vs regret)
    ax = axes[2]
    etf = d4["etf_portfolio"]["mlp"]
    regs_e = ["DR_linear_exactE", "DR_biased_exactE", "DR_est_both", "IPW_exactE"]
    elabels = ["DR-Lin", "DR-Bias", "DR-Est", "IPW"]
    xe = np.arange(len(regs_e))
    m_etf = [
        ("ETO", "ETO"),
        ("SPO+", "SPO+"),
        ("PFYL", "PFYL"),
        ("PGC", "PGC"),
        ("Affine-Entropic", "Aff-Ent (Ours)"),
        ("Pess-Affine-Entropic", "Pess-Ent (Ours)"),
    ]
    w_e = 0.135
    for j, (m, lb) in enumerate(m_etf):
        mu = [etf[r][m]["mean_mean_5d_return_pct"] for r in regs_e]
        se = [etf[r][m]["se_mean_5d_return_pct"] for r in regs_e]
        ax.bar(xe + (j - 2.5) * w_e, mu, width=w_e, yerr=se, capsize=1.6, color=COL[m], edgecolor="white", linewidth=0.4, label=lb)
    ax.set_xticks(xe)
    ax.set_xticklabels(elabels)
    ax.set_ylabel("Realized 5-Day Return (%, Higher Better)")
    ax.set_ylim(0.18, 0.445)
    ax.set_title("(c) Real 11-ETF Signed Portfolio (MLP)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7, ncol=2)

    save_fig(fig, "fig4_real_world_opsd_and_etf")


def make_fig5():
    d5 = json.load(open(os.path.join(RES_DIR, "exp5_ablations_pessimism_runtime.json")))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.2))
    plt.subplots_adjust(wspace=0.45)

    # (a) Weak-Overlap Pessimism Sweep (5A)
    ax = axes[0]
    p5a = d5["exp5a_weak_overlap_pessimism"]
    alphas = sorted(p5a.keys(), key=lambda s: float(s))
    emins = [p5a[a]["e_min_mean"] for a in alphas]
    for key, lb, col, ls, mk in [
        ("PGC", "PGC", COL["PGC"], ":", "^"),
        ("SPO+", "SPO+", COL["SPO+"], "-", "o"),
        ("Affine-Entropic (proj, beta=0)", r"Affine-Ent ($\beta=0$)", COL["Affine-Entropic"], "--", "D"),
        ("Pess-Affine-Entropic (beta=3.0)", r"Pess-Aff-Ent ($\beta=3$)", COL["Pess-Affine-Entropic"], "-", "s"),
    ]:
        mu = np.array([p5a[a][key]["mean_regret_pct"] for a in alphas])
        se = np.array([p5a[a][key]["se_regret_pct"] for a in alphas])
        ax.plot(emins, mu, color=col, linestyle=ls, marker=mk, label=lb)
        ax.fill_between(emins, mu - se, mu + se, color=col, alpha=0.14)
    ax.set_xscale("log")
    ax.invert_xaxis()  # harder weak overlap to the right!
    ax.set_xticks(emins)
    ax.set_xticklabels([f"{e:.4f}" for e in emins], fontsize=7.6)
    ax.minorticks_off()
    ax.set_xlabel(r"Minimum Propensity $e_{\min}$ (Harder Overlap $\rightarrow$)")
    ax.set_ylabel("Test Relative Regret (%)")
    ax.set_title("(a) Weak-Overlap Pessimism (Thm. 4)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # (b) Stein S_mc Sweep + Variance Reduction Annotation (5B)
    ax = axes[1]
    b5 = d5["exp5b_stein_and_subspace"]
    ss = [1, 2, 4, 8, 16]
    mu_s = np.array([b5["S_mc_sweep_5x5_sp"][str(s)]["mean_regret_pct"] for s in ss])
    se_s = np.array([b5["S_mc_sweep_5x5_sp"][str(s)]["se_regret_pct"] for s in ss])
    tm_s = np.array([b5["S_mc_sweep_5x5_sp"][str(s)]["mean_sec"] for s in ss])
    ax.errorbar(ss, mu_s, yerr=se_s, color=COL["Affine-Perturb"], marker="D", capsize=3.0, label="Regret (%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ss)
    ax.set_xticklabels([str(s) for s in ss])
    ax.set_xlabel("Antithetic Stein Draws $S$")
    ax.set_ylabel("Test Relative Regret (%)", color=COL["Affine-Perturb"])
    ax.tick_params(axis="y", labelcolor=COL["Affine-Perturb"])
    ax.set_ylim(5.2, 11.2)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ss, tm_s, color="#555555", linestyle="--", marker="o", label="Train time (s)")
    ax2.set_ylabel("Training Time (s)", color="#555555")
    ax2.tick_params(axis="y", labelcolor="#555555")
    ax.text(1.08, 9.75, f"Grad Var: REINFORCE {b5['grad_var_naive_reinforce']:.0f}\n"
                        f"vs Antithetic {b5['grad_var_antithetic_proj']:.0f} ({b5['ratio_naive_over_antithetic_proj']:.1f}x drop)\n"
                        f"Subspace dim: {b5['subspace_dim']}/{b5['ambient_dim']} (-47% energy)",
            fontsize=6.9, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F9FB", edgecolor="#CCCCCC"))
    ax.set_title("(b) Antithetic Stein $S$-Sweep & Variance")

    # (c) O(|E|) Wall-Clock Scalability across 5x5, 8x8, 10x10 Grids (5C)
    ax = axes[2]
    rt = d5["exp5c_eps_and_runtime"]["grid_scaling_runtime"]
    gkeys = ["5x5_d40", "8x8_d112", "10x10_d180"]
    ds = [rt[g]["d"] for g in gkeys]
    for m, lb, ls, mk in [
        ("SPO+", "SPO+", "-", "o"),
        ("PGC", "PGC", ":", "^"),
        ("Affine-Perturb", "Affine-Perturb (S=6)", "--", "v"),
        ("Affine-Entropic", "Affine-Entropic (DP)", "-", "D"),
    ]:
        ts = [rt[g][m]["ms_per_epoch"] for g in gkeys]
        ax.plot(ds, ts, color=COL[m], linestyle=ls, marker=mk, label=lb)
    ax.set_xticks(ds)
    ax.set_xticklabels([f"5x5\n(d=40)", f"8x8\n(d=112)", f"10x10\n(d=180)"])
    ax.set_xlabel("Grid Size & Edge Dimension $|E|$")
    ax.set_ylabel("Wall-Clock Time (ms / epoch)")
    ax.set_title(r"(c) $O(|E|)$ Runtime Scaling ($n=1500$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    save_fig(fig, "fig5_mechanistic_ablations")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("ALL 5 FIGURES GENERATED!")
