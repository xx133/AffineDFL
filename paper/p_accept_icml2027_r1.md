# P-Accept Evaluation Report: main.pdf

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.106`

## Executive Verdict & Positioning

### Positioning: **Strong Accept**  |  $P(\text{Accept}) = \mathbf{92.3\%}$ *(90% CI: [80.4%, 98.0%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{76.0\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **92.3%** *(90% CI: 80.4%–98.0%)* | **3.42×** the ICML 2027 base rate (27.0%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **76.0%** *(90% CI: 63.7%–86.2%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+3.48` log-odds lift) | Cutoffs at ICML 2027: Rej `<11%` · B-Rej `<23%` · B-Acc `<47%` · Acc `<76%` · Strong `≥76%` |
| **Target Venue** | **ICML 2027** ($\pi_v = 27.0\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `antigravity:gemini-4-neon` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `96.4%` · Direct Pairwise `75.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted ICML 2027 Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Methodology** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Overall** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+2.714`
- **Cohort-Anchored Relative Score Z-Score:** `+1.69` (candidate `6.30` vs. ref mean `3.68`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.67` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `icml26_online_dr_submodular` | **WIN** | `+2.0` | Although Paper_B's Theorem 1 is a clever, valid structural insight that breaks the single-query O(T^{2/3}) Frank-Wolfe barrier for 1/e-approximation, the surrounding pure-theory submission is undermined by severe internal mathematical contradictions in its bandit theorems (Table 1 vs. Propositions 6 and 7), missing geometric assumptions, and sloppy proof execution atop largely imported reductions. Paper_A is clearly stronger overall because its core diagnostic and impossibility theorems (Theorems 1 and 2) are mathematically airtight and high-impact, backed by a comprehensive algorithmic and empirical validation whose flaws are comparatively minor and non-fatal. |
| `icml26_linear_core_surrogates` | **WIN** | `+3.0` | Paper_A is decisively stronger because its core theoretical contributions—refuting nonlinear plug-in DFL surrogates and proving the Bregman Rigidity / Convexity-Consistency Trilemma—are mathematically sound, genuinely surprising, and backed by a coherent algorithmic suite and thorough real-world evaluation. In contrast, Paper_B suffers a fatal mathematical breakdown that invalidates both its multi-class and structured linear H-consistency theorems (leaving only an elementary binary construction alongside a broken C2 example and unproved O(1/T) smoothness claims), placing it a clear tier below Paper_A. |
| `icml25_confounded_offline_reward` | **WIN** | `+3.0` | Paper_A is decisively stronger: its breakdown and Bregman Rigidity impossibility theorems are mathematically airtight, directly refute an influential prescription in the literature, and are backed by cohesive combinatorial algorithms and thorough multi-domain experiments. In contrast, Paper_B contains multiple first-principles mathematical errors in its core algorithm, PBRS formulation, and regret proof (including a clipping bug that breaks optimism in its own negative-reward benchmarks), alongside incremental building blocks and weak, unfairly configured tabular simulations. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A theory-oriented DFL or causal-ML PC member could plausibly support Accept based on the genuinely sharp theoretical diagnosis in Theorems 1–2 (exact refutation of Hu et al.'s plug-in recipe, h-invariant PGC failure, oracle-exact skewed-noise breakdown, and the Bregman Rigidity trilemma) plus striking IPW/misspecified-DR convergence curves in Figures 1–2. However, the formal error in Theorem 4, losing 3/3 real-world DR-Est benchmarks and 3/3 full-bandit regimes, overclaimed algorithmic novelty relative to existing differentiable-layer DFL, and unhelpful pessimism prevent this from being a strong champion.
- **Veto Risk / Fatal Flaw Audit (`major`):** Theorem 4 (Eq. 13) is formally false as stated because penalizing only the projected residual r_tilde ignores the O(n^{-1/2}) context-sampling generalization error of f_hat(X)^T pi_eps(f(X))—implying zero excess population risk from finite samples whenever Y = f*(X) = f_hat(X) (so r_tilde = 0). Compounding this, in the primary realistic estimated-nuisance regime (DR-Est), AffineDFL loses on all 3/3 real-world datasets (to PFYL/PGC) and loses 3/3 full-bandit rows (to SPO+/ETO), while omitting existing affine-in-score differentiable-layer DFL baselines (e.g., QPTL, IntOpt, direct-regret perturbed optimizers).

### Where Your Draft Beats Accepted Peers
- Exact, mathematically verified refutation of Hu et al. (2024)'s plug-in offline DFL recipe (Theorem 1 & Corollary 1), including closed-form wrong-arm minimizers at e_1 > 1/2, the non-obvious h-invariant wrong-arm trough for PGC, and oracle-nuisance failure under right-skewed cost noise (verified cleanly in Figure 1).
- Clean, elementary Bregman Rigidity / Convexity–Consistency Trilemma (Theorem 2) proving that no surrogate can simultaneously preserve score-unbiasedness, convexity in cost predictions c, and combinatorial decision focus on Z (collapsing to ETO on R^d and constant policies on R^d_{>=0}).
- Compelling empirical proof of doubly robust consistency restoration under pure IPW and misspecified DR-Biased regimes (Figure 2a–b monotonic convergence vs. SPO+ divergence 71.0%->77.2%, symmetric MLP warm-start proving SPO+ actively degrades from ETO's 19.85% up to 29.63%, and 2.3x–5.0x gains on Matching and OPSD energy dispatch).
- Honest inclusion of the US 11-ETF near-zero-mean symmetric-return boundary test illuminating where Theorem 1's sign-inversion mechanism is naturally muted.

### Highest-Leverage Gaps & Revision Priorities
1. Formal mathematical error in Theorem 4 (Eq. 13): penalizing only residual variance Var_n(r_tilde^T pi_eps) omits the O(n^{-1/2}) empirical generalization error of the plug-in term f_hat(X)^T pi_eps(f(X)), falsely implying zero excess population risk in finite samples when Y = f*(X) = f_hat(X) (r_tilde = 0); empirically, Pess-Affine (beta=3) also underperforms unpenalized Affine-Ent on 9/12 real-world rows in Table 3.
2. Weak performance in realistic deployable regimes: AffineDFL loses 3/3 real-world benchmarks under DR-Est (to PFYL on OPSD GB and PGC on OPSD DK/11-ETF), ties PGC/SPO+ on 5x5 SP and Knapsack DR-Est, and wins 0/3 full-bandit rows in Table 2 (losing to SPO+ and naive ETO), while prose selectively highlights artificially half-scaled DR-Biased and pure IPW.
3. Overstated algorithmic novelty and missing baselines: l_eps(c, theta) = theta^T pi_eps(c) directly mirrors standard DR policy optimization paired with known differentiable combinatorial layers (entropic DP, Sinkhorn, perturbed argmin + standard antithetic Stein), yet omits citations and comparisons to existing affine-in-score DFL layers (QPTL, IntOpt, direct-regret perturbed optimizers).
4. Unablated or vacuous components and theoretical looseness: subspace projection P_{L(Z)} has identically zero effect on gradients for unpenalized Affine-Entropic/Perturb (beta=0) and is never ablated for Pess-Affine regret; Theorem 3(c)'s deterministic argmin bound incurs an exponential |V(Z)| factor (and omits Sinkhorn/Gaussian); and the Intro overstates Theorem 1 as holding for 'any biased f_hat' when it requires downward bias alpha < c_1*/c_2*.

### Blind Comparative Standing Notes
1. Sits second in the top tier thanks to genuinely sharp, mathematically exact refutation and Bregman Rigidity theorems backed by striking IPW and DR-Biased convergence plots, but trails Paper_08 due to a formally false Theorem 4, 0/3 real-world DR-Est wins, and 0/3 full-bandit wins.
2. Top tier (#2, borderline accept) due to its genuinely sharp, mathematically exact theoretical refutation of plug-in offline DFL (Theorems 1–2) and strong IPW/misspecified-DR convergence evidence, held back from #1 by a formally false Theorem 4, losing 3/3 real-world DR-Est benchmarks and 3/3 full-bandit regimes, and incremental algorithmic novelty.
3. Ranks second as the only other solid-accept candidate thanks to exact, high-impact refutation and Bregman-rigidity theorems (Theorems 1–2) backed by striking IPW/DR-Biased plots, but loses top spot due to a formally false Theorem 4, 0/3 real-world DR-Est wins, and overstated algorithmic novelty.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Pages | Topic Sim |
| :---: | :--- | :---: | :---: |
| 1 | Adversarial Combinatorial Semi-bandits with Graph Feedback | 18 | `0.137` |
| 2 | Automatic Reward Shaping from Confounded Offline Data | 29 | `0.074` |
| 3 | Principled Algorithms for Optimizing Generalized Metrics in Binary Classification | 22 | `0.049` |
| 4 | Mastering Multiple-Expert Routing: Realizable $H$-Consistency and Strong Guarantees for Learning to Defer | 32 | `0.075` |
| 5 | Log-Sum-Exponential Estimator for Off-Policy Evaluation and Learning | 80 | `0.137` |
| 6 | Adversarial Robustness in Two-Stage Learning-to-Defer: Algorithms and Guarantees | 27 | `0.092` |
| 7 | Decision-focused Sparse Tangent Portfolio Optimization | 18 | `0.076` |
| 8 | Linear-Core Surrogates: Smooth Loss Functions with Linear Rates for Classification and Structured Prediction | 36 | `0.116` |
| 9 | Upper-Linearizability of Online Non-Monotone DR-Submodular Maximization over Down-Closed Convex Sets | 16 | `0.121` |
| 10 | A Solver-Free Training Method for Predict-then-Optimize | 27 | `0.180` |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
