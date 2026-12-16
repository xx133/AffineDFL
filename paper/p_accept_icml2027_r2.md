# P-Accept Evaluation Report: main.pdf

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.108`

## Executive Verdict & Positioning

### Positioning: **Strong Accept**  |  $P(\text{Accept}) = \mathbf{93.6\%}$ *(90% CI: [82.9%, 98.4%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{77.8\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **93.6%** *(90% CI: 82.9%–98.4%)* | **3.47×** the ICML 2027 base rate (27.0%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **77.8%** *(90% CI: 66.0%–87.6%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+3.68` log-odds lift) | Cutoffs at ICML 2027: Rej `<11%` · B-Rej `<23%` · B-Acc `<47%` · Acc `<76%` · Strong `≥76%` |
| **Target Venue** | **ICML 2027** ($\pi_v = 27.0\%$) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `antigravity:gemini-4-neon` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `97.4%` · Direct Pairwise `75.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted ICML 2027 Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Methodology** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Overall** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+2.998`
- **Cohort-Anchored Relative Score Z-Score:** `+2.20` (candidate `7.10` vs. ref mean `3.72`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.67` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `icml26_online_dr_submodular` | **WIN** | `+2.0` | Although Paper_B's core 1/e-linearizability theorem is a genuine and elegant theoretical breakthrough, its pure-theory contribution is thin beyond Theorem 1 and severely undermined by false and three-way contradictory bandit theorems (Proposition 6 vs. Proposition 7 vs. Table 1), a proof slip inside Theorem 1, and missing regularity assumptions. Paper_A wins clearly (+2) because its core impossibility and breakdown theorems (Theorems 1-2, Corollary 1) are mathematically airtight and broadly impactful for offline decision-focused learning, and are backed by honest, thorough real-world and synthetic validation despite modest algorithmic novelty over QPTL and a secondary mismatch in projected pessimism. |
| `icml26_linear_core_surrogates` | **WIN** | `+3.0` | Paper_A is a clear tier above Paper_B: its closed-form breakdown theorems and structural trilemma deliver an airtight, genuinely surprising theoretical contribution that overturns an influential offline DFL prescription and is backed by broad multi-polytope and real-world experiments. By contrast, Paper_B repackages classical smoothed-hinge ideas under overstated novelty while suffering from multiple first-principles mathematical contradictions, a broken C2 example, a flawed structured variance/complexity claim, and an under-controlled empirical study with an inverted mechanistic explanation. |
| `icml25_confounded_offline_reward` | **WIN** | `+3.0` | Paper_A is decisively stronger (a full tier above) because its core negative and structural impossibility theorems (Theorems 1-2) are mathematically rigorous, genuinely surprising, and practically consequential for offline partial-feedback DFL, backed by substantial multi-polytope and real-world validation. In contrast, Paper_B suffers from fundamental mathematical flaws that break both its causal upper-bound construction (skipping unvisited actions) and its flagship gap-dependent regret guarantee (Definition 4.3, Lemma 4.4, and Algorithm 1's clipping/bonus), compounded by narrow tabular experiments with a crippled baseline. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A senior PC member would support this paper as a solid accept primarily for its sharp theoretical diagnosis—exposing exact phase-transition and oracle-nuisance failures in Hu et al. (2024)'s plug-in DFL prescription and framing a clean Convexity–Consistency Trilemma that inverts full-feedback DFL wisdom. However, it falls short of strong-champion or best-paper caliber because the proposed affine solvers are largely unifying/classical layers (where existing 2019 QPTL already matches or beats Affine-Entropic on OPSD yet is omitted from most benchmarks), realistic cross-fitted DR-Est gains are modest/mixed, and the eponymous subspace projection fails to improve optimization.
- **Veto Risk / Fatal Flaw Audit (`minor`):** No major technical or novelty veto flaws observed; the central theoretical diagnosis and impossibility trilemma are sound and empirically confirmed. The biggest non-fatal vulnerabilities are incremental solver novelty (with existing affine layers like QPTL omitted from 4/6 benchmarks yet beating Affine-Entropic on OPSD), weak/mixed gains under realistic cross-fitted DR-Est (including 0/4 wins on OPSD DK), and an internal contradiction where Algorithm 1 projects residuals inside pessimism despite Section 5.4 showing this degrades regret by 6.0%.

### Where Your Draft Beats Accepted Peers
- Sharp, exact theoretical refutation of Hu et al. (2024)'s plug-in DFL prescription (Theorem 1 & Corollary 1), including closed-form wrong-arm phase transitions at e1 = 0.50, h-invariant breakdown of PGC, and oracle-exact (f-hat = f*, e-hat = e*) breakdown under i.i.d. right-skewed noise that cancels symmetrically in full feedback (verified to three decimals in Fig. 1).
- Clean Convexity–Consistency Trilemma (Theorem 2) that explains a genuine structural inversion between full-feedback DFL (which favors convex surrogates) and offline partial-feedback DFL (where only non-convex affine-in-score smoothed decision layers preserve Neyman-orthogonal double robustness).
- Decisive empirical demonstration of asymptotic divergence vs. monotone convergence under misspecified-outcome DR and IPW across multiple polytopes (Fig. 2a–b: SPO+ diverging 71.0% -> 77.2% while Affine-Entropic drops to 18.96%; Fig. 3b: 5.0x IPW reduction on 5x5 Bipartite Matching; Table 3: 2.3x–3.1x IPW/DR-Biased reduction on OPSD GB).
- Commendable transparency in testing several failure/boundary modes directly, including existing QPTL validation on OPSD, cold-start MLP soft-min saturation (9.46% -> 5.19% with symmetric Bregman MSE warm-start), the near-zero-mean 11-ETF boundary case, and the ablation exposing that subspace projection harms pessimism gradients.

### Highest-Leverage Gaps & Revision Priorities
1. Missing existing affine-in-score baselines (QPTL, IntOpt, direct-regret perturbed optimizers of Dalle et al. 2022) across Table 2 (5x5 SP), Fig. 3 (Knapsack/Matching), and US 11-ETF, even though existing 2019 QPTL outperforms Affine-Entropic on 3/8 OPSD settings (GB IPW 12.90% vs. 13.94%, DK DR-Lin 4.85% vs. 5.35%, DK DR-Est 5.03% vs. 5.41%) and ties on 2/8, leaving the algorithmic value-add over prior affine layers under-proven.
2. Headline 2.4x–5.0x gains are concentrated in pure IPW and artificially halved DR-Biased (0.5 f-hat) regimes, whereas under realistic cross-fitted DR-Est the proposed solvers largely tie or lose to PGC, PFYL, QPTL, or SPO+ on 5 of 6 evaluated non-matching benchmarks, and Affine-Entropic wins 0/4 rows on OPSD DK (losing DR-Biased and IPW to ETO, 11.78% vs. 12.27% and 16.35% vs. 21.46%, contrary to Fig. 4 caption spin).
3. Internal contradiction on the eponymous 'Subspace-Projected' mechanism: P_L(Z) is a mathematical no-op for unpenalized (beta = 0) gradients of both Affine-Entropic and Affine-Perturb (variance 152.21 vs. 152.21) and actively hurts pessimistic (beta > 0) optimization by +6.0% regret (34.40% unprojected vs. 40.48% projected in Sec. 5.4), directly contradicting Algorithm 1 line 3.
4. Incomplete and fragile Empirical-Bernstein pessimism (Pess-Affine): Algorithm 1 omits pessimism for black-box Affine-Perturb despite Table 1's check mark; mini-batch variance estimation mismatches Theorem 4's full-sample global-ERM bound; and hand-tuned beta (ranging 0 to 8 across tables) degrades OPSD accuracy (beta = 1.2), shows overlapping SE bands in Fig. 5a, and still loses to ETO on Full-Bandit ISW-B (47.92% vs. 44.36%).

### Blind Comparative Standing Notes
1. Runner-up solid accept offering a sharp, empirically verified theoretical diagnosis and Convexity-Consistency Trilemma refuting plug-in offline DFL, but ranked below Paper_08 because its affine solvers are largely incremental over existing 2019 QPTL, its eponymous subspace projection degrades pessimism, and realistic DR-Est gains largely vanish.
2. Top-tier solid accept anchored by a sharp, empirically verified theoretical refutation of plug-in offline DFL and an illuminating Convexity-Consistency Trilemma, ranking just behind Paper_07 because its solver contribution is largely redundant with existing QPTL (omitted from most tasks), its eponymous subspace projection hurts pessimism by 6%, and realistic DR-Est gains are flat.
3. Strong second-place solid accept anchored by a sharp, empirically confirmed theoretical refutation of plug-in offline DFL and Convexity–Consistency Trilemma, held back from #1 by largely unifying solver novelty (where 2019 QPTL matches or beats it on OPSD yet is omitted elsewhere), weak DR-Est gains, and a self-defeating subspace projection.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Pages | Topic Sim |
| :---: | :--- | :---: | :---: |
| 1 | Adversarial Combinatorial Semi-bandits with Graph Feedback | 18 | `0.146` |
| 2 | Automatic Reward Shaping from Confounded Offline Data | 29 | `0.073` |
| 3 | Principled Algorithms for Optimizing Generalized Metrics in Binary Classification | 22 | `0.048` |
| 4 | Mastering Multiple-Expert Routing: Realizable $H$-Consistency and Strong Guarantees for Learning to Defer | 32 | `0.076` |
| 5 | Log-Sum-Exponential Estimator for Off-Policy Evaluation and Learning | 80 | `0.130` |
| 6 | Adversarial Robustness in Two-Stage Learning-to-Defer: Algorithms and Guarantees | 27 | `0.101` |
| 7 | Decision-focused Sparse Tangent Portfolio Optimization | 18 | `0.084` |
| 8 | Linear-Core Surrogates: Smooth Loss Functions with Linear Rates for Classification and Structured Prediction | 36 | `0.117` |
| 9 | Upper-Linearizability of Online Non-Monotone DR-Submodular Maximization over Down-Closed Convex Sets | 16 | `0.127` |
| 10 | A Solver-Free Training Method for Predict-then-Optimize | 27 | `0.184` |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
