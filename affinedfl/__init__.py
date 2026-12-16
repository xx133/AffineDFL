"""AffineDFL: Affine-in-Score Decision-Focused Learning for Offline Partial-Feedback CLO."""
from .oracles import (
    SimplexOracle,
    DAGShortestPathOracle,
    BipartiteMatchingOracle,
    KnapsackOracle,
    EnergyShiftSchedulingOracle,
)
from .scores import compute_semibandit_scores, compute_bandit_scores, project_to_subspace
from .trainers import train_clo_policy, evaluate_clo_policy
