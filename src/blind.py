"""Exposure-blind policy: one that sees control, dose, week and streak, but NOT this week's exposure.

Solved as an MDP in which exposure is replaced by its marginal distribution for that week of the
year, mu_t(e) = P(exposure = e in week t) under the environment chain (p0 propagated through
P_env). Its transitions do not depend on the current exposure, so its policy doesn't either.
Evaluated in the true model it is a feasible exposure-blind policy, so

    value of exposure information (VOI) = U(optimal) - U(blind)  >= 0.

The best possible blind policy could also infer exposure from the control history (a POMDP), so
this VOI is an upper bound on what exposure monitoring adds beyond what control reveals.
"""
import numpy as np

from .mdp import AsthmaMDP, apply_action, next_streak
from .rewards import reward


def exposure_marginals(env) -> np.ndarray:
    """mu[t, e] for t = 0..52 (week 52 = next year's week 0)."""
    mu = np.zeros((53, 3))
    mu[0] = env.p0
    for t in range(52):
        mu[t + 1] = mu[t] @ env.P[t]
    return mu


class BlindMDP(AsthmaMDP):
    """Same clinical model and reward, exposure averaged out with mu_t."""

    def __post_init__(self):
        super().__post_init__()
        self.mu = exposure_marginals(self.env_probs)

    def transition(self, state, action):
        c, m, e, t, k = state
        m2 = apply_action(m, action)
        pc = sum(self.mu[t, x] * self.clinical.clinical_probs(c, m2, x, self.share(x, t)) for x in range(3))
        px = [sum(self.mu[t + 1, x] * self.clinical.exacerbation_prob(c2, x, self.share(x, t + 1))
                  for x in range(3)) for c2 in range(3)]
        out = {}
        for c2 in range(3):
            for e2 in range(3):
                p = pc[c2] * self.mu[t + 1, e2]
                if p > 0:
                    out[(c2, m2, e2, t + 1, next_streak(k, c2))] = (p, reward(action, c2, m2, px[c2]))
        return out
