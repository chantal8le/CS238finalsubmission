"""Finite-horizon backward induction (DM book Ch 7.2 / 7.5, horizon = 52 weeks).

U_52(s) = 0
Q_t(s, a) = sum_{s'} T(s' | s, a) [ R(s, a, s') + U_{t+1}(s') ]
U_t(s) = max_a Q_t(s, a),   pi_t(s) = argmax_a Q_t(s, a)

The policy is non-stationary: the best action depends on the week, which is what lets it
anticipate the smoke season. No discounting (gamma = 1) over a one-year horizon.
"""
import itertools

import numpy as np

from . import config as cfg
from .mdp import AsthmaMDP, allowed_actions

N_K = cfg.WELL_STREAK_CAP + 1
TIE_TOL = 1e-9   # on ties prefer "maintain", then step down (fewer, cheaper changes)


def solve(mdp: AsthmaMDP):
    """Return (U, policy, Q).

    U[t, c, m, e, k]        optimal expected reward-to-go from week t (U[52] = 0)
    policy[t, c, m, e, k]   optimal action in {-1, 0, +1}
    Q[t, c, m, e, k, a+1]   action values (-inf for disallowed actions)
    """
    T = cfg.N_WEEKS
    U = np.zeros((T + 1, 3, 3, 3, N_K))
    Q = np.full((T, 3, 3, 3, N_K, 3), -np.inf)
    policy = np.zeros((T, 3, 3, 3, N_K), dtype=int)
    for t in reversed(range(T)):
        for c, m, e, k in itertools.product(range(3), range(3), range(3), range(N_K)):
            s = (c, m, e, t, k)
            for a in allowed_actions(s):
                Q[t, c, m, e, k, a + 1] = sum(
                    p * (r + U[(t + 1,) + (s2[0], s2[1], s2[2], s2[4])])
                    for s2, (p, r) in mdp.transition(s, a).items())
            q = Q[t, c, m, e, k]
            best = q.max()
            for a in (0, -1, 1):                      # tie-break order
                if q[a + 1] >= best - TIE_TOL:
                    policy[t, c, m, e, k] = a
                    break
            U[t, c, m, e, k] = best
    return U, policy, Q


def as_policy(policy_table):
    """Wrap the table as a state -> action function usable by mdp.rollout."""
    def pi(state):
        c, m, e, t, k = state
        return int(policy_table[t, c, m, e, k])
    return pi
