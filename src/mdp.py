"""The asthma MDP: state, actions, transitions, and a sampling simulator.

State s = (c, m, e, t, k)
  c  asthma control      0 well, 1 partly, 2 poorly
  m  medication level    0 low, 1 medium, 2 high (in effect during week t)
  e  exposure            0 low, 1 medium, 2 high (observed before deciding)
  t  week                0..51; t = 52 is terminal
  k  consecutive well-controlled weeks, capped at WELL_STREAK_CAP
     (only needed so a GINA-style "step down after 3 months" rule stays Markov)

Action a in {-1, 0, +1}: step down, maintain, step up.

Timing within one week:
  1. observe (c, m, e, t, k); choose a; m' = m + a takes effect immediately
  2. c' ~ P(c' | c, m', e)          (clinical, uses this week's exposure)
  3. e' ~ P(e' | e, t)              (environment, independent of medication)
  4. attack during the new week with P(X | c', e'); reward uses that probability
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from . import config as cfg
from .clinical_model import ClinicalModel
from .environment_model import EnvironmentModel
from .rewards import reward

ACTIONS = (-1, 0, 1)
State = Tuple[int, int, int, int, int]


def apply_action(m: int, a: int) -> int:
    return m + a


def valid_actions(state: State) -> List[int]:
    """Only bounds for now. Add clinical constraints here (they must use the state only)."""
    _, m, *_ = state
    return [a for a in ACTIONS if 0 <= m + a <= 2]


def allowed_actions(state: State) -> List[int]:
    """Actions the optimizer may choose: the bounds plus clinical constraints (config)."""
    acts = valid_actions(state)
    if cfg.STEP_DOWN_REQUIRES_WELL and state[0] != 0:
        acts = [a for a in acts if a != -1]
    return acts


def next_streak(k: int, next_control: int) -> int:
    return min(k + 1, cfg.WELL_STREAK_CAP) if next_control == 0 else 0


def is_terminal(state: State) -> bool:
    return state[3] >= cfg.N_WEEKS


@dataclass
class AsthmaMDP:
    clinical: ClinicalModel
    env_probs: callable = None   # defaults to Eva's recent-period P_env

    def __post_init__(self):
        if self.env_probs is None:
            self.env_probs = EnvironmentModel("recent")

    def transition(self, state: State, action: int) -> Dict[State, Tuple[float, float]]:
        """Full distribution: {next_state: (probability, reward)}. For DP solvers."""
        if action not in valid_actions(state):
            raise ValueError(f"action {action} not allowed in {state}")
        c, m, e, t, k = state
        m2 = apply_action(m, action)
        pc = self.clinical.clinical_probs(c, m2, e, self.share(e, t))
        pe = self.env_probs(e, t)
        out = {}
        for c2 in range(3):
            for e2 in range(3):
                p = pc[c2] * pe[e2]
                if p == 0:
                    continue
                r = reward(action, c2, m2, self.clinical.exacerbation_prob(c2, e2, self.share(e2, t + 1)))
                out[(c2, m2, e2, t + 1, next_streak(k, c2))] = (p, r)
        return out

    def share(self, exposure: int, week: int) -> float:
        """Smoke share of this exposure level in this week (0 = treat as pollen if unknown)."""
        f = getattr(self.env_probs, "smoke_share", None)
        return f(exposure, week) if f is not None else 0.0

    def expected_reward(self, state: State, action: int) -> float:
        return sum(p * r for p, r in self.transition(state, action).values())

    def step(self, state: State, action: int, rng: np.random.Generator):
        """Sample one week. Returns (next_state, reward, info) with a sampled attack."""
        c, m, e, t, k = state
        m2 = apply_action(m, action)
        if action not in valid_actions(state):
            raise ValueError(f"action {action} not allowed in {state}")
        c2 = rng.choice(3, p=self.clinical.clinical_probs(c, m2, e, self.share(e, t)))
        e2 = rng.choice(3, p=self.env_probs(e, t))
        p_x = self.clinical.exacerbation_prob(c2, e2, self.share(e2, t + 1))
        attack = bool(rng.random() < p_x)
        r = reward(action, c2, m2, p_x)
        s2 = (int(c2), m2, int(e2), t + 1, next_streak(k, c2))
        return s2, r, {"exacerbation": attack, "p_exacerbation": p_x}

    def rollout(self, policy, start: State = (1, 1, 0, 0, 0), seed: int = 0,
                exposure_path=None):
        """Simulate 52 weeks under policy(state) -> action. Returns a list of week records.

        exposure_path: optional length-52 sequence of real weekly exposure levels (e.g. one
        year from Eva's eugene_weekly_exposure.csv). Then e follows that year instead of
        being sampled, and start's e is replaced by exposure_path[0].
        """
        rng = np.random.default_rng(seed)
        s, log = start, []
        if exposure_path is not None:
            s = (s[0], s[1], int(exposure_path[0]), s[3], s[4])
        while not is_terminal(s):
            a = policy(s)
            s2, r, info = self.step(s, a, rng)
            if exposure_path is not None and s2[3] < cfg.N_WEEKS:
                e2 = int(exposure_path[s2[3]])
                info["p_exacerbation"] = self.clinical.exacerbation_prob(s2[0], e2, self.share(e2, s2[3]))
                r = reward(a, s2[0], s2[1], info["p_exacerbation"])
                info["exacerbation"] = bool(rng.random() < info["p_exacerbation"])
                s2 = (s2[0], s2[1], e2, s2[3], s2[4])
            log.append({"week": s[3], "c": s[0], "m": s[1], "e": s[2], "k": s[4],
                        "action": a, "reward": r, **info})
            s = s2
        return log
