"""Exact policy evaluation by propagating the state distribution forward through the year.

Gives the same expected values as averaging infinitely many simulated years (mdp.rollout),
without Monte Carlo noise, so small differences between policies and scenarios are reliable.
"""
import numpy as np

from . import config as cfg
from .mdp import AsthmaMDP, next_streak

N_K = cfg.WELL_STREAK_CAP + 1
POLLEN_WEEKS = range(0, 28)    # Jan - mid-Jul: NAB High weeks are ~all pollen here
SMOKE_WEEKS = range(28, 44)    # mid-Jul - Oct: High weeks are mostly wildfire smoke


def evaluate(mdp: AsthmaMDP, policy, start=(1, 1, 0, 0, 0), by_week: bool = False) -> dict:
    """Expected yearly outcomes of `policy(state) -> action` from `start` (c, m, e, t, k).

    If start's exposure is None, week-0 exposure is drawn from the environment's p0.
    Attacks are split by the source of the exposure in the week they happen (smoke share).
    by_week=True adds arrays of length 52: dose_by_week (expected dose level in effect),
    high_dose_by_week (P(dose = high)) and high_exposure_by_week (P(exposure = High)).
    """
    c0, m0, e0, _, k0 = start
    dist = np.zeros((3, 3, 3, N_K))
    if e0 is None:
        dist[c0, m0, :, k0] = mdp.env_probs.p0
    else:
        dist[c0, m0, e0, k0] = 1.0
    out = dict(ret=0.0, attacks=0.0, attacks_smoke=0.0, attacks_pollen_or_low=0.0,
               well=0.0, poorly=0.0, med=0.0, changes=0.0, high_weeks=0.0,
               med_pollen_season=0.0, med_smoke_season=0.0, high_dose_weeks=0.0)
    weekly = np.zeros((3, cfg.N_WEEKS))
    for t in range(cfg.N_WEEKS):
        new = np.zeros_like(dist)
        for c, m, e, k in zip(*np.nonzero(dist)):
            p_s = dist[c, m, e, k]
            s = (int(c), int(m), int(e), t, int(k))
            a = policy(s)
            m2 = m + a
            out["changes"] += p_s * (a != 0)
            out["med"] += p_s * m2
            out["high_dose_weeks"] += p_s * (m2 == 2)
            weekly[:, t] += p_s * np.array([m2, m2 == 2, e == 2])
            if t in POLLEN_WEEKS:
                out["med_pollen_season"] += p_s * m2 / len(POLLEN_WEEKS)
            if t in SMOKE_WEEKS:
                out["med_smoke_season"] += p_s * m2 / len(SMOKE_WEEKS)
            out["high_weeks"] += p_s * (e == 2)
            for (c2, _, e2, _, k2), (p, r) in mdp.transition(s, a).items():
                w = p_s * p
                new[c2, m2, e2, k2] += w
                share = mdp.share(e2, t + 1)
                px = mdp.clinical.exacerbation_prob(c2, e2, share)
                out["ret"] += w * r
                out["attacks"] += w * px
                out["attacks_smoke"] += w * px * share
                out["well"] += w * (c2 == 0)
                out["poorly"] += w * (c2 == 2)
        dist = new
    out["attacks_pollen_or_low"] = out["attacks"] - out["attacks_smoke"]
    out["med"] /= cfg.N_WEEKS
    if by_week:
        out["dose_by_week"], out["high_dose_by_week"], out["high_exposure_by_week"] = weekly
    return out
