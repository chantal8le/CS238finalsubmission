"""Calendar (fixed seasonal) dosing schedules: fast exact evaluation and tuning.

A calendar rule (policies.calendar) ignores control and exposure, so from a fixed start dose its
dose path m_0, m_1, ... is deterministic. Its expected return then only needs the 3x3
distribution over (control, exposure), propagated week by week, which we do for thousands of
candidate rules at once with numpy. Results equal evaluate.evaluate() exactly
(tests/test_climate_framings.py).

Rule family: (low, high) in {(0,1), (0,2), (1,2)}, window start 0..51, length 1..51 (cyclic),
plus the three fixed doses. tune() returns the best rule for a given environment.
"""
import numpy as np

from . import config as cfg
from .rewards import DAYS_PER_YEAR, attack_qaly_loss

T = cfg.N_WEEKS


def candidate_rules():
    rules = [(lvl, lvl, 0, 0) for lvl in range(3)]                  # fixed doses
    for low, high in ((0, 1), (0, 2), (1, 2)):
        rules += [(low, high, s, L) for s in range(T) for L in range(1, T)]
    return rules


def dose_paths(rules, m0: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(doses [N, T] in effect each week, changed [N, T] = 1 if the dose moved that week)."""
    N = len(rules)
    low, high, start, length = (np.array(x) for x in zip(*rules))
    doses, changed = np.zeros((N, T), int), np.zeros((N, T), bool)
    m = np.full(N, m0)
    for t in range(T):
        target = np.where((t - start) % T < length, high, low)
        step = np.sign(target - m)
        m = m + step
        doses[:, t], changed[:, t] = m, step != 0
    return doses, changed


def evaluate_paths(clinical, env, doses, changed, c0: int = 1) -> np.ndarray:
    """Expected yearly return of each dose path (start: control c0, exposure ~ p0)."""
    N = len(doses)
    share = env.share                                             # [52, 3]
    # clinical mixture P[t, c, m, e, c'] and attack probability px[t, c', e'] (for week t)
    tables = clinical.tables                                      # [2, c, m, e, c']
    s_ce = share[:, None, None, :, None]
    Pc = (1 - s_ce) * tables[0][None] + s_ce * tables[1][None]      # [52, c, m, e, c']
    ex = clinical.exac_tables                                     # [2, c', e']
    wk = np.arange(T + 1) % T
    px = (1 - share[wk][:, None, :]) * ex[0][None] + share[wk][:, None, :] * ex[1][None]  # [53, c', e']
    U = np.asarray(cfg.UTILITY); SE = np.asarray(cfg.SIDE_EFFECT_DISUTILITY)
    cost = np.asarray(cfg.DRUG_COST_PER_WEEK); L = attack_qaly_loss()
    d = np.zeros((N, 3, 3)); d[:, c0, :] = env.p0
    ret = np.zeros(N)
    for t in range(T):
        m = doses[:, t]
        P_sel = Pc[t][:, m].transpose(1, 0, 2, 3)                 # [N, c, e, c']
        new = np.einsum("nce,ncek,ef->nkf", d, P_sel, env.P[t])    # [N, c', e']
        # reward: control & side effects & money (per path) + attack term
        sym = (1 - U[None, :] + SE[m][:, None]) / 52               # [N, c']
        money = (cost[m] + cfg.CHANGE_COST_USD * changed[:, t]) / cfg.WTP_PER_QALY
        lost = (new.sum(axis=2) * sym).sum(axis=1) + np.einsum("nkf,kf->n", new, px[t + 1]) * L + money
        ret -= DAYS_PER_YEAR * lost
        d = new
    return ret


def tune(clinical, env, m0: int = 1, c0: int = 1):
    """Best calendar rule for this patient and environment: (rule, return, all returns)."""
    rules = candidate_rules()
    doses, changed = dose_paths(rules, m0)
    rets = evaluate_paths(clinical, env, doses, changed, c0)
    i = int(np.argmax(rets))
    return rules[i], float(rets[i]), rets


def describe(rule) -> str:
    low, high, start, length = rule
    names = ("low", "medium", "high")
    if length == 0:
        return f"fixed {names[low]}"
    return f"{names[high]} weeks {start}-{(start + length - 1) % T}, {names[low]} otherwise"
