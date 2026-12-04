"""Weekly reward.

Default ("qaly" mode): minus the quality-adjusted life DAYS lost that week, with every term
taken from published utilities or converted from dollars with a willingness-to-pay threshold.
See config.py for sources. "points" mode keeps the original hand-picked weights.
"""
from . import config as cfg

DAYS_PER_YEAR = 365.0


def attack_qaly_loss() -> float:
    """Extra QALYs lost per attack, beyond the week's control-level utility."""
    u_attack = ((1 - cfg.HOSPITAL_FRACTION) * cfg.ATTACK_UTILITY
                + cfg.HOSPITAL_FRACTION * cfg.HOSPITAL_UTILITY)
    return max(cfg.UTILITY[2] - u_attack, 0.0) * cfg.ATTACK_WEEKS / 52


def reward(action: int, next_control: int, next_med: int, p_exac: float) -> float:
    """Expected reward for one week (uses P(X), so simulator and DP see the same value)."""
    changed = action != 0
    if cfg.REWARD_MODE == "points":
        return -(cfg.W_EXAC * p_exac + cfg.SYMPTOM_COST[next_control]
                 + cfg.MED_COST[next_med] + cfg.CHANGE_COST * changed)
    qaly_lost = ((1 - cfg.UTILITY[next_control] + cfg.SIDE_EFFECT_DISUTILITY[next_med]) / 52
                 + p_exac * attack_qaly_loss()
                 + (cfg.DRUG_COST_PER_WEEK[next_med] + cfg.CHANGE_COST_USD * changed)
                 / cfg.WTP_PER_QALY)
    return -DAYS_PER_YEAR * qaly_lost
