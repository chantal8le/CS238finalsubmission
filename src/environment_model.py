"""Environment model: Eva's Eugene, OR exposure chain (P_env): wildfire smoke + pollen.

P_env[w, e, e'] = P(exposure in week w+1 = e' | exposure in week w = e), weeks 0-51 with
week 0 starting Jan 1. Built by Eva's env/transitions.py + env/scenarios.py into
data/processed/p_env.npz, which is read in place (no copy).

Exposure = max(smoke level, pollen level) that week; pollen is real NAB data (env/pollen.py).
smoke_share[w, e] = P(level e in week w comes from smoke rather than pollen), fitted per period /
scenario, lets the clinical model use smoke- or pollen-specific effects.
Smoke levels (weekly, from daily PM2.5 in the Jun 15 - Oct 31 fire window):
  High = >= 1 day > 30 ug/m3, Moderate = otherwise >= 1 day > 9, Low = otherwise.
"""
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
# In the shared repo, read Eva's file in place; the standalone copy keeps it in data/.
P_ENV_PATH = next((p for p in (_ROOT / "data" / "processed" / "p_env.npz",
                               _ROOT / "data" / "p_env.npz") if p.exists()),
                  _ROOT / "data" / "processed" / "p_env.npz")
PERIODS = ("historical", "recent", "all",   # real smoke: 2003-2014, 2015-2025, 2003-2025
           "future_moderate", "future_severe")  # Eva's scenarios built from recent years


def load_p_env(period: str = "recent", path: Path = P_ENV_PATH):
    """Return (P_env (52,3,3), p0 (3,)) -- same as Eva's env.transitions.load_p_env."""
    with np.load(path) as z:
        return z[f"P_env_{period}"], z[f"p0_{period}"]


class EnvironmentModel:
    def __init__(self, period: str = "recent", path: Path = P_ENV_PATH):
        self.period = period
        self.P, self.p0 = load_p_env(period, path)
        with np.load(path) as z:
            key = f"smoke_share_{period}"
            if key not in z:
                raise KeyError(f"{key} missing from {path.name}: rerun env/transitions.py and env/scenarios.py")
            self.share = z[key]

    def smoke_share(self, exposure: int, week: int) -> float:
        """P(exposure level in this week comes from smoke). Week 52 = next year's week 0."""
        return float(self.share[week % len(self.share), exposure])

    def environment_probs(self, exposure: int, week: int) -> np.ndarray:
        """P(next_exposure | exposure, week)."""
        return self.P[week, exposure]

    __call__ = environment_probs


def environment_probs(exposure: int, week: int) -> np.ndarray:
    """Module-level default (recent period), kept for backwards compatibility."""
    return _DEFAULT(exposure, week)


_DEFAULT = EnvironmentModel("recent")
