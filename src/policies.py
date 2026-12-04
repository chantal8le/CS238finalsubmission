"""Baseline policies to compare against the DP-optimal policy. Each maps state -> action."""
from . import config as cfg


def guideline(state):
    """GINA-inspired: step up if poorly controlled; step down after STEP_DOWN_WEEKS well weeks."""
    c, m, e, t, k = state
    if c == 2 and m < 2:
        return 1
    if c == 0 and k >= cfg.STEP_DOWN_WEEKS and m > 0:
        return -1
    return 0


def maintain(state):
    return 0


def fixed(level):
    """Move to `level` and stay there."""
    def policy(state):
        m = state[1]
        return (level > m) - (level < m)
    return policy


def calendar(start: int, length: int, high: int = 2, low: int = 1):
    """Calendar rule: target `high` in the `length` weeks from week `start` (cyclic, so a window
    can run Dec -> Jan), `low` otherwise; move one dose level per week toward the target.
    Ignores control and exposure: a fixed seasonal schedule."""
    def policy(state):
        target = high if (state[3] - start) % 52 < length else low
        m = state[1]
        return (target > m) - (target < m)
    return policy


def seasonal(start: int = 9, length: int = 20, high: int = 2, low: int = 1):
    """Pre-seasonal step-up: high in weeks 9-28 (early Mar - mid Jul), medium otherwise.

    The window is where High exposure is likely in Eugene's historical record (P(High) >= ~0.35,
    almost all NAB pollen). Smoke weeks (late Jul - Oct) are rarely High (P < 0.05 per week).
    A window tuned per patient is in src/calendar.py.
    """
    return calendar(start, length, high, low)
