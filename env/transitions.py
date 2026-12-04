"""Estimate week-to-week exposure transition probabilities P_env and initial distribution p0.

P_env[w, e, e'] = P(exposure in week w+1 = e' | exposure in week w = e), shape (52, 3, 3),
levels 0 = Low, 1 = Moderate, 2 = High. P_env[51] is the transition from week 51 into week 0
of the next year, so the chain wraps around the year.
p0[e] = P(exposure in week 0 = e).

Estimation:
    - Count observed transitions (year, w) -> (year, w+1), including week 51 -> next year's week 0.
      Pairs with a missing week are dropped.
    - Weeks are pooled into seasonal bins of `bin_width` weeks (default 4): every week in a bin
      shares one 3x3 matrix, estimated from all transitions starting in that bin.
    - Smoothing is hierarchical, so rare events (High smoke) are not invented where they never
      happen (e.g. winter, which is Low by construction for wildfire smoke):
          global[e]     = all years, all weeks, plus `alpha` added to every cell
          pooled[b, e]  = (counts over all years in bin b + k * global[e])      / (n + k)
          period[b, e]  = (counts over the period in bin b + k * pooled[b, e])  / (n + k)
      `alpha` is the "smoothing count" (default 0.5); `k` is the prior weight in pseudo-
      observations (default 2). Rows with no data fall back to the level above them.

Periods: historical = 2003-2014, recent = 2015-2025 (and `all` = 2003-2025).
Future scenarios (future_moderate, future_severe) are built from these in env/scenarios.py (TODO).

Usage (from the repo root):
    python3 env/transitions.py
    python3 env/transitions.py --bin-width 2 --alpha 1 --k 4

Input:  data/processed/eugene_weekly_exposure.csv (column `exposure`, from env/discretize.py)
Output: data/processed/p_env.npz   (P_env_<period>, p0_<period>, and smoke_share_<period>:
        the share of each week's Moderate / High exposure that comes from smoke, not pollen)

Teammates can load it with:
    from env.transitions import load_p_env
    P, p0 = load_p_env("historical")   # P: (52, 3, 3), p0: (3,)
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
WEEKLY_PATH = REPO_ROOT / "data" / "processed" / "eugene_weekly_exposure.csv"
P_ENV_PATH = REPO_ROOT / "data" / "processed" / "p_env.npz"

N_WEEKS, N_LEVELS = 52, 3
LEVEL_NAMES = ["Low", "Moderate", "High"]
PERIODS = {"historical": (2003, 2014), "recent": (2015, 2025), "all": (2003, 2025)}
DEFAULTS = dict(bin_width=4, alpha=0.5, k=2.0)


def transition_pairs(weekly: pd.DataFrame, column: str = "exposure") -> pd.DataFrame:
    """One row per observed (from_year, week, e -> e') transition, including Dec -> Jan."""
    s = weekly.set_index(["year", "week"])[column].sort_index()
    nxt = s.copy()
    # Shift each (year, week) to the label of the week before it, so it lines up as "next".
    nxt.index = pd.MultiIndex.from_tuples(
        [(y, w - 1) if w > 0 else (y - 1, N_WEEKS - 1) for y, w in nxt.index], names=["year", "week"])
    pairs = pd.DataFrame({"e": s, "e_next": nxt.reindex(s.index)}).dropna().astype(int)
    return pairs.reset_index()


def count_matrix(pairs: pd.DataFrame, bin_width: int) -> np.ndarray:
    n_bins = -(-N_WEEKS // bin_width)
    counts = np.zeros((n_bins, N_LEVELS, N_LEVELS))
    np.add.at(counts, (pairs["week"] // bin_width, pairs["e"], pairs["e_next"]), 1)
    return counts


def shrink(counts: np.ndarray, prior: np.ndarray, k: float) -> np.ndarray:
    """(counts + k * prior) / (n + k), row-wise; prior broadcasts against counts."""
    n = counts.sum(axis=-1, keepdims=True)
    return (counts + k * prior) / (n + k)


def week0_counts(weekly: pd.DataFrame, column: str) -> np.ndarray:
    wk0 = weekly.loc[weekly["week"] == 0, column].dropna()
    return np.bincount(wk0.astype(int), minlength=N_LEVELS).astype(float)


def fit_chain(data: pd.DataFrame, prior: pd.DataFrame, *, column: str = "exposure",
              bin_width: int = DEFAULTS["bin_width"], alpha: float = DEFAULTS["alpha"],
              k: float = DEFAULTS["k"]) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit (P, p0) to the weekly series in `data`, smoothed toward the chain fit to `prior`.

    `prior` supplies the global and pooled-bin levels of the hierarchy (normally all real
    years; in validation, all years except the held-out ones). Returns (P, p0, n_pairs).
    """
    prior_counts = count_matrix(transition_pairs(prior, column), bin_width)
    glob = prior_counts.sum(axis=0) + alpha
    glob /= glob.sum(axis=1, keepdims=True)                         # (3, 3)
    pooled = shrink(prior_counts, glob[None], k)                     # (bins, 3, 3)

    pairs = transition_pairs(data, column)
    P_bins = shrink(count_matrix(pairs, bin_width), pooled, k)
    P = P_bins[np.arange(N_WEEKS) // bin_width]                      # expand bins -> weeks

    # p0: week-0 counts shrunk toward the prior's week-0 distribution (no uniform smoothing,
    # so a level never seen in week 0, e.g. High wildfire smoke in January, keeps probability 0).
    p0_prior = week0_counts(prior, column)
    p0_prior /= p0_prior.sum()
    p0 = shrink(week0_counts(data, column), p0_prior, k)
    return P, p0, len(pairs)


def source_counts(weekly: pd.DataFrame, bin_width: int) -> tuple[np.ndarray, np.ndarray]:
    """Per (bin, level): weeks whose exposure level came from smoke, and all weeks at that level.

    A week where smoke and pollen are both at the exposure level counts half to each.
    """
    d = weekly.dropna(subset=["exposure", "smoke_level", "pollen_level"])
    e = d["exposure"].astype(int).to_numpy()
    smoke = (d["smoke_level"].to_numpy() == e).astype(float)
    pollen = (d["pollen_level"].to_numpy() == e).astype(float)
    from_smoke = np.where(smoke + pollen > 0, smoke / np.maximum(smoke + pollen, 1), 0.0)
    n_bins = -(-N_WEEKS // bin_width)
    num, den = np.zeros((n_bins, N_LEVELS)), np.zeros((n_bins, N_LEVELS))
    b = d["week"].astype(int).to_numpy() // bin_width
    np.add.at(num, (b, e), from_smoke)
    np.add.at(den, (b, e), 1.0)
    return num, den


def fit_smoke_share(data: pd.DataFrame, prior: pd.DataFrame, *, bin_width: int, k: float) -> np.ndarray:
    """smoke_share[w, e] = P(this week's exposure level e comes from wildfire smoke | week w).

    The rest comes from pollen. Exposure is max(smoke, pollen), so the clinical model uses this
    to apply smoke- or pollen-specific effects without adding the source to the MDP state.
    Smoothed like P_env: period bin -> all-years bin -> all-years level (k pseudo-weeks each).
    Level 0 (Low) has no exposure effect, so its share is irrelevant; it is set to 0.
    """
    pn, pd_ = source_counts(prior, bin_width)
    glob = (pn.sum(axis=0) + 0.5) / (pd_.sum(axis=0) + 1.0)            # (levels,)
    pooled = (pn + k * glob) / (pd_ + k)
    n, d = source_counts(data, bin_width)
    share = (n + k * pooled) / (d + k)
    share[:, 0] = 0.0
    return share[np.arange(N_WEEKS) // bin_width]


def estimate(weekly: pd.DataFrame, *, bin_width: int, alpha: float, k: float,
             column: str = "exposure") -> dict[str, np.ndarray]:
    out = {}
    for name, (y0, y1) in PERIODS.items():
        sub = weekly[weekly["year"].between(y0, y1)]
        P, p0, n = fit_chain(sub, weekly, column=column, bin_width=bin_width, alpha=alpha, k=k)
        out[f"P_env_{name}"], out[f"p0_{name}"], out[f"n_pairs_{name}"] = P, p0, np.array(n)
        out[f"smoke_share_{name}"] = fit_smoke_share(sub, weekly, bin_width=bin_width, k=k)
    out["bin_width"], out["alpha"], out["k"] = np.array(bin_width), np.array(alpha), np.array(k)
    out["pollen_source"] = np.array(",".join(sorted(weekly.get("pollen_source", pd.Series(["none"]))
                                                     .dropna().astype(str).unique())))
    return out


def expected_weeks_per_level(P: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Expected number of weeks per year at each level when simulating from p0 through P."""
    dist, total = p0.copy(), p0.copy()
    for w in range(N_WEEKS - 1):
        dist = dist @ P[w]
        total += dist
    return total


def load_p_env(period: str = "historical", path: Path = P_ENV_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Return (P_env, p0) for a period or scenario: P_env (52, 3, 3), p0 (3,).

    Periods: historical, recent, all (env/transitions.py).
    Scenarios: future_moderate, future_severe (env/scenarios.py).
    """
    with np.load(path) as z:
        key = f"P_env_{period}"
        if key not in z:
            have = sorted(k[len("P_env_"):] for k in z.files if k.startswith("P_env_"))
            hint = " Run python3 env/scenarios.py first." if period.startswith("future") else ""
            raise KeyError(f"'{period}' not in {path.name}; available: {have}.{hint}")
        return z[key], z[f"p0_{period}"]


def load_smoke_share(period: str = "historical", path: Path = P_ENV_PATH) -> np.ndarray:
    """smoke_share[w, e] (52, 3): share of level-e weeks in week w that come from smoke."""
    with np.load(path) as z:
        key = f"smoke_share_{period}"
        if key not in z:
            raise KeyError(f"{key} not in {path.name}; rerun env/transitions.py and env/scenarios.py.")
        return z[key]


def print_report(res: dict, weekly: pd.DataFrame) -> None:
    for name, (y0, y1) in PERIODS.items():
        P, p0 = res[f"P_env_{name}"], res[f"p0_{name}"]
        assert np.allclose(P.sum(axis=2), 1) and np.isclose(p0.sum(), 1)
        obs = (weekly[weekly["year"].between(y0, y1)]
               .groupby("year")["exposure"].value_counts().unstack(fill_value=0)
               .reindex(columns=range(N_LEVELS), fill_value=0).mean())
        exp = expected_weeks_per_level(P, p0)
        print(f"\n{name} ({y0}-{y1}), {int(res[f'n_pairs_{name}'])} transitions")
        print("  weeks/year   " + "  ".join(f"{l:>8}" for l in LEVEL_NAMES))
        print("  observed     " + "  ".join(f"{v:8.2f}" for v in obs))
        print("  model        " + "  ".join(f"{v:8.2f}" for v in exp))

    bw = int(res["bin_width"])
    print(f"\nP(next week High) by season bin ({bw}-week bins, from Low / Moderate / High):")
    for b in range(-(-N_WEEKS // bw)):
        w = b * bw
        date = (datetime.date(2001, 1, 1) + datetime.timedelta(days=7 * int(w))).strftime("%b %d")
        cells = []
        for name in ("historical", "recent"):
            col = res[f"P_env_{name}"][w, :, 2]
            cells.append(f"{name[:4]}: " + " / ".join(f"{v:.3f}" for v in col))
        print(f"  weeks {w:2d}-{min(w + bw, N_WEEKS) - 1:2d} ({date})   " + "   ".join(cells))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, val in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=type(val), default=val)
    ap.add_argument("--input", type=Path, default=WEEKLY_PATH)
    ap.add_argument("--output", type=Path, default=P_ENV_PATH)
    args = ap.parse_args(argv)

    weekly = pd.read_csv(args.input)
    res = estimate(weekly, **{k: getattr(args, k) for k in DEFAULTS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **res)
    print(f"Saved {args.output}  (pollen source: {res['pollen_source']})")
    if "synthetic" in str(res["pollen_source"]):
        print("  WARNING: exposure includes SYNTHETIC placeholder pollen, not real NAB data.")
    print("  Future scenarios are not in this file until you run: python3 env/scenarios.py")
    print_report(res, weekly)
    return 0


if __name__ == "__main__":
    sys.exit(main())
