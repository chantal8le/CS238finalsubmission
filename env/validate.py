"""Validate P_env on held-out years.

For each period, hold out 2 years, refit the chain on the remaining years of that period
(with the smoothing prior also built WITHOUT any held-out year, so nothing leaks), simulate
many years from the refit chain, and ask whether each held-out real year looks like a
plausible draw:

  1. Summary statistics: Moderate weeks, High weeks, longest High run, and the first
     Moderate-or-High week of the fire season. For each, the held-out year's value is
     compared to the simulated 5th-95th percentile range, and its percentile is reported.
  2. Predictive fit: average log-likelihood per week-to-week transition of the held-out
     year under (a) the seasonal chain and (b) a season-blind chain (one 3x3 matrix for all
     weeks, same smoothing). Higher (less negative) is better; the seasonal chain should win.

Default column is `smoke_level` (real data). Validating `exposure` while pollen is the
synthetic placeholder mostly tests the placeholder generator against itself, so treat
--column exposure results as a pipeline check only.

Usage (from the repo root):
    python3 env/validate.py
    python3 env/validate.py --holdout-historical 2005 2009 --holdout-recent 2017 2022
    python3 env/validate.py --column exposure

Output: printed report + data/processed/validation_holdout.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.transitions import (DEFAULTS as FIT_DEFAULTS, N_WEEKS, PERIODS, WEEKLY_PATH,  # noqa: E402
                             fit_chain, transition_pairs)

OUT_PATH = REPO_ROOT / "data" / "processed" / "validation_holdout.csv"
FIRE_SEASON_START_WEEK = 23
HOLDOUTS = {"historical": [2008, 2012], "recent": [2020, 2023]}


def simulate(P: np.ndarray, p0: np.ndarray, n_years: int, rng: np.random.Generator) -> np.ndarray:
    """(n_years, 52) array of simulated levels, each year started from p0."""
    sims = np.empty((n_years, N_WEEKS), dtype=int)
    sims[:, 0] = rng.choice(3, size=n_years, p=p0)
    cum = P.cumsum(axis=2)
    for w in range(N_WEEKS - 1):
        u = rng.random(n_years)[:, None]
        sims[:, w + 1] = (u > cum[w, sims[:, w]]).sum(axis=1)
    return np.minimum(sims, 2)


def year_stats(levels: np.ndarray) -> dict[str, float]:
    """Stats for one 52-week series (NaN = missing week)."""
    lv = np.asarray(levels, dtype=float)
    high = lv == 2
    run = best = 0
    for h in high:
        run = run + 1 if h else 0
        best = max(best, run)
    fire = np.where((np.arange(N_WEEKS) >= FIRE_SEASON_START_WEEK) & (lv >= 1))[0]
    return {
        "moderate_weeks": float((lv == 1).sum()),
        "high_weeks": float(high.sum()),
        "longest_high_run": float(best),
        "first_fire_season_mod_or_high_week": float(fire[0]) if len(fire) else np.nan,
    }


def mean_loglik(year_df: pd.DataFrame, P: np.ndarray, column: str) -> float:
    pairs = transition_pairs(year_df, column)
    pairs = pairs[pairs["year"] == year_df["year"].iloc[0]]          # within the held-out year
    return float(np.log(P[pairs["week"], pairs["e"], pairs["e_next"]]).mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--column", default="smoke_level", choices=["smoke_level", "exposure", "pollen_level"])
    ap.add_argument("--holdout-historical", type=int, nargs="+", default=HOLDOUTS["historical"])
    ap.add_argument("--holdout-recent", type=int, nargs="+", default=HOLDOUTS["recent"])
    ap.add_argument("--n-sim", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input", type=Path, default=WEEKLY_PATH)
    ap.add_argument("--output", type=Path, default=OUT_PATH)
    args = ap.parse_args(argv)

    weekly = pd.read_csv(args.input)
    holdouts = {"historical": args.holdout_historical, "recent": args.holdout_recent}
    all_held = [y for ys in holdouts.values() for y in ys]
    prior = weekly[~weekly["year"].isin(all_held)]
    rng = np.random.default_rng(args.seed)
    if args.column != "smoke_level" and (weekly["pollen_source"] == "synthetic").any():
        print(f"NOTE: '{args.column}' includes SYNTHETIC pollen; this is a pipeline check only.\n")

    rows = []
    for period, held in holdouts.items():
        y0, y1 = PERIODS[period]
        train = weekly[weekly["year"].between(y0, y1) & ~weekly["year"].isin(held)]
        P, p0, n = fit_chain(train, prior, column=args.column, **FIT_DEFAULTS)
        P_flat, _, _ = fit_chain(train, prior, column=args.column, **{**FIT_DEFAULTS, "bin_width": N_WEEKS})
        sims = simulate(P, p0, args.n_sim, rng)
        sim_stats = pd.DataFrame([year_stats(s) for s in sims])

        print(f"=== {period} ({y0}-{y1}): trained on {train['year'].nunique()} years "
              f"({n} transitions), held out {held}, column '{args.column}'")
        print(f"  {'statistic':36}{'simulated 5-95%':>17}{'sim mean':>10}" +
              "".join(f"{y:>12}" for y in held))
        for stat in sim_stats.columns:
            s = sim_stats[stat].dropna()
            lo, hi = np.percentile(s, [5, 95])
            cells = ""
            for year in held:
                obs = year_stats(weekly[weekly["year"] == year].sort_values("week")[args.column])[stat]
                if np.isnan(obs):
                    cells += f"{'none':>12}"
                    pct = np.nan
                else:
                    pct = 100 * (s < obs).mean() + 50 * (s == obs).mean()   # mid-rank percentile
                    flag = "" if lo <= obs <= hi else " *"
                    cells += f"{obs:>7.0f} ({pct:2.0f}%){flag}".rjust(12)
                rows.append(dict(period=period, year=year, statistic=stat, observed=obs,
                                 sim_p05=lo, sim_p95=hi, sim_mean=s.mean(), percentile=pct,
                                 inside_90=bool(lo <= obs <= hi) if not np.isnan(obs) else np.nan,
                                 column=args.column))
            note = " (share of sims with none: {:.0%})".format(sim_stats[stat].isna().mean()) \
                if sim_stats[stat].isna().any() else ""
            print(f"  {stat:36}{f'{lo:.0f}-{hi:.0f}':>17}{s.mean():>10.1f}{cells}{note}")

        for year in held:
            ydf = weekly[weekly["year"] == year]
            ll_s, ll_f = mean_loglik(ydf, P, args.column), mean_loglik(ydf, P_flat, args.column)
            print(f"  {year} log-likelihood per transition: seasonal {ll_s:.3f}   "
                  f"season-blind {ll_f:.3f}   ({'seasonal better' if ll_s > ll_f else 'season-blind better'})")
            rows.append(dict(period=period, year=year, statistic="loglik_seasonal", observed=ll_s, column=args.column))
            rows.append(dict(period=period, year=year, statistic="loglik_season_blind", observed=ll_f, column=args.column))
        print()

    print("  * = outside the simulated 5-95% range. (x%) = percentile of the held-out year among simulations.")
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"\nSaved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
