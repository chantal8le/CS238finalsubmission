"""Future climate scenarios: future_moderate and future_severe P_env.

Approach: build "future years" by modifying the RECENT real weekly series (2015-2025), then
estimate P_env from them with exactly the same code as the real periods (transitions.fit_chain).
Modifying years, rather than editing matrices, keeps the seasonal structure realistic and
works unchanged once real pollen replaces the placeholder.

For each recent year and each of `n_reps` random replicates:
  1. Longer fire season: the smoke series inside the fire-season window (weeks 23-43,
     Jun 15 - Oct 31) is stretched to start `fire_earlier` weeks earlier and end
     `fire_later` weeks later (time warp, nearest week).
  2. More High smoke: each Moderate smoke week in the core fire season (~Jul 1 - Sep 30,
     weeks 25-38, before the stretch in step 1) becomes High with probability `high_upgrade`.
     Late-October Moderate weeks are excluded because many are early wood-stove smoke.
     (Code applies step 2 before step 1.)
  3. Earlier, longer pollen season: the pollen series inside its season window is warped so
     the season starts `pollen_start_earlier` weeks earlier and ends `pollen_end_earlier`
     weeks earlier. Length grows by start_earlier - end_earlier. With NAB data the season runs
     from week 48 (late Nov) to week 38 (mid-Sep), so the window is (-4, 38), and the warp is
     CYCLIC: a season that starts earlier wraps back into December. Each year is warped on its
     own 52-week series, so the wrapped December weeks come from that same year's early season
     (a cyclic approximation; the chain pools years, so this only matters for year-to-year detail).
  4. exposure = worse of smoke and pollen (missing if either is missing).

Scenario settings are ASSUMPTIONS for sensitivity analysis, anchored roughly to:
  - pollen: Anderegg et al. 2021 (PNAS): North American pollen seasons started ~20 days
    earlier and lasted ~8-10 days longer in 2018 than in 1990.
      moderate: start 2 weeks earlier, 1 week longer
      severe:   start 4 weeks earlier, 2 weeks longer
  - smoke: Eugene went from 4 High smoke weeks (2003-2014) to 18 (2015-2025). The scenarios
    continue that direction:
      moderate: fire season 1 week earlier + 1 week later, 25% of Moderate smoke weeks -> High
      severe:   fire season 2 weeks earlier + 3 weeks later, 50% of Moderate smoke weeks -> High

Usage (from the repo root; run after env/transitions.py, which rewrites p_env.npz):
    python3 env/scenarios.py
    python3 env/scenarios.py --n-reps 50 --seed 1

Adds P_env_future_moderate / p0_future_moderate (and _severe) to data/processed/p_env.npz.
Load with: from env.transitions import load_p_env; P, p0 = load_p_env("future_severe")
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.transitions import (DEFAULTS as FIT_DEFAULTS, N_WEEKS, P_ENV_PATH, PERIODS,  # noqa: E402
                             WEEKLY_PATH, expected_weeks_per_level, fit_chain, fit_smoke_share,
                             load_p_env)

BASE_PERIOD = "recent"
FIRE_WINDOW = (23, 43)     # weeks containing Jun 15 and Oct 31 (env/discretize.py window)
UPGRADE_WINDOW = (25, 38)  # core fire season, ~Jul 1 - Sep 30: only these Moderate weeks get upgraded
# Pollen season from NAB (2003-2025): Moderate+ pollen first appears ~week 48 (late Nov,
# cedar / alder), is near-constant mid-Mar - early Jul, fades by week 33, with a few late weed
# weeks to week 38; weeks 39-47 are always Low. Negative = weeks of the previous December.
POLLEN_WINDOW = (-4, 38)
SEASON_ORIGIN = 39         # first off-season week: season start / end are measured from here

SCENARIOS = {
    "future_moderate": dict(fire_earlier=1, fire_later=1, high_upgrade=0.25,
                            pollen_start_earlier=2, pollen_end_earlier=1),
    "future_severe":   dict(fire_earlier=2, fire_later=3, high_upgrade=0.50,
                            pollen_start_earlier=4, pollen_end_earlier=2),
}


def warp(series: np.ndarray, old: tuple[float, float], new: tuple[float, float]) -> np.ndarray:
    """Stretch/shift the part of a 52-week series inside `old` window onto the `new` window.

    Windows are cyclic: week -1 is week 51 (December), so a season can wrap across the new
    year. Weeks inside the new window take the value of the corresponding (nearest) week of
    the old window. Weeks outside the new window keep their value if they were also outside
    the old window, and become Low (0) otherwise (the season has moved away from them).
    """
    (a, b), (c, d) = old, new
    assert b - a < N_WEEKS and d - c < N_WEEKS, "a window can't cover the whole year"
    out = series.astype(float).copy()
    old_weeks = np.arange(a, b + 1) % N_WEEKS
    new_pos = np.arange(c, d + 1)
    new_weeks = new_pos % N_WEEKS
    out[np.setdiff1d(old_weeks, new_weeks)] = 0
    src = np.rint(a + (new_pos - c) * (b - a) / (d - c)).astype(int) % N_WEEKS
    out[new_weeks] = series[src]
    return out


def make_future_years(weekly: pd.DataFrame, params: dict, n_reps: int, rng: np.random.Generator) -> pd.DataFrame:
    fire_new = (FIRE_WINDOW[0] - params["fire_earlier"], FIRE_WINDOW[1] + params["fire_later"])
    pollen_new = (POLLEN_WINDOW[0] - params["pollen_start_earlier"],
                  POLLEN_WINDOW[1] - params["pollen_end_earlier"])
    weeks = np.arange(N_WEEKS)
    in_core = (weeks >= UPGRADE_WINDOW[0]) & (weeks <= UPGRADE_WINDOW[1])

    rows = []
    for rep in range(n_reps):
        for year, g in weekly.groupby("year"):
            g = g.sort_values("week")
            smoke = g["smoke_level"].to_numpy(dtype=float)
            # Upgrade before warping, in original timing, so only core-season Moderate weeks
            # (not late-October weeks that are partly wood smoke) can become High.
            upgrade = in_core & (smoke == 1) & (rng.random(N_WEEKS) < params["high_upgrade"])
            smoke[upgrade] = 2
            smoke = warp(smoke, FIRE_WINDOW, fire_new)
            pollen = warp(g["pollen_level"].to_numpy(dtype=float), POLLEN_WINDOW, pollen_new)
            rows.append(pd.DataFrame({
                "year": rep * 10_000 + year,      # keeps Dec -> Jan pairs within a replicate
                "source_year": year, "rep": rep, "week": np.arange(N_WEEKS),
                "smoke_level": smoke, "pollen_level": pollen,
                "exposure": np.maximum(smoke, pollen),   # NaN if either is missing
            }))
    return pd.concat(rows, ignore_index=True)


def per_year_counts(df: pd.DataFrame, column: str, level: int) -> float:
    return float((df[column] == level).groupby(df["year"]).sum().mean())


def first_week(df: pd.DataFrame, column: str, min_level: int, after: int = 0) -> float:
    hit = df[(df[column] >= min_level) & (df["week"] >= after)]
    return float(hit.groupby("year")["week"].min().mean())


def season_edges(df: pd.DataFrame, column: str, min_level: int,
                 origin: int = SEASON_ORIGIN) -> tuple[float, float]:
    """Mean first and last week at >= min_level, counting from the off-season week `origin`.

    Returned as week numbers relative to Jan 1, so -3 means the 3rd-to-last week of December.
    """
    hit = df[df[column] >= min_level]
    shifted = (hit["week"] - origin) % N_WEEKS
    to_week = lambda s: s + origin - N_WEEKS
    by_year = shifted.groupby(hit["year"])
    return float(to_week(by_year.min()).mean()), float(to_week(by_year.max()).mean())


def last_week(df: pd.DataFrame, column: str, min_level: int) -> float:
    hit = df[df[column] >= min_level]
    return float(hit.groupby("year")["week"].max().mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-reps", type=int, default=30, help="random replicates of each recent year")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input", type=Path, default=WEEKLY_PATH)
    ap.add_argument("--p-env", type=Path, default=P_ENV_PATH)
    args = ap.parse_args(argv)

    weekly = pd.read_csv(args.input)
    y0, y1 = PERIODS[BASE_PERIOD]
    base = weekly[weekly["year"].between(y0, y1)].copy()
    if (base["pollen_source"] == "synthetic").any():
        print("WARNING: pollen in the base years is SYNTHETIC placeholder data.\n")

    with np.load(args.p_env) as z:
        store = {k: z[k] for k in z.files}
    fit_kw = {k: store[k].item() for k in FIT_DEFAULTS}
    rng = np.random.default_rng(args.seed)

    summaries = {"recent (real)": base}
    for name, params in SCENARIOS.items():
        future = make_future_years(base, params, args.n_reps, rng)
        P, p0, n = fit_chain(future, weekly, column="exposure", **fit_kw)
        assert np.allclose(P.sum(axis=2), 1) and np.isclose(p0.sum(), 1)
        store[f"P_env_{name}"], store[f"p0_{name}"], store[f"n_pairs_{name}"] = P, p0, np.array(n)
        store[f"smoke_share_{name}"] = fit_smoke_share(future, weekly, bin_width=int(fit_kw["bin_width"]),
                                                       k=float(fit_kw["k"]))
        store[f"params_{name}"] = np.array(json.dumps(params))
        summaries[name] = future

    np.savez(args.p_env, **store)
    print(f"Added {', '.join(SCENARIOS)} to {args.p_env}\n")

    print("Per-year averages (from the modified years themselves):")
    header = ["High smoke wks", "High pollen wks", "pollen starts", "pollen ends",
              "smoke season ends", "exposure L/M/H (model)"]
    print(f"  {'':16}" + "".join(f"{h:>18}" for h in header[:5]) + f"  {header[5]}")
    for name, df in summaries.items():
        key = "recent" if name.startswith("recent") else name
        P, p0 = load_p_env(key, args.p_env)
        lmh = "/".join(f"{v:.1f}" for v in expected_weeks_per_level(P, p0))
        cells = [per_year_counts(df, "smoke_level", 2), per_year_counts(df, "pollen_level", 2),
                 *season_edges(df, "pollen_level", 1),
                 last_week(df, "smoke_level", 1)]
        print(f"  {name:16}" + "".join(f"{c:18.1f}" for c in cells) + f"  {lmh}")
    print("\n  (average week numbers; for pollen, negative = weeks of the previous December)")

    print("\nP(next week High | this week Low) by 4-week bin:")
    print("  " + "".join(f"{b * 4:>6}" for b in range(13)) + "   <- first week of bin")
    for key in ["historical", "recent", *SCENARIOS]:
        P, _ = load_p_env(key, args.p_env)
        print("  " + "".join(f"{P[b * 4, 0, 2]:6.2f}" for b in range(13)) + f"   {key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
