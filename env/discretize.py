"""Turn daily Eugene PM2.5 into weekly Low / Moderate / High wildfire smoke exposure levels.

We isolate wildfire smoke because it is the PM2.5 source expected to grow with climate
change. Winter PM2.5 in Eugene is mostly wood-stove smoke trapped by inversions, which is
not climate-driven (it also declined after ~2015, cause not established: LRAPA's mandatory
curtailment program dates to 1991-1993, so it is not a new rule). So only days inside the
fire-season window count toward `smoke_level`; weeks entirely outside it are Low.
`pm25_level_all` keeps the all-source level (same rules, no window) for comparison.

Rules (all adjustable, see DEFAULTS and the command-line flags):
    - Fire-season window: June 15 - October 31 (`fire_season_start`, `fire_season_end`).
      Starts mid-June to catch e.g. 2008-06-29 (California fire smoke); ends Oct 31 to
      catch e.g. the 2022 Cedar Creek fire. October also has some early wood-smoke
      Moderate days, a known limitation (NOAA HMS smoke maps could refine this later).
    - Each day is Low (<= 9.0), Moderate (9.0 < x <= 30.0) or High (> 30.0) ug/m^3.
    - Weeks are numbered 0-51 within each year: week = (day_of_year - 1) // 7.
      The leftover 1-2 days at the end of the year fold into week 51.
    - High week:     at least `high_min_days` High days (default 1).
    - Moderate week: otherwise, at least 1 High day, or at least
                     `moderate_min_days` Moderate days (default 1).
    - Low week:      everything else.
    - Missing data:  a week with fewer than `min_valid_days` measured days
                     (default 2) gets no level (blank). Weeks are still labeled from
                     the days that were measured, so in 2003 (every 3rd day) a short
                     smoke event can be missed; `n_valid` records how many days were measured.

Usage (from the repo root):
    python3 env/discretize.py
    python3 env/discretize.py --high-threshold 30 --moderate-min-days 1

Input:  data/processed/eugene_pm25_daily.csv   (from env/download_pm25.py)
Output: data/processed/eugene_weekly_exposure.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DAILY_PATH = REPO_ROOT / "data" / "processed" / "eugene_pm25_daily.csv"
WEEKLY_PATH = REPO_ROOT / "data" / "processed" / "eugene_weekly_exposure.csv"
POLLEN_PATH = REPO_ROOT / "data" / "processed" / "eugene_weekly_pollen.csv"

LOW, MODERATE, HIGH = 0, 1, 2
LEVEL_NAMES = {LOW: "Low", MODERATE: "Moderate", HIGH: "High"}
N_WEEKS = 52

DEFAULTS = dict(
    moderate_threshold=9.0,   # ug/m^3; above this a day is Moderate (EPA AQI "Good" upper bound)
    high_threshold=30.0,      # ug/m^3; above this a day is High (below EPA's 35.4 so High weeks aren't too rare)
    high_min_days=1,          # High days needed for a High week
    moderate_min_days=1,      # Moderate days needed for a Moderate week
    min_valid_days=2,         # fewer measured days than this -> week is missing
    fire_season_start="06-15",  # MM-DD, first day counted as possible wildfire smoke
    fire_season_end="10-31",    # MM-DD, last day counted
)


def week_of_year(dates: pd.DatetimeIndex) -> np.ndarray:
    """Week 0-51; days 358-366 (the last 1-2 extra days) fold into week 51."""
    return np.minimum((dates.dayofyear.to_numpy() - 1) // 7, N_WEEKS - 1)


def classify_days(pm25: pd.Series, moderate_threshold: float, high_threshold: float) -> pd.Series:
    """Daily level 0/1/2, NaN where PM2.5 is missing."""
    level = pd.Series(np.nan, index=pm25.index)
    level[pm25.notna()] = LOW
    level[pm25 > moderate_threshold] = MODERATE
    level[pm25 > high_threshold] = HIGH
    return level


def in_window(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """True for dates whose month-day falls in [start, end] (MM-DD strings, same year)."""
    md = dates.strftime("%m-%d")
    return np.asarray((md >= start) & (md <= end))


def _week_level(n_high: pd.Series, n_moderate: pd.Series, n_valid: pd.Series, *,
                high_min_days: int, moderate_min_days: int, min_valid_days: int) -> pd.array:
    level = np.full(len(n_high), LOW, dtype=float)
    level[((n_high >= 1) | (n_moderate >= moderate_min_days)).to_numpy()] = MODERATE
    level[(n_high >= high_min_days).to_numpy()] = HIGH
    level[(n_valid < min_valid_days).to_numpy()] = np.nan
    return pd.array(level, dtype="Int64")  # blank = missing


def weekly_levels(daily: pd.DataFrame, *, moderate_threshold: float, high_threshold: float,
                  high_min_days: int, moderate_min_days: int, min_valid_days: int,
                  fire_season_start: str, fire_season_end: str) -> pd.DataFrame:
    df = pd.DataFrame({"pm25": daily["pm25"]}, index=daily.index)
    df["day_level"] = classify_days(df["pm25"], moderate_threshold, high_threshold)
    df["fire_season"] = in_window(df.index, fire_season_start, fire_season_end)
    df["fs_pm25"] = df["pm25"].where(df["fire_season"])
    df["fs_level"] = df["day_level"].where(df["fire_season"])
    df["year"] = df.index.year
    df["week"] = week_of_year(df.index)

    count = lambda lvl: (lambda s: int((s == lvl).sum()))
    weekly = df.groupby(["year", "week"]).agg(
        week_start=("pm25", lambda s: s.index.min().date()),
        n_days=("pm25", "size"),
        n_valid=("pm25", "count"),
        n_low=("day_level", count(LOW)),
        n_moderate=("day_level", count(MODERATE)),
        n_high=("day_level", count(HIGH)),
        pm25_mean=("pm25", "mean"),
        pm25_max=("pm25", "max"),
        fire_season_days=("fire_season", "sum"),
        fs_valid=("fs_pm25", "count"),
        fs_moderate=("fs_level", count(MODERATE)),
        fs_high=("fs_level", count(HIGH)),
    )
    rules = dict(high_min_days=high_min_days, moderate_min_days=moderate_min_days,
                 min_valid_days=min_valid_days)

    # All-source PM2.5 level (no window), kept for comparison / sensitivity.
    weekly["pm25_level_all"] = _week_level(weekly["n_high"], weekly["n_moderate"],
                                           weekly["n_valid"], **rules)

    # Wildfire smoke level: only fire-season days count. Weeks with no fire-season days are
    # Low; partial weeks need min_valid_days measured fire-season days (or all of them).
    smoke = _week_level(weekly["fs_high"], weekly["fs_moderate"], weekly["fs_valid"],
                        **{**rules, "min_valid_days": 0})
    in_season = weekly["fire_season_days"] > 0
    too_sparse = in_season & (weekly["fs_valid"] < np.minimum(min_valid_days, weekly["fire_season_days"]))
    smoke[(~in_season).to_numpy()] = LOW
    smoke[too_sparse.to_numpy()] = pd.NA
    weekly["smoke_level"] = smoke
    weekly = weekly.drop(columns=["fs_valid", "fs_moderate", "fs_high"])
    weekly[["pm25_mean", "pm25_max"]] = weekly[["pm25_mean", "pm25_max"]].round(2)
    return weekly.reset_index()


def add_pollen(weekly: pd.DataFrame, pollen: pd.DataFrame | None) -> pd.DataFrame:
    """Merge weekly pollen levels and set exposure = worse of smoke and pollen.

    `pollen` has columns year, week, pollen_level, pollen_source (from env/synthetic_pollen.py
    now, env/pollen.py once NAB data arrives). Without it, exposure = smoke only.
    A week whose smoke (or, when pollen is used, pollen) level is missing has missing exposure.
    """
    weekly = weekly.drop(columns=["pollen_level", "pollen_source", "exposure"], errors="ignore")
    if pollen is None:
        weekly["pollen_level"] = pd.array([pd.NA] * len(weekly), dtype="Int64")
        weekly["pollen_source"] = "none"
        weekly["exposure"] = weekly["smoke_level"]
        return weekly
    weekly = weekly.merge(pollen[["year", "week", "pollen_level", "pollen_source"]],
                          on=["year", "week"], how="left")
    weekly["pollen_level"] = weekly["pollen_level"].astype("Int64")
    weekly["exposure"] = weekly[["smoke_level", "pollen_level"]].max(axis=1, skipna=False).astype("Int64")
    return weekly


def print_summary(weekly: pd.DataFrame) -> None:
    counts = (weekly.assign(level=weekly["smoke_level"].map(LEVEL_NAMES).fillna("Missing"))
                    .pivot_table(index="year", columns="level", values="week",
                                 aggfunc="count", fill_value=0))
    counts = counts.reindex(columns=["Low", "Moderate", "High", "Missing"], fill_value=0)
    print("\nWeeks per smoke level by year:")
    print(counts.to_string())
    print("\nTotal:", counts.sum().to_dict())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, val in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=type(val), default=val)
    ap.add_argument("--input", type=Path, default=DAILY_PATH)
    ap.add_argument("--output", type=Path, default=WEEKLY_PATH)
    ap.add_argument("--pollen", type=Path, default=POLLEN_PATH,
                    help="weekly pollen levels to merge into exposure (if the file exists)")
    ap.add_argument("--no-pollen", action="store_true", help="exposure = smoke only")
    args = ap.parse_args(argv)

    daily = pd.read_csv(args.input, parse_dates=["date"], index_col="date")
    weekly = weekly_levels(daily, **{k: getattr(args, k) for k in DEFAULTS})
    pollen = None
    if not args.no_pollen and args.pollen.exists():
        pollen = pd.read_csv(args.pollen)
        sources = sorted(pollen["pollen_source"].unique())
        print(f"Merging pollen from {args.pollen} (source: {', '.join(sources)})")
        if "synthetic" in sources:
            print("  WARNING: pollen is SYNTHETIC placeholder data, not real NAB counts.")
    else:
        print("No pollen merged: exposure = smoke only.")
    weekly = add_pollen(weekly, pollen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(args.output, index=False)
    print(f"Saved {len(weekly)} weeks -> {args.output}")
    print_summary(weekly)
    return 0


if __name__ == "__main__":
    sys.exit(main())
