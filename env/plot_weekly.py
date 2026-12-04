"""Plot weekly smoke exposure levels for a visual sanity check.

Figure 1 (top):    grid of years (rows) x weeks 0-51 (columns), colored Low / Moderate / High,
                   with a divider between the 2003-2014 baseline and 2015-2025 recent period.
Figure 1 (bottom): share of years with a High wildfire-smoke week, per week of the year and period.

Usage (from the repo root):
    python3 env/plot_weekly.py
Input:  data/processed/eugene_weekly_exposure.csv   (from env/discretize.py)
Output: figures/eugene_weekly_smoke.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parent.parent
WEEKLY_PATH = REPO_ROOT / "data" / "processed" / "eugene_weekly_exposure.csv"
FIG_PATH = REPO_ROOT / "figures" / "eugene_weekly_smoke.png"

SPLIT_YEAR = 2015
FIRE_SEASON = ("06-15", "10-31")  # keep in sync with env/discretize.py DEFAULTS
LEVEL_COLORS = ["#cde2fb", "#5598e7", "#104281"]   # Low, Moderate, High (one-hue sequential)
PERIOD_COLORS = {"2003-2014": "#2a78d6", "2015-2025": "#eb6834"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def month_ticks() -> tuple[list[float], list[str]]:
    starts = pd.to_datetime([f"2001-{m:02d}-01" for m in range(1, 13)]).dayofyear
    return [(d - 1) / 7 for d in starts], MONTHS


def main() -> int:
    weekly = pd.read_csv(WEEKLY_PATH)
    grid = weekly.pivot(index="year", columns="week", values="smoke_level").sort_index()
    years = grid.index.to_numpy()
    data = np.ma.masked_invalid(grid.to_numpy(dtype=float))

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 10), height_ratios=[3, 1.3],
                                  facecolor=SURFACE, constrained_layout=True)

    # --- Grid -------------------------------------------------------------------
    ax.set_facecolor("#f0efec")  # shows through masked (missing) cells
    ax.pcolormesh(np.arange(53) - 0.5, np.arange(len(years) + 1) - 0.5, data,
                  cmap=ListedColormap(LEVEL_COLORS), vmin=-0.5, vmax=2.5,
                  edgecolors=SURFACE, linewidth=1.0)
    ax.set_yticks(range(len(years)), years)
    ax.invert_yaxis()
    ticks, labels = month_ticks()
    ax.set_xticks([t - 0.5 for t in ticks], labels, ha="left")
    ax.set_xlim(-0.5, 51.5)
    ax.tick_params(length=0)
    split_row = int(np.searchsorted(years, SPLIT_YEAR))
    ax.axhline(split_row - 0.5, color=INK, linewidth=2)
    ax.text(51.8, split_row - 0.5, f"{SPLIT_YEAR} split", va="center", fontsize=9, color=INK)
    for md in FIRE_SEASON:
        wk = (pd.Timestamp(f"2001-{md}").dayofyear - (1 if md == FIRE_SEASON[0] else 0)) / 7 - 0.5
        ax.axvline(wk, color=INK, linewidth=1.2, linestyle="--")
    ax.set_title("Eugene weekly wildfire smoke exposure (PM2.5, fire season only), 2003-2025", loc="left",
                 fontsize=13, fontweight="bold", color=INK)
    handles = [Patch(color=c, label=l) for c, l in zip(LEVEL_COLORS, ["Low", "Moderate", "High"])]
    handles.append(Patch(facecolor="#f0efec", edgecolor=GRID, label="Missing"))
    handles.append(Line2D([], [], color=INK, linewidth=1.2, linestyle="--", label="Fire-season window"))
    ax.legend(handles=handles, ncols=5, loc="lower left", bbox_to_anchor=(0, 1.04),
              frameon=False, handlelength=1.2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- Seasonal profile ---------------------------------------------------------
    weekly["period"] = np.where(weekly["year"] < SPLIT_YEAR, "2003-2014", "2015-2025")
    weekly["high"] = weekly["smoke_level"] == 2
    prof = (weekly.dropna(subset=["smoke_level"])
                  .groupby(["period", "week"])["high"].mean().unstack(0))
    for period, color in PERIOD_COLORS.items():
        ax2.plot(prof.index, prof[period] * 100, color=color, linewidth=2, label=period)
    ax2.set_xticks(ticks, labels, ha="left")
    ax2.set_xlim(0, 51)
    ax2.set_ylim(0, max(40, float(prof.max().max()) * 100 + 5))
    ax2.set_ylabel("% of years High")
    ax2.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax2.spines[side].set_visible(False)
    ax2.legend(frameon=False, loc="upper center", ncols=2)
    ax2.set_title("Share of years with a High wildfire-smoke week", loc="left",
                  fontsize=11, color=INK)

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150, facecolor=SURFACE)
    print(f"Saved {FIG_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
