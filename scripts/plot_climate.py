"""Figures for the climate framings (run scripts/climate_framings.py first).

Usage (from the repo root):  python -m scripts.plot_climate
Writes:
  figures/exposure_map.png      where the optimal policy reacts to exposure, and what seeing
                                exposure is worth (patient x attenuation x side-effect cost)
  figures/climate_cost_map.png  climate cost (historical -> future severe) on the same grid
  figures/dose_by_week.png      realized schedule: P(on high dose) by week, per scenario
  figures/calendar_vs_state.png stale-rule regret (calendar vs state rule) and the tuned
                                calendar windows per scenario
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.patients import LABELS

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"                               # categorical slots 1, 2
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced",
                                                 "#1b64be", "#0e3d7e"])
SCEN = ["historical", "recent", "future_moderate", "future_severe"]
SCEN_LABEL = {"historical": "Historical 2003–14", "recent": "Recent 2015–25",
              "future_moderate": "Future moderate", "future_severe": "Future severe"}
SCEN_COLOR = dict(zip(SCEN, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))   # ordinal blue ramp
SCEN_STYLE = dict(zip(SCEN, [(0, (1, 1.5)), (0, (4, 2)), (0, (7, 2, 1.5, 2)), "solid"]))
PATIENTS = ["base", "sensitive", "mild", "mild_sensitive"]
MONTHS = [(0, "Jan"), (9, "Mar"), (17, "May"), (26, "Jul"), (35, "Sep"), (43, "Nov")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titlecolor": INK, "figure.facecolor": SURFACE,
})


def month_axis(ax):
    ax.set_xticks([w for w, _ in MONTHS], [m for _, m in MONTHS])
    ax.set_xlim(0, 51)


def heat(ax, df, patient, value, fmt, vmax):
    g = df[df.patient == patient].pivot_table(index="se_high", columns="attenuation", values=value)
    ax.imshow(g.values, cmap=SEQ, vmin=0, vmax=vmax, origin="lower", aspect="auto")
    for (i, j), v in np.ndenumerate(g.values):
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(g.columns)), [f"{a:g}" for a in g.columns])
    ax.set_yticks(range(len(g.index)), [f"{s:.3f}" for s in g.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax.images[0]


def exposure_map():
    df = pd.read_csv(RES / "exposure_map.csv")
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), constrained_layout=True)
    rows = [("responds_pct", "{:.0f}%", "% of states acting\ndifferently in High weeks", 35),
            ("voi", "{:.2f}", "Value of seeing exposure\n(QALY days / yr)", 0.22)]
    for r, (col, fmt, title, vmax) in enumerate(rows):
        for c, p in enumerate(PATIENTS):
            im = heat(axes[r, c], df, p, col, fmt, vmax)
            if r == 0:
                axes[r, c].set_title(LABELS[p], fontweight="bold")
            if c == 0:
                axes[r, c].set_ylabel("High-dose side-effect cost\n(utility / yr)")
        fig.colorbar(im, ax=axes[r, :], shrink=0.85, pad=0.01).set_label(title, fontsize=9)
    fig.supxlabel("Medication × exposure interaction (attenuation: how much a higher dose blunts the exposure effect)",
                  fontsize=10, color=INK)
    fig.suptitle("When does exposure-guided dosing pay off?  (recent exposure; default side-effect cost 0.010, attenuation 0)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(FIG / "exposure_map.png", dpi=200)
    plt.close(fig)


def climate_cost_map():
    df = pd.read_csv(RES / "exposure_map.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True)
    for c, p in enumerate(PATIENTS):
        im = heat(axes[c], df, p, "climate_cost", "{:.2f}", 1.1)
        axes[c].set_title(LABELS[p], fontweight="bold")
        axes[c].set_xlabel("Attenuation")
        if c == 0:
            axes[c].set_ylabel("High-dose side-effect cost\n(utility / yr)")
    fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01).set_label("QALY days / yr lost,\nhistorical → future severe", fontsize=9)
    fig.suptitle("Climate cost of exposure under the optimal policy: higher if exposure matters more, lower if dose blunts it",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(FIG / "climate_cost_map.png", dpi=200)
    plt.close(fig)


SHOWCASE = [("base", 1.0, 0.0), ("sensitive", 1.0, 0.5), ("mild_sensitive", 5.0, 0.5)]


def dose_by_week():
    df = pd.read_csv(RES / "dose_by_week.csv")
    m = pd.read_csv(RES / "exposure_map.csv")
    fig = plt.figure(figsize=(13, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1])
    top = [fig.add_subplot(gs[0, c]) for c in range(3)]
    bottom = fig.add_subplot(gs[1, :])
    for c, (p, se, att) in enumerate(SHOWCASE):
        q = (df.patient == p) & (df.se_scale == se) & (df.attenuation == att)
        extra = m[(m.patient == p) & (m.se_scale == se) & (m.attenuation == att)].extra_high_dose_weeks.item()
        for s in SCEN:
            d = df[q & (df.scenario == s)].sort_values("week")
            kw = dict(color=SCEN_COLOR[s], ls=SCEN_STYLE[s], lw=2, label=SCEN_LABEL[s])
            top[c].plot(d.week, d.high_dose, **kw)
            if c == 0:
                bottom.plot(d.week, d.high_exposure, **kw)
        top[c].set_title(f"{LABELS[p]}\nattenuation {att:g}, side-effect ×{se:g}  ·  "
                         f"{extra:+.1f} high-dose wks/yr", loc="left", fontsize=9.5)
        top[c].set_ylim(0, 1.02)
        month_axis(top[c])
    top[0].set_ylabel("P(on high dose)")
    bottom.set_ylabel("P(High exposure)"); bottom.set_ylim(0, 1.02); month_axis(bottom)
    bottom.set_title("Exposure (same for every patient): pollen Mar–Jul, smoke Aug–Oct", loc="left", fontsize=9.5)
    bottom.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=4)
    fig.suptitle("Realized schedule under each scenario's optimal policy (+ = extra weeks on high dose, future severe vs historical)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(FIG / "dose_by_week.png", dpi=200)
    plt.close(fig)


def calendar_vs_state(se=2.0, att=0.5, focus="mild_sensitive"):
    c = pd.read_csv(RES / "calendar_vs_state.csv")
    r = pd.read_csv(RES / "calendar_rules.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), width_ratios=[1.1, 1], constrained_layout=True)
    # left: regret of the stale (historical) rule under future severe, per patient
    q = (c.se_scale == se) & (c.attenuation == att) & (c.scenario == "future_severe")
    sub = c[q].set_index("patient").reindex(PATIENTS)
    y = np.arange(len(PATIENTS))
    for off, col, color, name in [(-0.17, "regret_calendar", ORANGE, "Calendar rule (fixed weeks)"),
                                  (0.17, "regret_state", BLUE, "State rule (optimal MDP policy)")]:
        a1.barh(y + off, sub[col], height=0.3, color=color, label=name, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y + off, sub[col]):
            a1.text(v + 0.006, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    a1.set_yticks(y, [LABELS[p] for p in PATIENTS]); a1.invert_yaxis()
    a1.set_xlabel("QALY days / yr lost by keeping the rule tuned on historical exposure")
    a1.set_title(f"Regret under future severe exposure (attenuation {att:g}, side-effect ×{se:g})", loc="left")
    a1.legend(frameon=False, loc="lower right", fontsize=8.5)
    a1.grid(axis="y", visible=False)
    # right: tuned calendar windows per scenario for the focus patient
    rr = r[(r.patient == focus) & (r.se_scale == se) & (r.attenuation == att)].set_index("scenario")
    for i, s in enumerate(SCEN):
        start, length = int(rr.loc[s, "start"]), int(rr.loc[s, "length"])
        segs = [(start, min(length, 52 - start))] + ([(0, start + length - 52)] if start + length > 52 else [])
        a2.broken_barh(segs, (i - 0.32, 0.64), color=SCEN_COLOR[s])
        end = start + length if start + length <= 52 else start + length - 52
        a2.text(min(end, 51) + 0.6, i, f"weeks {start}–{(start + length - 1) % 52}", va="center",
                ha="left", fontsize=8.5, color=INK)
    a2.set_yticks(range(len(SCEN)), [SCEN_LABEL[s] for s in SCEN]); a2.invert_yaxis()
    month_axis(a2); a2.set_xlim(0, 56); a2.grid(axis="y", visible=False)
    a2.set_title(f"Best high-dose window, {LABELS[focus]}", loc="left")
    fig.suptitle("Calendar schedules go stale as seasons shift; the state rule doesn't",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(FIG / "calendar_vs_state.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    exposure_map(); climate_cost_map(); dose_by_week(); calendar_vs_state()
    print("Saved figures/exposure_map.png, climate_cost_map.png, dose_by_week.png, calendar_vs_state.png")
