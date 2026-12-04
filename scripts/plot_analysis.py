"""Figures for the uncertainty and sensitivity results (run the two analysis scripts first).

Usage (from the repo root):  python -m scripts.plot_analysis
Writes figures/sensitivity_gain.png, figures/posterior_uncertainty.png,
figures/interaction_sweep.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


SHORT = {"CI lower ends (.84/.75/.63)": "CI low ends", "CI upper ends (.90/.88/.80)": "CI high ends",
         "$110 (clinic visit per change)": "$110 per change", "generic FP/salmeterol": "FP/salm.", "brand Advair": "Advair",
         "plateau (high = +0.5 step)": "plateau", "all exposure log-ORs x2": "log-ORs x2"}


def sensitivity_gain():
    df = pd.read_csv(RES / "sensitivity_oat.csv")
    base = df.iloc[0]["gain"]
    df = df.iloc[1:]
    order = (df.groupby("parameter", sort=False)["gain"]
             .agg(lambda g: (g - base).abs().max()).sort_values().index)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for y, p in enumerate(order):
        g = df[df.parameter == p]
        lo, hi = min(g.gain.min(), base), max(g.gain.max(), base)
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, alpha=0.35, solid_capstyle="round")
        for _, r in g.iterrows():
            ax.plot(r.gain, y, "o", ms=8, color=BLUE, mec="white", mew=2)
        # one label per side; settings that land on (nearly) the same value share a label
        for right in (False, True):
            side = g[(g.gain >= base) == right]
            if side.empty:
                continue
            x = side.gain.max() if right else side.gain.min()
            ax.annotate(" / ".join(SHORT.get(v, v) for v in side.setting), (x, y),
                        xytext=(7 if right else -7, 0), textcoords="offset points", va="center",
                        ha="left" if right else "right", fontsize=8, color=INK2)
    ax.axvline(base, color=INK, lw=1, ls="--")
    ax.annotate(f"defaults: {base:.2f}", (base, len(order) - 0.4), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(-1.2, 3.3)
    ax.set_xlabel("Optimal policy's gain over the best baseline (QALY days / yr, recent exposure)")
    ax.set_title("Which assumptions decide how much adaptive dosing helps", loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity_gain.png", dpi=200)


def posterior():
    d = pd.read_csv(RES / "posterior_draws.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, label in [
        (axes[0], "gain", "Gain over best baseline (QALY days / yr)"),
        (axes[1], "climate_cost", "Climate cost, historical → future severe\n(QALY days / yr)"),
    ]:
        s = d[col]
        ax.hist(s, bins=30, color=BLUE, edgecolor="white", linewidth=1)
        lo, med, hi = s.quantile([.05, .5, .95])
        ax.axvline(med, color=INK, lw=1, ls="--")
        ax.set_title(f"median {med:.2f}, 90% interval [{lo:.2f}, {hi:.2f}]", fontsize=9,
                     color=INK2, loc="left")
        ax.set_xlabel(label)
        ax.set_ylabel("posterior draws")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Uncertainty from the 19-patient AAMOS sample ({len(d)} posterior draws)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "posterior_uncertainty.png", dpi=200)


def interaction():
    a = pd.read_csv(RES / "sensitivity_attenuation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, label in [
        (axes[0], "responds_pct", "% of states where High-exposure\naction differs from Low"),
        (axes[1], "climate_cost", "Climate cost, historical → future severe\n(QALY days / yr)"),
    ]:
        for patient, color in (("base", BLUE), ("sensitive", ORANGE)):
            g = a[a.patient == patient]
            ax.plot(g.attenuation, g[col], color=color, lw=2, marker="o", ms=7, mec="white",
                    mew=2, label=f"{patient} patient")
            ax.annotate(patient, (g.attenuation.iloc[-1], g[col].iloc[-1]),
                        xytext=(6, 6 if patient == "sensitive" else -6), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        ax.set_xlabel("Medication × exposure attenuation")
        ax.set_ylabel(label)
        ax.set_xlim(-0.05, 1.22)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("A dose that blunts exposure makes the policy react to exposure", x=0.01,
                 ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "interaction_sweep.png", dpi=200)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    sensitivity_gain()
    posterior()
    interaction()
    print(f"Saved figures to {FIG}")
