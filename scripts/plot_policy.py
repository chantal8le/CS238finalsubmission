"""Starter figures for the write-up: the optimal policy, results by scenario, a sample year.

Usage (from the repo root):  python -m scripts.plot_policy
Needs results/scenario_results.csv (python -m scripts.run_scenarios) and matplotlib.
Writes figures/policy_heatmap.png, figures/scenario_results.png, figures/sample_year.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from src import config as cfg
from src.analysis import env
from src.clinical_model import ClinicalModel
from src.mdp import AsthmaMDP
from src.solve import as_policy, solve

ROOT = Path(__file__).resolve().parent.parent
FIG, RES = ROOT / "figures", ROOT / "results"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# step down / hold / step up: a diverging pair around a neutral gray
ACTION_COLORS = ["#84b9f3", "#efefef", "#f6a37a"]
ACTION_TEXT = {-1: "step down", 0: "hold", 1: "step up"}
EXPO_COLORS = ["#efefef", "#9dc8f7", "#2370cd"]          # low / moderate / high (sequential)
CTRL_COLORS = ["#efefef", "#f6c3a5", "#e76624"]          # well / partly / poorly (sequential)
WEEK = 20                                                # a representative week (late May)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
})


def policy_heatmap():
    settings = [("Default (no interaction)", ClinicalModel()),
                ("With interaction (attenuation 0.75)", ClinicalModel(attenuation=0.75))]
    tables = [solve(AsthmaMDP(cm, env("recent")))[1] for _, cm in settings]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.6))
    cmap = ListedColormap(ACTION_COLORS)
    for row, ((title, _), table) in enumerate(zip(settings, tables)):
        for col, e in enumerate((0, 2)):
            ax = axes[row, col]
            grid = table[WEEK, :, :, e, 0]                     # rows = control, cols = dose
            ax.imshow(grid + 1, cmap=cmap, vmin=0, vmax=2)
            for c in range(3):
                for m in range(3):
                    ax.text(m, c, ACTION_TEXT[int(grid[c, m])], ha="center", va="center",
                            fontsize=9, color=INK)
            ax.set_xticks(range(3), [f"{x}\ndose" for x in cfg.MEDICATION])
            ax.set_yticks(range(3), [f"{x}\ncontrolled" for x in cfg.CONTROL])
            ax.set_xticks(np.arange(-.5, 3), minor=True)
            ax.set_yticks(np.arange(-.5, 3), minor=True)
            ax.grid(which="minor", color=SURF, linewidth=3)
            ax.tick_params(which="both", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{title}\n{cfg.EXPOSURE[e].capitalize()} exposure week", fontsize=9,
                         color=INK, loc="left")
    fig.suptitle(f"Optimal action by control and current dose (recent exposure, week {WEEK})",
                 x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, "Same action in every week except the last; well-controlled streak k does "
             "not change it. Only the interaction case reacts to High exposure.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "policy_heatmap.png", dpi=200)


def scenario_results():
    d = pd.read_csv(RES / "scenario_results.csv")
    scen = ["historical", "recent", "future_moderate", "future_severe"]
    labels = ["historical\n2003-14", "recent\n2015-25", "future\nmoderate", "future\nsevere"]
    pols = [("optimal", BLUE), ("fixed high", ORANGE), ("guideline", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
    for ax, patient in zip(axes, ("base", "sensitive")):
        g = d[d.patient == patient]
        for name, color in pols:
            y = [-g[(g.scenario == s) & (g.policy == name)].ret.item() for s in scen]
            ax.plot(range(4), y, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
            ax.annotate(name, (3, y[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        ax.set_xticks(range(4), labels)
        ax.set_xlim(-0.3, 3.9)
        ax.set_title(f"{patient} patient", loc="left", fontsize=10, color=INK)
        ax.set_ylabel("QALY days lost per year (lower is better)")
        ax.grid(axis="y", color=GRID)
    fig.suptitle("Climate scenarios raise the loss for every policy; the optimal policy stays best",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "scenario_results.png", dpi=200)


def sample_path(period="recent", seed=None):
    """A simulated exposure year from P_env with at least one High week in the smoke season."""
    em = env(period)
    for s in range(10_000) if seed is None else [seed]:
        rng = np.random.default_rng(s)
        e = [int(rng.choice(3, p=em.p0))]
        for t in range(cfg.N_WEEKS - 1):
            e.append(int(rng.choice(3, p=em.P[t, e[-1]])))
        if any(x == 2 for x in e[28:44]) and any(x == 2 for x in e[:28]):
            return np.array(e), s
    raise RuntimeError("no suitable year found")


def sample_year():
    path, seed = sample_path()
    runs = []
    for title, cm in (("optimal, default", ClinicalModel()),
                      ("optimal, interaction 0.75", ClinicalModel(attenuation=0.75))):
        mdp = AsthmaMDP(cm, env("recent"))
        pol = as_policy(solve(mdp)[1])
        runs.append((title, mdp.rollout(pol, start=(1, 1, int(path[0]), 0, 0), seed=11,
                                        exposure_path=path)))
    fig, axes = plt.subplots(4, 1, figsize=(10, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [0.6, 0.6, 0.6, 1.6]})
    weeks = np.arange(cfg.N_WEEKS)
    strips = [("exposure", path, EXPO_COLORS, cfg.EXPOSURE)]
    for title, log in runs:
        strips.append((f"control\n({title.split(', ')[1]})", np.array([w["c"] for w in log]),
                       CTRL_COLORS, cfg.CONTROL))
    for ax, (name, vals, colors, levels) in zip(axes[:3], strips):
        ax.imshow(vals[None, :], aspect="auto", cmap=ListedColormap(colors), vmin=0, vmax=2,
                  extent=(-0.5, cfg.N_WEEKS - 0.5, 0, 1))
        ax.set_yticks([0.5], [name], fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    ax = axes[3]
    for (title, log), color, off in zip(runs, (BLUE, ORANGE), (-0.04, 0.04)):
        dose = np.array([w["m"] + w["action"] for w in log]) + off
        ax.step(weeks, dose, where="mid", color=color, lw=2, label=f"dose: {title}")
        x = [w["week"] for w in log if w["exacerbation"]]
        ax.plot(x, [dose[i] for i in x], "v", color=color, ms=8, mec="white")
    ax.set_yticks(range(3), cfg.MEDICATION)
    ax.set_ylim(-0.4, 2.4)
    ax.set_xlabel("week of year (0 = Jan 1)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    fig.suptitle(f"One simulated recent-exposure year (seed {seed}): exposure (light→dark = "
                 "low→high), control (light→dark = well→poorly), and dose", x=0.01, ha="left",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "sample_year.png", dpi=200)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    policy_heatmap()
    scenario_results()
    sample_year()
    print(f"Saved figures to {FIG}")
