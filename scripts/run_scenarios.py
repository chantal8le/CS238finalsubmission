"""Solve and evaluate every patient type under every exposure scenario.

Patients:  src/patients.py: base (moderate-severe AAMOS cohort), sensitive (exposure log-ORs x2),
           mild (AAMOS patients reporting mild asthma), mild_sensitive.
Scenarios: historical (2003-14), recent (2015-25), future_moderate, future_severe
           (Eva's P_env, wildfire smoke + NAB pollen).
For each pair: solve the MDP by backward induction, then evaluate the optimal policy and the
baselines (plus the best calendar rule tuned on HISTORICAL exposure for that patient) EXACTLY (state distribution propagated through the year; equals the average of
infinitely many simulated years). Start: partly controlled, medium dose, week-0 exposure ~ p0.

Usage (from the repo root):  python -m scripts.run_scenarios
Writes results/scenario_results.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import calendar as cal
from src.patients import PATIENTS, clinical
from src.environment_model import EnvironmentModel
from src.evaluate import evaluate
from src.mdp import AsthmaMDP
from src import policies
from src.solve import as_policy, solve

SCENARIOS = ("historical", "recent", "future_moderate", "future_severe")
BASELINES = {
    "guideline": policies.guideline,
    "fixed high": policies.fixed(2),
    "seasonal": policies.seasonal(),
    "maintain medium": policies.maintain,
}
START = (1, 1, None, 0, 0)
OUT = Path(__file__).resolve().parent.parent / "results" / "scenario_results.csv"
COLS = ["ret", "attacks", "attacks_smoke", "well", "poorly", "med", "med_pollen_season",
        "med_smoke_season", "changes", "high_weeks"]


def main():
    rows, tables = [], {}
    for patient in PATIENTS:
        cm = clinical(patient)
        rule, _, _ = cal.tune(cm, EnvironmentModel("historical"))
        tuned = {"calendar (tuned)": policies.calendar(rule[2], rule[3], rule[1], rule[0])}
        print(f"{patient}: best calendar rule on historical exposure = {cal.describe(rule)}")
        for scen in SCENARIOS:
            mdp = AsthmaMDP(cm, EnvironmentModel(scen))
            U, pol, _ = solve(mdp)
            tables[patient, scen] = pol
            for name, p in {"optimal": as_policy(pol), **BASELINES, **tuned}.items():
                rows.append({"patient": patient, "scenario": scen, "policy": name, **evaluate(mdp, p, START)})
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    for patient in PATIENTS:
        print(f"\n=== {patient} patient ===")
        sub = df[df["patient"] == patient].set_index(["scenario", "policy"])[COLS]
        print(sub.reindex(SCENARIOS, level=0).round(2).to_string())

    print("\nOptimal vs best baseline (QALY days / year):")
    for (patient, scen), g in df.groupby(["patient", "scenario"], sort=False):
        g = g.set_index("policy")["ret"]
        best = g.drop("optimal").idxmax()
        print(f"  {patient:14} {scen:16} optimal {g['optimal']:7.2f}   best baseline {best:11} "
              f"{g[best]:7.2f}   gain {g['optimal'] - g[best]:5.2f}")

    print("\nShare of states where the optimal action differs from the historical-optimal one:")
    for patient in PATIENTS:
        ref = tables[patient, "historical"]
        print(f"  {patient:14} " + "   ".join(
            f"{s}: {(tables[patient, s] != ref).mean():.1%}" for s in SCENARIOS[1:]))
    print("\nShare of states where the exposure-sensitive patient's optimal action differs from")
    print("the matching non-sensitive one:")
    for sens, ref in [("sensitive", "base"), ("mild_sensitive", "mild")]:
        print(f"  {sens:14} vs {ref:5} " + "   ".join(
            f"{s}: {(tables[sens, s] != tables[ref, s]).mean():.1%}" for s in SCENARIOS))

    print("\nDoes the optimal policy respond to exposure? States (all weeks, k=0) where the action")
    print("at High exposure differs from the action at Low, by patient and scenario:")
    for (patient, scen), pol in tables.items():
        diff = pol[:, :, :, 2, 0] != pol[:, :, :, 0, 0]
        weeks = sorted({int(t) for t in np.nonzero(diff)[0]})
        print(f"  {patient:14} {scen:16} {diff.mean():5.1%}   weeks: {weeks if len(weeks) < 20 else str(len(weeks)) + ' weeks'}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
