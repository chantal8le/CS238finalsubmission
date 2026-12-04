"""When does exposure-guided dosing pay off, and what does climate change do to dosing?

One grid over patient type x medication-exposure interaction (attenuation) x ICS side-effect
cost. For every cell:

1. MAP (results/exposure_map.csv)
   responds_pct   % of (week, control, dose) states where the optimal action at High exposure
                  differs from the action at Low (recent exposure)
   voi            value of seeing exposure: optimal minus the best exposure-blind policy
                  (src/blind.py), recent exposure, QALY days / yr
   climate_cost   optimal return, historical minus future_severe, QALY days / yr
   policy_shift_pct  % of states where the historical- and future_severe-optimal rules differ
   extra_high_dose_weeks  weeks / yr on high dose, future_severe minus historical (optimal)

2. DOSE BY WEEK (results/dose_by_week.csv): expected dose level and P(high dose) for every week
   under each scenario's optimal policy, plus P(High exposure). Shows how climate changes the
   realized schedule even when the rule barely changes.

3. CALENDAR VS STATE RULE (results/calendar_vs_state.csv): a calendar rule (src/calendar.py)
   and the optimal state-based rule are each tuned on HISTORICAL exposure, then used under
   recent / future exposure. Regret = return of the rule re-tuned for that scenario minus the
   return of the stale historical rule. results/calendar_rules.csv lists the tuned windows.

Usage (from the repo root):  python -m scripts.climate_framings [--workers 4]
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as cfg
from src import calendar as cal
from src.analysis import START, env, exposure_response, patched
from src.blind import BlindMDP
from src.evaluate import evaluate
from src.mdp import AsthmaMDP
from src.patients import PATIENTS, clinical
from src.solve import as_policy, solve

OUT = Path(__file__).resolve().parent.parent / "results"
SCENARIOS = ("historical", "recent", "future_moderate", "future_severe")
ATTENUATION = (0.0, 0.25, 0.5, 0.75, 1.0)
SE_SCALE = (0.5, 1.0, 2.0, 5.0)            # x default side-effect disutility (high dose 0.01/yr)
SE = np.asarray(cfg.SIDE_EFFECT_DISUTILITY)


def cell(item):
    patient, att, se = item
    with patched(SIDE_EFFECT_DISUTILITY=tuple(SE * se)):
        cm = clinical(patient, attenuation=att)
        key = {"patient": patient, "attenuation": att, "se_scale": se,
               "se_high": float(SE[2] * se)}
        mdps = {s: AsthmaMDP(cm, env(s)) for s in SCENARIOS}
        tables, evals = {}, {}
        for s, mdp in mdps.items():
            _, tables[s], _ = solve(mdp)
            evals[s] = evaluate(mdp, as_policy(tables[s]), START, by_week=True)
        # value of exposure information (recent)
        _, blind_table, _ = solve(BlindMDP(cm, env("recent")))
        blind = evaluate(mdps["recent"], as_policy(blind_table), START)["ret"]
        hist, sev = evals["historical"], evals["future_severe"]
        row = {**key,
               "responds_pct": 100 * exposure_response(tables["recent"]),
               "voi": evals["recent"]["ret"] - blind,
               "climate_cost": hist["ret"] - sev["ret"],
               "policy_shift_pct": 100 * float((tables["historical"][:51] != tables["future_severe"][:51]).mean()),
               "high_dose_weeks_hist": hist["high_dose_weeks"],
               "high_dose_weeks_severe": sev["high_dose_weeks"],
               "extra_high_dose_weeks": sev["high_dose_weeks"] - hist["high_dose_weeks"],
               "mean_dose_recent": evals["recent"]["med"],
               "ret_opt_recent": evals["recent"]["ret"]}
        weekly = [{**key, "scenario": s, "week": w,
                   "dose": evals[s]["dose_by_week"][w],
                   "high_dose": evals[s]["high_dose_by_week"][w],
                   "high_exposure": evals[s]["high_exposure_by_week"][w]}
                  for s in SCENARIOS for w in range(cfg.N_WEEKS)]
        # calendar vs state rule, both tuned on historical exposure
        cal_hist_rule, _, _ = cal.tune(cm, env("historical"))
        stale_doses, stale_changed = cal.dose_paths([cal_hist_rule])
        state_hist = as_policy(tables["historical"])
        comp, rules = [], []
        for s in SCENARIOS:
            rule_s, ret_cal_s, _ = cal.tune(cm, env(s))
            ret_cal_stale = float(cal.evaluate_paths(cm, env(s), stale_doses, stale_changed)[0])
            ret_state_s = evals[s]["ret"]
            ret_state_stale = evaluate(mdps[s], state_hist, START)["ret"]
            comp.append({**key, "scenario": s,
                         "ret_state": ret_state_s, "ret_state_stale": ret_state_stale,
                         "ret_calendar": ret_cal_s, "ret_calendar_stale": ret_cal_stale,
                         "regret_state": ret_state_s - ret_state_stale,
                         "regret_calendar": ret_cal_s - ret_cal_stale,
                         "state_minus_calendar": ret_state_s - ret_cal_s})
            low, high, start, length = rule_s
            rules.append({**key, "scenario": s, "low": low, "high": high, "start": start,
                          "length": length, "rule": cal.describe(rule_s)})
    return row, weekly, comp, rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    grid = list(itertools.product(PATIENTS, ATTENUATION, SE_SCALE))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(cell, grid))
    OUT.mkdir(exist_ok=True)
    tables = {
        "exposure_map": pd.DataFrame([r[0] for r in results]),
        "dose_by_week": pd.DataFrame([w for r in results for w in r[1]]),
        "calendar_vs_state": pd.DataFrame([c for r in results for c in r[2]]),
        "calendar_rules": pd.DataFrame([c for r in results for c in r[3]]),
    }
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    m = tables["exposure_map"]
    for col, label in [("responds_pct", "% of states acting differently in High vs Low weeks"),
                       ("voi", "value of seeing exposure, QALY days / yr"),
                       ("climate_cost", "climate cost (historical -> future severe), QALY days / yr"),
                       ("extra_high_dose_weeks", "extra weeks on high dose / yr, future severe vs historical")]:
        print(f"\n{label}  (rows: patient, side-effect x; cols: attenuation)")
        print(m.pivot_table(index=["patient", "se_scale"], columns="attenuation", values=col).round(2).to_string())
    c = tables["calendar_vs_state"]
    print("\nRegret of keeping the HISTORICAL rule under future_severe (QALY days / yr):")
    print(c[c.scenario == "future_severe"].pivot_table(
        index=["patient", "se_scale"], columns="attenuation",
        values=["regret_calendar", "regret_state"]).round(3).to_string())
    print(f"\nSaved {', '.join(f'results/{n}.csv' for n in tables)}")


if __name__ == "__main__":
    main()
