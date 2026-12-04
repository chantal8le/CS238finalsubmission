"""Rebuild the per-severity AAMOS-00 counts behind src/patients.py (config.MILD_*).

Same weekly control proxy and attack proxy as scripts/build_patient_weeks.py (GINA items adapted to
one week; questionnaires 5-9 days apart are consecutive), split by the patient-reported severity in
anonym_aamos00_patient_info.csv.

Data: AAMOS-00 on Edinburgh DataShare, https://doi.org/10.7488/ds/3775 (CC BY 4.0; Tsang et al. 2023,
Scientific Data). Needs anonym_aamos00_weeklyquestionnaire.csv and anonym_aamos00_patient_info.csv
(kept in the gitignored data/raw/aamos00/).

Usage (from the repo root):  python -m scripts.build_patient_types [data/raw/aamos00]
"""
import sys

import numpy as np
import pandas as pd


def main(root="data/raw/aamos00"):
    w = pd.read_csv(f"{root}/anonym_aamos00_weeklyquestionnaire.csv").sort_values(["user_key", "date"])
    sev = pd.read_csv(f"{root}/anonym_aamos00_patient_info.csv").set_index("user_key").severity
    for c in ["weekly_night_symp", "weekly_day_symp", "weekly_limit_activity"]:
        w[c] = w[c].fillna(0)            # same assumption as build_patient_weeks.py
    flags = pd.DataFrame({"day": w.weekly_day_symp > 2, "night": w.weekly_night_symp >= 1,
                          "reliever": w.weekly_relief_inhaler >= 2, "limit": w.weekly_limit_activity >= 1})
    w["control"] = np.select([flags.sum(axis=1) == 0, flags.sum(axis=1) <= 2], [0, 1], 2)
    w["exac"] = ((w.weekly_oral == 3) | (w.weekly_hospital != 0) | (w.weekly_er != 0)).astype(int)
    w["severity"] = w.user_key.map(sev)
    w["next_control"] = w.groupby("user_key").control.shift(-1)
    gap = w.groupby("user_key").date.shift(-1) - w.date
    t = w[w.next_control.notna() & gap.between(5, 9)]

    def report(name, tt, ww):
        cnt = pd.crosstab(tt.control, tt.next_control).reindex(index=range(3), columns=range(3), fill_value=0)
        ex = ww.groupby("control").exac.agg(["sum", "size"]).reindex(range(3), fill_value=0)
        print(f"{name}: {tt.user_key.nunique()} patients, {len(tt)} transitions")
        print("  BASELINE_COUNTS =", tuple(map(tuple, cnt.values.tolist())))
        print("  EXAC_COUNTS     =", tuple(map(tuple, ex.values.tolist())))

    report("all (pooled cohort)", t, w)
    for group in ["Mild", "Moderate", "Severe"]:
        report(group, t[t.severity == group], w[w.severity == group])


if __name__ == "__main__":
    main(*sys.argv[1:])
