"""One-at-a-time sensitivity analysis (base patient).

Each assumption is moved to the low and high end of its range (from src/config.py and
MODEL_DESCRIPTION.md) while everything else stays at its default. For every setting:
  gain           optimal minus best baseline, recent exposure (QALY days / yr)
  gain_guideline optimal minus the guideline policy, recent exposure
  changes        dose changes / yr under the optimal policy
  responds       % of (week, control, dose) states where the action at High exposure
                 differs from the action at Low (does the policy react to exposure?)
  climate_cost   optimal return, historical minus future_severe (QALY days / yr)
  policy_shift   % of states where the historical- and future_severe-optimal actions differ

Then a dedicated sweep of the medication x exposure interaction (EXPOSURE_MED_ATTENUATION),
the one assumption that decides whether the optimal policy responds to exposure.

Usage (from the repo root):  python -m scripts.sensitivity [--workers 4]
Writes results/sensitivity_oat.csv and results/sensitivity_attenuation.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as cfg
from src.analysis import patched, run_case
from src.clinical_model import ClinicalModel

OUT = Path(__file__).resolve().parent.parent / "results"
SE = np.asarray(cfg.SIDE_EFFECT_DISUTILITY)

# (parameter, setting label, ClinicalModel kwargs, config patches).  "base" is run once.
SETTINGS = [
    ("baseline", "defaults", {}, {}),
    ("Medication: improve OR", "2.5 (GOAL low)", {"med_or_improve": 2.5}, {}),
    ("Medication: improve OR", "6 (GOAL high)", {"med_or_improve": 6.0}, {}),
    ("Medication: worsen OR", "1.2", {"med": 1.2, "med_or_improve": cfg.MED_OR_IMPROVE["base"]}, {}),
    ("Medication: worsen OR", "2.2", {"med": 2.2, "med_or_improve": cfg.MED_OR_IMPROVE["base"]}, {}),
    ("Dose-response shape", "plateau (high = +0.5 step)", {}, {"DOSE_EFFECT_POSITION": (-1.0, 0.0, 0.5)}),
    ("Exposure OR on control (smoke + pollen)", "weak", {"exposure": "weak"}, {}),
    ("Exposure OR on control (smoke + pollen)", "strong", {"exposure": "strong"}, {}),
    ("Exposure OR on attacks", "weak", {"exac_exposure": "weak", "exac_smoke": "weak"}, {}),
    ("Exposure OR on attacks", "strong", {"exac_exposure": "strong", "exac_smoke": "strong"}, {}),
    ("Exposure-sensitive patient", "all exposure log-ORs x2", {"sensitivity": "sensitive"}, {}),
    ("Medication x exposure interaction", "attenuation 0.5", {"attenuation": 0.5}, {}),
    ("Attack rate (EXAC_SCALE)", "x0.5 (0.045)", {"exac_scale": 0.045}, {}),
    ("Attack rate (EXAC_SCALE)", "x2 (0.18)", {"exac_scale": 0.18}, {}),
    ("Dirichlet prior alpha", "0.5", {"alpha": 0.5}, {}),
    ("Dirichlet prior alpha", "2", {"alpha": 2.0}, {}),
    ("Utilities by control", "CI lower ends (.84/.75/.63)", {}, {"UTILITY": (0.84, 0.75, 0.63)}),
    ("Utilities by control", "CI upper ends (.90/.88/.80)", {}, {"UTILITY": (0.90, 0.88, 0.80)}),
    ("Attack duration", "1 week", {}, {"ATTACK_WEEKS": 1}),
    ("Attack duration", "4 weeks", {}, {"ATTACK_WEEKS": 4}),
    ("Hospitalized share of attacks", "2%", {}, {"HOSPITAL_FRACTION": 0.02}),
    ("Hospitalized share of attacks", "15%", {}, {"HOSPITAL_FRACTION": 0.15}),
    ("Side-effect disutility", "none (x0)", {}, {"SIDE_EFFECT_DISUTILITY": tuple(SE * 0)}),
    ("Side-effect disutility", "x3", {}, {"SIDE_EFFECT_DISUTILITY": tuple(SE * 3)}),
    ("Drug prices", "generic FP/salmeterol", {}, {"DRUG_COST_PER_WEEK": (14.17, 16.91, 22.83)}),
    ("Drug prices", "brand Advair", {}, {"DRUG_COST_PER_WEEK": (34.81, 43.71, 59.19)}),
    ("Willingness to pay", "$50k / QALY", {}, {"WTP_PER_QALY": 50_000}),
    ("Willingness to pay", "$150k / QALY", {}, {"WTP_PER_QALY": 150_000}),
    ("Dose-change cost", "$110 (clinic visit per change)", {}, {"CHANGE_COST_USD": 110.0}),
]


def outcomes(kwargs: dict, patches: dict) -> dict:
    with patched(**patches):
        cm = ClinicalModel(**kwargs)
        rec = run_case(cm, "recent")
        hist = run_case(cm, "historical", baselines=False)
        fut = run_case(cm, "future_severe", baselines=False)
    return {
        "ret_opt": rec["ret_opt"], "best_baseline": rec["best_baseline"],
        "gain": rec["gain"], "gain_guideline": rec["gain_guideline"],
        "changes": rec["changes_opt"], "mean_med": rec["med_opt"],
        "responds_pct": 100 * rec["exposure_response"],
        "climate_cost": hist["ret_opt"] - fut["ret_opt"],
        "policy_shift_pct": 100 * float((hist["table"] != fut["table"]).mean()),
    }


def _oat(item):
    param, label, kwargs, patches = item
    return {"parameter": param, "setting": label, **outcomes(kwargs, patches)}


def _att(item):
    patient, att = item
    return {"patient": patient, "attenuation": att,
            **outcomes({"sensitivity": patient, "attenuation": att}, {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    cols = ["gain", "gain_guideline", "changes", "responds_pct", "climate_cost", "policy_shift_pct"]

    with ProcessPoolExecutor(args.workers) as pool:
        oat = pd.DataFrame(pool.map(_oat, SETTINGS))
        att = pd.DataFrame(pool.map(_att, [(p, a) for p in ("base", "sensitive")
                                           for a in (0.0, 0.25, 0.5, 0.75, 1.0)]))
    oat.to_csv(OUT / "sensitivity_oat.csv", index=False, float_format="%.4f")
    att.to_csv(OUT / "sensitivity_attenuation.csv", index=False, float_format="%.4f")

    print("One-at-a-time sensitivity (base patient; QALY days / yr; % of states)")
    print(oat.set_index(["parameter", "setting"])[["best_baseline"] + cols].round(2).to_string())

    base = oat.iloc[0]
    swing = (oat.iloc[1:].groupby("parameter", sort=False)["gain"]
             .agg(lambda g: (g - base["gain"]).abs().max()).sort_values(ascending=False))
    print(f"\nLargest change in the optimal policy's gain over the best baseline "
          f"(default {base['gain']:.2f} QALY days / yr):")
    for p, v in swing.items():
        print(f"  {p:36} {v:5.2f}")

    print("\nMedication x exposure interaction (attenuation), both patients:")
    print(att.set_index(["patient", "attenuation"])[cols + ["mean_med"]].round(2).to_string())
    print(f"\nSaved {OUT / 'sensitivity_oat.csv'} and {OUT / 'sensitivity_attenuation.csv'}")


if __name__ == "__main__":
    main()
