"""Side-effect threshold: how large must the high-dose ICS side-effect disutility be before
adaptive dosing pays off? (No published ICS side-effect utility decrement exists.)

High-dose decrement d (annual utility), medium = d / 3, low = 0. Base patient, recent exposure.
Usage (from the repo root):  python -m scripts.side_effect_threshold
Writes results/side_effect_threshold.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.analysis import patched, run_case
from src.clinical_model import ClinicalModel

OUT = Path(__file__).resolve().parent.parent / "results" / "side_effect_threshold.csv"
DECREMENTS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1)


def one(d: float) -> dict:
    with patched(SIDE_EFFECT_DISUTILITY=(0.0, d / 3, d)):
        r = run_case(ClinicalModel(), "recent")
    return {"high_dose_decrement": d, "gain": r["gain"], "best_baseline": r["best_baseline"],
            "gain_guideline": r["gain_guideline"], "changes": r["changes_opt"], "mean_med": r["med_opt"]}


def main():
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame(pool.map(one, DECREMENTS))
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(df.round(2).to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
