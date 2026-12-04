"""How much do the results depend on AAMOS-00 being only 19 patients?

The control transitions (256 week-to-week transitions) and the attack proxy come from a small
cohort, so they are uncertain. Their Dirichlet / Beta posteriors say how uncertain. This script
draws N plausible sets of inputs from those posteriors, re-solves the MDP for each draw, and
reports the spread of the results (posterior predictive uncertainty, DM book Ch 4).

For each draw (base patient):
  * recent exposure: optimal vs every baseline (gain over the best baseline), dose changes,
    whether the policy responds to exposure, and how often its actions match the policy
    solved with the point estimate
  * regret of the point-estimate policy: how much worse the policy we report does in that
    draw than the draw's own optimal policy (= what better data could buy)
  * climate cost: optimal return under historical minus under future_severe exposure

Also: prior strength alpha = 0.5 / 1 / 2 (point estimates, no sampling).

Usage (from the repo root):  python -m scripts.posterior_uncertainty [--draws 200] [--workers 4]
Writes results/posterior_draws.csv and results/prior_strength.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as cfg
from src.analysis import run_case, sample_clinical_inputs
from src.clinical_model import ClinicalModel
from src.solve import as_policy

OUT = Path(__file__).resolve().parent.parent / "results"
_REF = {}


def _reference_table():
    if "table" not in _REF:
        _REF["table"] = run_case(ClinicalModel(), "recent", baselines=False)["table"]
    return _REF["table"]


def one_draw(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base, exac = sample_clinical_inputs(rng)
    cm = ClinicalModel(base_matrix=base, exac_rates=exac)
    ref = _reference_table()
    r = run_case(cm, "recent", extra_policies={"point_estimate_policy": as_policy(ref)})
    hist = run_case(cm, "historical", baselines=False)
    fut = run_case(cm, "future_severe", baselines=False)
    row = {k: v for k, v in r.items() if k != "table"}
    row.update(
        seed=seed,
        p_well_stay=base[0, 0], p_partly_stay=base[1, 1], p_poorly_stay=base[2, 2],
        p_poorly_improve=base[2, :2].sum(),
        exac_well=exac[0], exac_partly=exac[1], exac_poorly=exac[2],
        agree_with_point_policy=float((r["table"] == ref).mean()),
        regret_point_policy=r["ret_opt"] - r["ret_point_estimate_policy"],
        climate_cost=hist["ret_opt"] - fut["ret_opt"],
        policy_differs_hist_vs_future=float((hist["table"] != fut["table"]).mean()),
    )
    return row


def summarize(df: pd.DataFrame):
    q = lambda s: f"{s.median():7.2f}   [{s.quantile(.05):6.2f}, {s.quantile(.95):6.2f}]"
    print(f"\nPosterior uncertainty, {len(df)} draws (base patient, recent exposure unless noted)")
    print(f"{'':44}median    90% interval")
    print(f"  {'optimal return (QALY days / yr)':42}{q(df.ret_opt)}")
    print(f"  {'gain over best baseline':42}{q(df.gain)}")
    print(f"  {'gain over guideline':42}{q(df.gain_guideline)}")
    print(f"  {'dose changes / yr (optimal)':42}{q(df.changes_opt)}")
    print(f"  {'attacks / yr (optimal)':42}{q(df.attacks_opt)}")
    print(f"  {'regret of the point-estimate policy':42}{q(df.regret_point_policy)}")
    print(f"  {'share of states matching that policy':42}{q(df.agree_with_point_policy)}")
    print(f"  {'climate cost, historical -> future_severe':42}{q(df.climate_cost)}")
    print(f"  {'% states where High != Low exposure action':42}{q(100 * df.exposure_response)}")
    print(f"  {'% states differing historical vs future':42}{q(100 * df.policy_differs_hist_vs_future)}")
    print(f"\n  optimal beats every baseline in {(df.gain > 0).mean():.0%} of draws; "
          f"best baseline: {df.best_baseline.value_counts().to_dict()}")
    print(f"  policy responds to exposure (any state) in {(df.exposure_response > 0).mean():.0%} of draws; "
          f"historical and future_severe policies differ in {(df.policy_differs_hist_vs_future > 0).mean():.0%}")


def prior_strength():
    rows = []
    for alpha in (0.5, 1.0, 2.0):
        r = run_case(ClinicalModel(alpha=alpha), "recent")
        rows.append({"alpha": alpha, **{k: v for k, v in r.items() if k != "table"}})
    df = pd.DataFrame(rows)
    print("\nPrior strength (Dirichlet alpha per cell), point estimates, recent exposure:")
    print(df[["alpha", "ret_opt", "gain", "best_baseline", "gain_guideline", "changes_opt",
              "exposure_response"]].round(3).to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one_draw, range(args.draws)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "posterior_draws.csv", index=False, float_format="%.5f")
    summarize(df)
    prior_strength().to_csv(OUT / "prior_strength.csv", index=False, float_format="%.5f")
    print(f"\nSaved {OUT / 'posterior_draws.csv'} and {OUT / 'prior_strength.csv'}")


if __name__ == "__main__":
    main()
