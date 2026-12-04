"""Check that the model's attack risk matches the literature for BOTH pollen and smoke exposure.

Part 1, attack odds ratios. The literature numbers are TOTAL effects: case-crossover studies
compare attacks on exposed vs unexposed days without conditioning on symptom control. The
model has two paths from exposure to attacks: a direct attack OR, and worse control (which
raises attack risk). So we compute the OR the model IMPLIES, for a patient on usual treatment
(medium dose) whose control is at its usual-care steady state:
    direct     attack OR at the same control level (what config says)
    1 week     exposed this week and next (control shifts once, then the attack week)
    3 weeks    exposed for 3 weeks in a row (a typical High pollen or smoke spell)
and compare with the target:  pollen High 1.17 (0.99-1.37), UK Biobank admissions;
smoke High 1.36 (1.17-1.58), Gan 2020 ED visits scaled to Eugene High-smoke weeks.
For the exposure-sensitive patient the targets are scaled by the same factor (no data).

Part 2, attacks per year attributable to each source, by scenario: expected attacks on usual
treatment (maintain medium) minus the same with that source's effects switched off.

Usage (from the repo root):  python -m scripts.exposure_check
"""
import numpy as np

from src import config as cfg
from src.clinical_model import ClinicalModel
from src.environment_model import EnvironmentModel
from src.evaluate import evaluate
from src.mdp import AsthmaMDP
from src import policies

PATIENTS = ("base", "sensitive")
SCENARIOS = ("historical", "recent", "future_moderate", "future_severe")
TARGETS = {"pollen": (1.17, 0.99, 1.37), "smoke": (1.36, 1.17, 1.58)}   # High vs Low
MED = cfg.BASELINE_MED
OFF = (1.0, 1.0, 1.0)


def usual_care_control(cm: ClinicalModel) -> np.ndarray:
    """Steady-state control distribution on medium dose, Low exposure."""
    P = cm.tables[0][:, MED, 0, :]
    w, v = np.linalg.eig(P.T)
    d = np.real(v[:, np.argmin(abs(w - 1))])
    return d / d.sum()


def attack_prob(cm: ClinicalModel, d: np.ndarray, e: int, src: int, weeks: int) -> float:
    """P(attack in the last of `weeks` weeks at exposure e from source src), from control d."""
    for _ in range(weeks):
        d = d @ cm.tables[src][:, MED, e, :]
    return float(d @ cm.exac_tables[src][:, e])


def odds_ratio(p1, p0):
    return (p1 / (1 - p1)) / (p0 / (1 - p0))


def part1():
    print("PART 1: implied attack odds ratio, High vs Low exposure, medium dose, usual-care control")
    print(f"{'patient':10} {'source':7} {'direct':>7} {'1 week':>7} {'3 weeks':>8}   target (95% range)    verdict")
    for patient in PATIENTS:
        cm = ClinicalModel(sensitivity=patient)
        d = usual_care_control(cm)
        for name, src in (("pollen", 0), ("smoke", 1)):
            direct = (cm.exac_or, cm.exac_smoke_or)[src][2]
            ors = [odds_ratio(attack_prob(cm, d, 2, src, n), attack_prob(cm, d, 0, src, n)) for n in (1, 3)]
            t, lo, hi = (x ** cm.sensitivity for x in TARGETS[name])
            verdict = "within range" if lo <= ors[0] <= hi and lo <= ors[1] <= hi else \
                      ("ABOVE range (exposure counted twice?)" if ors[1] > hi else "check")
            print(f"{patient:10} {name:7} {direct:7.2f} {ors[0]:7.2f} {ors[1]:8.2f}   "
                  f"{t:.2f} ({lo:.2f}-{hi:.2f}){'':5} {verdict}")
    print("  (sensitive targets = base targets ^ sensitivity factor; an assumption, not data)")


def part2():
    print("\nPART 2: attacks per year on usual treatment (maintain medium), by exposure source")
    print(f"{'patient':10} {'scenario':16} {'attacks':>8} {'High wks':>9} {'from pollen':>12} {'from smoke':>11} "
          f"{'% exposure':>11}")
    for patient in PATIENTS:
        for scen in SCENARIOS:
            env = EnvironmentModel(scen)
            run = lambda **kw: evaluate(AsthmaMDP(ClinicalModel(sensitivity=patient, **kw), env),
                                        policies.maintain, start=(1, MED, None, 0, 0))
            full = run()
            no_pollen = run(pollen_exposure=OFF, exac_exposure=OFF)
            no_smoke = run(exposure=OFF, pollen_exposure=cfg.POLLEN_EXPOSURE_OR["base"], exac_smoke=OFF)
            none = run(exposure=OFF, exac_exposure=OFF, exac_smoke=OFF)
            from_pollen = full["attacks"] - no_pollen["attacks"]
            from_smoke = full["attacks"] - no_smoke["attacks"]
            share = (full["attacks"] - none["attacks"]) / full["attacks"]
            print(f"{patient:10} {scen:16} {full['attacks']:8.3f} {full['high_weeks']:9.1f} "
                  f"{from_pollen:12.4f} {from_smoke:11.4f} {share:10.1%}")
    print("  from pollen / smoke = attacks minus attacks with that source's effects switched off;")
    print("  % exposure = share of all attacks that would not happen without any exposure effect.")


if __name__ == "__main__":
    part1()
    part2()
