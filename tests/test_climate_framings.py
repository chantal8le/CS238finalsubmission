"""Patient types, calendar rules, the exposure-blind policy, and per-week evaluation."""
import numpy as np
import pytest

from src import calendar as cal
from src import policies
from src.analysis import START, env
from src.blind import BlindMDP, exposure_marginals
from src.clinical_model import baseline_matrix
from src.evaluate import evaluate
from src.mdp import AsthmaMDP
from src.patients import PATIENTS, clinical, mild_inputs
from src.solve import as_policy, solve


def test_mild_inputs_are_valid_and_milder():
    base, exac = mild_inputs()
    assert np.allclose(base.sum(axis=1), 1) and np.all(base >= 0)
    assert np.allclose(base[2], baseline_matrix()[2])           # never-observed row = cohort
    assert base[0, 0] > baseline_matrix()[0, 0] and base[1, 0] > baseline_matrix()[1, 0]
    assert np.all(np.diff(exac) >= 0)


@pytest.mark.parametrize("patient", list(PATIENTS))
def test_patient_types_build(patient):
    cm = clinical(patient, attenuation=0.5)
    assert np.allclose(cm.tables.sum(axis=-1), 1)


@pytest.mark.parametrize("rule", [(1, 2, 9, 20), (0, 2, 48, 30), (2, 2, 0, 0), (0, 1, 40, 51)])
def test_fast_calendar_evaluation_is_exact(rule):
    cm, E = clinical("mild_sensitive", attenuation=0.5), env("future_severe")
    doses, changed = cal.dose_paths([rule])
    fast = cal.evaluate_paths(cm, E, doses, changed)[0]
    low, high, start, length = rule
    slow = evaluate(AsthmaMDP(cm, E), policies.calendar(start, length, high, low), START)["ret"]
    assert np.isclose(fast, slow)


def test_calendar_window_wraps_into_december():
    pol = policies.calendar(start=48, length=10, high=2, low=1)
    assert pol((1, 1, 0, 50, 0)) == 1 and pol((1, 1, 0, 3, 0)) == 1 and pol((1, 2, 0, 20, 0)) == -1


def test_seasonal_baseline_covers_pollen_season():
    pol = policies.seasonal()
    assert pol((1, 1, 0, 10, 0)) == 1 and pol((1, 2, 0, 35, 0)) == -1


def test_blind_policy_ignores_exposure_and_voi_nonnegative():
    cm, E = clinical("sensitive", attenuation=0.75), env("recent")
    mu = exposure_marginals(E)
    assert np.allclose(mu.sum(axis=1), 1)
    _, blind, _ = solve(BlindMDP(cm, E))
    assert (blind == blind[:, :, :, :1]).all()
    mdp = AsthmaMDP(cm, E)
    U, opt, _ = solve(mdp)
    voi = evaluate(mdp, as_policy(opt), START)["ret"] - evaluate(mdp, as_policy(blind), START)["ret"]
    assert voi >= -1e-9


def test_by_week_outputs_add_up():
    mdp = AsthmaMDP(clinical("base"), env("recent"))
    r = evaluate(mdp, policies.guideline, START, by_week=True)
    assert np.isclose(r["dose_by_week"].mean(), r["med"])
    assert np.isclose(r["high_dose_by_week"].sum(), r["high_dose_weeks"])
    assert np.isclose(r["high_exposure_by_week"].sum(), r["high_weeks"])
