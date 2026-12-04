"""Smoke vs pollen effects, the exposure-sensitive patient, and exact policy evaluation."""
import numpy as np
import pytest

from src import config as cfg
from src.clinical_model import ClinicalModel
from src.environment_model import EnvironmentModel
from src.evaluate import evaluate
from src.mdp import AsthmaMDP
from src import policies
from src.solve import as_policy, solve

SCENARIOS = ["historical", "recent", "all", "future_moderate", "future_severe"]


@pytest.mark.parametrize("scen", SCENARIOS)
def test_smoke_share_is_a_probability(scen):
    s = EnvironmentModel(scen).share
    assert s.shape == (cfg.N_WEEKS, 3)
    assert np.all((s >= 0) & (s <= 1))
    assert np.all(s[:, 0] == 0)                     # Low has no source
    assert s[:20, 2].max() < 0.05                   # spring High weeks are pollen


def test_future_scenarios_have_more_smoke():
    share = lambda scen: EnvironmentModel(scen).share[23:44, 2].mean()
    assert share("historical") <= share("recent") <= share("future_severe")


def test_share_zero_is_the_single_exposure_model():
    cm = ClinicalModel()
    for c, m, e in np.ndindex(3, 3, 3):
        assert np.allclose(cm.clinical_probs(c, m, e), cm.table[c, m, e])
        assert np.isclose(cm.exacerbation_prob(c, e),
                          cm._exac(cm.exac_base[c], cfg.EXAC_EXPOSURE_OR["base"][e]))


@pytest.mark.parametrize("share", [0.0, 0.3, 1.0])
def test_mixture_is_a_distribution(share):
    cm = ClinicalModel(sensitivity="sensitive")
    for c, m, e in np.ndindex(3, 3, 3):
        p = cm.clinical_probs(c, m, e, share)
        assert np.all(p >= 0) and np.isclose(p.sum(), 1)


def test_smoke_attack_or_is_used_for_smoke_weeks():
    cm = ClinicalModel()
    p_low, p_smoke = cm.exacerbation_prob(1, 0, 1.0), cm.exacerbation_prob(1, 2, 1.0)
    odds = lambda p: p / (1 - p)
    assert np.isclose(odds(p_smoke) / odds(p_low), cfg.EXAC_SMOKE_OR["base"][2])


def test_sensitivity_scales_log_odds_and_zero_removes_exposure():
    base, sens, none = (ClinicalModel(sensitivity=s) for s in ("base", "sensitive", 0.0))
    assert np.allclose(np.log(sens.exac_smoke_or), 2 * np.log(base.exac_smoke_or))
    for c, m in np.ndindex(3, 3):
        assert np.allclose(none.clinical_probs(c, m, 2, 0.5), none.clinical_probs(c, m, 0))
    assert none.exacerbation_prob(2, 2, 0.5) == none.exacerbation_prob(2, 0)
    assert sens.exacerbation_prob(2, 2, 0.5) > base.exacerbation_prob(2, 2, 0.5)


def test_exact_evaluation_matches_dp_value():
    mdp = AsthmaMDP(ClinicalModel(sensitivity="sensitive"), EnvironmentModel("future_severe"))
    U, pol, _ = solve(mdp)
    assert np.isclose(evaluate(mdp, as_policy(pol))["ret"], U[0, 1, 1, 0, 0])


def test_exact_evaluation_matches_simulation():
    mdp = AsthmaMDP(ClinicalModel(), EnvironmentModel("recent"))
    exact = evaluate(mdp, policies.guideline)
    sims = [mdp.rollout(policies.guideline, seed=s) for s in range(400)]
    ret = [sum(w["reward"] for w in log) for log in sims]
    assert abs(np.mean(ret) - exact["ret"]) < 4 * np.std(ret) / np.sqrt(len(ret))
