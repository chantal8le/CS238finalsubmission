import itertools

import numpy as np
import pytest

from src import config as cfg
from src.clinical_model import ClinicalModel, baseline_matrix, exacerbation_baseline
from src.environment_model import environment_probs
from src.mdp import AsthmaMDP, is_terminal, valid_actions
from src import policies

SCENARIOS = ["weak", "base", "strong"]
STATES = list(itertools.product(range(3), range(3), range(3), range(cfg.N_WEEKS),
                                range(cfg.WELL_STREAK_CAP + 1)))


@pytest.fixture(scope="module")
def mdp():
    return AsthmaMDP(ClinicalModel())


@pytest.mark.parametrize("med,exp", list(itertools.product(SCENARIOS, SCENARIOS)))
def test_clinical_rows_are_distributions(med, exp):
    cm = ClinicalModel(med=med, exposure=exp)
    assert np.all(cm.table >= 0)
    assert np.allclose(cm.table.sum(axis=-1), 1)


def test_baseline_matches_data_at_baseline_levels():
    cm = ClinicalModel()
    for c in range(3):
        assert np.allclose(cm.clinical_probs(c, cfg.BASELINE_MED, cfg.BASELINE_EXPOSURE),
                           baseline_matrix()[c])


def expected_control(p):
    return float(np.dot(p, [0, 1, 2]))


def test_more_medication_never_worsens_control():
    cm = ClinicalModel()
    for c, e in itertools.product(range(3), range(3)):
        ec = [expected_control(cm.clinical_probs(c, m, e)) for m in range(3)]
        assert ec[0] >= ec[1] >= ec[2]


def test_more_exposure_never_improves_control():
    cm = ClinicalModel()
    for c, m in itertools.product(range(3), range(3)):
        ec = [expected_control(cm.clinical_probs(c, m, e)) for e in range(3)]
        assert ec[0] <= ec[1] <= ec[2]


def test_exacerbation_monotone_in_control_and_exposure():
    cm = ClinicalModel()
    assert np.all(np.diff(exacerbation_baseline()) >= 0)
    for e in range(3):
        p = [cm.exacerbation_prob(c, e) for c in range(3)]
        assert p[0] <= p[1] <= p[2]
    for c in range(3):
        p = [cm.exacerbation_prob(c, e) for e in range(3)]
        assert p[0] <= p[1] <= p[2]


def test_environment_rows_are_distributions():
    for e, t in itertools.product(range(3), range(cfg.N_WEEKS)):
        p = environment_probs(e, t)
        assert p.shape == (3,) and np.all(p >= 0) and np.isclose(p.sum(), 1)


def test_action_bounds():
    assert valid_actions((0, 0, 0, 0, 0)) == [0, 1]
    assert valid_actions((0, 1, 0, 0, 0)) == [-1, 0, 1]
    assert valid_actions((0, 2, 0, 0, 0)) == [-1, 0]


def test_every_transition_is_valid(mdp):
    for s in STATES:
        for a in valid_actions(s):
            out = mdp.transition(s, a)
            assert np.isclose(sum(p for p, _ in out.values()), 1)
            for (c2, m2, e2, t2, k2), (p, r) in out.items():
                assert m2 == s[1] + a and 0 <= m2 <= 2
                assert t2 == s[3] + 1
                assert k2 == (min(s[4] + 1, cfg.WELL_STREAK_CAP) if c2 == 0 else 0)
                assert r <= 0


def test_invalid_action_raises(mdp):
    with pytest.raises(ValueError):
        mdp.transition((0, 2, 0, 0, 0), 1)


def test_rollout_lasts_52_weeks_and_respects_bounds(mdp):
    for pol in [policies.guideline, policies.maintain, policies.fixed(0), policies.fixed(2),
                policies.seasonal()]:
        log = mdp.rollout(pol, seed=3)
        assert len(log) == cfg.N_WEEKS
        assert [w["week"] for w in log] == list(range(cfg.N_WEEKS))
        assert all(0 <= w["m"] <= 2 for w in log)
    assert is_terminal((0, 0, 0, cfg.N_WEEKS, 0))


@pytest.mark.parametrize("period", ["historical", "recent", "all", "future_moderate", "future_severe"])
def test_eva_p_env_loads_and_fits_interface(period):
    from src.environment_model import EnvironmentModel
    env = EnvironmentModel(period)
    assert env.P.shape == (cfg.N_WEEKS, 3, 3) and np.isclose(env.p0.sum(), 1)
    for e, t in itertools.product(range(3), range(cfg.N_WEEKS)):
        assert np.isclose(env(e, t).sum(), 1)


def test_rollout_follows_real_exposure_path(mdp):
    path = [0] * 30 + [1, 2, 2, 1] + [0] * 18
    log = mdp.rollout(policies.guideline, exposure_path=path, seed=1)
    assert [w["e"] for w in log] == path


# ------------------------------------------------------------------ solver
@pytest.fixture(scope="module")
def solved(mdp):
    from src.solve import solve
    return solve(mdp)


def test_solver_actions_are_valid(solved):
    _, pol, _ = solved
    for s in STATES:
        c, m, e, t, k = s
        assert pol[t, c, m, e, k] in valid_actions(s)


def test_bellman_consistency(mdp, solved):
    U, pol, _ = solved
    for s in STATES[::97]:
        c, m, e, t, k = s
        a = pol[t, c, m, e, k]
        q = sum(p * (r + U[t + 1, s2[0], s2[1], s2[2], s2[4]])
                for s2, (p, r) in mdp.transition(s, a).items())
        assert np.isclose(q, U[t, c, m, e, k])
    assert np.all(U[cfg.N_WEEKS] == 0)


def test_optimal_beats_every_baseline_in_expectation(mdp, solved):
    """DP value at the start state >= simulated mean return of each baseline (within noise)."""
    from src.solve import as_policy
    U, pol, _ = solved
    start = (1, 1, 0, 0, 0)
    v_opt = U[0, 1, 1, 0, 0]
    sim_opt = np.mean([sum(w["reward"] for w in mdp.rollout(as_policy(pol), start, seed=s))
                       for s in range(400)])
    assert abs(sim_opt - v_opt) < 3            # simulation agrees with DP value
    for pol_b in [policies.guideline, policies.maintain, policies.fixed(2)]:
        sim_b = np.mean([sum(w["reward"] for w in mdp.rollout(pol_b, start, seed=s))
                         for s in range(400)])
        assert v_opt >= sim_b - 3


def test_optimal_steps_down_only_when_well(solved):
    """GINA-style constraint (config.STEP_DOWN_REQUIRES_WELL): no step-down unless well controlled."""
    _, pol, _ = solved
    assert not (pol[:, 1:] == -1).any()
