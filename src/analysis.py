"""Shared helpers for the uncertainty and sensitivity scripts.

run_case() solves one MDP and evaluates the optimal policy and the baselines exactly
(src/evaluate.py), returning the summary numbers the report needs.
"""
from contextlib import contextmanager

import numpy as np

from . import config as cfg
from . import calendar, policies
from .environment_model import EnvironmentModel
from .evaluate import evaluate
from .mdp import AsthmaMDP
from .solve import as_policy, solve

BASELINES = {
    "guideline": policies.guideline,
    "fixed high": policies.fixed(2),
    "seasonal": policies.seasonal(),
    "maintain medium": policies.maintain,
}
START = (1, 1, None, 0, 0)        # partly controlled, medium dose, week-0 exposure ~ p0

_ENVS = {}


def env(period: str) -> EnvironmentModel:
    """Eva's P_env for a period / scenario (cached; it never changes within a run)."""
    if period not in _ENVS:
        _ENVS[period] = EnvironmentModel(period)
    return _ENVS[period]


@contextmanager
def patched(**values):
    """Temporarily set config values, e.g. patched(ATTACK_WEEKS=4). Restored afterwards.

    The clinical model reads config when it is built and the reward reads it on every call,
    so build the ClinicalModel *inside* the with-block.
    """
    old = {k: getattr(cfg, k) for k in values}
    try:
        for k, v in values.items():
            setattr(cfg, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)


def exposure_response(policy_table) -> float:
    """Share of (week, control, dose) at k = 0 where the optimal action at High exposure differs
    from the action at Low. Week 51 is left out: there the horizon ends and actions can differ
    for reasons unrelated to exposure."""
    p = policy_table[:51, :, :, :, 0]
    return float((p[:, :, :, 2] != p[:, :, :, 0]).mean())


def run_case(clinical, period: str, baselines=True, extra_policies=None) -> dict:
    """Solve under `period` and evaluate. Returns a flat dict of results plus the policy table."""
    mdp = AsthmaMDP(clinical, env(period))
    U, table, _ = solve(mdp)
    opt = evaluate(mdp, as_policy(table), START)
    out = {"ret_opt": opt["ret"], "attacks_opt": opt["attacks"], "changes_opt": opt["changes"],
           "med_opt": opt["med"], "well_opt": opt["well"], "poorly_opt": opt["poorly"],
           "exposure_response": exposure_response(table), "table": table}
    if baselines:
        rets = {name: evaluate(mdp, pol, START)["ret"] for name, pol in BASELINES.items()}
        # best calendar rule for this patient, tuned on HISTORICAL exposure (as in run_scenarios)
        rule, _, _ = calendar.tune(clinical, env("historical"))
        rets["calendar (tuned)"] = evaluate(
            mdp, policies.calendar(rule[2], rule[3], rule[1], rule[0]), START)["ret"]
        best = max(rets, key=rets.get)
        out.update({f"ret_{name}": r for name, r in rets.items()})
        out["best_baseline"] = best
        out["gain"] = opt["ret"] - rets[best]                # QALY days / yr saved vs best baseline
        out["gain_guideline"] = opt["ret"] - rets["guideline"]
    for name, pol in (extra_policies or {}).items():
        out[f"ret_{name}"] = evaluate(mdp, pol, START)["ret"]
    return out


def sample_clinical_inputs(rng: np.random.Generator, alpha: float = None):
    """One draw of the AAMOS-estimated inputs from their posteriors.

    Control transitions: each row ~ Dirichlet(counts + alpha), the same prior whose mean is
    the point estimate (DM book Ch 4.2). Attack proxy: each level ~ Beta(x + a, n - x + b);
    a draw that is lower for a worse control level is made non-decreasing with a running
    max, the sampling analogue of the pool-adjacent-violators fix in exacerbation_baseline().
    """
    alpha = cfg.DIRICHLET_ALPHA if alpha is None else alpha
    counts = np.asarray(cfg.BASELINE_COUNTS, float) + alpha
    base = np.array([rng.dirichlet(row) for row in counts])
    a, b = cfg.EXAC_PRIOR
    exac = np.array([rng.beta(x + a, n - x + b) for x, n in cfg.EXAC_COUNTS])
    return base, np.maximum.accumulate(exac)
