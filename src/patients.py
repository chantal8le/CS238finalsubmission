"""Patient types: which AAMOS-00 patients the clinical baseline comes from, and how sensitive
the patient is to exposure.

    base             moderate-severe: pooled AAMOS-00 cohort (19 patients), literature exposure ORs
    sensitive        moderate-severe, every exposure log-OR x2
    mild             AAMOS-00 patients reporting MILD asthma (2 patients, 26 transitions), each row
                     shrunk toward the pooled cohort (config.PATIENT_PRIOR_*)
    mild_sensitive   mild, every exposure log-OR x2 (the classic seasonal-allergic patient)

Everything else (medication effect, exposure ORs, utilities, costs) is shared.
"""
import numpy as np

from . import config as cfg
from .clinical_model import ClinicalModel, baseline_matrix, exacerbation_baseline

PATIENTS = {
    "base": dict(group="all", sensitivity="base"),
    "sensitive": dict(group="all", sensitivity="sensitive"),
    "mild": dict(group="mild", sensitivity="base"),
    "mild_sensitive": dict(group="mild", sensitivity="sensitive"),
}
LABELS = {
    "base": "Moderate-severe",
    "sensitive": "Moderate-severe, exposure-sensitive",
    "mild": "Mild",
    "mild_sensitive": "Mild, exposure-sensitive",
}


def _pav(rates: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: the closest non-decreasing sequence."""
    blocks = [[r * w, w, [i]] for i, (r, w) in enumerate(zip(rates, weights))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            s, w, idx = blocks.pop(i + 1)
            blocks[i] = [blocks[i][0] + s, blocks[i][1] + w, blocks[i][2] + idx]
            i = max(i - 1, 0)
        else:
            i += 1
    out = np.empty(len(rates))
    for s, w, idx in blocks:
        out[idx] = s / w
    return out


def mild_inputs():
    """(3x3 baseline P(c'|c), unscaled P(X|c')) for the mild patient, shrunk toward the cohort."""
    pooled = baseline_matrix()
    counts = np.asarray(cfg.MILD_BASELINE_COUNTS, float)
    k = cfg.PATIENT_PRIOR_TRANSITIONS
    base = (counts + k * pooled) / (counts.sum(axis=1, keepdims=True) + k)
    x, n = np.asarray(cfg.MILD_EXAC_COUNTS, float).T
    kx = cfg.PATIENT_PRIOR_ATTACK_WEEKS
    rates = (x + kx * exacerbation_baseline()) / (n + kx)
    return base, _pav(rates, n + kx)


def clinical(patient: str, **kwargs) -> ClinicalModel:
    """ClinicalModel for a patient type; kwargs (e.g. attenuation=0.5) are passed through."""
    p = PATIENTS[patient]
    kwargs.setdefault("sensitivity", p["sensitivity"])
    if p["group"] == "mild":
        base, exac = mild_inputs()
        kwargs.setdefault("base_matrix", base)
        kwargs.setdefault("exac_rates", exac)
    return ClinicalModel(**kwargs)
