"""Clinical model: P(c' | c, m', e) and P(X | c', e').

Baseline transitions come from AAMOS-00 counts (smoothed). Medication and exposure
shift that baseline through odds ratios on "improve" and "worsen" mass.

Exposure is max(smoke, pollen). Smoke and pollen get their own odds ratios, and each call can
pass `smoke_share` = P(this level comes from smoke | week, level) from Eva's P_env file; the
result is the mixture  share * P_smoke + (1 - share) * P_pollen. smoke_share = 0 (the default)
gives the pollen-only model, which is the original single-exposure model.
"""
import numpy as np

from . import config as cfg


def baseline_matrix(alpha: float = cfg.DIRICHLET_ALPHA) -> np.ndarray:
    """Smoothed 3x3 P(c' | c) at the baseline medication and exposure (posterior mean)."""
    counts = np.asarray(cfg.BASELINE_COUNTS, dtype=float) + alpha
    return counts / counts.sum(axis=1, keepdims=True)


def _shift_row(row: np.ndarray, c: int, odds_mult_worse: float,
               odds_mult_better: float = None) -> np.ndarray:
    """Multiply odds of worsening by `odds_mult_worse` and odds of improving by
    `odds_mult_better` (default: the inverse of odds_mult_worse).

    "Worse" = all mass on c' > c, "better" = all mass on c' < c. The split inside each
    group keeps the baseline proportions. Staying absorbs the rest.
    """
    row = row.copy()
    better, worse = row[:c].sum(), row[c + 1:].sum()

    def scale(p, mult):
        if p <= 0:
            return 0.0
        odds = p / (1 - p) * mult
        return odds / (1 + odds)

    if odds_mult_better is None:
        odds_mult_better = 1 / odds_mult_worse
    new_better = scale(better, odds_mult_better)
    new_worse = scale(worse, odds_mult_worse)
    total = new_better + new_worse
    if total >= 1:                               # rare; keep a sliver of "stay"
        new_better, new_worse = new_better / total * 0.999, new_worse / total * 0.999
    if better > 0:
        row[:c] *= new_better / better
    if worse > 0:
        row[c + 1:] *= new_worse / worse
    row[c] = 1 - row[:c].sum() - row[c + 1:].sum()
    return row


def exacerbation_baseline() -> np.ndarray:
    """Beta-smoothed P(X | c') at low exposure, forced non-decreasing in c'.

    With only 27 well-controlled weeks, smoothing alone puts "well" (1/27) above
    "partly" (5/120). Pool-adjacent-violators merges such levels into one pooled rate.
    """
    a, b = cfg.EXAC_PRIOR
    blocks = [[x, n, [i]] for i, (x, n) in enumerate(cfg.EXAC_COUNTS)]
    rate = lambda blk: (blk[0] + a) / (blk[1] + a + b)
    i = 0
    while i < len(blocks) - 1:
        if rate(blocks[i]) > rate(blocks[i + 1]):
            x, n, idx = blocks.pop(i + 1)
            blocks[i] = [blocks[i][0] + x, blocks[i][1] + n, blocks[i][2] + idx]
            i = max(i - 1, 0)
        else:
            i += 1
    out = np.empty(3)
    for blk in blocks:
        out[blk[2]] = rate(blk)
    return out


class ClinicalModel:
    def __init__(self, med="base", exposure="base", exac_exposure="base",
                 alpha=cfg.DIRICHLET_ALPHA, med_or_improve=None, exac_scale="base",
                 attenuation=None, pollen_exposure=None, exac_smoke="base", sensitivity="base",
                 base_matrix=None, exac_rates=None):
        """base_matrix / exac_rates: override the AAMOS baseline P(c'|c) (3x3) and the unscaled
        P(X | c') (3,), e.g. with a draw from their posterior (scripts/posterior_uncertainty.py).
        exposure / pollen_exposure: control ORs for smoke / pollen weeks (pollen defaults to
        the POLLEN_EXPOSURE_OR scenario with the same name as `exposure`). exac_exposure / exac_smoke: attack ORs for pollen / smoke weeks.
        sensitivity: "base", "sensitive", or a number; every exposure log-OR is multiplied by it.
        """
        self.attenuation = cfg.EXPOSURE_MED_ATTENUATION if attenuation is None else attenuation
        self.base = baseline_matrix(alpha) if base_matrix is None else np.asarray(base_matrix, float)
        self.med_or = cfg.MED_OR[med] if isinstance(med, str) else float(med)
        # improve-OR: explicit number, else the scenario matching `med`, else same as med_or
        if med_or_improve is not None:
            self.med_or_improve = float(med_or_improve)
        elif isinstance(med, str):
            self.med_or_improve = cfg.MED_OR_IMPROVE[med]
        else:
            self.med_or_improve = self.med_or
        # exposure ORs: a scenario name or an explicit (low, moderate, high) tuple
        pick = lambda table, v: table[v] if isinstance(v, str) else tuple(v)
        self.sensitivity = (cfg.EXPOSURE_SENSITIVITY[sensitivity] if isinstance(sensitivity, str)
                            else float(sensitivity))
        sens = lambda ors: tuple(o ** self.sensitivity for o in ors)
        self.exp_or = sens(pick(cfg.EXPOSURE_OR, exposure))                         # smoke
        if pollen_exposure is None:   # pollen scenario follows the smoke scenario name
            pollen_exposure = exposure
            pollen_table = cfg.POLLEN_EXPOSURE_OR if isinstance(exposure, str) else None
        else:
            pollen_table = cfg.POLLEN_EXPOSURE_OR
        self.pollen_exp_or = sens(pick(pollen_table, pollen_exposure))
        self.exac_or = sens(pick(cfg.EXAC_EXPOSURE_OR, exac_exposure))              # pollen
        self.exac_smoke_or = sens(pick(cfg.EXAC_SMOKE_OR, exac_smoke))
        scale = cfg.EXAC_SCALE[exac_scale] if isinstance(exac_scale, str) else float(exac_scale)
        self.exac_base = (exacerbation_baseline() if exac_rates is None
                          else np.asarray(exac_rates, float)) * scale
        # precompute P[source, c, m, e, c'] (source 0 = pollen, 1 = smoke)
        self.tables = np.stack([self._table(self.pollen_exp_or), self._table(self.exp_or)])
        self.table = self.tables[0]   # pollen / single-exposure table (smoke_share = 0)
        # P(X)[source, c', e']
        self.exac_tables = np.array([[[self._exac(self.exac_base[c], ors[e]) for e in range(3)]
                                      for c in range(3)] for ors in (self.exac_or, self.exac_smoke_or)])

    @staticmethod
    def _exac(p: float, odds_ratio: float) -> float:
        odds = p / (1 - p) * odds_ratio
        return odds / (1 + odds)

    def _table(self, exp_or) -> np.ndarray:
        """3x3x3x3 table P[c, m, e, c'] for one source's exposure ORs."""
        table = np.empty((3, 3, 3, 3))
        for c in range(3):
            for m in range(3):
                for e in range(3):
                    d = cfg.DOSE_EFFECT_POSITION[m] - cfg.DOSE_EFFECT_POSITION[cfg.BASELINE_MED]
                    exp_mult = exp_or[e] / exp_or[cfg.BASELINE_EXPOSURE]
                    # medication x exposure interaction (0 = none): higher dose blunts exposure
                    exp_mult **= max(1 - self.attenuation * d, 0.0)
                    worse = self.med_or ** -d * exp_mult
                    better = self.med_or_improve ** d / exp_mult
                    table[c, m, e] = _shift_row(self.base[c], c, worse, better)
        return table

    def clinical_probs(self, control: int, medication: int, exposure: int,
                       smoke_share: float = 0.0) -> np.ndarray:
        """P(next_control | control, medication after action, exposure this week)."""
        t = self.tables[:, control, medication, exposure]
        return t[0] if smoke_share == 0 else (1 - smoke_share) * t[0] + smoke_share * t[1]

    def exacerbation_prob(self, next_control: int, next_exposure: int,
                          smoke_share: float = 0.0) -> float:
        """P(exacerbation during the coming week | its control level and exposure)."""
        p = self.exac_tables[:, next_control, next_exposure]
        return float((1 - smoke_share) * p[0] + smoke_share * p[1])
