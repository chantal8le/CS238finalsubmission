# Adaptive asthma controller medication under climate-driven exposure (CS238 final project)

A finite-horizon MDP that chooses, week by week for a year, whether a patient with
asthma should step their inhaled corticosteroid (ICS) dose up, hold it, or step it down,
given their current asthma control and their environmental exposure (wildfire smoke and
pollen in Eugene, OR). We solve it exactly with backward induction and compare the optimal
policy with guideline-style baselines under historical, recent, and projected future exposure.

- **Environment model** (Eva): `env/`
- **Clinical model, reward, MDP, solver** (Chantal): `src/`

`MODEL_DESCRIPTION.md` describes the full model: every equation, where each number comes from,
the baselines, the analyses and their results, and the limitations.

## The MDP

| | |
|---|---|
| State | `(c, m, e, t, k)`: control `c` ∈ {well, partly, poorly}, ICS level `m` ∈ {low, medium, high}, exposure `e` ∈ {low, moderate, high}, week `t` = 0–51, and `k` = consecutive well-controlled weeks (capped at 12, so the guideline step-down rule stays Markov). 18,252 states. |
| Actions | −1 step down, 0 hold, +1 step up (within the low–high bounds; the optimizer steps down only when the patient is well controlled, as in GINA) |
| Timing | The new dose `m' = m + a` takes effect this week. Then `c' ~ P(c' \| c, m', e)`, `e' ~ P_env[t, e, ·]`, and an attack happens with `P(X \| c', e')`. |
| Reward | Minus the quality-adjusted life **days** lost that week: symptom burden from control-level utilities, attack disutility, ICS side effects, and drug cost converted at $100k/QALY |
| Horizon | 52 weeks, no discounting, solved by backward induction (Kochenderfer, *Algorithms for Decision Making*, Ch. 7) |

Where the numbers come from (every value in `src/config.py` is tagged `[DATA]`, `[LIT]`,
`[ASSUMPTION]` or `[CHOICE]`):

- **Control transitions:** AAMOS-00 smartphone study, 256 week-to-week transitions from 19
  patients, Dirichlet-smoothed. This is the baseline at medium dose and low exposure.
- **Medication effect:** odds ratios calibrated to GOAL (Bateman 2004) for improvement and
  checked against FAST (McKeever 2018) for attacks
- **Exposure effect:** separate for smoke and pollen, mixed by how often each source causes a
  given week's exposure level. Smoke: Gan 2020 (Oregon; reliever fills for control, ED visits
  for attacks). Pollen attacks: a UK Biobank case-crossover study. Pollen control: DellaValle 2012
  (daily symptoms in children on maintenance medication, by tree pollen quintile).
- **Exacerbations:** AAMOS attack proxy, scaled to FAST's usual-care attack rate
- **Utilities:** Oh 2022 (by control level) and Lloyd 2007 (attacks)
- **Drug cost:** CMS NADAC prices for generic fluticasone propionate at GOAL's doses
- **Exposure chain:** EPA PM2.5 and NAB pollen for Eugene 2003–2025, as seasonal Markov
  chains. Historical is 2003–2014, recent is 2015–2025, and there are two future scenarios.
  See `MODEL_DESCRIPTION.md`, section 4.

## Repository layout

```
env/                 Eva: PM2.5 download, discretizing, pollen, P_env fitting, scenarios, validation
data/processed/      p_env.npz: the fitted exposure chains (read by src/environment_model.py)
src/
  config.py          every tunable number, with its source
  clinical_model.py  P(c' | c, m', e) and P(attack | c', e')
  environment_model.py  loads Eva's P_env for a period or scenario
  rewards.py         weekly reward (QALY days lost)
  mdp.py             states, actions, transitions, simulation (rollout)
  policies.py        baselines: guideline, maintain, fixed, seasonal / calendar(start, length)
  patients.py        patient types: base, sensitive, mild (AAMOS mild subgroup), mild_sensitive
  blind.py           exposure-blind MDP (same model, exposure unseen) -> value of exposure info
  calendar.py        calendar rules: vectorized exact evaluation + tuning over ~8k windows
  solve.py           backward induction
  evaluate.py        exact policy evaluation (no simulation noise)
  analysis.py        helpers for the uncertainty / sensitivity scripts
scripts/
  run_scenarios.py   4 patients x 4 exposure scenarios -> results/scenario_results.csv
  climate_framings.py  patient x attenuation x side-effect grid: exposure map, dose by week,
                     calendar vs state rule -> results/{exposure_map,dose_by_week,calendar_*}.csv
  plot_climate.py    figures for climate_framings -> figures/
  build_patient_types.py  rebuild the per-severity AAMOS counts behind src/patients.py
  exposure_check.py  implied attack ORs vs literature, attacks attributable to smoke / pollen
  posterior_uncertainty.py  re-solve under 500 posterior draws of the AAMOS inputs
  sensitivity.py     one-at-a-time sensitivity + medication x exposure sweep
  side_effect_threshold.py  how big a side-effect cost makes stepping down pay
  plot_analysis.py   figures for the two analyses -> figures/
  plot_policy.py     policy heatmap, scenario results, sample year -> figures/
  build_patient_weeks.py  rebuild the AAMOS counts (needs the AAMOS-00 download)
tests/               62 tests (distributions, monotonicity, Bellman consistency, smoke/pollen mix, ...)
results/             CSV outputs of the scripts above
figures/             figures used in the write-up
MODEL_DESCRIPTION.md full model description: equations, sources, results, limitations
```

## How to run

From the repo root, with Python 3 and `numpy` (plus `pytest` for the tests):

```bash
python -m pytest tests            # 62 tests, a few seconds
python -m scripts.run_scenarios    # 4 patients x 4 scenarios, solved and evaluated (~20 s)
python -m scripts.climate_framings --workers 6  # 80-cell grid (~2 min), then:
python -m scripts.plot_climate     # exposure map, climate cost, dose by week, calendar vs state
python -m scripts.exposure_check   # attack-risk check for smoke and pollen (~2 s)
python -m scripts.posterior_uncertainty  # AAMOS posterior draws (~7 min; --draws 100 is faster)
python -m scripts.sensitivity      # one-at-a-time sensitivity + interaction sweep (~2 min)
python -m scripts.side_effect_threshold  # how big a side-effect disutility makes stepping down pay
python -m scripts.plot_analysis    # uncertainty / sensitivity figures (needs matplotlib)
python -m scripts.plot_policy      # policy heatmap, scenario results, sample year (needs matplotlib)
```

Everything above runs from `data/processed/p_env.npz`. The raw data behind it is not included:
the EPA PM2.5 files can be re-downloaded with `env/download_pm25.py`, but the NAB pollen counts are
licensed, so the exposure pipeline in `env/` can't be rerun from this repository alone.

## Results: four patients × four exposure scenarios (real smoke + NAB pollen)

Exact expected values per year, start partly controlled on medium dose. Return is in QALY
days (higher is better). Patients (`src/patients.py`):

- **Moderate-severe** (`base`): the pooled AAMOS-00 cohort (17 of 19 patients report moderate
  or severe asthma).
- **Mild** (`mild`): the AAMOS-00 patients who report mild asthma. Only 2 patients and 26
  transitions, so each row is shrunk toward the cohort (prior weight 3 transitions; 2 weeks for
  the attack rates, made non-decreasing in control). A well-controlled mild patient stays
  well 68% of weeks at medium dose, compared with 7% for the cohort.
- **Exposure-sensitive** (`sensitive`, `mild_sensitive`): every exposure log-odds-ratio doubled.

| Patient | Scenario | Optimal | Guideline | Fixed high | Calendar (tuned) | Seasonal | Attacks / yr |
|---|---|---:|---:|---:|---:|---:|---:|
| Moderate-severe | historical | **−87.01** | −88.10 | −87.55 | −87.47 | −92.91 | 0.46 |
| Moderate-severe | future severe | **−87.47** | −88.53 | −87.99 | −87.91 | −93.31 | 0.47 |
| Mod-severe, sensitive | historical | **−89.05** | −89.99 | −89.47 | −89.39 | −94.82 | 0.52 |
| Mod-severe, sensitive | future severe | **−90.00** | −90.89 | −90.38 | −90.30 | −95.58 | 0.56 |
| Mild | historical | **−69.07** | −71.97 | −73.19 | −72.80 | −73.22 | 0.39 |
| Mild | future severe | **−69.32** | −72.24 | −73.37 | −72.99 | −73.58 | 0.40 |
| Mild, sensitive | historical | **−70.16** | −73.18 | −74.01 | −73.67 | −74.37 | 0.43 |
| Mild, sensitive | future severe | **−70.70** | −73.75 | −74.42 | −74.08 | −75.14 | 0.46 |

All 16 patient × scenario rows are in `results/scenario_results.csv`. *Calendar (tuned)* is the
best high-dose window (start, length, low level) tuned on historical exposure. *Seasonal* is
now the pollen-season window (weeks 9–28) at the default settings.

- **The optimal policy is worth much more for mild patients:** it gains 2.9–3.1 QALY days / yr
  over the best baseline (the guideline), against 0.3–0.5 for moderate-severe patients (where
  the best baseline is the tuned calendar rule, which is close to "always high").
- **Attack risk matches the literature for both sources.** For a patient on usual treatment,
  the model's attack OR for a High week vs a Low week is 1.20 for pollen (target 1.17,
  range 0.99–1.37) and 1.41 for smoke (target 1.36, range 1.17–1.58). That includes the
  extra risk from worse control. After 3 straight High weeks it is 1.23 and 1.47, still in range.
- **Exposure costs more for the sensitive patient, but doesn't change what they should do.**
  Going from historical to future severe costs the base patient 0.5 QALY days a year and the
  sensitive patient 1.0. Exposure causes 10–13% of the base patient's attacks and 19–25% of the
  sensitive patient's. Pollen causes most of them, and smoke's share more than doubles from recent
  to future severe. In the future scenarios the pollen season starts 2–4 weeks earlier, wrapping
  into December, but those added weeks are mostly Moderate, so High pollen weeks barely change. Yet the optimal policy is identical in every scenario, and High weeks get
  the same action as Low weeks.
- **Why:** a dose step helps just as much in a High week as in a Low week, so exposure raises
  risk without making extra medication more worthwhile. Once a higher dose also blunts the
  exposure effect (attenuation 0.25 for the sensitive patient, 0.75 for the base one), about
  21% of states get a different action in High weeks. PROSE (Teach 2015) gives weak evidence for that.
- The optimal policy adapts week to week, stepping up when control slips and down when well.
  For the moderate-severe patient under recent exposure it beats the best baseline (the tuned
  calendar) by 0.45 QALY days a year, fixed high by 0.53, and the guideline by 1.07.
- **Robust to the small AAMOS sample** (moderate-severe patient, recent exposure): across 500
  posterior draws of the clinical inputs, the optimal policy beats every baseline in 97% of them
  (gain 0.47, 90% interval 0.01–1.25), and the policy we report is near-optimal in each (regret
  ≤ 0.15 QALY days / yr at the 95th percentile). In the other 3% the tuned calendar wins by at most
  0.06, because the optimizer may step down only when the patient is well controlled and the
  calendar rule has no such restriction.
- **What decides the gain:** willingness to pay, side-effect disutility, and the medication
  effect (see `figures/sensitivity_gain.png`). Exposure assumptions mostly change the climate
  cost, not the policy.

### Climate framings (`scripts/climate_framings.py`, `scripts/plot_climate.py`)

At the default settings the optimal rule ignores exposure (see above). To find **when** it
doesn't, we solve a grid of 4 patients × medication-exposure attenuation (0, 0.25, 0.5, 0.75, 1)
× high-dose side-effect cost (×0.5, 1, 2, 5 of 0.010 utility / yr): 80 cells, each solved
for all four scenarios, plus an exposure-blind policy (`src/blind.py`) and the best calendar rule.

![exposure map](figures/exposure_map.png)

1. **Where exposure-guided dosing pays off** (`figures/exposure_map.png`). The optimal policy
   reacts to exposure only when a higher dose blunts the exposure effect (attenuation > 0)
   **and** high dose has a real cost. Then up to 22% of states (moderate-severe patients, low
   side-effect cost) or 26–33% (mild sensitive patient, side-effect ×5, attenuation ≥ 0.5) act
   differently in High weeks. Even there, seeing exposure is worth little: at most
   0.21 QALY days / yr over the best exposure-blind policy, because the seasonal calendar
   already predicts most High weeks.
2. **Climate changes the realized schedule more than the rule** (`figures/dose_by_week.png`).
   Between historical and future severe exposure, the rule changes in ≤ 2% of states, but the
   patient spends more weeks on high dose: +0.3 at default, +1.5 for the sensitive
   moderate-severe patient (attenuation 0.5), and +3.6 for the mild sensitive patient
   (side-effect ×5, attenuation 0.5). The climate cost under the optimal policy
   (`figures/climate_cost_map.png`) shrinks as attenuation grows: 0.96 → 0.10 QALY days / yr for
   the sensitive patient.
3. **Calendar rules go stale; the state rule doesn't** (`figures/calendar_vs_state.png`). For
   the mild sensitive patient (side-effect ×2, attenuation 0.5) the best high-dose window
   widens from weeks 7–31 (historical) to 5–36 (recent) to 5–39 (future severe). Keeping the
   historical window under future severe costs 0.27 QALY days / yr (0.36 at attenuation 1);
   keeping the historical **state** rule costs ≈ 0. The state rule also beats the best calendar
   rule outright: by 2.4–4.7 QALY days / yr for mild patients and 0.1–2.3 for moderate-severe
   ones (more as side effects cost more). For moderate-severe patients the best calendar is
   nearly "always high", so it has no season to go stale.

![dose by week](figures/dose_by_week.png)
![calendar vs state](figures/calendar_vs_state.png)

**Caveats.** The effects are small in absolute terms (tenths of a QALY day per year). The mild
patient rests on 2 AAMOS patients, shrunk toward the cohort. Attenuation has only weak support
(PROSE) and is a sensitivity axis, not a calibrated value.

See `MODEL_DESCRIPTION.md` for every calibration, sensitivity range, and limitation.
