"""All tunable numbers in one place.

Every value is tagged with where it comes from:
  [DATA]        estimated from AAMOS-00 (see scripts/build_patient_weeks.py)
  [LIT]         taken from / anchored on a published effect size
  [ASSUMPTION]  placeholder chosen to behave sensibly -- needs a source or a sensitivity range
  [CHOICE]      a project priority, not something data can tell us (reward weights)
"""

# ---------------------------------------------------------------- encodings
CONTROL = ("well", "partly", "poorly")      # c
MEDICATION = ("low", "medium", "high")      # m, abstract ICS intensity
EXPOSURE = ("low", "moderate", "high")      # e, worse of wildfire smoke and NAB pollen that week
N_WEEKS = 52                                # decisions at t = 0..51
WELL_STREAK_CAP = 12                        # k = consecutive well-controlled weeks, capped

# ---------------------------------------------------------------- clinical baseline
# [DATA] AAMOS-00 consecutive-week transition counts, rows = c, cols = c'.
# 256 transitions from 19 patients, control proxy = GINA items from weekly questionnaire.
BASELINE_COUNTS = (
    (9, 4, 0),
    (6, 68, 21),
    (0, 17, 131),
)
# [ASSUMPTION] symmetric Dirichlet pseudo-count added to every cell (Laplace = 1.0).
# Mainly matters for the sparse "well" row (n = 13). Try 0.5 / 1 / 2 in sensitivity.
DIRICHLET_ALPHA = 1.0

# [ASSUMPTION] The AAMOS patients were on their *usual* regimen (dose unknown).
# We treat the data as describing m = medium under the data's typical exposure (= low).
BASELINE_MED = 1
BASELINE_EXPOSURE = 0

# ---------------------------------------------------------------- medication effect
# [ASSUMPTION -> needs LIT] Odds ratio per one medication level ABOVE baseline:
# odds(improve) are multiplied by OR, odds(worsen) divided by OR. Below baseline: reversed.
# Anchor on ICS step-up trials (e.g. CARE-BADGER, STICS) and keep a range.
# FAST check (McKeever 2018, NEJM 378:902; UK adults on ICS with >=1 attack in prior year):
# replaying FAST inside the model (quadruple = step up for 2 weeks when control slips) with
# base settings gives attack IRR ~0.60. FAST's intention-to-treat IRR for steroid courses is
# 0.82 (HR 0.81), but only ~50% of the quadrupling group reported actually quadrupling, so
# the effect among people who did it is larger (~0.55-0.65). "weak" ~ matches the ITT figure.
MED_OR = {"weak": 1.2, "base": 1.6, "strong": 2.2}
# [LIT, calibrated] Separate OR for IMPROVING per level above baseline (None = same as MED_OR).
# A single shared OR barely helps a poorly controlled patient (their baseline improve mass is
# only ~12%), so the solver preferred stepping DOWN when poorly controlled.
# Calibration to GOAL (Bateman et al. 2004, AJRCCM 170:836, Figure 2, fluticasone arm):
#   - run-in on usual treatment: ~8% of patients have a well-controlled week. Our baseline
#     (m = medium, no change), started from the same not-controlled mix, gives 7-9%. Good match.
#   - after stepping up: ~30% by week 2, ~35-40% by weeks 4-8. One step (medium -> high) with
#     improve-OR 4 gives 26% / 32% / 37% at weeks 2 / 4 / 12; OR 6 gives 32% / 41% / 45%.
#   - GOAL keeps rising to ~65% by week 52 because patients climbed 2-3 dose steps and trial
#     adherence was 89%; we don't try to match that.
# Trial effects are likely optimistic for real-world use -> range 2.5 (weak) .. 6 (strong).
MED_OR_IMPROVE = {"weak": 2.5, "base": 4.0, "strong": 6.0}

# [LIT -> confirm] Where each dose level sits on the effect scale (in "steps"). Linear
# (-1, 0, 1) means medium -> high helps as much as low -> medium. ICS dose-response is
# flat at higher doses (e.g. Masoli et al. 2004, Thorax: most of the benefit of fluticasone
# is reached by ~100-250 mcg/day), so a plateau like (-1, 0, 0.3) is more realistic.
DOSE_EFFECT_POSITION = (-1.0, 0.0, 1.0)

# ---------------------------------------------------------------- exposure effect
# [ASSUMPTION anchored on LIT] Odds ratio for each exposure level (low, moderate, high),
# applied to odds(worsen) (and its inverse to odds(improve)). Low = 1 by definition.
# Derivation: Gan et al. 2020 (Oregon smoke) OR 1.077 per 10 ug/m3 PM2.5 (reliever fills).
# In Eva's Eugene fire-season weeks the mean PM2.5 is Low 4.5, Moderate 8.5, High 40.9
# (median 22.4) ug/m3, i.e. +4 and +36 (+18 by median) over Low:
#   moderate ~ 1.077**0.4 = 1.03,  high ~ 1.077**1.8 = 1.14 (median) .. 1.077**3.6 = 1.31 (mean)
# "strong" assumes control responds more than reliever fills do.
# AAMOS (UK) weekly mean PM2.5 is ~4.7 ug/m3, so the data baseline is Eva's "Low".
EXPOSURE_OR = {
    "weak": (1.0, 1.0, 1.14),
    "base": (1.0, 1.03, 1.31),
    "strong": (1.0, 1.1, 1.8),
}

# Exposure is max(smoke, pollen), so a High week can be either source. The MDP gets, for each
# week and level, the share that comes from smoke (Eva's smoke_share, fitted from the weekly data
# per period / scenario) and mixes the smoke- and pollen-specific effects with it.
# Control effect of SMOKE = EXPOSURE_OR above. Control effect of POLLEN:
# [LIT] DellaValle et al. 2012, Epidemiology 23:55 (430 asthmatic children, CT/MA/NY, daily
# diaries, residence-level pollen models), Table 4, children ON maintenance medication (like our
# patient), same-day symptom ORs vs the lowest quintile. NAB levels map onto its tree quintiles:
# Moderate (15-89 grains/m3) ~ 17-91, High (90-1499) ~ 92-379.
#   weak   "any symptom", tree:        1.04 (17-91), 1.02 (92-379) -> (1, 1.04, 1.04)
#   base   wheeze, tree:               1.13 (0.97-1.32), 1.19 (1.01-1.41)
#   strong shortness of breath, tree:  1.31 (1.07-1.61), 1.37 (1.09-1.71)
# Grass in that study stays below ~15 grains/m3 (Eugene's NAB High starts at 20) and shows no
# effect among medication users (any symptom 1.00 at >15), so the tree values stand in for grass.
# Caveats: daily symptoms, not weekly control; children, not adults; rescue-medication ORs ~1.0.
# NB: sensitized children NOT on maintenance medication show grass ORs of 2-4 (Table 5) -- weak,
# cross-sectional support for a medication x exposure interaction (EXPOSURE_MED_ATTENUATION).
POLLEN_EXPOSURE_OR = {
    "weak": (1.0, 1.04, 1.04),
    "base": (1.0, 1.13, 1.19),
    "strong": (1.0, 1.31, 1.37),
}

# [ASSUMPTION, scenario] Exposure-sensitive patient: every exposure log-OR (control and attacks,
# smoke and pollen) is multiplied by this factor. 2 = twice the log-odds effect, e.g. High pollen
# attack OR 1.17 -> 1.37 (the upper 95% CI of the UK Biobank estimate), High smoke control OR
# 1.31 -> 1.72 (close to the "strong" setting). A stand-in for susceptible subgroups (e.g. allergic
# sensitization, children) until a subgroup estimate is chosen.
EXPOSURE_SENSITIVITY = {"base": 1.0, "sensitive": 2.0}

# ---------------------------------------------------------------- patient types (src/patients.py)
# [DATA] AAMOS-00 split by the patient-reported severity in anonym_aamos00_patient_info.csv
# (scripts/build_patient_types.py). Only 2 of the 19 patients with transitions are "Mild"
# (26 transitions, never poorly controlled); Moderate (10) and Severe (7) look alike (~60% of
# weeks poorly controlled), so the pooled cohort is the "moderate-severe" patient.
# Mild counts (rows = this week well/partly/poorly, cols = next week) and attack-proxy weeks:
MILD_BASELINE_COUNTS = ((9, 4, 0), (5, 8, 0), (0, 0, 0))
MILD_EXAC_COUNTS = ((1, 22), (2, 16), (0, 0))
# [ASSUMPTION] Each mild row is shrunk toward the pooled cohort estimate with the same prior
# strength the pooled estimate uses (Dirichlet alpha = 1 per cell -> 3 pseudo-transitions per row;
# Beta(1,1) -> 2 pseudo-weeks per attack rate), centered on the cohort instead of uniform.
# The never-observed "poorly" row therefore equals the cohort's.
PATIENT_PRIOR_TRANSITIONS = 3.0
PATIENT_PRIOR_ATTACK_WEEKS = 2.0

# [ASSUMPTION, LIT says small] Medication x exposure interaction: each level above baseline
# shrinks the log exposure effect by this fraction (0 = no interaction; 0.5 = high dose halves
# the exposure effect; 1 = high dose cancels it; low dose amplifies it symmetrically).
# PROSE (Teach et al. 2015, JACI 136:1476): pre-season ICS boost (dose doubled for the fall
# season) vs placebo, any exacerbation in 90 days 11.1% vs 12.7%, OR 0.86 (0.32-2.30), NS,
# in inner-city children (viral season, not pollen/smoke). -> base 0, sensitivity up to ~0.5.
EXPOSURE_MED_ATTENUATION = 0.0

# ---------------------------------------------------------------- exacerbations
# [DATA] AAMOS-00 exacerbation-proxy weeks / total weeks by control level that week
# (oral steroids more than usual, ER visit, or hospital admission).
EXAC_COUNTS = ((1, 27), (5, 120), (37, 177))
EXAC_PRIOR = (1.0, 1.0)           # [ASSUMPTION] Beta(1,1) smoothing
# [LIT, calibrated] The AAMOS proxy (oral steroids "more than usual" that week) counts every
# week of a course and maintenance users, so it is ~10x too high. Scale it so that a patient
# kept on usual treatment matches FAST's usual-care arm (UK adults like AAMOS):
#   FAST: 52% had a severe attack within a year; 0.61 steroid courses / patient-year.
#   Model with scale 0.09: 49% and 0.68 / year.  GOAL (milder, trial) would be ~0.02.
EXAC_SCALE = {"low": 0.02, "base": 0.09, "high": 1.0}
# [LIT, pollen] UK Biobank case-crossover: OR 1.17 (0.99-1.37) for asthma admission, high
# vs low pollen. Used for POLLEN weeks (and for any week when no smoke share is given).
# Odds ratio for each exposure level (low, moderate, high).
EXAC_EXPOSURE_OR = {
    "weak": (1.0, 1.0, 1.0),
    "base": (1.0, 1.03, 1.17),
    "strong": (1.0, 1.1, 1.37),
}

# [LIT, smoke] Gan et al. 2020 (J Expo Sci Environ Epidemiol 30:618; Oregon 2013 fire season,
# case-crossover, all-payer claims): asthma ED visits OR 1.089 (1.043-1.136) per 10 ug/m3 smoke
# PM2.5. Scaled like EXPOSURE_OR to Eva's Eugene fire-season weeks (+4 ug/m3 Moderate, +36 mean
# / +18 median High over Low):  base = mean, 1.089**0.4, 1.089**3.6;  weak = median High;
# strong = upper CI, 1.136**0.4, 1.136**3.6.  (Johnston 2006, oral-steroid starts OR ~1.3 per
# 5 ug/m3, is too steep to extrapolate to +36.)
EXAC_SMOKE_OR = {
    "weak": (1.0, 1.03, 1.17),
    "base": (1.0, 1.03, 1.36),
    "strong": (1.0, 1.05, 1.58),
}

# ---------------------------------------------------------------- reward
# REWARD_MODE = "qaly": reward = -(quality-adjusted life DAYS lost this week), i.e.
#   R = -365 * [ (1 - U[c'])/52                                     symptom burden  [LIT]
#              + P(X) * attack QALY loss                            exacerbations   [LIT]
#              + (DRUG_COST_PER_WEEK[m'] + CHANGE_COST_USD*1[a!=0]) / WTP   money -> QALYs ]
# REWARD_MODE = "points": the original hand-picked weights below (kept for comparison).
REWARD_MODE = "qaly"

# [LIT] EQ-5D utility by control level (well, partly, uncontrolled): pooled meta-analysis,
# Oh et al. 2022, Front Pharmacol 13:908837. 95% CIs: .84-.90, .75-.88, .63-.80.
UTILITY = (0.87, 0.82, 0.72)

# [LIT] Lloyd, Price & Brown 2007, Prim Care Respir J 16:22 (UK, moderate-severe asthma):
# EQ-5D 0.89 no attack, 0.57 attack treated with oral steroids, 0.33 hospital admission.
ATTACK_UTILITY = 0.57
HOSPITAL_UTILITY = 0.33
HOSPITAL_FRACTION = 0.05   # [ASSUMPTION] share of attacks needing admission -- find a source
ATTACK_WEEKS = 2           # [ASSUMPTION] how long the attack-level utility lasts
# The attack decrement is measured against the UNCONTROLLED utility (0.72), not 0.89, because
# the week's control-level utility is already charged separately (avoids double counting).

# [CHOICE] Willingness to pay per QALY (USD). US convention $100k-150k; sensitivity 50/100/150k.
WTP_PER_QALY = 100_000

# [DATA] CMS NADAC (national average pharmacy acquisition cost), file dated 2026-11-11, median
# of last ~60 days. Mapping = GOAL's fluticasone-propionate (FP) arm, so the dose steps match the
# calibration of MED_OR_IMPROVE: generic FP Diskus, 1 blister per dose, twice daily (14/week).
#   low    FP 100 mcg bid             $2.0552/blister x 14            = $28.77/wk
#   medium FP 250 mcg bid             $2.6813/blister x 14            = $37.54/wk
#   high   FP 500 mcg bid (2 x 250)   $2.6813 x 28                    = $75.08/wk
# Alternatives in the same file: generic fluticasone/salmeterol 100/50, 250/50, 500/50 Diskus =
# $14.17 / $16.91 / $22.83 per week (combination is CHEAPER than FP alone); brand Advair
# 100/50, 250/50, 500/50 = $34.81 / $43.71 / $59.19 per week.
# NADAC is a pharmacy acquisition cost, not what a patient or insurer pays.
DRUG_COST_PER_WEEK = (28.77, 37.54, 75.08)
# [ASSUMPTION -> needs LIT] Utility decrement from ICS side effects by level (annual utility
# points, like UTILITY). With real NADAC prices, drug cost alone never makes stepping down
# worthwhile, so side effects are what keeps the policy off "always high" (GINA's reason
# to step down). Default 0 = not modeled; see MODEL_DESCRIPTION.md §7.4 for the threshold analysis.
SIDE_EFFECT_DISUTILITY = (0.0, 0.0033, 0.01)   # [ASSUMPTION] small; threshold analysis in docs
# [CHOICE] cost of changing dose, USD. 0 = patient-directed adjustment within a written action
# plan (as in FAST, and GINA's ICS-formoterol reliever/maintenance approach), no visit needed.
# 110 = each change needs a clinic visit -> the policy stops adjusting week to week.
CHANGE_COST_USD = 0.0

# legacy "points" weights  [CHOICE]
W_EXAC = 10.0
SYMPTOM_COST = (0.0, 1.0, 3.0)
MED_COST = (0.0, 0.4, 0.9)
CHANGE_COST = 0.25

# ---------------------------------------------------------------- guideline policy
# [LIT, GINA 2026 Box 4-13 p.112] step up if poorly controlled; step down after
# STEP_DOWN_WEEKS consecutive well-controlled weeks (GINA: well controlled for >= 3 months).
STEP_DOWN_WEEKS = 12

# ---------------------------------------------------------------- action constraints
# [CHOICE, GINA 2026 Box 4-13] The optimizer may step DOWN only when asthma is well controlled this week
# (GINA: consider stepping down once good control is achieved and maintained). Baseline protocols
# (seasonal, fixed) are evaluated as written. Set False to let the optimizer choose freely.
STEP_DOWN_REQUIRES_WELL = True
