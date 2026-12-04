# Methods and MDP solution: adaptive ICS dosing under climate-driven exposure

This is the single reference for the write-up. It describes the model **as it is now**: what
each piece does, the equation behind it, where every number comes from, and why each modeling
choice was made. The environmental exposure model is Eva's (`env/`); it is summarized here
as far as the MDP uses it.

Every number lives in `src/config.py` and is tagged **[DATA]** (estimated from data), **[LIT]**
(taken from or calibrated to a published study), **[ASSUMPTION]** (a placeholder with a
sensitivity range), or **[CHOICE]** (a project decision, not something data can settle).

The formal subsections give the formulation and solution method as equations and algorithms,
and describe the clinical dosing strategies the model is compared against. Every equation
matches the code; file and function names are given so each piece can be checked.

---

## 1. Problem

Each week of one year, a patient with persistent asthma on an inhaled corticosteroid (ICS)
can step their dose down, hold it, or step it up. The aim is a dosing policy that minimizes the
year's loss of quality-adjusted life, given the patient's current asthma control and this week's
environmental exposure (wildfire smoke and pollen in Eugene, Oregon). We solve the MDP exactly
and compare the optimal policy with guideline-style and fixed policies under historical, recent,
and two projected future exposure scenarios.

### 1.1 Problem class

We solve a **finite-horizon, undiscounted Markov decision process (MDP)** with a known model,
by **exact dynamic programming (backward induction)**. This follows Kochenderfer, Wheeler &
Wray, *Algorithms for Decision Making* (2022), §7.2 and §7.5.

$$
\mathcal{M} = (\mathcal{S}, \mathcal{A}, T, R, H, b_0), \qquad H = 52 \text{ weeks},\quad \gamma = 1 .
$$

The model is fully specified (estimated offline from data and the literature), so no learning
happens at solve time. The horizon is short and the state space small, so we compute the
optimal policy **exactly**, with no function approximation or sampling.

## 2. MDP formulation

**State** `s = (c, m, e, t, k)`:

| variable | values | meaning |
|---|---|---|
| `c` | 0 well, 1 partly, 2 poorly controlled | asthma control this week (GINA symptom-control categories) |
| `m` | 0 low, 1 medium, 2 high | ICS dose level in effect |
| `e` | 0 low, 1 moderate, 2 high | exposure this week = worse of wildfire smoke and pollen |
| `t` | 0 … 51 (52 = terminal) | week of year; week 0 starts Jan 1 |
| `k` | 0 … 12 | consecutive well-controlled weeks, capped at 12 |

`k` is only there so the guideline baseline's "step down after ~3 months of good control" rule
depends on the current state alone (the Markov property). 3·3·3·52·13 = **18,252 states**.

**Actions** `a ∈ {−1, 0, +1}` (step down, hold, step up), within dose levels 0–2.
**Constraint [CHOICE]:** the optimizer may step down only when the patient is well controlled
that week (`STEP_DOWN_REQUIRES_WELL`), following GINA's advice to step down once asthma is well
controlled (GINA 2026, Box 4-13, p. 112). Baseline policies are evaluated as written.

**Timing within one week** (`src/mdp.py`):

1. Observe `(c, m, e, t, k)` and choose `a`. The new dose `m' = m + a` takes effect **this week**.
2. Next week's control: `c' ~ P(c' | c, m', e)` (clinical model, §3).
3. Next week's exposure: `e' ~ P_env[t, e, e']` (environment model, §4). It doesn't depend on medication.
4. An attack happens in the new week with probability `P(X | c', e')` (§3.4).
5. Reward `R(a, c', m', P(X))` (§5). It uses the attack *probability*, so the solver and the
   simulator see the same expected value.
6. `k' = min(k + 1, 12)` if `c' = well`, else 0.

**Modeling choices on timing [CHOICE]:**
- *No lag.* A dose change affects control in the same week. ICS take days to weeks for full
  effect, so a one-week lag would be more realistic, but it would add "last week's dose" to the
  state and triple its size. A lag would shrink the benefit of reacting quickly, so our gain
  from adaptive dosing is an upper bound in that respect.
- *Medication acts on attacks only through control.* A higher dose lowers attack risk by
  improving control. We don't add a direct ICS effect on attacks, because the indirect route
  already reproduces FAST's attack reduction (§3.5), and a direct effect would double-count.

**Horizon and objective:** 52 weeks, undiscounted (γ = 1), maximize expected total reward.
Undiscounted is natural for a one-year horizon.

### 2.1 State, action and timing (formal)

**State** (`src/mdp.py`): $s = (c, m, e, t, k)$

| Symbol | Meaning | Values |
|---|---|---|
| $c$ | asthma control this week | 0 well, 1 partly, 2 poorly controlled |
| $m$ | ICS dose level in effect | 0 low, 1 medium, 2 high (GOAL fluticasone 100 / 250 / 500 µg bid) |
| $e$ | environmental exposure this week | 0 Low, 1 Moderate, 2 High; $e = \max(\text{smoke}, \text{pollen})$ |
| $t$ | week of the year | 0–51; $t = 52$ is terminal |
| $k$ | consecutive well-controlled weeks | 0–12 (capped) |

$k$ exists only so that the guideline step-down rule ("step down after 3 months of good
control") depends on the current state alone. Without it, the guideline baseline couldn't be
evaluated within the same MDP. The optimal policy may also use it.

$$
|\mathcal{S}_t| = 3 \cdot 3 \cdot 3 \cdot 13 = 351 \text{ per week}, \qquad |\mathcal{S}| = 351 \cdot 52 = 18{,}252 .
$$

**Actions:** $a \in \{-1, 0, +1\}$ (step down, hold, step up). Two action sets are used:

$$
\mathcal{A}_{\text{valid}}(s) = \{a : 0 \le m + a \le 2\}, \qquad
\mathcal{A}(s) = \mathcal{A}_{\text{valid}}(s) \setminus \{-1 \text{ if } c \neq \text{well}\}.
$$

The optimizer chooses from $\mathcal{A}(s)$ (`allowed_actions`): it may step down only when
the patient is well controlled that week, following GINA 2026 Box 4-13
(`STEP_DOWN_REQUIRES_WELL`). Baseline policies only need $\mathcal{A}_{\text{valid}}(s)$
(`valid_actions`), so they are evaluated exactly as written.

**Timing within one week**, given $s = (c, m, e, t, k)$ and action $a$:

1. The new dose takes effect immediately: $m' = m + a$.
2. Next week's control: $c' \sim P(c' \mid c, m', e, t)$ (clinical model, this week's exposure).
3. Next week's exposure: $e' \sim P_{\text{env}}(e' \mid e, t)$ (independent of the dose).
4. Attack probability for the coming week: $p_X(c', e', t+1)$.
5. Streak update: $k' = \min(k+1, 12)$ if $c' = 0$, else $k' = 0$.

## 3. Clinical model (`src/clinical_model.py`)



### 3.1 Baseline control transitions [DATA]

From AAMOS-00 (Tsang et al. 2023): 22 UK adults with asthma, smartphone app plus connected
devices, weekly questionnaires. We mapped the weekly questionnaire onto the four GINA
symptom-control items (daytime symptoms > 2 days, any night waking, reliever > 2×/week, any
activity limitation) and classified each week as well (0 items), partly (1–2), or poorly (3–4)
controlled. Questionnaires 5–9 days apart count as consecutive weeks, which gives 256 transitions
from 19 patients.

Transition counts (rows = this week, columns = next week; well / partly / poorly):
well (9, 4, 0), partly (6, 68, 21), poorly (0, 17, 131).

Each row gets a symmetric Dirichlet prior with α = 1 per cell [ASSUMPTION], and we use the
posterior mean:

| from \ to | well | partly | poorly |
|---|---:|---:|---:|
| well | 0.63 | 0.31 | 0.06 |
| partly | 0.07 | 0.70 | 0.22 |
| poorly | 0.01 | 0.12 | 0.87 |

**Anchoring [ASSUMPTION]:** AAMOS-00 has no medication data (removed during anonymization), and
its patients were on their usual treatment. We treat the baseline as **medium dose, low
exposure**. AAMOS weekly PM2.5 averages ≈ 4.7 µg/m³, which falls in the "Low" level.

### 3.2 Medication and exposure effects (odds-ratio shifts)

Medication and exposure shift the baseline row through odds ratios. For a row with
improve-mass `p_b` (all mass on better levels) and worsen-mass `p_w`:

```
odds(improve) × M_better,  odds(worsen) × M_worse,  "stay" absorbs the rest
```

The split within the "better" and "worse" groups keeps its baseline proportions. With
`d = pos(m') − pos(medium)` the dose step relative to baseline (`DOSE_EFFECT_POSITION` = (−1, 0, 1)):

```
E      = OR_exposure(e) ^ max(1 − attenuation · d, 0)       exposure multiplier
M_worse  = MED_OR ^ (−d) · E
M_better = MED_OR_IMPROVE ^ d / E
```

| parameter | value (range) | source |
|---|---|---|
| `MED_OR_IMPROVE` (odds of improving, per step above medium) | **4** (2.5–6) | [LIT] calibrated to GOAL (Bateman 2004), Fig. 2: our no-change baseline reproduces GOAL's ~8% well-controlled run-in; one step up gives 26 / 32 / 37% at weeks 2 / 4 / 12 vs GOAL's ~30% by week 2 and 35–40% by weeks 4–8 |
| `MED_OR` (odds of worsening, ÷ per step) | **1.6** (1.2–2.2) | [ASSUMPTION], checked against FAST (§3.5). The weak end matches the Cochrane null result (Kew 2022, §3.5) |
| Smoke exposure OR on control (low, moderate, high) | **(1, 1.03, 1.31)**; weak (1, 1, 1.14), strong (1, 1.1, 1.8) | [LIT] Gan 2020 (Oregon 2013 fire season): OR 1.077 per 10 µg/m³ smoke PM2.5 for asthma reliever fills, scaled to Eugene's fire-season weekly means (Low 4.5, Moderate 8.5, High 40.9 µg/m³ → +4 and +36 over Low) |
| Pollen exposure OR on control | **(1, 1.13, 1.19)**; weak (1, 1.04, 1.04), strong (1, 1.31, 1.37) | [LIT] DellaValle 2012, Table 4, children *on* maintenance medication, same-day wheeze (base), any symptom (weak), shortness of breath (strong), at the tree-pollen quintiles matching NAB Moderate (17–91 grains/m³) and High (92–379) |
| `EXPOSURE_MED_ATTENUATION` | **0** (0–1 in sensitivity) | [LIT says small] PROSE (Teach 2015): pre-season ICS boost vs placebo, OR 0.86 (0.32–2.30), not significant |
| `DOSE_EFFECT_POSITION` | (−1, 0, 1), linear | [ASSUMPTION]; ICS dose-response flattens at high doses (Masoli 2004), so a plateau (−1, 0, 0.5) is a sensitivity case |

**Smoke vs pollen weeks.** Exposure is max(smoke, pollen), so a High week can come from either
source. Eva's `smoke_share[w, e]` is the share of level-`e` weeks in week `w` that come from
smoke. The model uses the mixture `P = share · P_smoke + (1 − share) · P_pollen`. This is exact
if the source is independent of control given the week and level, and it leaves the state space
unchanged. With real NAB pollen, ~95% of High weeks are pollen (Jan–mid-Jul) and smoke High weeks
fall in mid-Jul–Oct.

**Exposure-sensitive patient [ASSUMPTION, scenario]:** every exposure log-OR (control and attacks,
smoke and pollen) is multiplied by 2, e.g. High pollen attack OR 1.17 → 1.37 (the UK Biobank upper
CI). This stands in for susceptible subgroups (allergic sensitization, children).

### 3.3 Why the improve and worsen effects are separate

A single shared OR barely helps a poorly controlled patient: poorly controlled is sticky in
AAMOS (87% stay), and only ~12% of that row is "improve." With one OR, the solver chose to step
*down* when poorly controlled, which is clinically backwards. A separate, larger improve-OR
(calibrated to GOAL) fixes this.

### 3.4 Attacks `P(X | c', e')`

| piece | value | source |
|---|---|---|
| Base rate by control | AAMOS proxy weeks (oral steroids more than usual, ER visit, or admission): 1/27 well, 5/120 partly, 37/177 poorly; Beta(1,1)-smoothed; well and partly pooled (pool-adjacent-violators) so risk never falls as control worsens | [DATA] |
| Scale | × `EXAC_SCALE` = **0.09** → weekly risk 0.4% / 0.4% / 1.9% | [LIT, calibrated] to FAST usual care: 52% with a severe attack within a year and 0.61 steroid courses/yr; the model gives 49% and 0.68. The raw proxy counts every week of a course and maintenance users, so it's ~10× too high |
| Pollen exposure OR (low, moderate, high) | **(1, 1.03, 1.17)**; weak (1, 1, 1), strong (1, 1.1, 1.37) | [LIT] Fuertes 2025 (UK Biobank case-crossover): asthma admission OR 1.17 (0.99–1.37), any pollen high vs low, same day |
| Smoke exposure OR | **(1, 1.03, 1.36)**; weak (1, 1.03, 1.17), strong (1, 1.05, 1.58) | [LIT] Gan 2020: asthma ED visits OR 1.089 (1.043–1.136) per 10 µg/m³, scaled like the control OR |

Applied as `odds(X) × OR(e')`, with the same smoke/pollen mixture as §3.2.

**Check** (`scripts/exposure_check.py`): the literature ORs are *total* effects, while the model
also raises attack risk through worse control. The model's implied total High-vs-Low attack OR on
usual treatment is 1.20 (pollen) and 1.41 (smoke) after one week, and 1.23 and 1.47 after three
High weeks. All are inside the literature confidence intervals.

### 3.5 Medication effect on attacks: FAST and Cochrane

Replaying FAST (McKeever 2018: UK adults on ICS with ≥ 1 attack in the prior year; quadruple ICS
for 7 days when control slips) inside the model gives an attack IRR of ~0.60. FAST's
intention-to-treat IRR is 0.82, but only about half the quadrupling arm actually quadrupled, so
~0.55–0.65 among those who did is plausible. On the other side, a Cochrane review (Kew 2022:
8 blinded trials, 1,774 participants, mostly *doubling* the dose) found no reduction in oral
steroid need, OR 0.97 (0.76–1.25). We use FAST for the base case and report the weak medication
setting (`MED_OR` 1.2, `MED_OR_IMPROVE` 2.5) as the Cochrane-consistent end.

### 3.6 Transition model (formal)

The transition factorizes as

$$
T(s' \mid s, a) = P(c' \mid c, m+a, e, t)\; P_{\text{env}}(e' \mid e, t)\;
\mathbb{1}[m' = m+a]\; \mathbb{1}[k' = f(k, c')]\; \mathbb{1}[t' = t+1].
$$

So each state-action pair has at most $3 \times 3 = 9$ successors.

#### 3.6.1 Clinical transitions $P(c' \mid c, m', e)$ (`src/clinical_model.py`)

**Baseline.** A smoothed 3×3 matrix from AAMOS-00 week-to-week control transitions (256
transitions, 19 patients). It is treated as medium dose at Low exposure:

$$
B_{c,c'} = \frac{n_{c,c'} + \alpha}{\sum_{j} (n_{c,j} + \alpha)}, \qquad \alpha = 1 \;(\text{Dirichlet posterior mean}).
$$

**Odds shifts.** For a row $c$, let $W = \sum_{c' > c} B_{c,c'}$ be the probability of getting
worse and $G = \sum_{c' < c} B_{c,c'}$ the probability of getting better. Medication and
exposure multiply the **odds** of these two masses:

$$
d = \text{pos}(m') - \text{pos}(m_{\text{base}}), \quad \text{pos} = (-1, 0, 1), \qquad
x_e = \left(\frac{\mathrm{OR}^{\text{exp}}_e}{\mathrm{OR}^{\text{exp}}_0}\right)^{s}
$$

$$
\tilde{x}_e = x_e^{\max(1 - \alpha_{\text{att}}\, d,\; 0)}, \qquad
\text{mult}_{\text{worse}} = \mathrm{OR}_{\text{med}}^{-d}\, \tilde{x}_e, \qquad
\text{mult}_{\text{better}} = \mathrm{OR}_{\text{improve}}^{\,d} \,/\, \tilde{x}_e
$$

$$
W' = \operatorname{logit}^{-1}\!\big(\operatorname{logit}(W) + \log \text{mult}_{\text{worse}}\big), \qquad
G' = \operatorname{logit}^{-1}\!\big(\operatorname{logit}(G) + \log \text{mult}_{\text{better}}\big).
$$

- Within the "worse" and "better" groups, the probabilities keep their baseline proportions.
- "Stay" takes the remainder, $1 - W' - G'$. If $W' + G' \ge 1$, both are rescaled to sum to 0.999.
- $s$ is the patient's exposure sensitivity: 1 for the base patient, 2 for the sensitive one.
- $\alpha_{\text{att}}$ is the medication × exposure interaction (attenuation); the default is 0.
- Base values: $\mathrm{OR}_{\text{med}} = 1.6$ and $\mathrm{OR}_{\text{improve}} = 4.0$ (calibrated to GOAL). Smoke $\mathrm{OR}^{\text{exp}} = (1, 1.03, 1.31)$ (Gan 2020); pollen $\mathrm{OR}^{\text{exp}} = (1, 1.13, 1.19)$ (DellaValle 2012).

**Smoke vs pollen.** The exposure level is the worse of smoke and pollen, so a High week can
come from either source. We don't add the source to the state. Instead, the exposure pipeline
estimates

$$
\sigma_{t,e} = P(\text{level } e \text{ in week } t \text{ comes from smoke}),
$$

and the clinical transition is the mixture

$$
P(c' \mid c, m', e, t) = \sigma_{t,e}\, P_{\text{smoke}}(c' \mid c, m', e) + (1 - \sigma_{t,e})\, P_{\text{pollen}}(c' \mid c, m', e).
$$

This is exact if, given the week and the level, the source is independent of the patient's
control.

#### 3.6.2 Attack probability $p_X(c', e', t+1)$

- **Baseline by control level:** Beta(1,1)-smoothed AAMOS attack-proxy rates. These are made
  non-decreasing in $c'$ with pool-adjacent-violators (isotonic regression), then scaled by
  0.09 to match FAST's usual-care attack rate: $p_0(c')$.
- **Exposure odds ratio:** $\mathrm{OR}^X$ by source. Pollen $(1, 1.03, 1.17)$ is from UK
  Biobank (Fuertes 2025). Smoke $(1, 1.03, 1.36)$ is from Gan 2020's ED-visit estimate, scaled to Eugene's
  weekly PM2.5. Both are raised to the power $s$.

$$
p_X^{\text{src}}(c', e') = \operatorname{logit}^{-1}\!\big(\operatorname{logit}(p_0(c')) + \log \mathrm{OR}^{X,\text{src}}_{e'}\big),
$$

$$
p_X(c', e', t+1) = \sigma_{t+1,e'}\, p_X^{\text{smoke}}(c', e') + (1 - \sigma_{t+1,e'})\, p_X^{\text{pollen}}(c', e').
$$

## 4. Environment model (Eva; `env/`, loaded by `src/environment_model.py`)

- **Data:** EPA AQS daily PM2.5 for Eugene (Amazon Park monitor), 2003–2025, counted only in the
  Jun 15–Oct 31 fire window so that winter wood-stove smoke is excluded. Pollen comes from the AAAAI
  National Allergy Bureau (NAB) Eugene station counts.
- **Weekly levels:** smoke High = ≥ 1 day > 30 µg/m³, Moderate = otherwise ≥ 1 day > 9 µg/m³.
  Pollen level = the worst of tree, grass, and weed on the NAB reporting scale (High = NAB High
  or Very high). Exposure = max(smoke, pollen).
- **Transitions:** `P_env[w, e, e']`, one 3×3 matrix per 4-week seasonal bin, with hierarchical
  smoothing (period bin → all-years bin → overall average). `p0` is the week-0 distribution.
- **Periods:** historical 2003–2014, recent 2015–2025. **Future scenarios** are built by
  modifying the recent years: *future moderate* has a fire season 1 week earlier and 1 later,
  25% of core-season Moderate smoke weeks become High, and the pollen season starts 2 weeks
  earlier. *Future severe* uses 2 earlier / 3 later, 50%, and 4 weeks earlier.
- **High-exposure weeks per year:** historical 15.6, recent 19.7, future moderate 19.7, future
  severe 21.0. The pollen shift mostly adds Moderate weeks, so most of the future scenarios'
  extra risk comes from smoke.

### 4.1 Exposure chain $P_{\text{env}}$ (`env/transitions.py`, `env/scenarios.py`)

The exposure chain is a seasonal (time-varying) Markov chain over $\{0, 1, 2\}$. It is fitted
from weekly exposure levels in Eugene, OR: EPA PM2.5 in the June 15 – October 31 fire window,
and NAB pollen counts.

- Weeks are pooled into 4-week bins $b(t) = \lfloor t/4 \rfloor$. Week 51 links to the next year's week 0.
- Hierarchical shrinkage with prior weight $k = 2$ and smoothing count $\alpha = 0.5$, where $n$ are transition counts and $N$ their row totals:

$$
g_{e} = \frac{\sum_{b} n_{b,e,\cdot} + \alpha}{\text{row sum}}, \qquad
\pi_{b,e} = \frac{n^{\text{all}}_{b,e,\cdot} + k\, g_{e}}{N^{\text{all}}_{b,e} + k}, \qquad
P_{\text{env}}(\cdot \mid e, t) = \frac{n^{\text{period}}_{b(t),e,\cdot} + k\, \pi_{b(t),e}}{N^{\text{period}}_{b(t),e} + k}.
$$

  This keeps rare events, such as High smoke in winter, at essentially zero where they were never observed.
- **Periods:** historical (2003–2014) and recent (2015–2025).
- **Future scenarios:** made by modifying the recent years, 30 random replicates per year, then refitting with the same estimator:
  - the fire season is stretched (1/1 or 2/3 weeks earlier/later);
  - Moderate smoke weeks in the core season become High with probability 0.25 or 0.5;
  - the pollen season window (week 48 of the previous year to week 38) is moved 2 or 4 weeks earlier and made 1 or 2 weeks longer. The shift wraps into December.
- $\sigma_{t,e}$ is estimated by the same binning and shrinkage, counting a week where both sources are at the level as half for each.

## 5. Reward (`src/rewards.py`): quality-adjusted life days lost per week

```
R = −365 × [ (1 − U(c') + SE(m')) / 52              symptom burden + ICS side effects
            + P(X) · L_attack                        attacks
            + (drug$(m') + change$ · 1[a ≠ 0]) / WTP ]   money converted to QALYs
```

A QALY is a year of life weighted by health-related quality of life on a 0–1 scale (1 = full
health). The reward is in *days* so that differences are readable.

| term | value | source |
|---|---|---|
| `U(c)` well / partly / uncontrolled | 0.87 / 0.82 / 0.72 | [LIT] Oh 2022 meta-analysis of EQ-5D by control level |
| attack utility (oral steroids / hospital) | 0.57 / 0.33 | [LIT] Lloyd, Price & Brown 2007 |
| hospitalized share, attack duration | 5%, 2 weeks | [ASSUMPTION]; sensitivity 2–15% and 1–4 weeks changes the gain by ≤ 0.07 QALY days/yr, so the defaults are kept |
| `L_attack` | (0.72 − 0.558) × 2/52 = 0.0062 QALY ≈ 2.3 days | measured from the *uncontrolled* utility, because that week's control utility is already charged (no double counting) |
| `SE(m)` side-effect disutility low / medium / high | 0 / 0.0033 / 0.01 per year | [ASSUMPTION]: no published ICS side-effect utility exists, so this is reported as a **threshold result** (§7.4) |
| `drug$(m)` per week | $28.77 / $37.54 / $75.08 | [DATA] CMS NADAC (Nov 2026), generic fluticasone propionate Diskus 100 / 250 / 500 µg twice daily, matching GOAL's doses. NADAC is a pharmacy acquisition cost, not what patients pay |
| `change$` | **$0** | [CHOICE] the patient adjusts the dose under a written asthma action plan, with no visit (as in FAST and GINA's self-management approach). Sensitivity: $110 per change, for a clinic visit |
| `WTP` | $100,000 / QALY | [CHOICE] US convention; sensitivity $50k / $150k |

**Why the side-effect term matters:** with real generic prices, money alone never makes stepping
down worthwhile, so without side effects the optimum is "go to high and stay." Side effects are
GINA's reason to step down to the lowest effective dose.

### 5.1 Reward equation (formal)

The reward is minus the **quality-adjusted life days lost** in the week, an expected value
(it uses $p_X$, not a sampled attack):

$$
R(s, a, s') = -365\left[\frac{1 - U(c') + \mathrm{SE}(m')}{52} + p_X(c', e', t+1)\, \Delta Q_X + \frac{\mathrm{cost}(m') + C_{\text{chg}}\,\mathbb{1}[a \neq 0]}{\mathrm{WTP}}\right]
$$

$$
\Delta Q_X = \max\!\big(U(\text{poorly}) - u_X,\, 0\big)\cdot \frac{\text{attack weeks}}{52}, \qquad
u_X = (1-h)\,u_{\text{OCS}} + h\, u_{\text{hosp}} .
$$

| Term | Values | Source |
|---|---|---|
| $U(c')$ | well 0.87, partly 0.82, poorly 0.72 | Oh 2022 meta-analysis |
| $u_{\text{OCS}}$, $u_{\text{hosp}}$, $h$, attack weeks | 0.57, 0.33, 5%, 2 | Lloyd 2007; $h$ and duration are assumptions |
| $\mathrm{SE}(m')$ | 0, 0.0033, 0.01 per year | assumption (threshold analysis in §7.4) |
| $\mathrm{cost}(m')$ | \$28.77, \$37.54, \$75.08 per week | CMS NADAC, generic fluticasone propionate |
| $C_{\text{chg}}$, WTP | \$0 (patient-directed action plan), \$100,000/QALY | choice |

The attack loss is measured against the *uncontrolled* utility because that week's
control-level utility is already charged. This avoids counting it twice.

## 6. Solving and evaluating

- **Solver** (`src/solve.py`): finite-horizon backward induction (Kochenderfer, *Algorithms for
  Decision Making*, Ch. 7): `U_52 = 0`, `Q_t(s,a) = Σ T(s'|s,a)[R + U_{t+1}(s')]`,
  `π_t(s) = argmax_a Q_t(s,a)`. The policy is non-stationary (it can depend on the week). On ties
  it prefers hold, then step down, then step up. All 18,252 states take about 1 second.
- **Exact evaluation** (`src/evaluate.py`): the state distribution is propagated forward through
  the year under a policy. This gives the same expected values as averaging infinitely many
  simulated years, with no Monte Carlo noise. Start: partly controlled, medium dose, week-0
  exposure ~ `p0`, `k = 0`. `mdp.rollout` simulates single years, used for figures and tests.
- **Baselines** (`src/policies.py`):
  - *Guideline (GINA-style):* step up when poorly controlled, step down after 12 consecutive
    well-controlled weeks (~3 months).
  - *Fixed high:* move to high and stay.
  - *Seasonal ramp-up:* medium, raised to high in weeks 9–28 (March to mid-July, the weeks
    where historical P(High) ≥ ~0.35, mostly pollen). It was weeks 30–39 (smoke season) before
    real NAB pollen was added.
  - *Calendar (tuned):* the best cyclic window rule `calendar(start, length, high, low)` out of
    ~8,000 candidates, tuned on historical exposure (`src/calendar.py`; see §7.7).
  - *Maintain medium:* never change.
- **Tests** (`tests/`, 62): distributions sum to 1, monotonicity (more medication never worsens
  expected control; more exposure never improves it), bounds, Bellman consistency, DP value =
  simulated return, the step-down constraint, the smoke/pollen mixture, the patient types, calendar-rule evaluation, and the exposure-blind policy.

### 6.1 Solution algorithm: backward induction (`src/solve.py`)

**Bellman recursion** for a finite horizon:

$$
U_{52}(s) = 0
$$

$$
Q_t(s, a) = \sum_{s'} T(s' \mid s, a)\,\big[R(s, a, s') + U_{t+1}(s')\big]
$$

$$
U_t(s) = \max_{a \in \mathcal{A}(s)} Q_t(s, a), \qquad
\pi^*_t(s) = \arg\max_{a \in \mathcal{A}(s)} Q_t(s, a).
$$

```
Algorithm 1  Backward induction
  U[52, ·] ← 0
  for t = 51 down to 0:
      for each (c, m, e, k) in 3×3×3×13:
          s ← (c, m, e, t, k)
          for each a in A(s):          # allowed_actions: bounds + step down only if well
              Q[t, s, a] ← Σ_{s'} T(s'|s,a) · ( R(s,a,s') + U[t+1, s'] )
          U[t, s] ← max_a Q[t, s, a]
          π[t, s] ← first a in (hold, down, up) with Q[t,s,a] ≥ U[t,s] − 1e-9
  return U, π, Q
```

- **The policy changes over the year** ($\pi^*_t$ depends on $t$). That is necessary for a
  finite horizon, and it lets the policy anticipate seasonal exposure through $P_{\text{env}}$.
- **Ties** within $10^{-9}$ are broken toward holding, then stepping down. This gives the
  fewest changes and the lowest dose among equally good actions.
- **Cost:** about $52 \times 351 \times 3 \times 9 \approx 4.9 \times 10^5$ backups, about 1 second in Python.
- **Optimality:** by the principle of optimality, $U_0$ is the exact optimal expected return
  over all history-dependent policies that respect $\mathcal{A}(s)$. The state is Markov by
  construction, and $k$ makes the guideline rule Markov too.

### 6.2 Policy evaluation



#### 6.2.1 Exact forward evaluation (`src/evaluate.py`)

For any policy $\pi$ (optimal or baseline), we propagate the state distribution forward
(Chapman–Kolmogorov), starting from $\mu_0 = b_0$:

$$
\mu_{t+1}(s') = \sum_{s} \mu_t(s)\, T(s' \mid s, \pi_t(s)), \qquad
\mathbb{E}[\text{return}] = \sum_{t=0}^{51} \sum_{s} \mu_t(s) \sum_{s'} T(s' \mid s, \pi_t(s))\, R(s, \pi_t(s), s').
$$

Other outcomes are computed the same way, as expectations under $\mu_t$: attacks per year,
attacks in smoke-driven weeks ($\sum \mu\, T\, p_X\, \sigma$), well and poorly controlled
weeks, mean dose (overall and by season), dose changes, and High-exposure weeks.

This equals the average over infinitely many simulated years, with no Monte Carlo noise. That
matters because policies differ by under 1 QALY day a year. For the optimal policy, it matches
$U_0(b_0)$ from backward induction to about $10^{-12}$ (`tests/test_exposure_sources.py`).

**Start distribution:** $b_0$ = partly controlled, medium dose, $k = 0$, and week-0 exposure
drawn from $p_0$.

#### 6.2.2 Monte Carlo rollouts (`AsthmaMDP.rollout`)

Rollouts draw $c'$, $e'$ and the attack each week. They are used for example trajectories, for
replaying real years (`exposure_path=` one year of observed exposure), and as a check against
the exact evaluation.

#### 6.2.3 Attack-risk check (`scripts/exposure_check.py`)

Published odds ratios for exposure are **total** effects. In the model, exposure raises attack
risk directly and also by worsening control. So we compute the implied total odds ratio for a
patient on medium dose, starting from the steady state $\bar{d}$ of the baseline matrix:

$$
p_X^{(n)}(e) = \bar{d}^{\top} \big(P^{\text{src}}_{\cdot,1,e,\cdot}\big)^{n}\, p_X^{\text{src}}(\cdot, e), \qquad
\mathrm{OR}^{(n)} = \frac{\operatorname{odds}\, p_X^{(n)}(2)}{\operatorname{odds}\, p_X^{(n)}(0)}, \quad n \in \{1, 3\}.
$$

This is compared with the literature ranges for each source. Attacks attributable to each
source come from switching off that source's odds ratios and re-evaluating.

### 6.3 Comparison policies and their clinical basis (`src/policies.py`)

| Model policy | Rule in the model | Clinical counterpart | Simplifications |
|---|---|---|---|
| **Guideline** | Step up one level if poorly controlled. Step down one level once well controlled for ≥ 12 straight weeks. | **GINA stepwise management** (GINA 2026, Box 4-13, p. 112: "Consider stepping down when asthma symptoms have been well controlled and lung function has been stable for at least 3 months"; step down ICS by 25–50% at 3-month intervals) and the **NAEPP EPR-3 / 2020 update**: step up when asthma is not controlled (after checking inhaler technique, adherence and triggers); step down to the lowest effective dose once control is kept. | Assessed weekly, not at 1–3-month reviews. No adherence or technique checks. Because $k$ doesn't reset after a step-down, a patient who stays well keeps stepping down one level per week. |
| **Fixed high** / **maintain medium** / **fixed low** | Go to one dose level and stay. | **Fixed-dose maintenance ICS**, the most common real-world pattern (GINA Steps 2–4 at low, medium or high ICS dose). | No changes even when control is lost. |
| **Seasonal** | Target high dose in weeks 9–28 (Mar – mid Jul, where historical P(High) ≥ ~0.35), medium otherwise. Moves one level per week toward the target. | **Calendar-based pre-seasonal step-up**: start or raise ICS before a known trigger season and step down after it. Seen in seasonal allergic asthma and the **PROSE** pre-season boost (Teach 2015). | Fixed window chosen by hand from the exposure marginals. |
| **Calendar (tuned)** | `calendar(start, length, high, low)`: target `high` in a cyclic window of `length` weeks from `start` (wraps past week 51), `low` otherwise. The best of ~8,000 rules (fixed doses, plus (low, high) ∈ {(0,1), (0,2), (1,2)} × start 0–51 × length 1–51), tuned on **historical** exposure. | The best possible pre-seasonal schedule a clinician could write from past seasons. | Knows nothing about this year's control or exposure; tuned with hindsight on the historical chain. |
| **Optimal (DP)** | $\pi^*_t(s)$ from §6.1. In practice: when well controlled, aim for medium; when partly or poorly controlled, aim for high. | Closest to a **written self-management action plan** with patient-directed temporary step-ups, such as **FAST** (McKeever 2018): quadruple ICS for 7 days when control worsens. | Changes are free and act within the week. Steps down after one well week, not 12. |

**Clinical strategies not modeled as policies:**

- **SMART / MART:** ICS–formoterol as both maintenance and reliever, which GINA prefers at
  Steps 3–5. It's left out because the model has no reliever action.
- **As-needed ICS–formoterol at Steps 1–2.**
- Biologics, and oral corticosteroid courses as a decision.

The GINA step-down wording above is quoted in §9 (GINA). Other guideline details mentioned
here (short-term step-ups during viral infections or allergen seasons, NAEPP 2020's conditional
recommendation against short-term ICS increases in adherent patients) should be checked against
the current GINA report and the NAEPP 2020 Focused Update before citing.

**Note on the seasonal baseline:** the original window (weeks 30–39) was set when exposure was
smoke only. It now covers the pollen season (weeks 9–28), and the tuned calendar rule above is
the strongest calendar baseline. Older results that use `BASELINES["seasonal"]`
(`results/sensitivity_oat.csv`, posterior draws) were made with the old window.

### 6.4 Calendar rules: exact vectorized evaluation (`src/calendar.py`)

A calendar rule's dose depends only on the week, so its dose path $m_0, m_1, \dots, m_{51}$ is
deterministic (one step per week toward the target). Only control and exposure are random,
so the joint distribution $q_t(c, e)$ moves forward exactly:

$$q_{t+1}(c', e') = \sum_{c, e} q_t(c, e)\, P(c' \mid c, m_t, e)\, P_{\text{env}}[t, e, e'],$$

and the expected reward adds up week by week. Batching all ~8,000 rules into one `einsum`
gives every rule's exact return in about 0.14 s. It matches `evaluate()` to machine precision
(`tests/test_climate_framings.py`).

### 6.5 Exposure-blind policy and the value of exposure information (`src/blind.py`)

To measure what *seeing* exposure is worth, we solve a second MDP where the decision can't
depend on $e$. `BlindMDP` drops $e$ from the state and replaces it with the week's marginal
$\mu_t(e) = P(e_t = e)$ under the scenario's chain (from $p_0$ pushed through $P_{\text{env}}$):

$$P^{\text{blind}}(c' \mid c, m', t) = \sum_e \mu_t(e)\, P(c' \mid c, m', e), \qquad
p_X^{\text{blind}}(c', t+1) = \sum_{e'} \mu_{t+1}(e')\, p_X(c', e').$$

Backward induction gives the best exposure-blind rule $\pi^{\text{blind}}$. This is an
approximation, because it ignores the information that $c$ carries about past exposure. We then
evaluate that rule **exactly in the true MDP**, so the comparison is fair:

$$\text{VOI} = V^{\pi^*}(s_0) - V^{\pi^{\text{blind}}}(s_0) \;\ge\; 0.$$

## 7. Analyses

| analysis | script | output |
|---|---|---|
| 4 patients × 4 scenarios | `scripts/run_scenarios.py` | `results/scenario_results.csv` |
| patient-type counts (AAMOS severity split) | `scripts/build_patient_types.py` | printed (copied into `src/config.py`) |
| climate framings (patient × attenuation × side-effect grid) | `scripts/climate_framings.py` | `results/exposure_map.csv`, `dose_by_week.csv`, `calendar_vs_state.csv`, `calendar_rules.csv` |
| attack-risk check | `scripts/exposure_check.py` | printed |
| posterior uncertainty (500 draws) | `scripts/posterior_uncertainty.py` | `results/posterior_draws.csv`, `prior_strength.csv` |
| one-at-a-time sensitivity + interaction sweep | `scripts/sensitivity.py` | `results/sensitivity_oat.csv`, `sensitivity_attenuation.csv` |
| side-effect threshold | `scripts/side_effect_threshold.py` | `results/side_effect_threshold.csv` |
| figures | `scripts/plot_analysis.py`, `scripts/plot_policy.py`, `scripts/plot_climate.py` | `figures/*.png` |

### 7.1 Main results (base patient unless noted)

| scenario | optimal | calendar (tuned) | fixed high | guideline | maintain medium | attacks/yr (opt) |
|---|---:|---:|---:|---:|---:|---:|
| historical | −87.01 | −87.47 | −87.55 | −88.10 | −97.26 | 0.46 |
| recent | −87.29 | −87.74 | −87.82 | −88.36 | −97.50 | 0.47 |
| future moderate | −87.27 | −87.72 | −87.80 | −88.34 | −97.49 | 0.47 |
| future severe | −87.47 | −87.91 | −87.99 | −88.53 | −97.65 | 0.47 |

(QALY days per year; higher is better. Sensitive patient: −89.05 → −90.00 optimal.)

- **The optimal policy is a simple control-based rule** (`figures/policy_heatmap.png`): when well
  controlled, aim for medium (step up from low, step down from high). When partly or poorly
  controlled, aim for high. That's about 12 dose changes a year. It steps down after one good week,
  not 12, which is most of its advantage over the guideline.
- It beats the best baseline (the tuned calendar, which is nearly "always high") by ~0.45 QALY
  days/yr, fixed high by ~0.5 and the guideline by ~1.1.
- **It is not exposure-responsive at default settings.** The action in a High week equals the
  action in a Low week, and the policy is identical in all four scenarios. Exposure raises risk,
  but a dose step helps just as much in a Low week as in a High one, so the policy reacts *after*
  control slips instead of pre-emptively.
- **Climate cost** (historical → future severe, optimal policy): 0.46 QALY days/yr (base), 0.95
  (sensitive). Exposure causes 10–13% of the base patient's attacks on usual treatment and 19–25%
  of the sensitive patient's, mostly from pollen. Smoke's share more than doubles from recent to
  future severe.

### 7.2 Posterior uncertainty (the 19-patient sample)

Each of 500 draws samples the control transitions from their Dirichlet posterior and the attack
proxy from its Beta posteriors (running max to keep risk non-decreasing), then re-solves
(Bayesian parameter learning, Kochenderfer Ch. 4). §7.2–7.4 include the tuned calendar baseline
(tuned on historical exposure for each draw or setting).
- Optimal beats every baseline in **97%** of draws; gain over best baseline 0.47 (90% interval
  0.01–1.25). In the other 3% the tuned calendar wins by at most 0.06, because the optimizer may
  step down only when the patient is well controlled and the calendar has no such restriction.
- The policy solved with the point estimate is near-optimal in every draw: 95th-percentile regret
  is 0.15 QALY days/yr. More data would sharpen effect sizes but not change the recommendation.
- Climate cost 0.46 (0.37–0.56). Prior strength α = 0.5 / 1 / 2 moves the gain by < 0.1.

### 7.3 One-at-a-time sensitivity (`figures/sensitivity_gain.png`)

The gain from adaptive dosing depends almost entirely on how costly the high dose is:
willingness to pay ($150k → $50k: 0.03 → 1.98), side effects (×0 → ×3: 0.03 → 1.54), and the
medication effect (worsen OR 2.2 → 1.2: 0.00 → 1.54). When the high dose is effectively free
(cheaper high-dose products, no side effects, high WTP) or each change costs a clinic visit, the
policy collapses to "go to high and stay" and the gain is ~0. Exposure assumptions move the gain
by ≤ 0.13, but they double the climate cost (strong exposure ORs or the sensitive patient: 0.47 →
~0.9).

### 7.4 Side-effect threshold

| high-dose decrement (utility/yr) | 0 | 0.0025 | 0.005 | 0.01 (default) | 0.02 | 0.05 | 0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gain over best baseline | 0.03 | 0.05 | 0.15 | 0.44 | 0.99 | 2.33 | −1.68 |
| dose changes / yr | 2.2 | 6.8 | 11.7 | 11.7 | 11.6 | 10.8 | 0.7 |

Any side-effect cost above zero makes the policy adaptive, and the gain grows roughly in
proportion up to ~0.05. At 0.1 the best calendar schedule (mostly low dose) beats the optimal
policy by 1.68, because the optimizer can step down only when the patient is well controlled.
Without that restriction the optimal policy wins again (by 0.06).

### 7.5 Medication × exposure interaction (`figures/interaction_sweep.png`)

The only assumption that makes the policy react to exposure is that a higher dose blunts the
exposure effect. With attenuation ≥ 0.75 (base) or ≥ 0.25 (sensitive patient), a well-controlled
patient goes to (or stays at) high in High weeks, which changes ~21% of states. The interaction
also *shrinks* the climate cost (base 0.47 → 0.06 at attenuation 1), because the extra dose
offsets the extra exposure. Historical and future-severe policies still differ in ≤ 2% of
states: **climate change changes how often the rule fires (more High weeks), not the rule
itself.** Evidence for the interaction is weak: PROSE (OR 0.86, NS), plus cross-sectional hints
in DellaValle 2012 Table 5 (grass ORs of 2–4 in sensitized children *not* on maintenance
medication vs ~1 in those on it).

### 7.6 Patient types (`src/patients.py`)

| patient | control baseline and attack rates | exposure log-ORs |
|---|---|---|
| moderate-severe (`base`) | pooled AAMOS-00 cohort (17 of 19 report moderate or severe asthma) | ×1 |
| sensitive | pooled cohort | ×2 |
| mild | the 2 AAMOS-00 patients reporting mild asthma (26 transitions) | ×1 |
| mild sensitive | mild | ×2 |

**[DATA + CHOICE]** The mild baseline shrinks each row of the mild counts toward the pooled
cohort: `P_mild(c'|c) = (n_cc' + κ·P_all(c'|c)) / (n_c + κ)`, with κ = 3 transitions. Attack
rates use κ = 2 weeks, then a weighted pool-adjacent-violators fit keeps them non-decreasing
from well to poorly controlled. The never-observed poorly-controlled row equals the cohort's.
Result: a well-controlled mild patient stays well 68% of weeks at medium dose (cohort: 7%).

| patient | historical: optimal | guideline | fixed high | calendar (tuned) | future severe: optimal | gain over best baseline |
|---|---:|---:|---:|---:|---:|---:|
| moderate-severe | −87.01 | −88.10 | −87.55 | −87.47 | −87.47 | 0.43–0.47 |
| sensitive | −89.05 | −89.99 | −89.47 | −89.39 | −90.00 | 0.30–0.35 |
| mild | −69.07 | −71.97 | −73.19 | −72.80 | −69.32 | 2.90–2.93 |
| mild sensitive | −70.16 | −73.18 | −74.01 | −73.67 | −70.70 | 3.02–3.07 |

Adaptive dosing is worth ~6× more for mild patients: a mild patient is often well controlled,
so stepping down and avoiding high-dose side effects pays. For moderate-severe patients the best
baseline is the tuned calendar rule, which is close to "always high". At default settings the
optimal rule is still identical across scenarios for every patient.

#### 7.6.1 Patient types (formal)

| Patient | Control baseline / attack rates | Exposure log-ORs |
|---|---|---|
| `base` (moderate-severe) | pooled AAMOS-00 cohort | ×1 |
| `sensitive` | pooled cohort | ×2 |
| `mild` | AAMOS-00 patients reporting mild asthma (2 patients, 26 transitions) | ×1 |
| `mild_sensitive` | mild | ×2 |

The mild baseline shrinks each row toward the pooled cohort,
$\hat P_{\text{mild}}(c' \mid c) = (n_{cc'} + \kappa \hat P_{\text{all}}(c' \mid c)) / (n_c + \kappa)$
with $\kappa = 3$ transitions. Attack rates use $\kappa_X = 2$ weeks, then a weighted
pool-adjacent-violators fit keeps them non-decreasing from well to poorly controlled.
`scripts/build_patient_types.py` rebuilds the counts from the AAMOS-00 download.

### 7.7 Climate framings (`scripts/climate_framings.py`, figures from `scripts/plot_climate.py`)

A grid of 4 patients × attenuation (0, 0.25, 0.5, 0.75, 1) × high-dose side-effect cost
(×0.5, 1, 2, 5 of the default 0.010 utility/yr), each solved under all four scenarios.

1. **When exposure-guided dosing pays off** (`figures/exposure_map.png`). The policy reacts to
   exposure only when attenuation > 0 **and** high dose has a real cost: then 20–22% of states
   (moderate-severe) or 26–33% (mild sensitive, side effects ×5, attenuation ≥ 0.5) act
   differently in High weeks. The value of seeing exposure, measured against the best
   exposure-blind policy (`src/blind.py`: the same MDP with exposure replaced by its weekly
   marginal, evaluated exactly in the true MDP), is at most 0.21 QALY days/yr. The calendar
   already predicts most High weeks.

   ![](figures/exposure_map.png)

2. **Climate changes the realized schedule more than the rule** (`figures/dose_by_week.png`,
   `figures/climate_cost_map.png`). Historical and future-severe rules differ in ≤ 2% of states,
   but future-severe exposure adds weeks on high dose: +0.3/yr at default, +1.5 for the sensitive
   patient (attenuation 0.5), +3.6 for the mild sensitive patient (side effects ×5, attenuation
   0.5). Climate cost under the optimal policy falls as attenuation rises (sensitive: 0.96 → 0.10).

   ![](figures/dose_by_week.png)

   ![](figures/climate_cost_map.png)

3. **Calendar rules go stale; the state rule doesn't** (`figures/calendar_vs_state.png`). A
   calendar rule and the optimal state rule are each tuned on historical exposure, then used
   under future exposure. For the mild sensitive patient (side effects ×2, attenuation 0.5) the
   best high-dose window widens from weeks 7–31 (historical) to 5–36 (recent) to 5–39 (future
   severe). The stale calendar loses 0.27 QALY days/yr (0.36 at attenuation 1); the stale state
   rule loses ≈ 0. The state rule also beats the best calendar outright by 2.4–4.7 (mild) and
   0.1–2.3 (moderate-severe) QALY days/yr. For moderate-severe patients the best calendar is
   nearly "always high", so it has no season to go stale. Calendar returns are exact: a calendar
   rule's dose path is deterministic, so the (control, exposure) distribution is propagated
   forward for all ~8,000 rules at once (`src/calendar.py`).

   ![](figures/calendar_vs_state.png)

All three effects are small in absolute terms (tenths of a QALY day per year), and attenuation
is a sensitivity axis, not a calibrated value.

### 7.8 Reproducing the results

```bash
python -m pytest tests                 # model checks (distributions, monotonicity, Bellman, evaluation)
python -m scripts.run_scenarios        # 4 patients × 4 exposure scenarios -> results/scenario_results.csv
python -m scripts.climate_framings     # patient × attenuation × side-effect grid (VOI, dose by week, calendar vs state)
python -m scripts.plot_climate         # figures/exposure_map.png, climate_cost_map.png, dose_by_week.png, calendar_vs_state.png
python -m scripts.exposure_check       # implied attack ORs vs literature; attacks by source
```

## 8. Limitations

1. **Small clinical cohort.** Control transitions and attack rates come from 19 patients
   (AAMOS-00) who skew severe. Posterior sampling (§7.2) quantifies this: the recommendation is
   robust, the effect sizes are uncertain. The mild patient rests on just 2 patients, shrunk
   toward the cohort (§7.6).
2. **No medication data in AAMOS-00.** The baseline is assumed to be medium dose, and all
   medication effects come from trials (GOAL, FAST), which are likely optimistic for real-world use.
3. **Control proxy.** Weekly GINA-style control is built from a smartphone questionnaire with
   1-week recall (GINA uses 4 weeks). Blank "days" answers were read as 0.
4. **Attack proxy.** "Oral steroids more than usual" counts every week of a course, so it was
   rescaled to FAST. A week is treated as one possible attack.
5. **Exposure effects are borrowed.** Pollen's effect on control comes from daily symptoms in US
   children (DellaValle 2012), used for weekly control in adults. Grass ORs there are null among
   medicated children and Eugene's grass levels exceed the study's range. The UK Biobank grass-only
   attack OR (1.31) is higher than the all-pollen 1.17 we use. Smoke effects come from Oregon
   reliever fills and ED visits, scaled to Eugene's weekly levels.
6. **Side-effect disutility has no source.** It is reported as a threshold.
7. **Costs.** NADAC is the pharmacy acquisition cost, not the patient or insurer price.
   Generic fluticasone/salmeterol is cheaper than FP alone.
8. **Structure.** No dose-effect lag, no direct ICS effect on attacks, four stylized patient types (not a population),
   exposure independent of medication, and a fully observed control state.
9. **Future scenarios are stylized** (stretching and upgrading recent years), not climate-model
   projections for Eugene.

## 9. References

- **AAMOS-00:** Tsang KCH, Pinnock H, Wilson AM, Salvi D, Shah SA. Home monitoring with connected
  mobile devices for asthma attack prediction with machine learning. *Scientific Data* 2023
  (check the volume and article number). Data: Edinburgh DataShare,
  https://doi.org/10.7488/ds/3775 (CC BY 4.0).
- **GOAL:** Bateman ED, et al. Can guideline-defined asthma control be achieved? The Gaining
  Optimal Asthma ControL study. *Am J Respir Crit Care Med* 2004;170:836–844.
- **FAST:** McKeever T, et al. Quadrupling inhaled glucocorticoid dose to abort asthma
  exacerbations. *N Engl J Med* 2018;378:902–910.
- **Cochrane:** Kew KM, Flemyng E, Quon BS, Leung C. Increased versus stable doses of inhaled
  corticosteroids for exacerbations of chronic asthma in adults and children. *Cochrane Database
  Syst Rev* 2022, Issue 9, CD007524.
- **PROSE:** Teach SJ, et al. Preseasonal treatment with either omalizumab or an inhaled
  corticosteroid boost to prevent fall asthma exacerbations. *J Allergy Clin Immunol*
  2015;136:1476–1485.
- **Gan 2020:** Gan RW, et al. The association between wildfire smoke exposure and asthma-specific
  medical care utilization in Oregon during the 2013 wildfire season. *J Expo Sci Environ
  Epidemiol* 2020;30:618–628.
- **DellaValle 2012:** DellaValle CT, Triche EW, Leaderer BP, Bell ML. Effects of ambient pollen
  concentrations on frequency and severity of asthma symptoms among asthmatic children.
  *Epidemiology* 2012;23(1):55–63.
- **UK Biobank pollen:** Fuertes E, Konstantinoudis G, van der Plaat D, et al. Vulnerability to
  pollen-related asthma hospital admissions in the UK Biobank: a case-crossover study. *Allergy*
  2025;80(7):2081–2083. doi:10.1111/all.16612.
- **Utilities:** Oh et al. 2022, *Front Pharmacol* 13:908837 (EQ-5D by asthma control,
  meta-analysis). Lloyd A, Price D, Brown R. The impact of asthma exacerbations on health-related
  quality of life in moderate to severe asthma patients in the UK. *Prim Care Respir J*
  2007;16:22–27.
- **Dose-response:** Masoli M, et al. The dose-response relationship of inhaled corticosteroids in
  asthma. *Thorax* 2004 (cited for the plateau sensitivity case only).
- **GINA:** Global Initiative for Asthma. *Global Strategy for Asthma Management and Prevention*,
  2026 update. www.ginasthma.org. Step-down: Box 4-13, p. 112 ("Consider stepping down when asthma
  symptoms have been well controlled and lung function has been stable for at least 3 months";
  "Stepping down ICS doses by 25–50% at 3-month intervals is feasible and safe for most patients").
  Self-management: "provide a written asthma action plan" before stepping down (Box 4-13).
- **Prices:** Centers for Medicare & Medicaid Services, National Average Drug Acquisition Cost
  (NADAC), file dated Nov 11, 2026.
- **Exposure data:** US EPA Air Quality System pre-generated daily files; AAAAI National Allergy
  Bureau, Eugene station.
- **Textbook:** Kochenderfer MJ, Wheeler TA, Wray KH. *Algorithms for Decision Making*. MIT Press, 2022.

### 9.1 References for the formal subsections

- Kochenderfer, Wheeler & Wray (2022). *Algorithms for Decision Making*. MIT Press. Ch. 7.
- Alagoz, Hsu, Schaefer & Roberts (2010). Markov decision processes: a tool for sequential decision making under uncertainty. *Med Decis Making* 30:474.
- Global Initiative for Asthma (GINA). *Global Strategy for Asthma Management and Prevention*, 2026 update. Box 4-13.
- NAEPP Expert Panel Report 3 (2007) and the 2020 Focused Updates to the Asthma Management Guidelines.
- Bateman et al. (2004). GOAL. *AJRCCM* 170:836.
- McKeever et al. (2018). FAST. *NEJM* 378:902.
- Teach et al. (2015). PROSE. *JACI* 136:1476.
- Gan et al. (2020). Wildfire smoke and asthma care in Oregon. *J Expo Sci Environ Epidemiol* 30:618.
- DellaValle et al. (2012). Pollen and asthma symptoms in children. *Epidemiology* 23:55.
- Fuertes et al. (2025). Pollen-related asthma admissions in the UK Biobank. *Allergy* 80:2081.
- Oh et al. (2022). *Front Pharmacol* 13:908837. Lloyd, Price & Brown (2007). *Prim Care Respir J* 16:22.
- Tsang KCH et al. (2023). AAMOS-00: a smartphone-based asthma monitoring study. *Scientific Data*. Data: Edinburgh DataShare, https://doi.org/10.7488/ds/3775 (CC BY 4.0).
