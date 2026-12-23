# First-guess doctrine (v1, forecaster's direction 2026-10-30)

The first guess answers two different questions, and they are judged separately:

1. **Layer 1 - is the model estimating the probability of exceeding FFG accurately?** The model probability of rainfall
   exceeding FFG within 25 mi (the ERO definition), judged against its declared target with pre-registered tests that
   must show an improvement (VALIDATION.md).
2. **Layer 2 - given that probability, should the categorical expression change** because of known limits in how the
   event is likely to develop or be reported? Forecaster-owned rules (this doctrine) with transparent triggers,
   measurable consequences and an audit trail.

The Layer 1 probability is never altered by doctrine: rules act on the category, and the map always shows the model
probability next to the category.

**Principle.** A rule can be meteorologically defensible without being statistically validated, but it cannot be
presented as statistically validated merely because the available sample failed to demonstrate harm. Non-inferiority
is a safeguard, not evidence that the physical rationale is correct - a rule may pass simply because it fires too
rarely for harm to be detectable. Rules accepted on non-inferiority are labeled "doctrine (not validated)" in
VALIDATION.md, on the map and in any write-up; only Layer 1 changes that pass a pre-registered improvement test are
called validated.

## Rules

| Rule | Status | Notes |
|---|---|---|
| **D1** Thresholds 5 / 15 / 40 / 70% | Unchanged | |
| **D2b** Low instability (GEFS CAPE < 50 J/kg and low rates, as the current cap) is a **categorical ceiling at Slight** | **Adopted for Days 1-3 only** (forecaster's decision 2026-10-30, after section 71; doctrine, not validated). Days 4-5 keep the 14% cap. Lead-dependent, not a universal low-instability rule | Raises cells now held at 14% into Slight; keeps the uncapped model from taking them to Moderate or higher. Measured cost: a small, consistent loss in flash-flood impact skill (Days 1-3 -0.0008, cool -0.0016; Days 4-5 -0.0005, cool -0.0014) that expanded flooding truth does not reverse. Days 1-3: rainfall-threshold truths improve (v2w, official). Days 4-5: they worsen too, so the rationale does not hold there (all four truths worsen), hence not adopted. Monitor the larger Slight footprint as an operational consequence, not as skill. See VALIDATION.md section 71 (statistical / empirical / doctrinal blocks). |
| **D3(a)** Antecedent precipitation wetness (30-day Stage IV >= 2x normal and >= 1 in; "WET") | Experimental, not a blanket exception; accumulate cases | A precipitation anomaly proxy, not a measurement of soil saturation or runoff potential. Observed through ~12 h before the run; ignores rain forecast before the valid period, so it can miss ground that becomes wet during Days 1-4 and overstate ground that has dried (an observed-plus-forecast version would be a new rule). History: 2007-2019 outside the West positive on average (O/E 1.70, 5th pct 1.12) but inconsistent across seasons and below 2x; West no signal; 2021-2025 opposite. Recent results show only non-inferiority. On 11/1 it would have raised 52 of WPC's 72 Moderate cells - possibly a broad override fitting one event. |
| **D3(b)** Recent flooding nearby (back-to-back events) | To develop | Safeguards: spatial proximity to verified flood reports or warning areas (warnings are large; flooding is often local); distinguish a continuing event from a new one. The trigger shares FFWs with the impact truth - state that dependence in every evaluation. |
| **D3(c)** Extreme accumulation | Strongest; next test | Two separate, labeled triggers: 24-h QPF >= 2 in (fixed; too high in some climates, too low in others) and a >= 10-yr ARI exceedance signal (climatologically normalized; depends on the ARI climatology and accumulation period). Require a spatially coherent signal, not an isolated maximum. |
| **D3(d)** Burn scars | When burn-scar data are available | Burn severity and hydrophobic soils change the runoff response sharply. |
| **Urban** | Separate rule to develop | Urban fraction alone is not an exception; drainage capacity and rainfall intensity matter. |
| **Terrain** | Separate rule to develop | Steep terrain, narrow valleys and slot canyons change how rates and accumulations are read; not a universal override. |
| **Training / backbuilding** | Separate rule to develop | Repeated cells over one basin and slow bands can matter more than peak instability - central to the low-CAPE problem. |
| **D4** Model B HIGH gate and small-area rule | Unchanged | |
| **D5** Labels | Live | Every cell a rule changes is marked with the reason; the pre-cap model probability is always shown (interactive map). |

## Status (forecaster's disposition, 2026-10-31)

| Item | Disposition |
|---|---|
| D2b low-instability ceiling | Adopted, Days 1-3 (section 71) |
| D3(a) antecedent wetness exemption | Experimental; not adopted (sections 70-71) |
| Southwest low-instability recalibration | Passed numerical criteria, deployment deferred; follow-up frozen (section 73) |
| Moderate requires impact / severity support | Failed; current doctrine retained (section 74) |
| Limited calibration support flag | Live diagnostic (display only) |
| Dakotas-type stack overconfidence | Not supported as a class-wide fault (sections 76-77); case covered by the limited calibration support flag |
| Moderate footprint vs WPC | Separate research question |
| Probability definition (sections 79-81) | Union-scale probability stays live; FFG-calibrated probability (formal ERO definition) on the map, display only; FFG-scale first guess in shadow; categories from it only after a pre-registered deployment test |
| FFG-calibrated probability as decision support | Experimental decision support now (map layer and readout); categories from the live first guess stay authoritative; category promotion only via the section 81 test at its endpoint; early-promotion path and an extra warm-season gate dropped (forecaster, 2026-11-01) |
| D2b CAPE boundary (section 82) | Retained at 50 J/kg; result GRADUAL (continuous CAPE dependence, no revised cutoff supported); no category rule follows; no live change (forecaster, 2026-10-31) |
| Days 2-3 afternoon update categories (T1+Q, sections 87/87b) | **Approved for the experimental afternoon category outlines** (forecaster, 2026-11-02), live from the 11/02 16:50Z run. Chain: low-rate maps -> Q -> doctrine (G-conv/D2b) -> HIGH gate -> small-area rule; each run fails rather than publish if Q did not run or a doctrine / HIGH invariant is violated. History: the forecaster's concern (Q must not override the doctrine gate) held the categories off the public layer until section 87b passed (P1-P3). The 00Z issued first guess and the section 81 category-promotion test are separate and unchanged |
| Project direction (forecaster, 2026-11-02) | Hold the live configuration (00Z Days 1-3 v2.0 HFA + urban, Days 4-5 E2, afternoon Days 2-3 T1+Q; no afternoon Day 1 or Days 4-5 categories); no deployment change follows from the 11/02 record. Priorities: nightly health, final-truth case review (likelihood / footprint / consequence kept apart), consequence-axis Stage A (section 88), section 81 frozen and independent, other ideas collect cases only. Not a broad tuning phase |
| Consequence axis (section 88) | **CLOSED (forecaster, 2026-11-02); completed research, data and code kept.** **Stage A NEGATIVE (2026-11-02)**: no duration passed the frozen test (dose shape and FFG-tertile criteria failed at 1, 3 and 6 h). Under the pre-set rule the line ends; no Stage B. Pattern recorded (association only at the S >= 3 end, composite flat) is not a basis to reopen it; any new consequence question needs its own pre-registration on independent data and the forecaster's decision. No live change |
| REFS guidance layers (forecaster 2026-11-04) | Display only, map layers + readout from the 2026-11-04 07:05Z build: REFS max P(rain > FFG) (1 / 3 / 6-h windows) and max P(rain > 5-yr ARI) (1-24 h), Days 1-2, 00Z REFS; not an input of the trained models (REFS enters the impact-scale map as its last step since 2026-12-24, next rows); REFS's own fill leaves ~21 coastal / lakeshore land cells blank (incl. the Florida east coast) |
| REFS step on Marginal and Slight, Days 1-3 (VALIDATION 227-237) | **LIVE from the 2026-12-24 00Z run (forecaster, 2026-12-23).** Last step of the impact-scale outlook on all six runs: REFS chance of rain above guidance, RRFS for gaps and as fallback. Moderate and High are never changed or added. Scored once at the end of January 2027 against the saved map without it: off if worse on both PP and warnings, otherwise it stays |
| REFS / RRFS for Moderates | **Not live.** The forecaster expects REFS / RRFS should be able to adjust or add Moderates, but wants more data and testing first: re-score at the end of March 2027 from the saved signals |
| Wider Southeast Slights, Oct-May (VALIDATION 193b, 210, 223, 234) | **Off for now (forecaster, 2026-12-23).** Better vs PP but a near miss on the fixed scorecard; the gain adds to the REFS step. Look again with the 12/22-12/24 storm |
| D2b consequence note (doctrine proposal v2) | **Live, display only, map readout** from the 2026-11-04 07:05Z nightly build (commit 269ed5f): governed D2b cells in NGP / SGP / MDWST / NE and ROCK / SW east of 117W; no SE; wording as approved; no number, category or threshold changed. Tier A Marginal ceiling NOT live: awaits section 90 validation and separate approval |
| D2b consequence (section 89, Dakotas 11/02 concern) | Step 1 audit (live history, discovery) and Step 2 held-out test (2007-2019 reforecast, cool season, FFW) both show far lower warning / impact yield in the D2b regime at matched probability while rainfall coverage is similar or modestly lower; **Step 2 PASS** (standardized FFW ratio 0.13, 90% upper bound 0.16; weaker outside the West: SE .73 - MDWST .41 - NE .36 - PLAINS .29). Supports **further consideration** of a narrower D2b doctrine only; the operational category (e.g. Marginal vs Slight) is a separate forecaster decision. Section 84 frozen and independent. No live change |
| Moderate character (section 85) | No CAPE, rate or Model B severity gate: the extra Moderate cells are not a consistently weaker meteorological population (gap within type; severity support tracks rainfall, not impacts; section 74 already failed). The FFG-scale shadow (section 81) is the candidate, judged on detection, impact yield and footprint together. No live change (forecaster, 2026-10-31) |

Two distinct problems, not to be fixed with the same intervention: (1) probability quality - some signals, notably the
deterministic AIFS 24-h total in the v2.0 stack, become excessive FFG-exceedance probabilities (Layer 1); (2) spatial
expression - per-cell Moderate impact rates are near WPC's (.39 vs .41-.49) but the Moderate area is 3-13x larger.
Lesson of section 74: a reliable probability model is not necessarily a useful categorical gate.

**After sections 76-78 (forecaster's judgment, 2026-10-31):** no CAPE-based category restriction, probability
adjustment or generic low-instability warning. Section 78 rejected the broad hypothesis (cool-season low-CAPE,
long-duration, flat rain has lower impact yield: observed the opposite, West-driven) while leaving the narrower
Plains / upper-Midwest stratiform question essentially unsampled - neither vindicating nor refuting the 10/31 Dakotas
forecast. The limited calibration support flag and the live audit stay. Every audit case answers two separate
questions: (1) is the rainfall-exceedance probability credible against the official target; (2) does that event
represent a meaningful flash-flood threat. An unresolved meteorological question is not turned into an arbitrary
categorical rule.

## System architecture (forecaster, 2026-11-01)

An ERO category is a decision on two axes, not a cut of one probability. **Axis 1 - likelihood:** calibrated
P(rain > FFG within 25 mi) (sections 79-81; section 81 finishes this axis, not the category problem). **Axis 2 -
consequence:** given exceedance, how far and how fast rain overwhelms the local threshold, with meteorological and
hydrologic context - future development, kept separate from axis 1 and never folded back into one number. **Category:**
forecaster doctrine as an explicit likelihood x consequence framework, not a learned gate. Lesson of sections 74 / 85:
consequence was being filtered into the probability; the shared / ours-only / WPC-only split reads as both axes high /
likelihood high / consequence high. Nothing in axis 2 touches the frozen section 81 test.

## Open decisions (forecaster / office; not settled by any score)

**Chosen direction, pending deployment validation (forecaster, 2026-10-31):** the primary probability for the ERO first
guess will be the calibrated probability of exceeding FFG within 25 miles. Categorical outlooks will apply forecaster
doctrine to this probability, incorporating meteorological and impact considerations. The UFVS-union probability will
remain available as a separate verification-oriented diagnostic. No live change until the section 81 deployment test
passes and forecaster approval is recorded. (This settles the FFG-vs-UFVS alignment question below in principle;
deployment still waits for the test.)

**Which target the primary first guess aligns with (open, recorded 2026-10-31 after sections 79-81):** the formal ERO
definition (rain exceeding FFG within 25 mi) or the UFVS union the office's verification scorecard uses (FFG, 5-yr
ARI, flash-flood and other reports). FFG alignment gives semantic consistency with the formal probability definition;
UFVS alignment may score better on the verification target currently used to assess performance (an FFG-scale first
guess will look under-forecast on it). Neither target by itself determines the right categorical forecast. The decision
belongs to the forecaster / office, not to whichever historical score looks better; it should be settled before option
(c) (categories from the FFG probability, section 81).

## Diagnostic metadata (display only)

**Limited calibration support** (forecaster's OK 2026-10-31; scripts/support72.py, table scripts/calib_support72.json).
The base models were trained on 2002-2024; the final stack and calibration only on Jul 2025 - Oct 2026 forecasts, so a
probability can rest on very little recent verification even when the weather itself is familiar. For every Days 1-3
cell at 15%+, the map looks up its section 72 stratum (area: California / interior Southwest / north-central /
Florida-Gulf boxes, else the CSU-MLP region; regime R / F / other; cool or warm season; bin 15-25 / 25-40 / 40%+;
Days 1-3 pooled; model probability before any low-instability rule) and marks the cell when that stratum has fewer than
30 cells, 5 valid days or 3 independent systems (runs of valid dates with gaps of at most one day), or when today's
probability exceeds the highest model value in that area x regime x season. The note shows the days, systems, observed
official-UFVS frequency (14-day block bootstrap 5-95% range) and that highest value, and says that the limitation concerns
the recent calibration sample, not the base models' training history. It never changes probabilities or categories and
implies no confidence discount. Not assessed for Days 4-5.

## Verification

Three views, every doctrine evaluation:

1. **Primary flash-flood truth:** Flash Flood Warnings + flash flood reports (as now; UFVS official also reported).
2. **Expanded flooding truth:** primary + areal Flood Warnings (FA.W).
3. **Warning-type breakdown:** FFW only, FA.W only, both; reports kept distinct from warnings (warning polygons
   reflect forecaster decisions, office practice and local thresholds).

This separates "does the rule suppress forecasts of flash flooding" from "does it suppress forecasts of flooding
more broadly". FA.W is not part of the primary target: Flood Warnings and Flash Flood Warnings are different products,
and merging them would change the question being evaluated.

## Ship what was scored (forecaster, 2026-11-10)

From the next model deploy on (base, stack, map or Model B), the file that goes live is the model whose score was
reported, with its own calibration map. Either freeze the fit-period model that was scored on the held-back rows, or
fit coefficients and map together on all rows with one nested procedure (leave-one-month-out over every month) and
report that procedure's score. Refitting the coefficients on more rows after scoring, with a map from other models,
is no longer allowed. Reason: VALIDATION.md section 105 - the shipped v2.0 / v1.2 stacks put 9-17% of cells >= 5% in a
different category than the scored models, so their published held-back scores do not describe them. Files live on
2026-11-10 stay as they are (more recent data; no evidence they are worse; a live-day comparison would be underpowered).

## Acceptance (non-inferiority, pre-declared)

For each stratum, delta = fair BSS(doctrine) - fair BSS(baseline) on primary truth, 14-day block bootstrap. A stratum
fails when P(delta < -m) >= 80%, with m = 0.001 overall and 0.002 in the cool season (Oct-May) and the WEST cool season
(Days 4-5: overall / cool / held-back). The 80% is a screening threshold, not a sharp line (79% is not different in
kind from 80%), so every evaluation reports delta, its 5/50/95% quantiles, P(delta < -m), and the sample behind it
(independent valid days, usable blocks, region x season coverage). Standing guardrails also apply (event CSI, 40%
POD, Day-1 systems, WEST Jun-Sep POD; Days 4-5 G1 / G2 / G5).

**Firing frequency is reported with every result.** A rule changing 2% of cells and one changing 40% are not
equivalent because both pass the same margin.

**Live audit.** Every day a rule fires goes on a case list with what verified on all three views. Review after 10
firing days or at 2027-06-01, whichever comes first; drop the rule if the cases go clearly against it.

## Residence-time x receptivity finding (forecaster, 2026-11-09)

| Item | Decision |
|---|---|
| Status of section 100 | Research-only discovery result on sample A, not independent confirmation |
| Probability use | None: the coverage effect is a calibration shift (Brier-neutral at .39); no ceiling or category-suppression rule |
| Next step | Consequence side first (section 101: controls for probability, region, lead, season; FFW and reports separately) |
| Likelihood side | Only after the coverage signal survives an independently specified evaluation, in its own pre-registered fit |
| Bands | Moderate primary; Slight secondary (residence time dominates there); no single universal interaction assumed |
| Measures | RU / SU frozen as in section 100; known proxy blind spots (Corfidi at KC, CPC memory in SNE) not fixed post hoc |

## Input-test rule (6') and the CPC shadow (forecaster, 2026-11-05)

| Item | Disposition |
|---|---|
| Rule (6), cool WEST / PLAINS | **Revised to (6')** for input tests written after 2026-11-05 (VALIDATION.md section 97): fail when P(delta < -.002) >= 80%, the non-inferiority form above. Section 96 showed the old P(worse) >= 50% form failed 7 / 10 no-information refits. Earlier verdicts are not reopened |
| CPC soil moisture outside the West (S2E; S1E alongside) | **Shadow** in the nightly from the first run after the static upload (VALIDATION.md section 97). Never changes the first guess or the site. Endpoint: >= 21 live runs not worse on the two-truth scorecard, then the forecaster's OK. Watch the cool-season West (S2E -.0017 in the backtest) |
