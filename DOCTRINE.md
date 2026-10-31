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
| **D2b** Low instability (GEFS CAPE < 50 J/kg and low rates, as the current cap) is a **categorical ceiling at Slight** | Candidate (section 71) | Replaces erasing Slight (D2a, judged too aggressive: instability is an indirect predictor of FFG exceedance, not a prerequisite - stratiform persistence, weakly unstable training, orographic and tropical rain all exceed FFG without much CAPE). A 70% cell shown as Slight is a large intervention, evaluated on its own (section 71 reports the cells the ceiling acts on by model probability). |
| **D3(a)** Wet ground (30-day Stage IV >= 2x normal and >= 1 in) | Experimental, not a blanket exception; accumulate cases | Evidence inconsistent (section 70). 30-day precipitation is a broad proxy; to separate: modeled soil moisture / saturation, precipitation vs local climatology, precipitation already in elevated streamflow, persistence over the preceding days. On 11/1 it would have raised 52 of WPC's 72 Moderate cells - a broad geographic override that may only fit this event. |
| **D3(b)** Recent flooding nearby (back-to-back events) | To develop | Safeguards: spatial proximity to verified flood reports or warning areas (warnings are large; flooding is often local); distinguish a continuing event from a new one. The trigger shares FFWs with the impact truth - state that dependence in every evaluation. |
| **D3(c)** Extreme accumulation | Strongest; next test | Two separate, labeled triggers: 24-h QPF >= 2 in (fixed; too high in some climates, too low in others) and a >= 10-yr ARI exceedance signal (climatologically normalized; depends on the ARI climatology and accumulation period). Require a spatially coherent signal, not an isolated maximum. |
| **D3(d)** Burn scars | When burn-scar data are available | Burn severity and hydrophobic soils change the runoff response sharply. |
| **Urban** | Separate rule to develop | Urban fraction alone is not an exception; drainage capacity and rainfall intensity matter. |
| **Terrain** | Separate rule to develop | Steep terrain, narrow valleys and slot canyons change how rates and accumulations are read; not a universal override. |
| **Training / backbuilding** | Separate rule to develop | Repeated cells over one basin and slow bands can matter more than peak instability - central to the low-CAPE problem. |
| **D4** Model B HIGH gate and small-area rule | Unchanged | |
| **D5** Labels | Live | Every cell a rule changes is marked with the reason; the pre-cap model probability is always shown (interactive map). |

## Verification

Three views, every doctrine evaluation:

1. **Primary flash-flood truth:** Flash Flood Warnings + flash flood reports (as now; UFVS official also reported).
2. **Expanded flooding truth:** primary + areal Flood Warnings (FA.W).
3. **Warning-type breakdown:** FFW only, FA.W only, both; reports kept distinct from warnings (warning polygons
   reflect forecaster decisions, office practice and local thresholds).

This separates "does the rule suppress forecasts of flash flooding" from "does it suppress forecasts of flooding
more broadly". FA.W is not part of the primary target: Flood Warnings and Flash Flood Warnings are different products,
and merging them would change the question being evaluated.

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
