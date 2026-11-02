# Section 88 step 3 (Stage A) — DRAFT v3, ready to freeze (2026-11-02)

Nothing has been run. No exposure has been joined to any severity field. v3 includes the forecaster's decisions and
clarifications of 2026-11-02. Freeze order:
1. Finish the gridded build and the 6-h QC.
2. Report object / cluster distributions (severity-blind).
3. Freeze this text into VALIDATION.md "88 step 3".
4. BEGIN-timing diagnostic.
5. Join and run Stage A.

## Question
Once an FFG exceedance has occurred, does greater observed overshoot (R_d, d = 1, 3, 6 h) distinguish more
consequential events, beyond FFG level, storm size and reporting opportunity? This is not the combined
occurrence-and-consequence process.

## Sample and unit
- NCEI Storm Events **Flash Flood** records, 2024-10-11 to 2025-12-31, CONUS. Exposure follows step 2 / 2a / 2b:
  40 km, fixed [BEGIN - 3 h, BEGIN + 3 h], A1 coverage. Flood records are analysed separately, never pooled.
- **Primary sample, per duration d: records with valid exposure and max R_d >= 1.** Records with max R_d < 1 are
  reported separately (count, region, severity distribution) and enter only the all-records sensitivity.
- Unit: the record, exposure from its own footprint, carrying the ID of the daily object that contains its max-R_d
  window and that object's event cluster (A2 / A3).
- Bootstrap: **5,000 event-cluster block resamples, seed 20261102** (recorded). Records outside any cluster form their
  own block. Seed 88 is a reproducibility check only and never decides the result. Sensitivity grouping: NCEI
  EPISODE_ID merges.
- Exceedance objects with no record get no severity ("no record"). They appear only in the descriptive yield table.

## Severity
- **Composite ordinal scale.** A consequence ranking; it does not equate one injury with $1M. Damage is property +
  crop in **constant 2025 dollars**. Factor = BLS CPI-U annual average, U.S. city average, all items, NSA,
  1982-84 = 100: 2025 / 2024 = 321.943 / 313.689 = **1.02631**, applied to 2024 records; 2025 records unchanged. BLS
  computed the 2025 average from 11 months (October 2025 not collected during the appropriations lapse).

| Level | Definition |
|---|---|
| S0 | No reported damage, injury or death (no *reported* consequence, not proof of none) |
| S1 | Damage > $0 and < $50k |
| S2 | $50k to < $1M |
| S3 | >= $1M, or any direct / indirect injury |
| S4 | Any direct / indirect death |

  The highest applicable level wins.
- **Unknown severity.** A blank or unparseable damage field with no casualties is "unknown" and is excluded from the
  primary regression. The sensitivity treats it as S0.
- **Damage-field limitation.** In the 2025 file, 72% of Flash Flood records carry "0.00K" property damage and none are
  blank. NCEI's encoding does not separate "no damage" from "not estimated", so S0 mixes known-zero with unestimated
  damage. This is unavoidable and is stated with every composite result. Pre-set handling:
  1. Report each WFO's "0.00K" share **with its denominator** (no-casualty records).
  2. Sensitivity A: exclude WFOs with **>= 20 no-casualty records** and >= 90% "0.00K" among them.
  3. Sensitivity B: merge S0 and S1.
  Neither sensitivity is scored.
- **Secondary outcomes, always reported with the composite:** (a) log1p(damage, 2025 $); (b) any injury or death
  (yes / no).

## Model, per duration d
- **Primary:** proportional-odds ordinal regression of severity on log R_d (max over evaluated windows).
  - Covariates: log FFG_d at the max pixel; log footprint-median FFG_d; **log1p(area)** of the daily object that
    contains the record's max-R_d window (pixels with R_d >= 1); **log1p(population)**; region (NE / SE / MDWST /
    PLAINS / WEST); season (warm Jun-Sep / cool).
  - **No record-duration covariate.**
  - Interpretation: log R_d = log Q_d - log FFG_d, so with log FFG at the max pixel in the model, the log R_d
    coefficient is the association with more rain at a fixed local FFG, conditional on the other covariates.
- **Population:** 2020 Census Centers of Population by Block Group (`CenPop2020_Mean_BG.txt`, census.gov, retrieved
  2026-11-02, sha256 e4a7ebbf...). Sum of block-group populations whose population centre lies within 40 km of the
  record point, then log1p.
  - Approximation, documented: each block group's whole population sits at one point, so a large rural block group
    straddling the buffer edge is counted fully or not at all.
  - It is a nuisance proxy for population exposure and reporting opportunity. It does not measure property value,
    transient population or local reporting practice.
- **Proportional-odds check (pre-set).**
  - Fit the four cumulative binary logits (S >= 1, >= 2, >= 3, >= 4) with the same covariates.
  - A cut point is estimable only with **>= 30 records on each side of it**.
  - The assumption fails materially if, among estimable cut points, any log R_d slope has the opposite sign to the
    ordinal estimate, or the largest absolute slope is more than 3 times the smallest.
  - **If it fails, the pre-set replacement is the S >= 3 binary logit**, which takes the ordinal coefficient's place in
    criterion 1. If S >= 3 is not estimable (fewer than 30 records at S3 / S4, or fewer than 30 below), that duration
    is **inconclusive**. No other model is tried.
- **Within-storm:** Kendall tau-b computed **separately within each eligible cluster**.
  - Eligible: >= 2 primary records with variation in both R_d and severity.
  - Summary = the **equal-weight mean** of the cluster-specific tau-b values, with a 90% CI from cluster bootstrap.
  - Reported: eligible clusters, contributing records, within-cluster pairs.

## Pass rule, per duration d
PASS(d) requires all of the following:
1. The primary coefficient (ordinal, or S >= 3 logit after a proportional-odds failure) is > 0 with 95% CI lower bound
   > 0.
2. Within-storm equal-weight mean tau-b > 0, as a directional requirement, not a significance gate. Its 90% CI is
   reported; a wide interval crossing 0 is labelled limited within-storm evidence. **A 90% CI upper bound < 0
   prevents PASS.**
3. Dose shape: the mean severity rank rises from the lowest to the highest quartile of R_d (among exceedances), with
   no quartile reversal larger than 1 bootstrap SD.
4. FFG strata: the coefficient is > 0 (point estimate) in each FFG_d tertile.
5. Robustness: the coefficient is positive in at least 4 of these 6 sensitivities, and none has a 95% CI upper bound
   < 0. Every estimate and its 95% CI is reported.
   - p90 instead of max
   - area fraction R_d >= 1.5 instead of max
   - 20-km footprint
   - [BEGIN - 3 h, END] window
   - spike-dropped
   - 0.95 spatial coverage

Reported, not scored: FFG < 2.5 mm, end-of-window FFG issuance, record end point, 20-km link distance, EPISODE_ID
blocks, unknown damage as S0, WFO damage-reporting exclusion, S0 + S1 merged, all-records (R_d < 1 included), seed 88.

## Verdict
- **Stage A positive:** PASS at one or more durations, and no duration whose coefficient has a 95% CI upper bound < 0.
  The verdict names the durations that pass; one duration earns only a duration-specific conclusion.
- **Inconclusive** durations are named as such.
- **Regional qualification:** each region with >= 100 primary records is reported. If dropping one region turns a
  PASS into a fail, the verdict says "driven by <region>".
- **Stage A negative:** no duration passes. The consequence line ends (no Stage B).
- **Truth named in every verdict:** "NCEI Storm Events Flash Flood severity (composite ordinal; S0 = no reported
  consequence), 2024-10-11 to 2025-12-31, among records with observed R_d >= 1".

## Descriptive, outside the verdict
- **Across-storm** (one row per cluster): cluster exposure = max R_d over the cluster's exceedance objects (gridded,
  not the maximum over records), against the fraction of the cluster's records at S3 / S4. Sensitivity: median
  severity rank. Descriptive: maximum severity.
  - Reported with: cluster duration, number of daily objects, unique exceedance area, records per cluster.
  - The cluster maximum still grows with windows, area and duration, so a raw positive relationship is **not**
    independent evidence of dose-response.
- **Model Q vs Model R** (secondary question): two parallel ordinal models with identical non-FFG covariates (object
  area, population, region, season). Model Q uses log Q_d; Model R uses log R_d. They are compared by out-of-cluster
  predictive log score: 10-fold cross-validation grouped by event cluster, seed 20261102. This tests whether the
  normalised exposure is a more useful summary than rainfall amount alone. It is **not** evidence that R adds
  information independent of Q (the two are mathematically related).
- **Recorded yield:** P(object has >= 1 record | max R_d), by FFG tertile and population tertile. An object with no
  record is "no record".
- **FFW (IEM) outcome**, with the QPE / FFG circularity stated.
- **2026 provisional sample:** LSR / FFW records, reported separately, never pooled.

## Before the join (severity-blind; record locations and times only, no damage or casualty field)
- Object and cluster size distributions, at 40 km and the 20-km link sensitivity. The largest cluster's share of
  systems, of exceedance area **and of primary records**.
- Records excluded by A1 (0.75 temporal coverage: a pragmatic eligibility rule, not a physical threshold).
- BEGIN-timing diagnostic (step 2b): peak timing over [BEGIN - 24 h, END + 6 h], with the duration-dependent search
  opportunity reported; never used to move windows.
