# Section 88 step 3 (Stage A) — DRAFT v2 for the forecaster, not frozen (2026-11-02)

Nothing has been run. No exposure has been joined to any severity field. v2 includes the forecaster's decisions of
2026-11-02 and the points marked **[new]**. Once agreed, this text goes into VALIDATION.md as "88 step 3", frozen
before the join.

## Question
Once an FFG exceedance has occurred, does greater observed overshoot (R_d, d = 1, 3, 6 h) distinguish more
consequential events, beyond FFG level, storm size and reporting opportunity? This is not the combined
occurrence-and-consequence process.

## Sample and unit
- NCEI Storm Events **Flash Flood** records, 2024-10-11 to 2025-12-31, CONUS. Exposure follows step 2 / 2a / 2b:
  40 km, fixed [BEGIN - 3 h, BEGIN + 3 h], A1 coverage. Flood records are analysed separately, never pooled.
- **Primary sample, per duration d: records with valid exposure and max R_d >= 1** (conditional on exceedance).
  Records with max R_d < 1 are reported separately (count, region and severity distribution) and enter only an
  all-records sensitivity.
- Unit: the record, exposure from its own footprint, carrying the ID of the daily object that contains its max-R_d
  window and that object's event cluster (A2 / A3).
- Bootstrap: **5,000 event-cluster block resamples, seed 20261102** (recorded). Records outside any cluster form their
  own block. A second seed (88) is a reproducibility check only. Sensitivity grouping: NCEI EPISODE_ID merges.
- Exceedance objects with no record get no severity ("no record"). They appear only in the descriptive yield table.

## Severity
- **Composite ordinal scale.** A consequence ranking; it does not equate one injury with $1M. Damage is property +
  crop in **constant 2025 dollars**, using the BLS CPI-U annual average 2024 -> 2025 (one factor for 2024 records;
  2025 records unchanged). The factor is recorded.

| Level | Definition |
|---|---|
| S0 | No reported damage, injury or death |
| S1 | Damage > $0 and < $50k |
| S2 | $50k to < $1M |
| S3 | >= $1M, or any direct / indirect injury |
| S4 | Any direct / indirect death |

  The highest applicable level wins.
- **Unknown severity.** A blank or unparseable damage field with no casualties is "unknown" and is excluded from the
  primary regression. The sensitivity treats it as S0.
- **[new] Damage-field limitation.** In the 2025 file, 72% of Flash Flood records carry "0.00K" property damage and
  none are blank. NCEI's encoding therefore does not separate "no damage" from "not estimated". The "unknown" class is
  close to empty, and S0 mixes known-zero with unestimated damage, so the S0 / S1 boundary is the least reliable
  part of the scale. Pre-set handling:
  1. Report each WFO's share of "0.00K" records.
  2. Sensitivity A: exclude records from WFOs with >= 90% "0.00K" among their records with no casualties (offices
     that rarely estimate damage).
  3. Sensitivity B: merge S0 and S1.
  Neither sensitivity is scored.
- **Secondary outcomes, reported separately** so the composite cannot hide its driver: (a) log1p(damage, 2025 $),
  (b) any injury or death (yes / no).

## Model, per duration d
- **Primary:** proportional-odds ordinal regression of severity on log R_d (max over evaluated windows).
  - Covariates: log FFG_d at the max pixel; log footprint-median FFG_d; **log1p(area)** of the daily object that
    contains the record's max-R_d window (pixels with R_d >= 1); log1p(population within 40 km); region (NE / SE /
    MDWST / PLAINS / WEST); season (warm Jun-Sep / cool).
  - **No record-duration covariate.**
- **[new] Interpretation.** With log FFG in the model, the log R_d coefficient equals the effect of more rain at the
  same FFG. As a reported secondary, the same model with log Q_d in place of log R_d and no FFG terms, compared by
  out-of-bootstrap log-likelihood, shows whether normalising by FFG adds information beyond rain amount. It does not
  enter the verdict.
- **Proportional-odds check (pre-set).** Fit the four cumulative binary logits (S >= 1, >= 2, >= 3, >= 4) with the same
  covariates. The assumption fails materially if any log R_d slope has the opposite sign to the ordinal estimate, or
  if the largest and smallest slopes differ by more than a factor of 3 (cuts with >= 30 events only). **If it fails,
  the pre-set replacement estimate is the S >= 3 binary logit** (the consequential threshold). It takes the ordinal
  coefficient's place in criterion 1. No other model is tried.
- **Within-storm:** pooled within-cluster Kendall tau between R_d and severity, using pairs of records in the same
  cluster only, with a cluster-bootstrap 90% CI. The number of contributing clusters and pairs is reported.
- **Across-storm:** one row per cluster.
  - Outcome: the fraction of the cluster's records at S3 / S4. Sensitivity: median severity rank. Descriptive: maximum
    severity.
  - **[new] Exposure:** the max R_d of the cluster's exceedance objects (from the gridded field), not the maximum over
    its records. A maximum over records grows with the number of records, the same reporting-opportunity problem on
    the exposure side.
  - Records per cluster is reported and enters as a covariate (log1p).

## Pass rule, per duration d
PASS(d) requires all of the following:
1. The primary coefficient (ordinal, or S >= 3 logit if the proportional-odds check fails) is > 0 with 95% CI lower
   bound > 0.
2. Within-storm tau > 0. Its 90% CI is reported; a wide interval is labelled limited within-storm evidence. **A tau
   with 90% CI upper bound < 0 prevents PASS.**
3. Dose shape: the mean severity rank rises from the lowest to the highest quartile of R_d (among exceedances), with
   no quartile reversal larger than 1 bootstrap SD.
4. FFG strata: the coefficient is > 0 (point estimate) in each FFG_d tertile.
5. Robustness: the coefficient is positive in at least 4 of these 6 sensitivities, and none has a 95% CI upper bound
   < 0. Every estimate and CI is reported.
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
  The verdict names the durations that pass. A positive result at one duration earns only a duration-specific
  conclusion.
- **Regional qualification:** each region with >= 100 primary records is reported. If dropping one region turns a
  PASS into a fail, the verdict says "driven by <region>".
- **Stage A negative:** no duration passes. The consequence line ends (no Stage B).
- **Truth named in every verdict:** "NCEI Storm Events Flash Flood severity (composite ordinal), 2024-10-11 to
  2025-12-31, among records with observed R_d >= 1".

## Before Stage A, after this freeze (severity-blind)
- BEGIN-timing diagnostic (step 2b): over [BEGIN - 24 h, END + 6 h], with the duration-dependent search opportunity
  reported.
- Object and cluster size distributions; the largest cluster's share of systems and of exceedance area; records
  excluded by A1.

## Secondary, never part of the verdict
- Recorded yield: P(object has >= 1 record | max R_d), by FFG tertile and population tertile.
- FFW (IEM) outcome, with the QPE / FFG circularity stated.
- 2026 provisional sample: LSR / FFW records, reported separately.

## Population (needs a decision: download)
- 2020 Decennial block-level population is not local. The only local census file is the 2020 urban-area outlines.
- Options:
  - (a) Block level: TIGER/Line 2020 tabblock20 (includes POP20), per-state files, several GB, census.gov.
  - (b) **[new, recommended]** 2020 Census Centers of Population by block group: one ~10 MB text file of block-group
    population centroids, census.gov. A 40-km buffer contains hundreds of block groups, so totals differ from
    block-level only through centroids near the buffer edge.
- Either way it is log1p(total population in the 40-km buffer), a proxy for exposure and reporting opportunity only
  (not property value, transient population or local reporting practice).
