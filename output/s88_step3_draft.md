# Section 88 step 3 (Stage A) — DRAFT for the forecaster, not frozen (2026-11-02; updated for step 2b: A4-r fixed window primary, no duration covariate; chaining checks decided)

Nothing here has been run. No exposure has been joined to any impact record. Once agreed, this text goes into
VALIDATION.md as "88 step 3", frozen before the join.

## Question
Among FFG exceedances, is greater observed overshoot (R_d, d = 1, 3, 6 h) associated with more consequential
impacts, beyond FFG level, storm size, reporting opportunity and record duration?

## Sample and unit
- Primary: NCEI Storm Events **Flash Flood** records, 2024-10-11 to 2025-12-31, CONUS, matched to exposure by
  step 2 / 2a / 2b (40 km, fixed [BEGIN - 3 h, BEGIN + 3 h], A1 coverage). Flood records are analysed separately, never pooled.
- Analysis unit: the record, with its exposure from its own footprint. Each record carries its daily object and
  event cluster (A2 / A3). **Bootstrap blocks: event clusters** (records outside any object form their own block).
  Sensitivity grouping: NCEI EPISODE_ID merges.
- Exceedance objects with no record are not given a severity. They enter only the descriptive yield table (below),
  labelled "no record".
- A record whose footprint has no valid exceedance (max R_d < 1) stays in the sample. That is the low end of the dose
  range, not a zero. It is reported separately as well (records below FFG).

## Severity scale (ordinal, from NCEI fields only, nominal dollars, no narrative)
| Level | Definition |
|---|---|
| S0 | Record, no reported damage, injury or death (a recorded event, not "no impact") |
| S1 | Property + crop damage > $0 and < $50k |
| S2 | $50k to < $1M |
| S3 | >= $1M, or any direct / indirect injury |
| S4 | Any direct / indirect death |

The highest applicable level wins. Damage is parsed from K/M/B. Unparseable or blank damage is treated as "not
reported" (S0 only if no casualties), with a sensitivity that drops those records. Episode-level damage fields are
not used (they mix event types).

## Association statistic, per duration d
- **Model:** proportional-odds ordinal regression of severity on log R_d (primary: max over evaluated windows), with
  covariates log FFG_d at the max pixel, log footprint-median FFG_d, log object area (pixels with R_d >= 1, 0 if none),
  log population within 40 km (census, data/raw/census), region (NE / SE / MDWST /
  PLAINS / WEST) and season (warm Jun-Sep / cool).
- **Estimate:** the log R_d coefficient beta_d with 95% CI from 2,000 cluster-block bootstrap resamples. Seeds 0-3
  are run and all reported; the verdict uses seed 0, and the others must agree on its sign.
- **Within-storm reading:** within-cluster Kendall tau between R_d and severity, using pairs of records in the same
  cluster only, with a cluster-bootstrap 90% CI.
- **Across-storm reading:** one row per cluster (max R_d, max severity, the same covariates at cluster level), the
  same model.

## Pass rule, per duration d
PASS(d) requires all of the following:
1. beta_d > 0 with 95% CI lower bound > 0.
2. Within-storm tau > 0 with 90% CI lower bound > 0. This guards against "bigger storms have higher maxima and more
   reports".
3. Dose shape: the mean severity rank rises from the lowest to the highest quartile of R_d, with no quartile reversal
   larger than 1 bootstrap SD.
4. FFG strata: beta_d > 0 (point estimate) in each FFG_d tertile.
5. Robustness: the beta_d sign is unchanged, and the CI excludes 0 in at least 4 of these 6 sensitivities:
   - p90 instead of max
   - area fraction R_d >= 1.5 instead of max
   - 20-km footprint
   - [BEGIN - 3 h, END] window
   - spike-dropped
   - 0.95 spatial coverage

The remaining sensitivities (FFG < 2.5 mm, end-of-window FFG issuance, record end point, EPISODE_ID blocks,
damage-blank dropped) are reported, not scored.

## Verdict
- **Stage A positive:** PASS at one or more durations, and no duration with beta_d < 0 and 95% CI upper bound < 0. The
  verdict names the durations that pass.
- **Regional qualification:** each region with >= 100 records is reported with its beta_d. If dropping one region
  turns a PASS into a fail, the verdict says "driven by <region>" and is not generalized to CONUS.
- **Stage A negative:** no duration passes. **The consequence line ends** (no Stage B).
- **Truth named in every verdict:** "NCEI Storm Events Flash Flood severity, 2024-10-11 to 2025-12-31".

## Secondary, reported, never part of the verdict
- **Recorded yield:** P(object has >= 1 record | max R_d), by FFG tertile and population tertile. Explicitly a
  reporting-yield curve; an object with no record is "no record", not zero severity.
- **FFW (IEM):** the same model with FFW issuance or FFW emergency as the outcome. The circularity is stated: FFWs are
  issued partly on radar QPE vs FFG.
- **2026 provisional sample:** LSR / FFW records, same exposure rules, reported separately, never pooled.

## Open choices for the forecaster
- The severity cut points ($50k, $1M) and whether injuries belong with S3.
- Whether the within-storm criterion (2) should be required, or only reported. Fewer clusters have two or more
  records of different severity, so it may be underpowered.
- The 4-of-6 robustness count.
- The population covariate source (census tracts within 40 km).
