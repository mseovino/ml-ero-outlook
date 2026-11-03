# Section 89 (draft, not frozen): D2b audit, then a held-out test of a narrower hypothesis (2026-11-03)

Prompted by the 11/02 Dakotas / MN case. The forecaster judges that the D2b-governed Slight should have been
Marginal, although coverage inside that Slight was about 19% (provisional). **Section 84 stays frozen and untouched.**
This section neither reads nor uses section 84's prospective sample (valid days after 2026-10-04) in any statistic.
Nothing live changes.

## Samples, fixed before any audit result
| Role | Sample | Score | Truths | Status |
|---|---|---|---|---|
| **A. Audit (discovery)** | Live-model out-of-sample rows, Days 1-3, valid 2025-07-02 .. 2026-10-04 (the sections 80-83 rows) | Layer 1 score before any low-instability rule; the D2b regime mask recomputed as live | Coverage: FFG (ufvs_ffg_masked) and v2w. Impact: FFW or reports | **Already used for discovery by section 83**, which found a large CAPE gradient in impact at equal score. The audit is therefore descriptive, and its numbers cannot count as a test. |
| **B. Held-out test** | GEFSv12 reforecast, 2007-10 .. 2019-06, **cool season only (Oct-early Jun)**, Days 1-3 (`refcst68_rows.parquet`, 50.6M rows) | The leave-one-season-out base probability (`refcst70_base_p`), regime from the reforecast's day-max CAPE and member-mean peak 6-h APCP (the section 70 definition) | **Impact only:** FFW (the only impact field in those rows; FFW issuance partly depends on QPE vs FFG, which is stated). No FFG or UFVS coverage truth exists for those years. | Never used for any D2b / CAPE-impact result. Different years and a different score generator, so it tests the physical relationship, not the live model's calibration. |
| C. Case log only | Live D2b-governed Slight cases after 2026-10-04 (Dakotas 11/02 first) | live | final UFVS, FFW / LSR | Logged per storm in AUDIT_CASES.md. Never pooled into A or B (it is section 84's period). |

## Step 1 — audit (sample A, descriptive)
- **Units:** cells whose pre-rule score is >= .15 and whose D2b-adjusted category is Slight. Two groups:
  - **G** = D2b-governed: regime cells (low CAPE, low rate, not Pacific, not a HIGH candidate);
  - **N** = all other Slight cells.
- **Matching:** within score strata .15-.25, .25-.40 and >= .40 (pre-rule score; G cells in the >= .40 stratum are the
  ones D2b lowered to .39), mean score matched to +-.005.
- **Reported, separately for coverage (FFG, v2w) and impact (FFW or reports):** observed rate, O/E, and G minus N.
  - Grouped by independent storm system (valid-date runs of connected cells, as in section 84's support count).
  - With storm counts, so the effective sample size is visible.
  - By region and season.
- **Output:** one written narrower hypothesis, or a statement that the audit does not support one. Expected form, if
  supported: "at matched probability, D2b-governed cells have a lower impact rate than other Slight cells, while
  coverage is similar or less different".

## Step 2 — held-out test (sample B), rules written after step 1 and frozen before B is read
- Pre-set now:
  - B's regime definition is section 70's.
  - Groups are formed as in step 1.
  - Primary truth = FFW.
  - Storm-block bootstrap.
  - The hypothesis, effect direction and pass threshold come from step 1 and are frozen before any B outcome is read.
- If step 1 yields no hypothesis, step 2 is not run, and section 84 remains the only evidence.
- **A live D2b change (for example a Marginal ceiling or a flag in a narrower regime) needs a step 2 pass and the
  forecaster's decision.**

## Limits stated up front
- Sample A is section 83's sample. The audit will largely restate its impact gradient; its added value is the
  storm grouping, the Slight-specific comparison, and keeping coverage and impact apart.
- Sample B is cool season only, has FFW-only impacts and uses a different score. It cannot test the warm season, the
  coverage side, or the live model's calibration.
- If B is too thin in regime cells with FFW, the result is INCONCLUSIVE and section 84 remains the evidence.
