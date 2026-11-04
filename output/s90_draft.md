# Section 90 (draft for the forecaster, not frozen): Tier A non-inferiority check - Marginal ceiling for D2b-regime cells, Plains / Midwest / Northeast, Oct 1 - Apr 30 (2026-11-04)

Candidate: D2b-regime cells in the Plains, Midwest and Northeast capped at Marginal (.14) from Oct 1 to Apr 30.
Comparator: the current Slight ceiling (.39). **A failed or inconclusive result means no Tier A category change.** A
pass is still followed by a separate forecaster approval before anything goes live. Section 84 is not altered or
consumed. Nothing has been run.

## Options for the evidence (forecaster's framing)
| Approach | Strength | Limitation | Role |
|---|---|---|---|
| Retrospective sample A reanalysis | Live-scale FFG and impact truth; available now | Same discovery sample that found the effect and selected the regional candidate | **Feasibility and power analysis only**, not confirmation |
| Prospective check beginning now | Tests the actual candidate on new live forecasts and verification | Shares the post-10/04 period with section 84: separate in hypothesis and protocol, **not independent in observations** | **Preferred adoption gate**, with the overlap disclosed and both protocols frozen |
| Prospective check after section 84 closes (~2027-08) | Cleanest separation from section 84 | Delays validation; needs another cool season | Strongest independent confirmation |

## Draft protocol for the prospective check (to be frozen before any new verification is read)
- **Population:**
  - Live 00Z first guess, Days 1-3, valid Oct 1 - Apr 30, from the freeze date onward.
  - Cells in the Plains (NGP, SGP), Midwest and Northeast.
  - D2b-regime cells: the live doctrine_gate conv mask, cells with pre-rule probability >= .15.
  - Pacific and the Southeast are excluded.
- **Products compared:**
  - Current: the live first guess with D2b at the .39 ceiling.
  - Candidate: the same, with these regime cells at min(p, .14).
  - The candidate is computed counterfactually from each night's archived pre-rule grids. No live change.
- **Outcomes, kept apart:**
  - (a) Rainfall coverage: final UFVS FFG layer; v2w reported.
  - (b) **Objective impact: NCEI Storm Events flash-flood records and LSR reports, not FFW**, once final.
  - (c) FFW issuance: secondary only. Warning behaviour could respond to the consequence note, so FFW is not
    objective impact truth here.
- **Measures:**
  - What the candidate gives up: coverage and impact events inside the current Slight area that fall outside the
    candidate's.
  - What it gains: false-alarm Slight area removed; reliability of regime cells against each truth.
  - Both are reported per region and per 7-day block.
- **Non-inferiority margins (to be set by the forecaster before freezing; these are placeholders):**
  - Loss of Slight-level impact detection in Tier A regions <= X% of Tier A impact events inside Slight+.
  - Loss of Slight-level FFG coverage detection <= Y%.
  - Brier on both truths not worse by more than Z.
  - Each margin judged on the upper 90% bound from a 7-day-block bootstrap.
- **Support (counted without outcomes where possible):** minimum regime blocks and regime-cell days per region. The
  minimum impact-event count is the only outcome-derived support check. If support is unmet by a stated end date ->
  INCONCLUSIVE.
- **Uncertainty:** 7-day-block bootstrap, 5,000 replicates, fixed seed.

## Feasibility (from sample A, discovery data, for power only)
Over 15 months, sample A held about 1,650 regime-cell rows in these three regions (NE 815, MDWST 439, PLAINS 399), with
54 impact events. A single October-April season will accrue fewer, so a prospective check is likely to need **two cool
seasons** to reach useful support. A power analysis on sample A would set the end date and the minimums before freezing.

## The consequence note and this check
The note became visible on its implementation date, to be recorded. It can influence forecaster judgment and warning
behaviour but not model output. The check therefore rests on objective impact records (Storm Events / LSR), and every
result separates forecasts issued before and after the note.
