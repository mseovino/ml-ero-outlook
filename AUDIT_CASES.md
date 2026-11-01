# Live audit list

Populations and cases watched on live runs (DOCTRINE.md "Live audit"). Each case is scored on the three verification
views (primary impact, expanded +FA.W, warning-type breakdown) plus official UFVS once UFVS is final (~3-7 days).
Nothing here changes a forecast. Each case is judged on two separate questions: (1) is the rainfall-exceedance
probability credible against the official target; (2) did that event represent a meaningful flash-flood threat
(impact truth, warning-type breakdown, forecaster notes).

## Populations

| Population | Definition | Why | Review |
|---|---|---|---|
| D2b firing | Days 1-3 cells governed by D2b (low-instability ceiling at Slight) | DOCTRINE.md D2b; section 71 | 10 firing days or 2027-06-01 |
| Southwest low instability | Section 73 population: 31-42N 117-102W, CAPE < 250, peak 6-h < 0.5 x FFG6, Oct-May, Days 1-3, model before rule >= 5% | Section 73 passed, deployment deferred | >= 15 affected systems (C0 >= 25%), evaluated as frozen in section 73 follow-up |
| Limited calibration support | Cells the map flags (scripts/support72.py) | Section 72; the flag | With each case |
| Plains / upper-Midwest stratiform | C0 >= 40%, CAPE < 250, AIFS share < 0.4 or long-duration per WPC discussion, not terrain, PLAINS or MDWST, cool season | Section 78: 1 system in 16 months (PLAINS), 2 (MDWST) - unsampled | Each case; cumulative yield once >= 8 systems |

## Cases

| Run | Day (valid) | Population | Note | Verified (official / impact / expanded) |
|---|---|---|---|---|
| 2026-10-31 | D1 (10/31) | D2b | 10 cells N Arizona raised to Slight (1 lowered to .39) | pending |
| 2026-10-31 | D2 (11/01) | D2b; Southwest low instability | 172 governed cells AZ/UT/NM/NV (44 lowered to .39); SW cells up to 69% before rule | pending |
| 2026-10-31 | D3 (11/02) | D2b; limited calibration support | 79 governed cells 43-48.5N (all raised to Slight); Dakotas/MN core 59% flagged (above the sample's 54% max); stack amplification diagnosed (EXPERIMENTS.md 2026-10-31) | pending |
| 2026-10-31 | D1 (10/31) | Southwest low instability | Arizona up to 57% (CAPE 60-80, not governed by D2b) | pending |

### Pre-verification note, 2026-10-31 (written before any 11/02 verification exists)
WPC Day 3 (valid 12Z 11/02 - 12Z 11/03): Slight Florida I-95 corridor; Marginal eastern SD - MN - WI - U.P. (2-4 in comma
head, "bupkis" instability, long-duration stratiform, near-normal antecedent soil moisture); Ozarks Marginal, Slight
possible later. Ours (10/31 run Day 3): FL max 28%; Ozarks max 23% (13 cells >= 15%); SD/MN max 59% (6 cells >= 40%,
limited calibration support flag). Expectation for SD/MN: the two truths may split - official UFVS can verify through
the Stage IV > 5-yr ARI pathway (cell 24-h ARI ~2.6 in at 45.5N 96W) under slow stratiform rain, while flash-flood
warnings/reports stay sparse. Record both when final; if they split, the case illustrates the rainfall-target vs
impact gap rather than a model error by its own target.

### Addendum, 2026-10-31 (forecaster's framing; still before any 11/02 verification exists)
FFG scale (section 81 display and shadow), SD/MN box 43-49N 104-92W: live max .59, 7 cells >= 40%, 150 Slight; FFG
probability max .48, 6 >= 40%; shadow max .48, 3 >= 40%, 119 Slight. Two sub-populations, scored separately:
(W) the 79 D2b-governed cells (western side; on the FFG scale .31-.37, two held at .39 from .41 / .48) - doctrine
acting as designed, no further adjustment proposed; (E) the ungoverned eastern edge, 45.0-45.5N 96.0-96.5W: three cells
at .59 live / .48 FFG / .48 shadow (still Moderate), and .43-.49 live cells that fall to .34-.37 on the FFG scale.
The three (E) Moderate cells are contiguous - one event, not three independent tests.
Per cell when final: (1) Stage IV > FFG within 25 mi; (2) Stage IV > 5-yr ARI; (3) FFW; (4) flash-flood or flood
report (LSR), and areal Flood Warning (FA.W) as slow-rise context; (5) rapid onset vs long-duration rain (sub-daily
Stage IV); (6) the forecaster's judgment whether observed impacts supported Moderate. No warning alone is not proof of
no impact.
Reading, fixed now: verifies on FFG without meaningful impact -> supports the distinction between FFG-exceedance
probability and categorical flash-flood threat, not an FFG-probability error; fails FFG -> a local forecast or
calibration error worth its own case study; verifies with impacts -> the concern was overstated. Either way a case
study, not a training example or a trigger for a new rule (no new low-CAPE threshold, dry-soil penalty or regional
adjustment from this case).
Context added 2026-10-31 (still before verification): NWS MPX / ABR / FGF AFDs (shared by the forecaster) put the
heaviest rain over eastern SD - west-central MN (our core), 1-2 in widespread, 2-3 in in a deformation band, ABR 25-35%
chance of >= 3 in by Tue afternoon; most of it Monday daytime (inside Day 3), "no convective rates capable of flash
flooding" (MPX), river/stream monitoring for the prolonged rain (ABR). Our Day 3 inputs at the (E) cells (10/31 00Z):
AIFS 24-h total 36-40 mm, peak 6-h 20-24 mm; FFG 1/3/6-h ~39 / 46 / 55-58 mm; 5-yr 24-h ARI ~2.6 in. Expected
reading: ARI pathway likely somewhere in the band, FFG exceedance at most local (needs ~2.2 in in 6 h), flash-flood
warnings unlikely, areal / river flooding possible. Model A does not and will not use AFDs.
Outcome grid fixed 2026-10-31 (before verification; for the (E) event as a whole, truths within 25 mi): FFG yes/no x
5-yr ARI yes/no x flash-flood impact (FFW or flash-flood report) yes/no; areal Flood Warnings / river rises recorded
alongside as slow-rise context, not as support for a flash-flood Moderate. Readings: FFG yes + no flash impact -> a
calibrated FFG probability does not by itself set the category (WPC SOP reserves Moderate for high-end impacts);
ARI only + no flash impact -> union event right, formal FFG event not; FFG yes + flash impact -> Moderate signal
defensible despite non-convective rain; ARI yes + flash impact without FFG -> note FFG's local miss; neither rainfall
threshold -> event forecast wrong. One event: it illustrates, it does not demonstrate.
Rule-edge note 2026-10-31 (before verification): the (E) cells meet D2b's low-rate condition (Day 3 peak 6-h 19.5-24.0
mm < 25.4) and escape it only on GEFS CAPE max 51-68 J/kg (threshold 50); governed neighbours 29-48. The surviving
Moderate sits on the CAPE edge of the existing rule, not in a new class. Not a reason to move the threshold from one
case; any change would be a D2b amendment evaluated like section 71.
