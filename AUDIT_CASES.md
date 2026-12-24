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
| 2026-10-31 | D1 (10/31) | D2b | 10 cells N Arizona raised to Slight (1 lowered to .39) | final: governed cells coverage .60 (6 of 10), impacts .20 (2); WPC MRGL 3 / SLGT 7 on them; Slight right on impacts, coverage at Moderate level |
| 2026-10-31 | D2 (11/01) | D2b; Southwest low instability | 172 governed cells AZ/UT/NM/NV (44 lowered to .39); SW cells up to 69% before rule | final 11/01: central AZ ours D1 Moderate cov .66 / imp .91 (WPC .76 / 1.00); SW CO imp .64 (WPC .79) |
| 2026-10-31 | D3 (11/02) | D2b; limited calibration support | 79 governed cells 43-48.5N (all raised to Slight); Dakotas/MN core 59% flagged (above the sample's 54% max); stack amplification diagnosed (EXPERIMENTS.md 2026-10-31) | final 11/02: 28 cov cells (FFG 25), 0 impacts; D3 Moderate cov .57; (E) FFG yes, ARI no, no flash impact |
| 2026-10-31 | D1 (10/31) | Southwest low instability | Arizona up to 57% (CAPE 60-80, not governed by D2b) | final: 9 cells >= 40% (central AZ) coverage .22 (.89 within one cell), impacts 0; WPC SLGT on 8; Moderate too high on both |
| 2026-10-31 | D1 (10/31) | none (missed event) | Southern MS / SE LA (Poplarville): every cell 3.6-4.9%, below Marginal; WPC Marginal; flash flood emergency (see below) | final: 4 cov / 4 imp cells, 1 FFE; ours D1 max .049, WPC Marginal |
| 2026-10-31 | D1 (10/31) | none (missed event) | Central LA (Turkey Creek - Glenmora): cells 0.7-1.6%; WPC none at 08Z, Marginal ~30 mi east at 16Z; ~15 in in 6 h (see below) | final: 5 cov / 4 imp cells; ours <= .06 D1-3, WPC none D1; missed by both |
| 2026-11-01 | D2 (11/02) | none (Moderate vs WPC Marginal) | Eastern KS / western MO (Kansas City): 5 Moderate cells .42-.55; FFG scale .34-.41 (shadow keeps 1); WPC Marginal (see below) | final: 5 cov cells (FFG), 0 impacts; ours D1 Moderate 16 cells cov .19; busted on both |
| 2026-11-01 | D3 (11/03) | none (placement) | WPC Slight western KY / middle TN where ours is Marginal (max 14%); our Slight 100-150 mi SW in the Mid-South (max 22%) | final: neither verified (KY/TN no obs; Mid-South 2 ARI cells, no impacts) |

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

### Southern Mississippi flash flood emergency, valid 12Z 10/31 - 12Z 11/01 (recorded 2026-11-01, before final verification)
Event (forecaster's report from MRMS, to be confirmed by Stage IV / UFVS / FFW / LSR): near-stationary marginal
supercells just west of Poplarville, MS (Pearl River County / Washington Parish), evening 10/31 - ~05Z; peaks ~15 in in
3 h and 19-20 in in 6 h; flash flood emergency. WPC MPD (shared by the forecaster; NWS text, not redistributed here):
PW 1.5-1.9 in, ~1000 J/kg MLCAPE, weak flow with veering, 2-3 in/hr rates in spots, FFG well above 3 in/hr, so flash
flooding expected only from cells persisting over an hour or in urban/sensitive spots.
Ours, box 30.5-31.5N 90.5-89.0W (first guess range; categories; WPC max category):
| Run | Lead | First guess | Ours | WPC |
|---|---|---|---|---|
| 10/27 | D5 | 16-25% | Slight | Marginal (08Z, 20Z) |
| 10/28 | D4 | 14-22% | Marginal-Slight | Marginal (08Z, 20Z) |
| 10/29 | D3 | 4-6% | none-Marginal | none (08Z), Marginal (20Z) |
| 10/30 | D2 | 4-8% | none-Marginal | Marginal (08Z, 20Z) |
| 10/31 | D1 | 3.6-4.9% | none (most cells 4.8-4.9%) | Marginal (08Z, 16Z) |
The Days 4-5 Slight comes from the extended-range model (closer to climatology), not from event-specific skill.
Inputs, 10/31 00Z Day 1: GEFS mean PW 1.70-1.82 in (matches the MPD); GEFS day-max CAPE 200-620 J/kg (above the D2b
line, not governed); HRRR neighbourhood peak 1-h 24-54 mm (to ~2.1 in/hr, the only rate signal); 24-h QPF 0.1-0.6 in
in AIFS / AIGEFS / GEFS / HRRR; 6-h FFG >= 5 in (top of the map scale).
Reading (forecaster, 2026-11-01): nobody expected this; a high-resolution model could show the rates, but no guidance
was going to show 15-20 in, wherever it put the storms. It is a likelihood miss below the scale of the inputs
(persistence of a near-stationary storm), not a calibration or category-rule error. Still, a Marginal was arguable and
WPC issued one; ours sat just under the 5% threshold. Not a trigger for a rule or threshold change. Consequence axis:
an extreme overshoot (~4x the 6-h FFG) over a tiny footprint - the test case for Stage A's cell-max vs upper-percentile
coverage control (EXPERIMENTS.md, consequence axis). Section 81: missed by both live and shadow (no category); WPC had
Marginal. Score with the 11/02 SD/MN case when UFVS is final: Stage IV > FFG / > 5-yr ARI within 25 mi,
FFW / FFW emergency, LSRs, sub-daily Stage IV peak vs MRMS.
Footprint note (forecaster, 2026-11-01): essentially one county, with catastrophic impacts. On the 0.5 deg grid that is
1-2 cells: in cell- or area-weighted scores (Brier, O/E, area retention) the event barely registers, while it dominates
any consequence measure. Keep both readings when scoring; it is the reason Stage A uses the storm, not the cell, as
its unit.

#### Second location, same valid day: central Louisiana (recorded 2026-11-01 ~10:30Z, before final verification)
Event (forecaster's report from MRMS, to be confirmed as above): ~15 in in 6 h just west of Turkey Creek, between there
and Glenmora (Evangeline / Rapides Parishes, ~30.9N 92.5W), overnight into the morning of 11/01, before 12Z. WPC MPD
valid 0646Z - 12Z 11/01 (shared by the forecaster; NWS text, not redistributed here): scattered convection overnight
under a mid-level shortwave from the ArkLaTex, 1000+ J/kg MLCAPE; right-moving cells near stationary (< 10 kt) with
rates above 3 in/hr; conditional but potentially significant; any cell stalling over an hour a significant flash-flood
risk.
Ours, the four grid points around the event (30.5-31.0N, 92.5-92.0W; the event sits between them), plus WPC:
| Run | Lead | First guess | Ours | WPC |
|---|---|---|---|---|
| 10/27 | D5 | 9-10% | Marginal | Marginal (08Z) |
| 10/28 | D4 | 7-9% | Marginal | Marginal (08Z, 20Z) |
| 10/29 | D3 | 4-6% | none (one point Marginal) | none (08Z), Marginal (20Z) |
| 10/30 | D2 | 1-3.5% | none | Marginal (08Z, 20Z) |
| 10/31 | D1 | 0.7-4.6% (event-side points 0.8-1.6%) | none; FFG probability 0-3% | none (08Z); Marginal at 92.0W only (16Z) |
Inputs, 10/31 00Z Day 1, at those points: GEFS mean PW 1.71-1.76 in; GEFS day-max CAPE 440-680 J/kg (MPD 1000+;
above the D2b line, not governed); 24-h QPF AIFS 0.48-0.54 in, AIGEFS 0.36-0.38, GEFS 0.22-0.34, HRRR 0.02-0.32;
AIFS ENS P(>= 1 in) 4-11%; peak 6-h AI rain / 6-h FFG 0.04-0.05; 6-h FFG >= 5 in. (HRRR sub-daily peak not extracted.)
Valid 11/01 (in case rain continued past 12Z): ours 0-0.7% at every lead; WPC 08Z Marginal (the Gulf Coast expansion
in the 08:59Z reissue).
Reading (2026-11-01, before verification; Claude's, not yet the forecaster's): same regime and night as Poplarville -
one plume, two stalled-storm events about 175 mi apart - so one case with two locations, not two independent tests.
Here we were further below Marginal (~1% vs ~4%) while WPC held Marginal at Days 2-3 and added it nearby at 16Z Day 1.
Common shape in both: Marginal at Days 4-5 from the extended-range model, then a collapse toward 0-5% by Days 1-2
as the event-specific inputs show modest QPF and no rate signal at the 0.5 deg / ensemble-mean scale. A likelihood
question, separate from Stage A: once final, check which inputs drove the D4 -> D1 drop and whether the same collapse
appears in past Gulf Coast cool-season events (hypothesis only; no rule or threshold change from this night).

### Day 2 Kansas City Moderate and Day 3 placement, 11/01 00Z run (recorded 2026-11-01 ~19:30Z, before any verification)
WPC (the forecaster's description of the 1731Z Days 2-3 issuance, an internal graphic, not reproduced; not yet on IEM
at recording - grid comparison when posted): Day 2 (valid 12Z 11/02 - 12Z 11/03) Marginal from the Dakotas / MN down
through IA / MO / OK to north TX, Slight only along the Florida east coast; Day 3 (valid 12Z 11/03 - 12Z 11/04)
Marginal from the upper TX coast through LA / MS / AR to IL / IN, with a Slight (15%) over western KY / middle TN.
WPC 08Z on IEM: Day 2 622 Marginal / 14 Slight cells, Day 3 368 Marginal, no Slight.
Ours, 11/01 00Z run: Day 2 CONUS 266 Marginal / 377 Slight / 13 Moderate. Moderate cells: SD/MN edge 46.0-46.5N
96.0-96.5W (.41-.42; part of the 10/31 SD/MN case, scored there); Kansas City 37.5-39.0N 95.5-94.5W (.42 x4, .55 at
39.0N 94.5W); SE Florida 26.0-27.0N (.42-.69). Kansas City on the FFG scale .34 x4 and .41 -> the shadow keeps one
Moderate cell (39.0N 94.5W). Day 3 CONUS 337 Marginal / 78 Slight; western KY / TN box (35.5-37.5N 89-86.5W) max .14
(36.5N 89.0W), 14 Marginal / 16 none; our Slight in the Mid-South (LA / MS / AR, max .22 at 34.0N 90.5W, 42 cells).
WPC's issuance is ~17 h newer than our 00Z run; the 11/02 run's Day 2 is the like-for-like check on the Day 3 placement.
Score when final: Kansas City Moderate per cell as the SD/MN (E) outcome grid (FFG / 5-yr ARI / flash-flood impact
within 25 mi), live vs shadow vs WPC Marginal; Day 3 - which Slight (WPC KY/TN or ours Mid-South) verified on FFG /
ARI / FFW+LSR. Contiguous areas: each is one event, illustrative only. No rule change from either.
Addendum 2026-11-02 ~01Z (before verification): WPC 20Z Day 2 (valid 12Z 11/02 - 12Z 11/03), forecaster-shared ERD,
paraphrased: still Marginal; trimmed east (WI and the IA/MO Mississippi Valley; HREF/REFS show little chance of
> 1 in/hr); Dakotas / northern MN remain a focus near the trowal; best > 1 in/hr chance in the KS/MO/OK/TX warm sector
late Monday, CAM neighbourhood probabilities 40-70% for > 2 in over SE KS / E OK / N TX, modest > 3 in over NE OK / far
SE KS; a small upgrade possible there pending CAM trends (dry soils, urban concern). WPC grid cells MRGL 08Z -> 20Z:
WI/IA/MO valley 51 -> 14; Kansas City / SE KS-NE OK / E OK-N TX all MRGL, no Slight.
Ours, Days 2-3 afternoon update (section 86 T1, display only, first cloud run 11/01): Moderate cells by box, 00Z ->
update: Kansas City 38.5-40N 96-94W 3 -> 7; SE KS / NE OK 36-38N 97-94.5W 2 -> 16 (max .42 -> .52); E OK / N TX
33-36N 0 -> 2; Dakotas / N MN 3 -> 4; WI/IA/MO valley max .15 both. The update moved the core south into WPC's
possible-upgrade zone (Moderate 36.0-39.0N 94.5-96.5W, max .52 at 38.5N 95.5W). Score with the Kansas City case: per
box, 00Z vs update vs WPC 20Z Marginal (FFG / 5-yr ARI / flash-flood impact within 25 mi).

### SE Florida coast, valid 2026-11-01 and 2026-11-02 (forecaster note 2026-11-02: WPC at 25% for coastal SE FL)
Our first guess over coastal SE FL (25.0-27.3N, 79.9-80.9W, 8 land cells), max probability by lead:
- valid 11/01: Day 5 (10/28) .18 -> Day 4 (10/29) .48 -> Day 3 .49 -> Day 2 .67 -> Day 1 .67. WPC: Marginal at Days 4-3
  (08Z), Slight from the Day 3 20Z issuance on.
- valid 11/02: Day 5 .15 -> Day 4 .17 -> Day 3 (10/31) .28 -> Day 2 (11/01) .69 (HIGH-gate held at .69). WPC Slight
  from Day 3 08Z on.
We reached Slight-or-higher from Day 4 (valid 11/01), ahead of WPC, but at Moderate on Days 1-2 where WPC held Slight
(forecaster quotes 25%). Score both valid days per lead on the three truths once final UFVS is in: early detection
(Day 4-5 lead) and the Moderate-vs-Slight level separately (likelihood vs consequence).

#### Addendum 2026-11-02 08Z: valid 11/02 at Day 1 (KC / Dakotas / SE FL)
WPC 08Z Day 1 (paraphrased from the forecaster's internal graphic, not reproduced): Slight over SE KS / SW MO / NE OK
and the SE FL coast; Marginal corridor from the eastern Dakotas / MN through MO / AR into N TX. Ours, valid 11/02
(cells: Slight+ / Moderate, max):
| Box | 00Z 11/01 Day 2 | 17Z update Day 2 (display only) | 00Z 11/02 Day 1 | FFG-scale Day 1 |
|---|---|---|---|---|
| Dakotas / N MN | 135 / 3, .42 | 127 / 4, .44 | 59 / 0, .34 | 24 >= 15%, .25 |
| Kansas City | 27 / 3, .55 | 26 / 7, .52 | 24 / 16, .69 | 23 / 10, .62 |
| SE KS / NE OK / SW MO | 44 / 3, .42 | 44 / 20, .52 | 49 / 23, .67 | 43 / 12, .54 |
| E OK / N TX / AR | 53 / 0, .33 | 39 / 2, .41 | 52 / 5, .50 | 32 / 0, .39 |
| SE FL coast | 8 / 5, .69 | 8 / 3, .52 | 8 / 5, .69 | 8 / 5, .69 |
Dakotas came down sharply at Day 1 (toward WPC Marginal); the KC / SE KS core went up to Moderate (39 cells, .67-.69)
where WPC has Slight. The afternoon update had already moved the core south into SE KS (Moderate 3 -> 20) but did not
anticipate the Dakotas drop. Score per box: 00Z Day 2, 17Z update, 00Z Day 1, FFG-scale, WPC 08Z / 20Z.
WPC 08Z Day 1 ERD (paraphrased): Slight for the Florida east coast (Space Coast to SE FL; persistent easterly flow,
HREF/REFS localized > 3 in likely) and for E KS / W MO / E OK (strong SW low-level jet ahead of a Plains shortwave,
PW ~1.75 in, more than one round plus possible training; HREF/REFS high neighborhood probabilities of > 3 in and
20-30+% of exceeding 3-h FFG 00-06Z). Marginal maintained for the northern Plains / upper Midwest: widespread 1-2 in,
but limited instability expected to keep rates in check. Ours at Day 1: Dakotas / N MN 59 Slight+ cells, 29 of them
D2b-governed (low instability, limited to Slight; none was headed for Moderate) - the same reasoning as WPC's Marginal,
but our doctrine stops at Slight, not Marginal. KC / SE KS / NE OK: 73 Slight+ cells, none D2b-governed; same area as
WPC's Slight, but we carry Moderate. SE FL: 19 Slight+ cells, same area, Moderate in 5.
Forecaster's judgment at forecast time (2026-11-02, before any verification; a forecast, not truth): KS / KC deserved a
Slight earlier than WPC added it (likely placement disagreement); a high-end Slight (~25%) is justified; our 55-69% and
Moderate are too high. Score three probability levels for the E KS / W MO / E OK box on the three truths: WPC 08Z
(15% band), forecaster ~25%, ours (.55 at Day 2, .67-.69 at Day 1); and reliability of our .55+ cells in this event.
Forecaster, refined (same day, before verification): Moderate could verify on *coverage* (likelihood; maybe ~55%), but
impacts are not expected to reach Moderate level (consequence). Score the two separately: exceedance coverage in the
box on v2w / official truth vs our .55-.69, and impact severity (FFW / report counts, any significant-impact reports)
vs a Moderate-impact benchmark.
WFO Tulsa AFD 11/02 (paraphrased; context only, never a model input): main line develops just west late afternoon and
sweeps east overnight, mainly damaging wind / leading-edge tornado threat; PW near seasonal maxima supports efficient
rain, but fast storm motion is expected to offset it; localized flooding most likely where NE Oklahoma gets multiple
rounds Monday afternoon-night. Bearing on the case: the live stack has no storm-motion term (section 34 Northeast
storm-motion inputs not adopted) and training / repeat rounds is a doctrine item still to develop - if coverage
verifies but impacts stay localized, note whether the motion/training distinction explains the gap.

### East-central FL coast (Palm Bay / Space Coast) flash flood emergency, 2026-11-02 (recorded ~17Z, before any verification)
Forecaster report (truth not yet in): WPC Day 1 raised to Moderate for coastal FL, and a flash flood emergency issued
near Palm Bay for 20-25 in of rain. About 9 in fell before 12Z 11/02 and the rest after, with heavy rain still going
at 12Z, so the event spans two Day 1 periods. Ours at the Palm Bay cell (28.0N 80.5W) and the coastal FL box max
(26.5-29.5N, 81.5-79.8W); none of these cells was D2b-governed:
| Valid period | Run | Palm Bay cell | Box max |
|---|---|---|---|
| 12Z 11/01 - 12Z 11/02 (~9 in) | 00Z 11/01 Day 1 | .57 Moderate | .57 (3 Moderate cells) |
| 12Z 11/02 - 12Z 11/03 (most of it) | 00Z 10/31 Day 3 | .19 Slight | .25 (27.0N 80.0W) |
| | 17Z 10/31 update Day 3 | .25 Slight | .40 |
| | 00Z 11/01 Day 2 | .33 Slight | .67 Moderate (2 cells, 27.0N 80.0W) |
| | 00Z 11/02 Day 1 | .38 Slight | .38 (Moderate dropped) |
Reading before verification: the first period had Moderate on the right cell; for the main period we held Palm Bay
at Slight at every lead and the Day 2 Moderate sat about 1 degree south, then dropped at Day 1, while WPC went up to
Moderate. 20-25 in and an emergency are magnitude / consequence, which no part of our stack (an exceedance
probability) represents. Score both periods per lead once Stage IV and final UFVS are in: exceedance coverage
(likelihood), placement of the Day 2 Moderate vs the Palm Bay maximum, and impact severity (FFE, report counts)
separately. Contrast with KS / KC the same day: there WPC was below us; here WPC finished above us.
Earlier leads for the first period (valid 12Z 11/01 - 12Z 11/02, ~9 in), Palm Bay cell / box max: Day 5 (00Z 10/28)
.15 Marginal / .18; Day 4 (10/29) .38 Slight / .48 with 2 Moderate cells; Day 3 (10/30) .39 Slight / .39; Day 2
(10/31) .53 Moderate / .60, 4 Moderate cells; Day 1 (11/01) .57 Moderate. Forecaster's view (2026-11-02): on that
period we were ahead of and above WPC - a win on likelihood for one day, with magnitude / impacts outside the stack.
WPC 01Z Day 1 update, valid 12Z 11/02 - 12Z 11/03 (paraphrased from the ERD the forecaster shared; not reproduced):
the Plains Slight was removed. Localized flash flooding still possible overnight from TX into IA; the early-evening
risk focused on a low-level convergence axis from western KS into southern NE as instability eroded; later the
strongest storms from TX into MO, with some early training but a mainly progressive line, keeping the threat
isolated and largely rate-driven / urban. Bearing on the case: by 01Z WPC was at Marginal where our 00Z 11/02 Day 1
carried Moderate (.55-.69) over KC / SE KS and the forecaster judged ~25%. The removal reason (progressive line,
limited training) matches the Tulsa AFD's fast-motion argument and the missing storm-motion / training term in our
stack. Score the box against all four levels (our Moderate, WPC 08Z Slight, WPC 01Z Marginal, forecaster ~25%) on
final UFVS: coverage (likelihood) and impacts (consequence) separately.
Spotter flash-flood report shared by the forecaster (not an LSR / NCEI record yet; reporter not recorded): ~02:21Z
11/03 (8:21 PM CST 11/02), Belle Plaine KS (Sumner Co., ~37.4N 97.3W), 4-5 in of water over the curb - nuisance /
urban street flooding, consistent with WPC 01Z's "isolated, rate-driven urban" wording. Ours at that cell: 00Z 11/01
Day 2 .20 Slight; 00Z 11/02 Day 1 .27 Slight (max .40 within ~55 km); FFG-scale Day 1 .14 (max .22). It sits on the
western edge, outside our KC / SE KS Moderate core. One report: a coverage data point when UFVS is final, not
evidence for either level by itself.
Forecaster's impression while the event was still ongoing (night of 11/02-11/03, before any verification): weaker
than expected overall. An observation of impacts in progress, not truth; score coverage (Stage IV / UFVS) and
impacts (LSR / FFW / NCEI) separately once final.
In-event (night 11/02-11/03, forecaster reading preliminary Stage IV; not truth): max ~2.7 in just west of Watertown
SD; Plains rates ~1-1.5 in/hr on a fast-moving line. Against the 00Z 11/02 FFG (HRAP-matched, median / min within
40 km): Watertown 1-h 1.50 / 1.34, 3-h 1.77 / 1.65, 6-h 2.17 / 2.01 in (ours Day 1 .17 Slight, D2b region; FFG-scale
.04) - 2.7 in could exceed the 6-h FFG locally only if it fell within ~6 h. KC 1-h 1.81 / 1.57, 3-h 2.32 / 2.05;
SE KS 1-h 1.89 / 1.57, 3-h 2.32 / 2.01; Wichita 1-h 2.05 / 1.65; NE OK 1-h 2.13 / 1.34 in - 1-1.5 in/hr on a
progressive line sits below the 1-h FFG almost everywhere and needs to linger to reach the 3-h FFG; ours Day 1 there
.50-.69 Moderate (FFG-scale .34-.47).

### Provisional UFVS check, valid 10/31 (California / Nevada) and valid 11/01 (recorded 2026-11-03; provisional, not final truth)
Source: the public map's provisional UFVS layers (posted 11/02 21:01-21:04Z), 0.5-degree cells, 00Z Day 1 first guess.
**Valid 12Z 10/31 - 12Z 11/01, CA / NV (west of 114W):** ours carried a Moderate in the Sierra foothills (6 cells near
37.2N 119.6W, max .50; Pacific cells exempt from the doctrine gate) inside a 16-cell Slight; WPC had Marginal only
(08Z / 16Z / 01Z). Provisional obs: 25 cells in the box; 1 inside our Moderate, 4 within one cell of it, 4 inside its
Slight. Southern NV (36.8N 114.8W): our 6-cell Slight (max .36) caught 6 obs cells (10 within one cell); WPC
Marginal. LA basin (33.8N 117.9W): our 5-cell Slight, no obs (false alarm). Misses: central NV 9 cells (ours .05).
Earlier leads over the Sierra area: Day 2 .47, Day 3 .39, Day 4 .15.
**Valid 12Z 11/01 - 12Z 11/02, CONUS:** 193 obs cells. Ours 00Z Day 1: 130 inside Slight+ (area 277 cells), 71 inside
Moderate (area 117). WPC 08Z: 126 inside Slight+ (288), 44 inside Moderate (77); WPC 01Z: 133 / 36 (296 / 69).
Main clusters: SW CO 61 cells (ours max .69 / mean .35; WPC Moderate), central AZ 53 (ours .69 / .54; WPC
Moderate), Florida east coast 27 (ours .67 / .27; WPC Slight - the Palm Bay first period), N MS / AL / TN 9 (ours .03;
WPC Marginal - a miss), SD 7 (ours .11; WPC Marginal). Score on final UFVS per lead, coverage and impacts separately.
**California Moderate, valid 10/31 - forecaster's notes at forecast time (from the session record, 10/31 01:49-07:43Z):**
asked whether the Day 2 25% / Moderate in California was mostly snow (the run's precipitation type said rain in the
~600-m foothill Moderate cells; only the high Sierra was partly snow); noted Fresno guidance split - 00Z RRFS 0.17 in,
HRRR 0.12, HREF / REFS 0.2 vs IFS / AIFS 0.67 (the Day 2 model sees no CAM input); then the forecaster judged California still too
high: a Slight defensible next to the Marginal being added, 25% / Moderate probably not, ranking the Day 1 CA Moderate second among
that run's problems. Diagnosis then: cells west of 117W are exempt from the doctrine gate; 6-h QPF ~0.4-0.5 in vs
6-h FFG ~2.1-2.3 in; the California prior was historically calibrated on v2w (impact rate .29 at >= .40 in the Sierra
band). **Impact check (2026-11-03):** the local impact-truth cache for valid 10/31 (IEM storm-based FFWs in the 12Z-12Z
window, plus UFVS report layers where posted; data/processed/ffw_live/20261031.npz) has 0 cells in the Sierra / San
Joaquin box and only 4 west of 114W, all at Las Vegas (36-36.5N, 115-115.5W) - inside our southern-NV Slight. So the
Sierra Moderate has provisional UFVS coverage (1 cell inside, 4 within one cell) but no warnings or reports:
consequence did not support a Moderate, as the forecaster judged. Recheck on final UFVS report layers.

### Provisional UFVS, valid 12Z 11/02 - 12Z 11/03 (recorded 2026-11-03 22:50Z; provisional, not final truth)
Source: public map, "UFVS provisional (posted Nov 03 21:09Z) [from WPC's later-lead copies: vday4, vday5]" - the
vday1 copy was missing and was recovered from later-lead copies. 93 observed 0.5-degree cells CONUS.
| Forecast | obs in SLGT+ (SLGT+ area) | obs in MDT (MDT area) | obs outside MRGL+ |
|---|---|---|---|
| ours 00Z 11/02 Day 1 | 35 (255) | 9 (45) | 27 |
| ours 00Z 11/01 Day 2 | 49 (395) | 8 (13) | 32 |
| ours 17Z 11/01 update Day 2 | 43 (338) | 7 (30) | 36 |
| ours 00Z 10/31 Day 3 | 42 (348) | 4 (7) | 28 |
| FFG-scale Day 1 (shadow) | 26 (156) | 8 (25) | 34 |
| WPC 08Z / 16Z / 01Z | 12 (36) / 20 (72) / 16 (22) | 0 / 3 (3) / 0 | 48 / 37 / 54 |
- **KC / SE KS / NE OK / W MO:** 10 obs cells. Ours Day 1: Moderate 37 cells holding 5 obs, Slight+ 108 holding 9.
  WPC: 08Z Slight+ 23 holding 3, 16Z 48 holding 4, 01Z none. Coverage was low for our Moderate (5 / 37) - a
  likelihood overforecast as well as the consequence one the forecaster expected; WPC's Marginal at 01Z missed 1
  cluster near 38.2N 95.2W (4 cells, ours .67).
- **Dakotas / MN (the D2b case):** 27 obs cells (24 near 44.7N 98.4W, Watertown area). Ours Day 1 Slight+ 63 cells,
  all D2b-limited, holding 12; WPC Marginal throughout (0 in Slight+). On coverage the governed Slight beat Marginal.
- **Florida east coast (Palm Bay second period):** 16 obs cells; ours Slight+ 18 holding 13, Moderate 3 holding 3;
  WPC 16Z Moderate 3 cells, Slight+ 14 of 18 obs-holding. Both caught it.
- **Unforecast by all:** AZ / NM clusters (8 cells near 36.8N 107.6W, 7 near 32.8N 110.3W; ours <= 3%).
Impacts (FFW / report layers) not separated here; score coverage and impacts per lead on final UFVS.
Forecaster's reading of the 11/02 provisional (2026-11-03): the KC / SE KS Moderate busted on coverage as well as on
impacts; a KC / SE KS Slight was still a fair call even though it did not verify as one; the Dakotas / MN should not
have been above Marginal (a forecaster judgment against the doctrine's Slight ceiling - one case, no threshold
change). AZ / NM clusters: nothing on MRMS per the forecaster. Local hourly Stage IV for 13Z-20Z 11/02 only (later
hours not downloaded): NW NM / SW CO box max 0.22 in, but its 6-h FFG drops to 0.24 in (near-zero guidance pixels) -
a candidate ST4 > FFG artifact against very low FFG; SE AZ box max 0.28 in vs 6-h FFG >= 1.50 in (no exceedance in
those hours). Check which UFVS layer produced these cells when the final posts (the provisional came from WPC's
vday4 / vday5 copies).

### Tennessee Valley Moderate vs WPC Marginal, valid 12Z 11/04 - 12Z 11/05 (recorded 2026-11-04 ~17Z; at forecast time, no verification)
Raised by the forecaster as the same pattern as the KC / SE KS case: ours Moderate, WPC Marginal, a progressive
system. WPC 08Z / 16Z Marginal for the Ohio / Tennessee Valleys and southern Appalachians (and SE Florida). Their
reasoning, paraphrased from the ERD the forecaster shared (not reproduced): slow-moving front with pre-frontal
PW ~1.75 in; 1-1.5 in/hr rates possible; very dry antecedent soils after a mostly rainless second half of October;
instability mostly under 1,000 J/kg, which limits rates; somewhat higher risk in southern Appalachian upslope terrain.
Ours, 00Z 11/04 Day 1 (from the public map JSON): 3 Moderate cells, all at 86.5W, 35.5-36.5N (Nashville area),
.40 / .48 / .40 (36.0N is the .48 cell), inside a 51-cell Slight (34.5-48.5N, 93.0-83.5W). Doctrine D2b did not act
on them: GEFS max CAPE was 240-440 J/kg, above the gate's < 50 J/kg condition (D2b governed 9 other cells, lowering
none). At the Moderate cells:
| Guidance | Value |
|---|---|
| HRRR 24-h QPF | 1.20-1.36 in |
| GEFS mean 24-h QPF | 0.82-1.60 in |
| AIFS / AIGEFS 24-h | 0.92-1.06 / 0.66-0.76 in |
| 6-h FFG | 3.2-3.3 in |
| Peak 6-h AI rain / 6-h FFG | 0.24-0.29 |
| REFS max P(rain > FFG) / P(> 5-yr ARI) | .05-.11 / .06-.08 |
| AIFS ENS P(24-h >= 1 in) | .26-.29 |
| FFG-scale probability (shadow, display) | .31-.39 Slight |
| Impact layer (display) | .16-.23 |
| 30-day Stage IV / normal (to 12Z 11/03) | 0.6-0.9 (46-68 mm) |
Every rainfall-against-FFG signal sits at Marginal to low Slight. The Moderate comes from the v2.0 likelihood model
itself, not from the QPF. The previous day repeated it one degree west: 00Z 11/03 Day 1 had a Moderate cell at 35.5N 87.5W
(.45) and 13 cells .30-.45 across middle TN / north MS / north AL. The provisional obs on the map for that day
(MRMS stand-in) had none in TN: the 27 obs cells were in AR, KS / MO / NE and SE FL. Also, valid 11/01 had 9
unforecast obs cells in N MS / AL / TN (ours .03). The region is not one where we are uniformly high. Common to this case and KC / SE KS:
progressive forcing, QPF well under FFG, and no storm-motion / training or antecedent-soil term in the stack. One more
case, not a basis for a threshold change. Score on final UFVS, coverage and impacts separately, with 11/03 and 11/04
together as a pair.
**Forecaster reasoning at the time, KC / SE KS (11/02) and TN (11/03, 11/04)** (pulled 2026-11-05 from the IEM AFOS
archive: WPC ERDs, MPDs, AFDs from OHX / HUN / MEG / PAH / EAX / TOP / ICT / TSA; paraphrased, not reproduced, not a model input):
- **MPDs:** none covered KC / SE KS on 11/02 or middle TN on 11/03 - 11/04. On 11/03, MPD 1552 (15-20Z, NE TX to W AR)
  and 1553 (22-04Z, E AR / N LA / NW MS / W TN) cited back-building and training, PW 1.8-2.1 in, MLCAPE 500-1,500, and
  CAM 2-3 in maxima mostly within ~2 h.
- **KC / SE KS, 11/02:**
  - EAX and TOP: storm motions of 40-60 kt on a progressive system limit training and the flash-flood concern, even
    with PW near the daily record.
  - WPC 08Z / 16Z: Slight, on HREF / REFS neighborhood P(> 3-h FFG) of 20-30%.
  - WPC 01Z: removed the Slight (progressive line).
- **TN, 11/03 (WPC Slight, not Marginal):**
  - WPC 16Z: storm forward motion may limit the threat; Slight kept because REFS / HREF showed widespread 1-2 in.
  - WPC 01Z: the line was progressive and observed rates were below the HRRR. WPC judged the HRRR overdone and the
    threat mainly localized urban, considered dropping to Marginal, and kept a lower-end Slight for possible
    overnight training.
  - OHX: low (10-20%) flash-flood risk; the concern was training along the boundary; hi-res P(> 2 in) 60-80% west
    of I-65.
  - PAH: progressive enough, with dry antecedent soils, to prevent a significant flood risk.
  - HUN: Slight; locally up to 4 in possible.
- **TN, 11/04:**
  - WPC Marginal throughout: dry antecedent soils after a mostly rainless second half of October; instability
    mostly < 1,000 J/kg limits rates; the terrain of the southern Appalachians called out as somewhat higher risk.
  - OHX: flooding risk low; brief rates of 0.5 in+; "wet ground" after the overnight rain could allow localized
    flooding.
  - WPC 01Z: Marginal kept from north GA into the southern Appalachians on a convective uptick with brief
    training.

The reasons the forecasters gave cluster on four things:
- (1) storm motion / training (progressive systems, limited training);
- (2) antecedent soil;
- (3) instability capping rates;
- (4) real-time evidence that the CAMs were too wet.

Our stack has (3) only through D2b's CAPE < 50, has no (1) or (2), and cannot use (4) at 00Z. These are hypotheses
from the text, not a diagnosis.
**North GA flash flood, valid 11/04 (forecaster, ~02:30Z 11/05, ongoing):** just west of Blue Ridge GA. MRMS ~3-3.5
in/hr and 5.5 in in 3 h. A considerable-tag FFW (FFC) covered NW Fannin / N-central Gilmer until 05:30Z: 3-4 in had
fallen, with 1.5-2.5 in/hr expected. Ours at 35.0N 84.5W: Day 1 .14 Marginal (.21 Slight within one cell), Day 2 .14,
Day 3 .14. WPC Marginal at every cycle, with terrain called out at 08Z. Guidance at the cell:
- HRRR 0.98 in, AIFS 0.86 in, GEFS 0.52 in against a 6-h FFG of 4.4 in (ratio 0.10);
- REFS P(> FFG) .00, FFG-scale .10, CAPE 84 J/kg.

No guidance input showed this. It was a localized terrain-locked training event inside a Marginal, as both
products had it.
**Update, ~04Z 11/05 (forecaster shared the FFC warning extension; paraphrased):** at 03:47Z 11/05, FFC upgraded the
warning to a **Flash Flood Emergency** for southern Fannin and northern Gilmer counties (Blue Ridge, Higdon, Colwell),
extended to 06:30Z. Details:
- source: law enforcement, reporting mudslides and a water rescue;
- rain: 5-6 in had fallen, with 1-3 in more possible;
- damage-threat tag: catastrophic.
Forecast state is unchanged from the entry above. Ours: Day 1 .14 Marginal at the cell (.21 Slight one cell away),
Day 2 .14, Day 3 .14. WPC: Marginal at every cycle, terrain risk called out. No input showed a signal: 24-h QPF
0.5-1.0 in against a 6-h FFG of 4.4 in, and REFS P(> FFG) .00.
Reading: an extreme-magnitude, terrain-anchored training event inside a Marginal. On likelihood, both products put
it at Marginal, consistent with the guidance. The magnitude and consequence (emergency, rescues, mudslides) are
outside what an exceedance probability represents, as with Palm Bay. A clear contrast with the TN Moderate one to two
degrees west on the same day, which looks to have verified poorly. Score both on final UFVS together. Record the
emergency as a high-end impact case for the consequence axis (section 88 was closed on Stage A; this is a case, not
a reopening).
**Correction and update, TN valid 11/04 (~04Z 11/05).** The north GA entry above said the TN Moderate "looks to have
verified poorly". That was premature. Current state:
- **Placement (forecaster's view):** the Day 1 Moderate lined up well with the heaviest rain in central TN.
- **Warnings (IEM storm-based warnings, 12Z 11/04 - 12Z 11/05):** no FFW or flood advisory from OHX, HUN, MEG, PAH,
  LMK, JKL or MRX. The only FF warnings in the East were FFC's (Blue Ridge) and one in Puerto Rico.
- **Reports (IEM LSRs, same offices and window):** 3 reports, all wind (HUN, MRX), none flood or rain.
Reading so far: right place, no impacts. Exceedance coverage (Stage IV against the ~3.3 in 6-h FFG and ARI) is
unknown until final UFVS. Score it with likelihood and consequence kept separate. This is consistent with section 93's
dry-soil reading (fewer impacts per heavy-rain placement).

## Southern New England Day 2 Moderate (55-69%), run 11/05 00Z, valid 12Z 11/06 - 12Z 11/07
**Forecaster's concern (11/05, paraphrased):** a 55% core over that large an area looks too high. WPC had just added
a Slight. Models show several inches with some CAPE, and the limited calibration support flag covers part of the area.
It has barely rained there in about three weeks. Above Slight is possible, but not a 55% area that big. RRFS showed
6-7 in totals with 1-1.5 in/h rates. That is one model, but with training it could cause problems; most likely
localized. Framed as coverage vs impacts.
**Ours (first guess Day 2):** 57 cells >= 15%, 15 cells >= 40% (40.0-42.5N, 74.0-70.5W: Long Island, CT, RI, SE MA),
7 cells >= 55%, max .69. All NE group. The D2b ceiling limited 20 low-instability cells (2 lowered to .39). No HIGH.
Layer medians in the >= 40% area:

| Layer | Median (max) |
|---|---|
| v1.0 base | .31 (.34) |
| v1.2 | .54 (.65) |
| v2.0 raw | .60 (.77) |
| First guess | .55-.69 core (low-rate map max .77 -> .73) |
| Impact layer | .31 (.47) |

**Inputs in the area:**
- AIFS 24-h total 43.7 mm median (56 max), 6-h peak 16.5 mm (21.8).
- FFG 6 / 3 / 1-h 83 / 68 / 55 mm median: high, consistent with the dry spell.
- AI 6-h peak / FFG ratio .20-.26.
- CPC soil moisture (11/03, the section 97 input) 52nd-67th percentile, near normal. The CPC bucket's long memory does
  not show the three dry weeks. The S2E shadow would therefore not lower this case on dryness.
- Local Stage IV ends 10/21, so the dry spell is unconfirmed here.

**Reading (before verification):** the Moderate is driven by the stack layers (v1.0 .31 -> v2.0 .60) with AI rates
far under a high FFG. This is the known Layer-1 pattern: high totals become excessive exceedance probability. The
coverage-vs-impacts question is open: localized training under RRFS-like rates could exceed FFG in spots without the
footprint a 55% core implies.
**Score on final UFVS, keeping these separate:**
- coverage within 40 km at the 40% / 55% cells;
- FFW / LSR impacts;
- WPC's issuances at 08Z / 16Z / 01Z.
Pair with the TN 11/03-11/04 cases (dry antecedent, Moderate, no impacts so far).
**Provisional check (recorded 2026-11-08; UFVS provisional posted 11/07 20:26Z, not final):** of the 15 cells >= 40%,
7 verified (coverage .47, impacts .47); of the 7 cells >= 55%, 5 verified (.71 / .71). Northern New England Slight+
(18 cells at Day 2) had no observations. Southern New England coverage was mostly report-driven (ST4 > FFG in 3 cells,
ARI in 3): ~35 urban flood LSRs (New Bedford / Fall River / Westport / Wareham 01-03Z, Providence, Cape Cod) and one
BOX FFW; NJ shore 8 LSRs 12-13Z. WPC 08Z Day 2 Slight 3 cells (all verified; 3 of 17 obs cells inside). Urban,
nuisance-to-moderate impacts, not high-end. The preliminary UFVS LSRFLASH layer was empty (placeholder); the IEM flood
LSRs added no new cells. Rescore on final UFVS (after 00Z 11/11).
**Final UFVS rescore (recorded 2026-11-13; output/case_sne1106/audit_final_1104.txt, scripts/audit_final_1104 boxes):**
- Box 40.0-42.5N 74.0-70.5W, 32 land cells: coverage obs 7 (Stage IV > FFG 3, > ARI 3, reports 7); impact cells 9;
  41 flood LSRs; 2 FFWs.
- Day 2 (run 11/05), ours: Moderate 15 cells -> coverage .40 (within one cell .73), impacts .47 (.87); Slight 10 cells ->
  .10 / .20; POD at Slight+ 7/7 coverage, 9/9 impacts. WPC 08Z: Slight 3 cells (all verified); POD 3/7, 3/9.
- Day 1: ours Moderate 6 cells .67 / .67, WPC Slight 6 cells .67 / .67; POD ours 7/7, WPC 4/7.
- Earlier leads: ours Slight+ covered all 7 coverage cells from Day 4 (WPC 0/7 at Days 3-5).
- Final vs provisional: Moderate coverage .47 -> .40 (impacts .47 unchanged).
- NJ shore (39.0-40.5N 75.0-73.5W): 6 impact cells from 12 LSRs and 2 FFWs, no UFVS coverage cell. Ours Day 2
  Slight / Moderate held all 6; WPC Day 2 none, Day 1 Marginal.
- N New England (42.5-45.5N 73.5-69.0W): 1 obs cell. Ours Day 2 Slight+ 14 cells, 1 hit. Over-forecast there.
- Reading: the southern New England Moderate verified at the low end of Moderate (.40 coverage, .47 impacts). The
  forecaster's view (Slight-to-low-Moderate, localized urban flooding) fits the outcome about as well as ours. Ours
  caught every impact cell, with more area; WPC was more precise but caught a third. Urban, nuisance-to-moderate impacts.

## Final UFVS scoring, valid 10/31 - 11/04 (recorded 2026-11-09; scripts/audit_final_1104.py -> output/audit_final_1104.txt)
Coverage = final UFVS (Stage IV > FFG / > 5-yr ARI, LSR, USGS). Impacts = storm-based FFW in the 12Z-12Z window | UFVS
report layers | IEM flood LSRs (coastal / tidal excluded), 0.5-degree land cells. "Hit" = share of forecast cells
holding an observation; "+1" = within one cell. Ours = 00Z first guess as issued; WPC = 08Z. The 11/04 final came only
from WPC's later-lead copies, which differ (vday2 used): read 11/04 with that caveat. Boxes as in each entry. Every
area is one or two contiguous events: illustrative, not a test; no rule or threshold change from these.

**CONUS, Day 1** (area cells / coverage cells inside / impact cells inside):

| Valid | Observed (cov / imp) | Ours SLGT+ | Ours MDT+ | WPC SLGT+ | WPC MDT+ |
|---|---|---|---|---|---|
| 10/31 | 63 / 19 | 68 / 24 / 4 | 15 / 3 / 0 | 23 / 7 / 2 | - |
| 11/01 | 190 / 130 | 277 / 130 / 107 | 116 / 71 / 65 | 288 / 125 / 112 | 77 / 44 / 42 |
| 11/02 | 94 / 46 | 251 / 35 / 13 | 45 / 9 / 3 | 36 / 11 / 10 | - |
| 11/03 | 39 / 12 | 110 / 4 / 0 | 1 / 0 / 0 | 42 / 0 / 2 | - |
| 11/04 | 13 / 7 | 50 / 3 / 3 | 3 / 0 / 0 | - | - |

On 11/01 (a big western / Florida day) we matched WPC at Slight+ and caught more in Moderate (71 vs 44 coverage cells,
65 vs 42 impact cells, on 116 vs 77 cells). On 11/02 - 11/04 (progressive Plains / Tennessee Valley systems) our
Slight+ area was 2.5-7x WPC's and held 3-14% coverage and 0-5% impacts: the "running hot" pattern, by area.

**Per case:**
- **Southern MS (Poplarville), 10/31:** 4 coverage cells (FFG and ARI), 4 impact cells, 6 FFWs incl. 1 emergency,
  8 flood LSRs. Ours Day 1 max .049 (no category), Day 2 Marginal (10 cells, .40 hit), Days 4-5 Slight (all 4 obs
  inside). WPC Marginal Days 1-2 and 4-5. Day 1 a likelihood miss just under Marginal, as recorded.
- **Central LA (Turkey Creek), 10/31:** 5 coverage (ARI 5, FFG 3), 4 impact cells. Ours <= .06 Days 1-3 (one Marginal
  cell at Day 3, verified), Marginal Days 4-5; WPC Marginal Days 2 and 4-5, none Day 1. Missed by both at Day 1.
- **Sierra foothills, 10/31:** 4 coverage cells (ARI 4, FFG 1), **0 impacts** (no FFW, no LSR). Our Moderate 6 cells
  hit .17 strict (1.00 within one cell), Slight 7 hit .43; WPC Marginal 18 hit .17. Coverage near our Moderate,
  consequence nil: the forecaster's view (25% / Moderate probably not) holds on impacts.
- **Southern NV, 10/31:** 10 coverage (ARI), 4 impact cells (Las Vegas FFWs). Our Slight 9 cells hit .89 coverage /
  .22 impacts; WPC Marginal throughout. **LA basin:** our 5-cell Slight, nothing observed.
- **SE FL coast / Palm Bay first period, 11/01:** SE FL 7 coverage / 4 impact cells; FL east coast box 18 / 12. Ours
  Slight+ at Days 1-4 held 15-18 of 18 coverage and 11-12 of 12 impact cells; Moderate 4-5 cells hit 1.00 on both. WPC
  Marginal at Days 3-4 (none inside Slight+), Slight Days 1-2 (10 of 18). Early and right on both axes.
- **SW Colorado, 11/01:** 28 coverage, 17 impact cells, 35 flood LSRs. Day 1 ours Moderate 14 cells hit 1.00 coverage /
  .64 impacts; WPC Moderate 19, 1.00 / .79. At Days 3-5 WPC led (Moderate Day 3, Slight Day 4) while ours was mostly
  Marginal. **Central AZ:** 21 coverage / 32 impact cells (15 FFWs); Day 1 both Moderate (ours 32 cells .66 / .91,
  WPC 21 cells .76 / 1.00); WPC Slight from Day 5, ours Slight+ only from Day 3. In the West we were 1-2 days later.
- **N MS / AL / TN, 11/01:** 9 coverage (FFG), 4 impact cells. Ours <= .09; WPC Marginal Days 1 and 3. Missed by both.
- **Kansas City / SE KS / NE OK / E OK, 11/02:** coverage 5 cells in KC (all FFG) and 4 in SE KS; **0 impact cells, no
  FFW, no flood LSR** in the three boxes. Ours Day 1 Moderate KC 16 cells hit .19 (.69 within one cell), SE KS 23 hit
  .17; E OK / N TX 5 Moderate + 37 Slight with nothing observed. WPC 08Z Slight KC 3 cells (.33), SE KS 21 (.14).
  Coverage busted at our Moderate and at WPC's Slight; impacts nil for both. The forecaster's reading (Moderate too
  high; even the Slight did not verify) stands on final truth.
- **Dakotas / N MN (D2b / stratiform case), 11/02:** 28 coverage cells (FFG 25, ARI 7), **0 impacts.** Ours Day 1
  Slight 63 (all D2b-limited) hit .19 and held 12 of 28; WPC Marginal 171 hit .12, none in Slight+. Day 3 Moderate
  7 cells hit .57. **(E) outcome grid:** 2 of 4 cells FFG yes, ARI no, flash impact no -> the fixed reading: "a
  calibrated FFG probability does not by itself set the category". The Slight holds on coverage; the forecaster's
  "not above Marginal" holds on consequence.
- **SE FL / Palm Bay second period, 11/02:** FL east coast 13 coverage / 13 impact cells, 19 FFWs incl. 1 emergency.
  Ours Day 1 Slight+ held 10 of 13 coverage and 11 of 13 impact cells (Moderate 1 cell); WPC 08Z 7 and 9. Our Day 2
  Moderate (3 cells, south of Palm Bay) hit 1.00. Day 3 ours max .28 (4 of 13) vs WPC Slight (7 of 13).
- **11/03, Day 3 placement and TN:** the W KY / middle TN box (WPC's Day 3 Slight) and middle TN / N MS / N AL had **no
  coverage and no impacts**; the Mid-South box had 2 ARI cells and no impacts. Day 1 ours Slight 33 + Moderate 1 in
  middle TN, WPC Slight 18: both busted; neither Day 3 Slight verified.
- **Middle TN (Nashville Moderate), 11/04:** **no coverage and no impacts** in 30 cells (11/04 caveat above). Ours
  Moderate 3 / Slight 18; WPC Marginal 21. The heaviest rain did not reach FFG or the 5-yr ARI anywhere in the box.
- **North GA (Blue Ridge), 11/04:** 5 coverage cells (all ARI), 5 impact cells, 5 FFWs incl. 2 emergency, 29 flood
  LSRs. Ours Slight 7 cells (max .21) held 3-4 of 5 at Days 1-3; WPC Marginal 12 (none in Slight+).

**Reading:** two different failure shapes. (1) Progressive Plains / Tennessee Valley systems on dry soils (KC 11/02,
TN 11/03 - 11/04): our Moderate and Slight were too high on coverage *and* impacts; WPC's Slight was also too high on
11/02 - 11/03 but over a much smaller area. (2) Stratiform / low-impact regimes (Dakotas 11/02, Sierra 10/31):
coverage verified at roughly our level with no flash impacts - the category-definition gap of section 99, not
miscalibration. Where it was convective and wet (Florida, SW CO, AZ) our Moderates verified on both axes; in the West
WPC led us by 1-2 days. Both shapes argue for keeping likelihood and consequence separate (the open section 99
product question); none of it is a basis for a rule change.

### Southwest D2b rows on final UFVS (recorded 2026-11-09; scripts/audit_d2b_sw.py -> output/audit_d2b_sw.txt)
- **10/31 Day 1, Arizona (147 land cells):** 22 coverage cells (ARI 20, FFG 6), 4 impact cells, 3 FFWs, 1 flood LSR.
  - D2b-governed (N AZ, 10 cells, .15-.39, 1 lowered from .45): coverage .60 (.90 within one cell), impacts .20.
    WPC 08Z on them: Marginal 3, Slight 7.
  - Ungoverned >= 40% (central AZ / Phoenix, 9 cells, .40-.57): coverage .22 strict (.89 within one cell), impacts 0.
    WPC Slight on 8 of them. Ungoverned >= 15%: 34 cells, coverage .35, impacts .03.
  - Our Slight+ held 18 of 22 coverage and 3 of 4 impact cells; WPC Slight+ 7 and 2.
- **11/01 Day 2 (10/31 run), AZ / UT / NM / NV (775 cells):** 144 coverage, 104 impact cells, 29 FFWs, 94 flood LSRs.
  - D2b-governed 172 cells (.16-.39; 44 lowered from up to .77): coverage .40 (.74 within one cell), impacts .33. WPC
    08Z had 46 of them at Moderate, 108 at Slight. On this day the governed cells verified at Moderate-level coverage
    and Slight-to-Moderate impacts: D2b held them low. One event day (section 73 population); illustrative only.
  - Ungoverned >= 40% (53 cells): coverage .55, impacts .60.

### UFVS impact layers vs the impact truth used here (recorded 2026-11-09; scripts/audit_impact_sources.py)
UFVS posts LSRFLASH, LSRREG, USGS and MPING (MPING was an empty placeholder on every day here; ERO and PP layers are
forecasts). FFWs are not in UFVS. The UFVS report layers are much sparser than the IEM LSR archive: valid 10/31 CONUS
0 UFVS report cells vs 13 IEM-LSR and 18 FFW cells; 11/01 29 vs 77 / 114; 11/04 2 vs 5 / 5. UFVS reports were zero at
Poplarville, Turkey Creek, southern NV and north GA (the last with two flash flood emergencies). LSRFLASH was nearly
always empty (1-2 cells CONUS per day). UFVS-only impacts would miss most of these events, so impacts here stay
FFW | UFVS reports | IEM flood LSRs. Why the UFVS LSR layers are thin (filtering or ingest) is unknown.

### Coverage vs impacts by event (recorded 2026-11-09; Claude's classification for the forecaster to check)
Category each truth supports, judged on the event area:
- Coverage: hit rate of our Day 1 top-category cells against the ERO bands (5-15 / 15-40 / 40-70 / 70+).
- Impacts (WPC SOP terms):
  - none: no FFW or flood LSR;
  - Marginal: isolated nuisance;
  - Slight: scattered, localized, mostly urban / street;
  - Moderate: numerous impacts or significant ones (emergency, rescues, homes), even if localized.

| Event (valid) | Ours D1 / WPC 08Z D1 | Coverage | Coverage supports | Impacts | Impacts support |
|---|---|---|---|---|---|
| Poplarville MS (10/31) | none (.049) / MRGL | 4 of 12 box cells | Slight | FFE, 6 FFWs, 8 LSRs | Moderate (localized, high-end) |
| Turkey Creek LA (10/31) | none / none | 5 of 9 | Slight | 2 FFWs, 1 LSR | Slight |
| Sierra foothills (10/31) | MDT / MRGL | MDT .17 (1.00 within one cell), SLGT .43 | Slight | none | none |
| Southern NV (10/31) | SLGT / MRGL | .89 | Moderate | 2 FFWs (Las Vegas), 1 LSR | Slight |
| LA basin (10/31) | SLGT / MRGL | 0 | none | none | none |
| N AZ D2b cells (10/31) | SLGT (D2b) / MRGL-SLGT | .60 | Moderate | 2 cells | Marginal-Slight |
| Central AZ >= 40% (10/31) | MDT / SLGT | .22 (.89 within one cell) | Slight | none in those cells | Marginal |
| FL Palm Bay first period (11/01) | MDT / SLGT | MDT 1.00, SLGT 1.00 | Moderate | 8 FFWs, 10 LSRs, ~9 in | Moderate |
| SW Colorado (11/01) | MDT / MDT | 1.00 | Moderate | 2 FFWs, 35 LSRs | Moderate |
| Central AZ (11/01) | MDT / MDT | .66 | Moderate | 15 FFWs, 24 LSRs | Moderate |
| SW D2b-governed, Day 2 (11/01) | SLGT (D2b) / mostly SLGT, 46 MDT | .40 | Moderate (low end) | .33 | Slight-Moderate |
| N MS / AL / TN (11/01) | none / MRGL | 9 cells (FFG) | Slight | 2 FFWs, 5 LSRs | Marginal-Slight |
| Kansas City (11/02) | MDT / SLGT | MDT .19, SLGT .50 | Slight | none | none |
| SE KS / NE OK (11/02) | MDT / SLGT | MDT .17, SLGT 0 | Marginal-Slight | none | none |
| E OK / N TX (11/02) | MDT + SLGT / SLGT | 0 | none | none | none |
| Dakotas / N MN (11/02) | SLGT (D2b) / MRGL | .19 | Slight | none | none |
| FL Palm Bay second period + SE FL (11/02) | SLGT (1 MDT; D2 MDT 3) / SLGT | SLGT .69, MDT 1.00 | Moderate | 19 FFWs incl. FFE, 20-25 in | Moderate (high-end) |
| Middle TN / W KY (11/03) | SLGT + 1 MDT / SLGT | 0 | none | none | none |
| Mid-South (11/03) | SLGT / SLGT | 0 (.14 within one cell) | Marginal | none | none |
| Nashville (11/04) | MDT / MRGL | 0 | none | none | none |
| North GA Blue Ridge (11/04) | SLGT (.21) / MRGL | .43 | Slight | 2 FFEs, 5 FFWs, 29 LSRs | Moderate (localized, high-end) |
| S New England (11/06, provisional) | D2 MDT / D2 SLGT | MDT .47, >= 55% .71 | Moderate | ~35 urban LSRs, 1 FFW | Slight |

**Groups:**
- **Coverage and impacts agree (9):** both Florida periods, SW CO, central AZ 11/01 (all Moderate); Turkey Creek
  (Slight); LA basin, E OK / N TX, TN 11/03, Nashville (none).
- **Coverage above impacts (9):** Sierra, southern NV, N AZ D2b, central AZ 10/31, KC, SE KS, Dakotas, SNE; plus SW D2b
  11/01 by half a category. Rain exceeded FFG / ARI more than it caused flash flooding. These are the
  category-definition cases: dry, stratiform, terrain-desert or urban-nuisance.
- **Impacts above coverage (2):** Poplarville and north GA. One- to two-cell, extreme, terrain- or storm-locked events
  with emergencies.

**Our Day 1 category against the impact category:**
- Right: FL first period, SW CO, central AZ 11/01.
- Too high: Sierra, central AZ 10/31, KC, SE KS, E OK, TN 11/03, Nashville, Dakotas, LA basin, SNE (Days 1-2), southern
  NV (Slight vs Slight-, about right).
- Too low: Poplarville, Turkey Creek, N MS / AL / TN, north GA, FL second period at Day 1, SW D2b 11/01 (partly).

**WPC 08Z Day 1 against the impact category:**
- Right: SW CO, central AZ 11/01, Dakotas (Marginal vs none), Sierra (Marginal vs none, close), Nashville (Marginal).
- Too high: KC, SE KS, E OK, TN 11/03, Mid-South, LA basin (Marginal).
- Too low: Poplarville, Turkey Creek, N GA, both Florida periods at 08Z.

Reading: on impacts, our misses are mostly on the high side, in the coverage-above-impacts group (dry / stratiform /
progressive). WPC's are mostly on the low side, in small high-end events and Florida. Both miss the one- to two-cell
extreme events. This is a classification for the forecaster to check, not a rule input.

**Bearing on the section 99 product question (recorded 2026-11-09; scripts/audit_lowrate_note.py, audit_impact_layer.py).**
Day 1 only, 10/31 - 11/06 boxes with local inputs (11/01 and 11/04 lack HRRR inputs on the laptop):
- **Day 1 low-rate note (HRRR peak 1-h / FFG1 < .35):** it would have flagged 10-18% of Slight+ cells in KC, SE KS,
  the Sierra and SNE, 0% in the TN boxes, and 83% only in the Dakotas. Flagged cells were not impact-poorer: pooled
  86 flagged cells coverage .22 / impacts .10 vs 301 unflagged .19 / .07 (impact yield .32 vs .30). The note would not
  have marked this stretch's coverage-above-impacts events; the HRRR rate signal was high at KC / TN, where WPC judged
  the HRRR overdone.
- **Impact layer (display) at Day 1 Slight+ cells, 22 boxes:** correlation with observed impacts .55 vs .48 for the
  first guess. Low where impacts were nil in stratiform / desert regimes (Dakotas .05, Sierra .08, southern NV .05) and
  Nashville (.11), but too low where impacts were high (SW CO .12 vs .58 observed, central AZ .30 vs .89, SNE .14 vs .41,
  N GA .11 vs .43) and not low at the KC / SE KS / TN busts (.15-.30 with zero impacts).
- The largest error group (KC / SE KS / TN, dry soils, progressive) busted on coverage as well as impacts: a likelihood
  problem, not the impact gap. Its candidate inputs are antecedent soil (the CPC shadow, running) and storm motion /
  training (untested since section 34).

### Meteorological reading of the 10/31 - 11/06 cases from the written discussions (recorded 2026-11-09)
Sources: WPC ERDs and MPDs and WFO AFDs, IEM AFOS archive (scripts/fetch_discussions.py; local excerpts via
scripts/digest_discussions.py, git-ignored). Paraphrased; never a model input.

**What the forecasters reasoned about, by event:**
- **S New England / NJ, 11/06 (coverage Moderate, impacts Slight):**
  - Setup: a stalled front with flow parallel to it gave training. PW near +3 SD, 40-45 kt LLJ, right-rear quadrant
    of a 100+ kt jet.
  - Every office (BOX, OKX, PHI, ALY, GYX) cited 2-3 weeks of dry weather, high FFG and long duration with mostly
    light-to-moderate rates. Rain was called "beneficial", with no natural-stream flash flooding expected.
  - BOX named the exact failure mode a day ahead: urban / poor-drainage flooding in New Bedford, Fall River and
    Providence, worsened by leaf-clogged drains; small streams would need 4+ in.
  - WPC 01Z: rates mostly at or below 0.5 in/hr, so the concern was cumulative.
  - The NJ shore morning burst (0.5-1 in in 15 min, MPD) was the one convective surprise.
- **KC / SE KS / NE OK, 11/02 (coverage Marginal-Slight, impacts none):**
  - EAX, TOP, ICT, OUN and TSA all expected a fast QLCS (storm motion 40-60 kt) with little training. PW was near
    record, but motion offset it.
  - SGF: D3-D4 drought, flooding minimal even with higher totals.
  - WPC removed the Slight at 01Z (progressive line, isolated rate-driven urban threat only).
- **Dakotas / MN, 11/02 (coverage Slight, impacts none):**
  - MPX, FSD, ABR and FGF: widespread 1-3 in from WAA and deformation, but no convective rates.
  - The rain fell into a drought-stricken area: dormant vegetation, unfrozen ground, soil recharge. FSD said rivers
    would need 2.5-4 in for action stage.
  - Only ponding was expected.
- **Sierra / southern NV, 10/31:**
  - Sierra: HNX treated it as a wetting rain with no flood concern; rates 0.1-0.33 in/hr.
  - Southern NV: VEF's flash-flood concern was confined to the convective Mohave County / Colorado River Valley
    period and burn scars. The night turned to stratiform rain.
- **TN, 11/03 - 11/04 (already recorded above):** progressive system, dry antecedent, instability capping rates, and
  observed rates below the HRRR.
- **Arizona / SW Colorado, 11/01 (Moderate on both axes):**
  - An atmospheric river onto soils already saturated by 2-3 wet months and Tropical Storm Vance's remnants.
  - Flow perpendicular to the Mogollon Rim and San Juans, with repeat-hit burn scars.
  - FGZ: "less rain than usual" would cause problems.
- **Florida east coast, 11/01 - 11/02 (Moderate on both axes):**
  - Soils saturated by many consecutive days of rain, the urban I-95 corridor, 2+ in PW.
  - Persistent easterly frictional convergence with backbuilding and slow cells along outflow boundaries; MPDs
    cite 2-4 in/hr.
- **Poplarville MS / central LA, 10/31 (impacts above coverage):**
  - MPDs: weak kinematics with veering, marginal supercells turning right and becoming nearly stationary (< 10 kt),
    2-3+ in/hr. A cell persisting over an hour was the significant risk.
- **North GA, 11/04 (impacts above coverage):** terrain-locked training under 3+ in/hr (recorded above).

**Overarching principle (a hypothesis, not a result):**
- Flash-flood impact follows two things:
  1. how long intense rain sits over one spot (rate x residence time: storm motion, training, backbuilding,
     stationarity);
  2. how receptive the surface is (antecedent wetness, impervious urban area, steep terrain, burn scars).
- Area-mean 24-h rainfall is not one of them. The forecasters reasoned on exactly these two every time:
  - When both were unfavorable (fast or long-duration-light rain on dry, dormant or rural ground), coverage verified
    at best and impacts did not: KC, TN, Dakotas, Sierra, SNE outside the cities.
  - When both were favorable (training or stalling on saturated, urban or steep ground), impacts verified even where
    coverage was one or two cells: Florida, the Mogollon Rim / San Juans, Poplarville, Blue Ridge.
- The first guess is driven mostly by daily totals relative to FFG (the Layer-1 pattern). It sees residence time only
  through rate inputs; there is no motion or training term. It sees receptivity only as far as FFG and the CPC shadow
  encode it.
- Sections 92 (storm motion alone) and 93 (dry soil alone) each found a small effect in the expected direction:
  - fast Moderates: impacts 3-8 points lower;
  - dry Moderates: O/E .87-.90 vs .98-.99.
  Neither was large enough alone. The discussions suggest the factors act together: forecasters never cite one alone
  ("progressive *and* dry", "long duration *and* dry", "saturated *and* urban *and* training"). The untested
  hypothesis is the joint condition.

## Northern / central California AR, valid 12Z 11/13 - 12Z 11/14 (first guess Day 3 55-69%, WPC none) — provisional UFVS, recorded 2026-11-15
Forecaster's concern (11/11): Day 3 at 55% with HIGH before the gate, while WPC had nothing; not useful as a first guess.
Scored with scripts/audit_final_1104 boxes on the provisional UFVS posted 11/14 21:03Z (output/case_ca1113/); rescore
on final.
- Box 36.5-40.5N 124.5-119.0W, 84 land cells: coverage obs 56 (Stage IV > FFG 31, > ARI 53, reports 15); impact cells
  16 (no FFW; 52 IEM flood LSRs, mostly Bay Area roadway / urban flooding, e.g. I-680 Walnut Creek, Hwy 1 Montara,
  101 Corte Madera, Hwy 9 Felton; some tide-related).
- WPC 08Z: no category at any lead, Days 1-5.
- Ours:
  - Day 3 (run 11/11): Moderate 38 cells -> coverage .92, impacts .29 (within one cell .53); Slight 30 -> .67 / .17.
  - Day 2: Moderate 18 -> 1.00 / .44; Slight 44 -> .80 / .18.
  - Day 1: Moderate 32 -> .97 / .41; Slight 26 -> .73 / .12.
  - POD at Slight+: coverage 55/56 (Day 3), impacts 16/16 at Days 1-3 and 15/16 at Day 4.
- Reading: as in sections 109-111, the rainfall side verified almost everywhere (.92 at Day 3 Moderate). Impacts
  came in at .29-.44 in the Moderate cells: Slight-to-Moderate impact rates, no FFWs, urban roadway flooding. The 55-69%
  overstated the impact level, as the backtest predicted. WPC's "nothing" missed both the heavy-rain footprint and every
  impact cell. The 113 shadow was not running for this init (deployed 11/13).
- **Final UFVS (rescored 2026-11-18): unchanged from provisional.** Day 3 Moderate coverage .92, impacts .29; Day 1-2
  Moderate .97-1.00 / .41-.44; POD at Slight+ 55/56 and 16/16; WPC none at all leads.
- Forecaster's assessment (2026-11-15): this should have been a solid Slight. WPC added a Marginal at the 16Z Day 1
  update (not in the scorecard, which uses 08Z). The verification fits that call: impact rates .29-.44 in our Moderate
  cells and .12-.18 in our Slight cells are Slight-level impact risk over a broad area. Ours put the right area too
  high, WPC's 08Z put it too low.

## Prospective: California and SE Florida, Days 4-5 from 11/15 (valid 11/18 and 11/19) — logged 2026-11-15, before verification
- WPC (forecaster, 11/15): introducing Slight for California and for SE Florida on Days 4 and 5.
- Ours, 00Z 11/15:
  - California Day 4 (valid 11/18): 115 cells Marginal+, 77 Slight+, 22 Moderate, max .69 (38.5N 122.5W; pre-rule 1.00,
    Days 4-5 have no HIGH).
  - California Day 5 (valid 11/19): 125 / 71 / 11, max .50 (33.5N 117.5W).
  - SE Florida Day 4: 17 / 12 / 3, max .60 (26.0N 80.0W).
  - SE Florida Day 5: 13 / 5 / 0, max .20.
- The 11/14 run already had California Day 4 Slight+ in 3 cells and Day 5 in 42 cells (max .69 / .63). SE Florida
  Day 4 had 6 cells, max .26.
- Same areas as WPC; ours carries Moderate cores where WPC has Slight (the 11/13 pattern). Score on both truths when
  final UFVS posts: coverage, impacts, and WPC's category at each lead.

## Florida and California, inits 11/15 - 11/18 (logged 2026-11-18, before verification)
Forecaster (11/18): lots of Moderate in Florida Days 1-3 and WPC had it before us; internal 25% for California Day 1,
and our 55% area is large.
- **Florida, by valid day (ours max / Moderate cells vs WPC 08Z):**
  - valid 11/18: D4 .60 / 3 (WPC MRGL), D3 .44 / 3 (WPC SLGT), D2 .67 / 5 (WPC MDT 4), D1 .69 / 8 (WPC MDT 4).
    Ours had the Moderate first here.
  - valid 11/19: D4 .16 (WPC SLGT 6), D3 .26 (WPC SLGT 15), D2 .52 / 2 (WPC MDT 5). WPC led by about two days.
  - valid 11/20: D5 .19 (WPC SLGT 13), D4 .32 (WPC SLGT 20), D3 .58 / 2 (WPC MDT 7). WPC led by about two days,
    with a larger Moderate.
  - valid 11/17: D2 .33 (WPC SLGT 12); D1 .05 (WPC SLGT 17). The Day 1 raw v2.0 was only .21, and the small-area rule
    removed it. A Day 1 miss to score.
- **California Day 1, init 11/18:** ours 82 cells Slight+, 56 Moderate, 46 at >= 55% (median of the Slight+ cells .57);
  WPC 08Z Slight 25 cells; forecaster internal 25%. In our >= 55% cells, the section 113 shadow gives P(impact) median
  .35 and P(impact or FFG exceedance) .58. Shadow products: w .25 has 19 cells >= 55% (median .42), w .50 has 17 (.37).
- Score all of these on both truths at final UFVS.

### WPC ERD reasoning, 11/15 - 11/18 (paraphrased; IEM AFOS QPFERD in data/raw/discussions/fl_west_1114_1118/; recorded 2026-11-18)
**Eastern Florida (multi-day event, valid 11/17 - 11/21):**
- WPC's progression (08Z): Marginal at Days 3-5 from 11/14 and 11/15 → Slight at Days 2-5 from 11/16 → Moderate on
  Day 2 from 11/17 → Moderate on Days 1, 2 and 3 on 11/18 (Space / Treasure Coasts, then the Space and southern First
  Coasts). At the 16Z 11/18 update the Slight was expanded to Homestead, with a "higher-end Slight" from Fort Lauderdale
  to Miami and a possible special upgrade to Moderate there.
- Setup cited:
  - a southern-stream wave cutting off over Florida, then a coastal low on Friday;
  - post-frontal low-level easterlies against westerlies aloft (anti-parallel flow), giving coastal convergence and
    back-building / training bands;
  - PW 1.25-1.75 in; CAPE 1000-2000 J/kg off the warm Gulf Stream; rates 2-3 in/h;
  - totals 3-5 in, later 5-10 in+; 48-72-h totals possibly over a foot;
  - major river flooding on the St. Johns, so later days need little extra rain.
- WPC said explicitly that the global guidance and the NBM (areal 1-2 in) were slow to resolve the mesoscale banding.
  The Moderate rested on the environment, the hi-res guidance and the multi-day antecedent rain.
- **Why ours lagged:** in our east-coast corridor the AI ensemble peak 6-h rain was only 11-26 mm against a 6-h FFG of
  about 110-130 mm (ratio <= .23); GEFS CAPE max 370-870.
  - Days 2-5 have no convection-allowing input, so they see the same smoothed global signal WPC discounted.
  - Day 1 (HRRR) had a peak 1-h rain of 87 mm on 11/18, and our Day 1 rose to .69.
  - The 11/17 Day 1 miss (raw .21, removed by the small-area rule) was on the south-Florida part of the event.
  - Antecedent accumulation enters our model only through the forecast-antecedent (HFA) inputs, not observed multi-day
    totals or river stage.
- Future: a CAM-based Day 2 signal (REFS / RRFS), and multi-day observed antecedent rain, are the two inputs this case
  argues for. Neither is a rule now; log it for the consequence / input work.

**California (AR valid 11/18 - 11/19):**
- WPC: Slight for the central Coast Ranges and Bay Area from 11/15 (Day 4); southern California Transverse /
  Peninsular Ranges Slight on 11/19 (burn scars, LA basin).
- Reasoning cited:
  - progressive, category-1 AR (IVT 500-750+ kg/m/s);
  - most rain in 3-6 h with the front;
  - RRFS 1 in/h rates and 4-6 in locally south of the Bay Area (50-90% chance of > 5 in);
  - snow levels low for an AR (~5,000-6,000 ft), keeping the Sierra mostly snow, with isolated flooding in the
    foothills and San Joaquin Valley.
- Ours: max .69 in the central coast at Days 1-3 (AI 6-h ratio up to .45-.50, CAPE 90-160). Forecaster internal 25%.
  Same direction as 11/13: the AI signal supports the footprint, but WPC's limiting factors (short duration, low snow
  level, category-1 strength) are not in our level. The low snow level is a variable our inputs lack (no snow-cover /
  snow-level field).

## South Texas, valid 11/08 (found in a final-UFVS scan 11/07 - 11/13, recorded 2026-11-18)
- Ours Moderate core near 27N 98W: Day 1 16 cells, coverage .94, impacts .62; Day 2 21 cells, .62 / .43.
- WPC 08Z Slight (57 cells at Day 1, 49 at Day 2): .47 / .42 and .51 / .43.
- Observed: 31 coverage cells, 24 impact cells.
- Reading: a Moderate that verified at Moderate-to-high level on both truths, while WPC carried Slight. A rare case where
  the impact rate supported our Moderate. Valid 11/09 in the same area: ours Moderate 8 cells, coverage .50, impacts 0.
- Other final days 11/07 and 11/10 - 11/12 had no Moderate of note.

## SE coast Day 4, init 11/18 (valid 12Z 11/21 - 12Z 11/22): WPC Slight, first guess nothing (logged 2026-11-18, before verification)
- WPC 08Z Day 4: Slight 22 cells, 29.0-33.5N 82.0-79.0W (NE Florida, Georgia and South Carolina coasts); Marginal+ 71.
- ERD reasoning (paraphrased): a surface low off the Florida east coast is drawn north by a neutral-to-negative-tilt
  trough. The 00Z GFS is deeper, faster and farther west (much wetter inland on Day 5); the ECMWF / UKMET keep the low
  near the coast and turn it out to sea. The heavy-rain event already under way in eastern Florida continues north.
- Ours, every layer low inside WPC's Slight:
  - v1.0 base (GEFS) max .02 (v3 part .065);
  - v1.2 (AI ensembles + GEFS) max .08;
  - E2 (+ EPS) .064;
  - the small-area rule removed 16 cells, leaving a final max .049.
  - No doctrine cap acted ("G: 0 cells capped").
- Reading: the miss is upstream, in the ensemble inputs, not in a gate. A coastal-low track with large spread (GFS west,
  ECMWF / UKMET out to sea) dilutes the ensemble probabilities our Days 4-5 base is built on. The multi-day Florida
  antecedent rain WPC leans on is not a Day 4-5 input. Same family as the 11/19 - 11/20 Florida lag.
- The AI-ensemble input fields for this init are only in the cloud state, so their values were not checked here. Score
  on both truths at final UFVS.

## East-central Florida, valid 11/19 (WPC HIGH at the 16Z update), logged before verification
- **WPC.** The forecaster's internal max was 55%; 16Z Day 1 has a High on the east-central coast inside a Moderate,
  with a Slight up the coast to NE Florida. Southern California is a Slight.
- **Ours, 00Z run, Day 1.**
  - Peak .565 near Brevard (27.5-28.5N, 80.5W): 3 cells >= 55%, 8 cells >= 40%, none >= 70%.
  - By lead: Day 3 .26, Day 2 .52, Day 1 .57.
  - Model B severity .007 vs Day 1 tau .405, so no HIGH.
  - Shadow components in the core: pI about .39, pU about .60 (w25 .557, w50 .521).
  - Inputs: CAPE 200-330, HRRR rate 80-117. The run was flagged DEGRADED (AIFS ENS lagged 12 h, AIGEFS lagged 6 h,
    06Z HRRR missing so 18Z/00Z used).
- **Ours, 16Z informal update (06Z + 12Z HRRR).**
  - Florida core still 40-55% with a thin 55% strip on the coast; no 70%.
  - Nationally: Day 1 v2.0 max .80, Model B severity max .10, HIGH 0, one base cell >= 70%. These look like
    Southern California, where the update has 55%+ around Los Angeles and 40%+ in central California, against WPC's
    Slight/Marginal there.
- **Why ours lagged here (from the 11/15-11/18 ERD notes):** mesoscale training, Gulf Stream instability and
  multi-day antecedent rain, which our inputs do not carry.
- **Score at final UFVS on both truths.** Questions for that check:
  - Was the High footprint reached (Moderate coverage inside the High)?
  - What did the impacts show?
  - Was the SoCal 55% a repeat of the Pacific over-forecast?
- **WPC ERD reasoning, 11/19 Day 1, 08Z and 16Z (paraphrased).**
  - **16Z High for Brevard County, coordinated with MLB.**
    - Driven by impacts already happening (water rescues, many streets flooded, water in homes, all-time record
      flooding) and by steady rain continuing through the day and night into 11/20.
    - Rates are not expected to be notable, with instability below about 500 J/kg; brief inch-plus rates are possible.
    - The risk rises from duration alone, because any more rain lands on record flooding with nowhere to go.
    - West Palm to Fort Lauderdale is a watch area: near-stationary cells with brief 1 in/h rates, with higher
      instability in south Florida.
  - **08Z higher-end Moderate (Cocoa Beach, Melbourne, Fort Pierce).**
    - Anti-parallel flow; PW 1.75-2 in; ML CAPE 500-1000; short training bands; 4 in/h possible in theory.
    - 00Z REFS gave >= 50% for 8 in or more, which WPC discounted for its high bias.
    - Ground primed by the heavy rain 16-19 days earlier; St. Johns flood wave still moving north; recent 3-6 in of
      rain; 12-17 in between Hollywood and Pembroke Pines raising Broward sensitivity.
    - Compared with the mid-November 2023 east Florida event and the event 2-3 weeks earlier.
    - Areas expanded west to account for recent rain.
  - **California.**
    - 08Z: Slight unchanged for the LA Basin. Transverse Ranges drainage of 1-2 in, much of it in 3-6 h; burn scars;
      widely scattered flash flooding at most.
    - 16Z: Slight trimmed from Point Conception to Oxnard as the steadiest rain moved east; 3/4 in/h possible.
- **Our reading.**
  - This High is an impacts-in-progress and duration call on saturated, record-flooded ground. None of the inputs that
    drive it are in our model: observed ongoing flooding, multi-day antecedent rain beyond what FFG carries, river
    stage, low-rate long duration.
  - Our probability model keys on rates versus FFG. A first guess of 40-57% with no HIGH is the expected limit of the
    design, not a failed gate. The D2b low-CAPE ceiling did not act (precap = final .565).
  - California is the opposite: we are high where WPC expects short-duration 1-2 in totals.
  - Candidate for later study, Day 1 only and research only: an "ongoing impacts / antecedent multi-day QPE" input
    (Stage IV 3-14 day totals, active FFWs at issuance). Not a change now.
- **Day 2, valid 11/20: WPC added a High (afternoon 11/19). Ours:**
  - **00Z Day 2 final .533**, peak 27.0N 80.0W, 4 cells >= 40%.
    - v2.0 raw .674; the low-rate map cut it (precap = final).
    - Section 113 shadow (no maps): pI .64, pU .73, w25 .69, w50 .67.
  - **11/18 00Z Day 3 final .58**, raw .75.
  - **Days 2-3 update (~17Z, 12Z GEFS + 06Z AI, experimental T1+Q).**
    - Day 2 max .69, with a 55% band over Brevard, Volusia, Orange and Seminole (27.9-29.3N, 80.6-81.7W).
    - Model B: base >= 70% on 6 cells, severity max .064 vs tau .40, so HIGH 0 and the display is held at 69%.
  - **Reading.** On Day 2 the probability side reached High range; only the Model B severity gate held it below. The
    shadow targets agree with that probability level.

## Valid 11/18 (12Z 11/18 - 12Z 11/19) on PROVISIONAL UFVS (posted 11/19 20:57Z), scored 2026-11-20
Script: scratchpad v1118.py / v1118b.py (monkeypatch of scripts/audit_final_1104). Output in output/case_v1118/.

**Impact truths.**
- **Broad:** FFW, UFVS report layers, or any IEM flood LSR. On this day 175 of the 181 LSRs were "FLOOD", mostly
  roadway flooding in the Bay Area and Sacramento Valley.
- **Strict:** FFW, LSR flash flood, or a UFVS flash report.

**California (34-41.5N, 124.5-117.5W).** 78 coverage cells, 42 broad-impact cells, 14 strict (11 of them FFW; most
FFWs were LOX overnight on SLO / Santa Barbara County).

| | ours Day 1 | WPC Day 1 |
|---|---|---|
| Area | Moderate 56 cells, Slight 26 | Slight 25 cells |
| Coverage | Moderate .96, Slight .54 | Slight 1.00 |
| Broad impacts | Moderate .71 | Slight .92 |
| Strict impacts | **Moderate .23**, Slight .04 | **Slight .52** |
| POD Slight+ | broad 42/42, strict 14/14 | broad 23/42, strict 13/14 |

- Days 2-3 look the same. Ours: Moderate strict .20 / .29, POD strict 13-14/14. WPC: strict .52 / .63, POD 13 and
  12/14.
- **Reading.**
  - On flash-flood impacts, WPC's tight Slight caught nearly as many events as our broad Moderate, at more than twice
    the hit rate. Our Moderate verified at about Slight level (.2-.3), matching the forecaster's internal 25%.
  - Our broad-impact lead comes almost entirely from roadway-flooding LSRs outside the WPC Slight.
  - Same pattern as 11/11 and 11/13.

**Florida east coast (25-30.5N, 82-79.8W).** 15 coverage cells, 11 broad, 9 strict.
- Day 1: ours Moderate 8 cells, coverage 1.00, strict .50, POD strict 7/9. WPC Moderate 4 cells, coverage 1.00,
  strict .75, POD 8/9.
- Day 3: ours POD strict 9/9 vs WPC 4/9. Ours led at Days 3-5 for this valid day.
- Comparable at Day 1, with WPC tighter.

Re-score at final UFVS.

Caveat (added 11/23, after the forecaster shared the WPC training text, DESIGN_TARGET.md section 5): the strict
measure depends on the LSR type, which is an office reporting choice. The same flooded road can be FLOOD at one office
and FLASH FLOOD at another. Read strict vs broad as a range, not as the right truth. The FFW-only count (11 of the 14
strict cells) is the least office-dependent part.

## Day 1 valid 11/24 (12Z 11/24 - 12Z 11/25): Florida Keys Slight considered, Marginal kept (logged 2026-11-24)
The forecaster issued the 16Z Day 1 update.

**Evidence for a Keys Slight.**
- 12Z HRRR: half-degree cell means 3.6-3.8 in over the Lower and Middle Keys, hourly point maxima about 5 in.
- 12Z RRFS (forecaster's image): Marathon 5.28, Key Largo 2.95, Homestead 1.61, Miami 0.89, Fort Lauderdale 1.06.
  The 06Z RRFS had Marathon 2.07, Homestead 0.39, Miami 0.15, with its main maximum on the Broward and Palm Beach
  coast. The 12Z run shifted the axis southwest onto the Keys and south Miami-Dade, toward the HRRR.
- Ours (00Z, modelb20): 31-32% at the Keys and south Miami-Dade, 25% Broward and Palm Beach (Slight range).
- KEY expects 2-4 in, locally 4-6. MFL Flood Watch (metro Palm Beach, Broward, Miami-Dade) from 00Z 11/25. MLB Flood
  Watch (Treasure Coast, Brevard, Okeechobee) from 06Z.

**Decision: Marginal kept.** The trainer and the shift lead advised it:
- KEY does not issue FFWs in the Keys, so a Keys Slight could verify only on QPE coverage, never on impacts. Expected
  flooding there is nuisance and tidal (king tides).
- The mainland Flood Watches reflect how sensitive the ground is, not expected impacts.

**Why it matters for us.**
- This is the reporting-culture point (DESIGN_TARGET.md section 5) at the forecast step, not only at verification.
- The model has no input for office warning practice. An office or region factor is a Model B / Stage 2 candidate;
  the Keys are a clean test.

**At final UFVS:** check whether the Keys verify on coverage with zero FFWs and zero flash LSRs. That would show
directly how much our coverage scores depend on rain that no one warns on.

**Northern California, same issuance (the forecaster's first ERO, sent about 16Z).**
- **North end:** the Marginal was pulled back to the CA/OR border. MFR had at most about 1 in for southern Curry and
  0.25-0.33 in north of Cape Blanco, with no rain-flood mention; the 12Z HRRR had Curry about 1.2 in at 0.3-0.5 in/hr.
  I suggested trimming to about Cape Mendocino. The forecaster kept Del Norte and northern Humboldt (HRRR about 1 in,
  0.5-0.9 in/hr peaks, possible older burn scars).
- **South end:** the Marginal was pulled out of the immediate Bay Area and now ends around western Marin. The 12Z HRRR had under 0.1 in south of SF through 12Z, about 0.9 in over the
  Marin, SF and Sonoma coast box with 1+ in/hr point rates around 08-10Z, and about 0.3-0.4 in over NE Napa and Lake.
- **Ours (00Z):** 24-36% (Slight range) from Mendocino to Marin, plus 18% on the SF Peninsula. This is our known hot
  regime: low-CAPE, fast Pacific front.
- **At final UFVS:** check whether anything verifies south of the Golden Gate or in SW Oregon (tests the trims), and
  check strict and broad impacts within the remaining Marginal.

**Follow-up, 11/25 (next day's issuances).**
- Day 1 (15:42Z 11/25): 25% along the NC coast into far SE VA; Slight for SE FL/Miami.
- Day 2 (19:49Z 11/25, valid 11/26-11/27): Slight for DE and NJ into NYC.
- On 11/24 all three had been considered and held: Slight at a normal level for the Carolinas, Marginal for metro
  SE FL, and upgrade language only for NYC, pending instability.
- Ours (~17Z 11/24 update) had flagged all three areas:
  - Day 2: Cape Fear 56%, Onslow/Carteret 42%, Upper Keys/Homestead 56%, Broward/Palm Beach 42%.
  - Day 3: central NJ 59%, NYC 53%.
- **At final UFVS:** score the 11/24 version, the 11/25 upgrades and ours for valid 11/25 and 11/26. This
  tests whether the Day 2-3 lead had enough signal to upgrade a day earlier, or whether the shorter-lead CAM consensus
  and instability information were needed.

## Valid 12/01 (12Z 12/01 - 12Z 12/02): Southern California, the first shadow Day 5 case (logged 2026-11-27, before verification)
**At Day 5 (00Z 11/27 run; WPC issued 0705Z 11/27):**

| | Peak | Moderate | Slight | Marginal |
|---|---|---|---|---|
| Current first guess (raw chain) | .69 | 40 cells, LA coast and around | 29 | 221 |
| Impact-scale shadow v3 | .40 | none | 48 | 221 |
| WPC | 25% (LA coast to San Diego) | none | south-central California | central coast to Arizona |

- The shadow and WPC nearly coincide. The raw chain is one category higher.
- Our forecaster's view: the shadow behaved as intended and is a usable first guess (an impression, not a verification claim).

**Question to answer at verification.** Does this end as a MDT-level event, so that the shadow (and WPC's Day 5) were
too low and the raw chain's MDT was right? Or does SLGT-level verify, as the shadow and WPC had it?
- This is the low-CAPE Pacific regime where the raw chain was hot before (11/11, 11/18).
- Track how the shadow, the raw chain and WPC evolve through Days 4..1 (runs 11/28 - 12/01). Note any WPC upgrade to
  MDT and its timing.
- Score on final UFVS (coverage), on FFWs (filtered to FF.W, see the HANDOFF gotcha), and on rain-driven flood LSRs.

## Valid 11/26 (Thanksgiving, 12Z 11/26 - 12Z 11/27): preliminary verification (2026-11-28; provisional UFVS)
**Truth.**
- Coverage: 119 cells, mostly Stage IV > FFG (111).
- Impacts:
  - 2 FF.W, both RAH, issued 08:50Z and 09:40Z (carryover from 11/25);
  - flash LSR: 1 (Cave Spring VA);
  - flood LSRs: 6 (Harrisonburg and Nokesville VA, Waterford Works NJ, Kingston and Bloomingburg NY);
  - impact cells: 13 strict, 23 with flood LSRs.
- The I-95 corridor had widespread rain over FFG (66 coverage cells in VA-SNE) but almost no flash-flood impacts, as
  the WFOs expected (dry soils, fast motion).

**Day 1, SLGT+ (cells / coverage hit rate / impact hit rate, strict and broad):**
- WPC: 47 / .70 / .02 and .15.
- Raw chain: 150 / .55 / .02 and .09. Its MDT is 60 cells, coverage .80, impacts .03 and .15.
- Shadow: 73 / .67 / .03 and .12, no MDT.

**Day 2:**
- WPC SLGT 15 cells (DE / NJ / NYC): coverage .73, impacts .07 and .27.
- Raw: SLGT+ 137, MDT 47.
- Shadow: SLGT+ 85, with an **MDT core of 22 cells: coverage .73, impacts .09 strict / .23 broad**. On strict impacts
  this is the MDT-bust watch item. On I (rain-driven flood LSRs) it is about .23, above the .15 bust floor.

**Day 3:**
- WPC MRGL only (the forecaster's 20Z): SLGT+ coverage POD 0 of 119.
- Raw SLGT+ 98 cells, coverage .57. Shadow SLGT+ 49 cells, coverage .65.

**Reading.** This is a coverage-without-impacts day. WPC's restraint fits the impacts. Both ML products detect far
more of the coverage, but the raw chain's Day 1-3 MDT, and the shadow's Day 2 MDT core, verified on coverage, not on
flash-flood impacts.

**12/01 case update (2026-11-28).**
- **Day 4, valid 12/01 (00Z 11/28 run; WPC 0652Z, MDT 40% proposed on the LA / OC coast):**
  - raw chain .69 MDT, 16 cells on the LA coast;
  - shadow .40 (SLGT; 0 MDT);
  - **shadow before the area rules: .56, MDT.**
- **Day 5 from the 11/27 run:** before the rules, 18 MDT cells at .49; final .40.
- In both runs the D20 MDT small-area rule removed the MDT: each group was under 20 cells.
- **The 12/01 test therefore includes the D20 rule.** If the LA coast verifies at MDT level, D20 cost the call twice.
  That is evidence for an exemption for compact terrain-locked or coastal events in a later, pre-registered version.
  No live tuning.

## Valid 12/02 (12Z 12/02 - 12Z 12/03): SE Arizona (logged 2026-11-28, before verification)
- **WPC Day 5 (0652Z 11/28):** SLGT over SE Arizona, MRGL across southern AZ / NM.
- **Raw chain:** MRGL only, .14.
- **Shadow:** .149 (MRGL). Before the rules it was .26 (SLGT); the S15 SLGT small-area rule removed it.
- **Question:** does SLGT verify? If it does, S15 cost the call.

**12/01 / 12/02 correction (2026-11-28).** The pre-rule numbers above (Day 4 .56 / 24 cells; Day 5 .49 / 18 cells) were recomputed on the laptop. Laptop dryness differs from the cloud's, which changes the calibration in 232 Day 4 cells. The cloud's own outputs show the D20 cap (.399) on **19 cells** (Day 4, 11/28 run; one cell short of the 20-cell rule) and **16 cells** (Day 5, 11/27 run) on the LA / Ventura / OC coast and Inland Empire. The MDT-removed-by-D20 reading stands; the cloud's pre-rule peak is unknown (>= .40). From the next run on, the cloud saves its own pre-rule grid (day{d}_impactov.npz 'pre'; map field fg_imp_pre).

**12/01 Day 4, as issued (WPC 0735Z 11/28).** MDT (40%) along the coast from LA / OC down to San Diego, the earlier
proposal extended south to San Diego. SLGT covers the SoCal deserts and southern / central Arizona, inside a MRGL
reaching southern Nevada. The shadow's pre-rule MDT (laptop recomputation) covered nearly the same LA-OC-San Diego
coastal strip. The published shadow held at .40 (D20 cap on 19 cells); the raw chain had .69 MDT over all of SoCal.

**12/01 WPC reasoning (Day 4 ERD, paraphrased; MDT upgrade).**
- **Synoptic:** an unusually strong low for the latitude, with near-record low MSLP for the time of year (00Z AIFS,
  ECMWF, GFS); a strong jet; IVT pushing PW to about the 99th percentile.
- **Consistency:** above average for a 4-day lead.
- **Ensembles:** ECMWF / AIFS give 50-90% for 2 in over southern CA; AIFS gives 40-60% for 3 in or more.
- **Instability:** CAPE 250-750 J/kg along the coast and from SE CA into AZ.
- **High-resolution:** West-WRF 1-2 in/hr, local event totals 3-7 in.
- **Concern:** orographic enhancement on the Transverse and Peninsular Ranges, with urban and burn-scar flash flooding.
- **Other areas:** SLGT in the interior valleys and southern NV (about 2 in totals, less instability); SLGT into AZ on
  Days 4-5.

**Why D20 disagrees.** The shadow's inputs have no instability or burn-scar term. D20's cool-season bust record (115h:
17 vs 3 without it) is dominated by low-CAPE Pacific events.

**Candidate for later**, a pre-registered round, only if live cases support it: keep compact MDT groups where
instability is real (e.g. GEFS CAPE >= 250 J/kg), and/or add a burn-scar factor.

**Check at verification:** were rates convective? Were the impacts in burn-scar or urban areas?

**12/01 Day 3 (WPC 0619Z 11/29).**
- Internal 55% (upper MDT) on the LA coast, inside a 40% band from the LA coast through OC to San Diego.
- 25% inland over the Mojave / Inland Empire, and SLGT over the SoCal deserts and southern / central AZ.
- **HIGH was considered.** The forecaster reports it is to be discussed on 11/30.
- **Our constraint:** Day 3 HIGH has been off in the live chain since 2026-10-22, so the raw chain tops out at .69 on
  Day 3, and neither it nor the shadow can show HIGH at this lead.

**12/01 Day 3, 00Z 11/29 run (exact cloud pre-rule values for the first time).**
- **Raw chain:** max .69, 52 MDT cells. That includes 29 in the SoCal coast / IE box, plus MDT around Las Vegas and
  Phoenix.
- **Shadow pre-rule:** max .52, 16 MDT cells (12 in the LA-OC / IE box near LA, plus Las Vegas). SLGT covers the SoCal
  coast to the Mojave and southern NV and the Phoenix area.
- **Shadow published:** max .40. **D20 capped 12 cells at .399**, so there is no MDT; 90 SLGT cells.
- **WPC Day 3 (0619Z):** internal 55% on the LA coast, 40% LA to SD.
- **Reading:** the shadow's MDT is smaller and weaker at Day 3 than at Days 4-5, and below WPC's 55%.

## 11/18-11/20 east-central Florida (Brevard HIGH, 11/19 16Z) — reviewed 2026-11-29

**What happened.** A multi-day easterly-flow event under a stationary Gulf upper low. Coastal convergence (925-850 mb
20-30 kt) trained bands along the Space Coast, with PW 1.75-2 in and modest instability. About 10 in fell on the
barrier island south of Cape Canaveral by mid-morning 11/19, with record flooding and water rescues.
- WPC: MDT Day 2 from the 11/17 issuances; MDT at 08Z on 11/19; HIGH (Brevard) at 16Z on 11/19, driven by the
  ongoing impacts.
- Damage-tagged FFWs: 4 cells on 11/18, 4 on 11/19 (MLB).
- Paraphrased from the WPC ERDs / MPDs, 11/17-11/19.

**Ours, in the Brevard / Indian River / St Lucie box (map files):**

| Valid | First guess, max by lead | Shadow before the area rules | Shadow final | WPC 08Z |
|---|---|---|---|---|
| 11/18 | D4 .34, D3 .44, D2 .41, D1 .69 | D2 .40, D1 .66 | D2 .39 (D20), D1 .66 MDT | D3 SLGT, D2-D1 MDT |
| 11/19 | D3 .26, D2 .52, D1 .57 | D2 .43, D1 .58 | **.39 at D2 and D1 (D20 removed the MDT)** | D2-D1 MDT, then HIGH 16Z |
| 11/20 | D3 .58, D2 .53, D1 .69 | — | D3 .49, D1 .75 | D3-D2 MDT, D1 HIGH |

**Reading:**
- **The first guess did well:** SLGT four days out and MDT on Days 1-2.
- **The shadow lost the 11/19 MDT to D20.** The coastal strip is too few land cells for 20. K2 did not rescue it:
  AIFS Single peaked at 1.6 in.
- **A coastal exemption is not supported by the backtest.** Removed coastal groups (60-km neighbourhood < 70%
  land) verified at .17 there, but at .70-.85 out of sample (exploratory, not adopted; see 116.5).
- **HIGH was out of reach:** Model B (GEFS 5-member, 100-yr) peaked at .02 against tau .41. GEFS does not
  resolve a mesoscale coastal-convergence event, and WPC's HIGH was effectively a nowcast.
- **The input that would help is CAM guidance** (WPC cited REFS 8 in+ probabilities >= 50%). We capture REFS for only
  3 days, so there is no training history yet. Building a REFS / HREF archive is a candidate next step.

- 2026-11-29 follow-up to the Florida 11/18-11/20 entry (VALIDATION 120):
  - **REFS:** the archive goes back to 2026-08-13, not about 3 days.
  - **REFS on the removed Day 1-2 MDT groups:** P(24-h > 10-yr) .70-.77, and the groups verified at .62-.86.
  - **REFS adjustment:** one fitted on Aug-Sep data fails out of sample (120.2). The cool-season REFS hindcast is
    the needed input.

- **Watch case: valid 2026-12-01 Southern California (logged 11/29, before the event; verify after the final truth).**
  - **First guess:**
    - MDT .69 over SoCal from the Day 5 run (11/27), Day 4 (11/28) and Day 3 (11/29).
    - Pre-gate the chain was 1.00 at Days 4-5 and .74-.75 at Day 3. That is a broad plateau over the LA / Ventura /
      Kern mountains, the Inland Empire, the Mojave and the Colorado River corridor.
  - **Day 3 HIGH gate:**
    - Day 3 is not HIGH-eligible, so the 36 cells at >= .70 were gated to .69.
    - Model B severity peaked at .46 (San Bernardino Mountains / Inland Empire); the LA basin was .23-.24. 57 cells
      had severity >= the Day 3 tau (.133) and the first guess >= .40. Compare Florida 11/19, which peaked at .02.
  - **D2b:** lowered 28 cells in the eastern Mojave / low deserts (117-115.5W) to .39.
  - **Shadow v3.3, corrected:**
    - Day 3: 28 MDT cells, max .63; 14 of them on the LA / Ventura / OC coast and mountains.
    - Day 4: 24 MDT cells, max .56.
    - The as-issued Day 4 (broken wetness) had no MDT.
  - **Questions for verification:**
    - Was HIGH-level impact reached, and where: coast vs inland?
    - Did D2b wrongly remove MDT in the deserts?
    - Would a Day 3 HIGH gate have helped here?
  - **WPC Day 3 update (ERD 11/29 afternoon, paraphrased):**
    - HIGH added over the San Gabriel / San Bernardino mountains and much of LA / Ventura counties, including the LA metro.
    - MDT broadly expanded through the Inland Empire, Kern / Inyo valleys and Death Valley, into southern NV west of
      Las Vegas; MDT kept over Orange / San Diego.
    - Cited 25-50 yr ARIs in both the mountains and the inland deserts.
  - **Our Day 3 (00Z 11/29) by subregion, against that:**
    - **LA / Ventura:** 8 cells. First guess .69 everywhere (pre-gate .75); Model B severity only .24; shadow max .63, with 7 MDT.
    - **San Gabriel / San Bernardino / IE:** first guess .69 (4 MDT); 2 D2b cuts; severity .46, the highest; shadow max .52.
    - **OC / SD:** first guess .69 (8 MDT); shadow .52 (8 MDT).
    - **Kern / Inyo / Death Valley:** pre-gate up to .75 (9 cells >= .70); D2b cut 8 cells to .39; shadow 2 MDT.
    - **Southern NV west of LV:** pre-gate up to .74; D2b cut 6 of 8 cells, so the first guess has no MDT; shadow max .26.
    - **E Mojave / CO River:** 10 D2b cuts; shadow 4 MDT.
    - So D2b removed MDT where WPC expanded it (Death Valley, southern NV). This is a direct test of the D2b low-CAPE ceiling.
    - Severity puts the high end in the mountains / IE, not the LA basin.

**12/02 Arizona and 12/06 Tennessee (logged 2026-12-02, before verification).**
- **Valid 12/02, Arizona (Phoenix / central AZ) - SLGT for several runs, MRGL on Day 1:**
  - Impact-scale peak .39 with 19-24 cells >= 15% on the 11/29, 11/30 and 12/01 runs (Days 4, 3, 2).
  - 12/02 run (Day 1): pre-rule peak .33 with 9 cells >= 15%; the SLGT small-area rule (isolated SLGT under 15
    cells -> MRGL) made it MRGL (peak .14). The coverage first guess fell .60 -> .38 overnight.
  - Inputs: GEFS max 1.9 -> 1.5 in, AIFS 2.4 in (11/30 run) -> 1.7 in; the 12/02 run's AIGEFS was lagged 18 h with no
    complete members (run DEGRADED). Part of the drop may be the missing input, not a real signal change.
  - **Questions for verification:** did SLGT-level impacts occur (was the SLGT right, or the Day 1 MRGL)? Did the
    small-area rule cost a correct SLGT?
- **Valid 12/06, middle Tennessee / Mid-South - Day 5 MDT:**
  - 12/02 run Day 5: impact-scale MDT on 44 cells, peak .49 near 36.5N 86.5W; coverage first guess peak .69 with
    323 cells >= 15%.
  - Only the second impact-scale MDT at Days 4-5 since 10/14; the first was the 11/28 run's Day 4 for 12/01 (the
    Southern California event, verified HIGH per the forecaster).
  - WPC Days 4-5: SLGT.
  - Caution: Days 4-5 impact-scale categories are not validated against PP v5 (sections 125-128 cover Days 1-3).
  - **Questions for verification:** PP v5 category over middle TN on 12/06; how the MDT evolves in the 12/03-12/05
    runs (dprog/dt, valid-time lock on the map).
- **Update 2026-12-04 (verification, provisional on WPC's preliminary layers):**
  - **12/02 AZ: PP v5 MDT (3 cells, Phoenix area 33.5-34N, 111.5-112W)**, SLGT over 31.5-34.5N, 108.5-112.5W; peak
    PP-I .31, 2 serious reports. So more than our SLGT: the 12/01 run's Day 2 had an MDT of 5 cells right there before
    the rules (pre-rule .67), removed by the MDT small-area rule; Day 1 ended MRGL. Both rule removals cost this case.
  - **Forecaster (2026-12-04):** whether 12/02 is MDT (and 12/01 MDT or HIGH) is still under review, but the Day 1
    MRGL was wrong either way: SLGT at least. Cause: the overnight drop (coverage .60 -> .38; GEFS / AIFS cooled; the run was DEGRADED
    because AIGEFS fell back 18 h to the 06Z 12/01 run, which barely differs from the previous run's input) plus the SLGT small-area rule (9-cell SLGT < 15 -> MRGL). Proposed: re-check the SLGT minimum vs PP v5
    (never done; 115e tuned it on the old truth), West reported separately; separately, a degraded-run guard.
  - **Day 1 chain traced (2026-12-04, from the cloud state; Arizona 31-36.5N, 108.5-115W, cells >= .15 / peak):**
    v1.2 base 32 / .54 -> v2.0 (HRRR) model 34 / .45 -> low-rate regional maps (cool-season West, CAPE < 500; the
    Day 1 HRRR peak rates were well under FFG) 20 / .38 = the published first guess -> impact-scale calibration 9 / .33
    -> SLGT small-area rule 0 / .149 (MRGL). PP v5: SLGT 40 cells + MDT 3. The base models had it; three post-processing
    steps each removed part of it. Guidance near Phoenix: ~1 in 24-h QPF in all four models, 6-h FFG 2.6 in, CAPE ~120.
  - **12/01 SoCal: still PP v5 MDT** (30 cells), peak .695 vs the .70 HIGH line, no CATASTROPHIC tags.
  - **12/06 TN dprog/dt:** Day 5 (12/02 run) MDT 44 cells peak .49; Day 4 (12/03) MDT 48 cells peak .56; Day 3 (12/04)
    no MDT on the map: pre-rule MDT 13 cells peak .54, removed by the Day 3 MDT small-area rule (min 20; would also
    have been removed under the earlier min 15); final peak .39. The coverage first guess fell .69 (125 cells >= .40)
    -> .54 (39 cells) between the 12/03 and 12/04 runs: the inputs cooled and the rule removed what was left.
    WPC: SLGT at Days 3-5. Verification after 12/06.

**12/14 Mid-Atlantic / Northeast and NC / VA, Day 2 from the 12/13 run (logged 2026-12-13, before verification).**
- Impact-scale MRGL+ on 196 cells (35-45.5N, 69-81.5W), SLGT on 32 (central / eastern NC into southwest VA); WPC 08Z
  Day 2 has MRGL on 18 cells in that box and nothing over most of it.
- Guidance in the MRGL area (medians): GEFS 0.9 in, AIFS 0.8 in, 6-h FFG 2.7 in, peak 6-h QPF / FFG .22, CAPE 60 J/kg,
  PW 1.2 in. SLGT cells: GEFS 1.5 in, AIFS 1.0 in, FFG 3.1 in, CAPE 80 J/kg. Rain well under FFG with almost no
  instability: a stratiform setup. The low-CAPE rule only limits cells to SLGT, so it did not act here.
- **Questions for verification:** did any flood impacts or FFG / ARI exceedances occur? If not, this is another
  cool-season eastern over-forecast at the MRGL / SLGT level (see the Southeast cool-season MDT finding, 162-165).

**12/14 central Florida: our MDT at Days 3-2-1, WPC MDT at Day 1 only (logged 2026-12-14, before verification).**
- Ours (impact layer, Florida box):
  - Day 3 (12/12 run): MDT 28 cells, peak .68.
  - Day 2 (12/13 run): MDT 24 cells plus 1 HIGH cell, peak .72.
  - Day 1 (12/14 run): MDT 10 cells, peak .56, 28-29.5N 81.5-83W.
- WPC:
  - no MDT in the 08Z / 20Z Day 3 and Day 2 outlooks;
  - MDT across central Florida on Day 1 (per the forecaster).
- Day 1 guidance in our MDT area (medians):
  - HRRR 24-h QPF ~4.7 in (5 in or more at the top of the map's scale; the 00Z HRRR had a foot locally per the
    forecaster);
  - AIFS 2.7 in, GEFS 1.7 in;
  - CAPE 760 J/kg, PW 1.9 in;
  - 6-h FFG 5 in or more, peak 6-h / FFG .27.
  - A convective event, not the low-instability regime of 174.
- The 166 operating point (rolled back 12/13) would have removed the Day 2 and Day 3 MDTs (P_M ~.22 at Day 2).
- The Day 2 HIGH cell was likely too hot even if MDT verifies.
- **Questions for verification:** does PP reach MDT over central Florida, and where? Was our 2-day lead on the MDT right?

**12/12 Louisiana: SLGT that likely busted, for WPC and for us (logged 2026-12-14, before final verification).**
- WPC: SLGT at Day 1 (08Z and 16Z); the forecaster's early read is that it did not verify.
- Ours:
  - Day 1 impact layer: peak .41 (one MDT-level cell), SLGT on 21 cells in 29-33N, 89-94W.
  - The next day's window (valid 12/13): still SLGT on 13 cells at Day 2, while WPC went MRGL, then none.
- **Questions for verification:** PP over Louisiana for 12/12 and 12/13. If both are below SLGT, this is a case where
  the model was as hot as WPC's upgrade, or hotter, and stayed hot a day longer.

**12/15 south / central Florida, Day 2 from the 12/14 run: WPC SLGT, ours MRGL (logged 2026-12-14, before verification).**
- WPC 08Z Day 2: SLGT on 20 cells, 24.5-28.5N, 80-82.5W. Ours: MRGL at most (published max .14).
- Our chain in WPC's SLGT:
  - coverage first guess median .075, max .23 (14 SLGT cells in Florida);
  - impact calibration median .03, max .15;
  - after rules max .14.
- Guidance in WPC's SLGT (medians):
  - GEFS 1.9 in, AIFS 1.0 in, AIGEFS 1.3 in;
  - CAPE 40 J/kg (max 640), PW 1.4 in;
  - 6-h FFG ~4.9 in, peak 6-h / FFG .18.
- Context:
  - 30-day rain is about 1.5-2.5x normal there (the map's wetness layer).
  - The Miami-area urban share reaches .66.
  - Day 1 HRRR QPF in this area: median .7 in, max 2.3 in.
- The forecaster's read of WPC's reasons: continuation from Day 1, urban areas, and areas made sensitive by heavy November
  rain.
- Structural gap: the model's Day 2 FFG and antecedent inputs are from 00Z on the run day, so Day 1's forecast rain
  cannot lower Day 2's effective FFG.
- **Questions for verification:** PP over south / central Florida on 12/15 (was SLGT needed?), and whether any impacts
  fell in the urban southeast coast.

## Open November and December cases scored on final observations (2026-12-24)
Truth: PP v5.4 as shown on the map, all 13 days final. Ours: the impact-scale map in the fall table (`data/processed/s205/fall.npz`, made 12/23, before the REFS and West Coast steps went live). Boxes are half-degree land boxes.
"S 48 (43)" = 48 boxes at Slight or higher, 43 of them Slight or higher in PP; "M" the same for Moderate. D5 to D1 = lead day. WPC's issuances were not scored here.

| Valid, area | boxes | PP Marginal / Slight / Moderate | UFVS / warned boxes | ours |
|---|---|---|---|---|
| 11/17 E-central and SE FL | 57 | 12 / 11 / 0 | 4 / 4 | D2 S 1 (1), nothing on the other days |
| 11/18 California | 257 | 49 / 67 / 16 | 68 / 11 | D5 S 11 (11); D4 S 49 (45); D3 S 48 (43), M 25 (13); D2 S 55 (53), M 26 (14); D1 S 57 (56), M 20 (10) |
| 11/18 E-central and SE FL | 57 | 14 / 24 / 5 | 15 / 9 | D5 none; D4 S 1 (1); D3 S 9 (9); D2 S 3 (3); D1 S 16 (13), M 3 (2) |
| 11/19 E-central and SE FL | 57 | 20 / 27 / 5 | 11 / 9 | D5-D3 none; D2 S 14 (14); D1 S 15 (15), no Moderate |
| 11/19 S and central CA | 145 | 38 / 49 / 14 | 37 / 12 | D5 S 35 (33); D4 S 16 (15); D3 S 39 (29), M 27 (7); D2 S 51 (41); D1 S 33 (26), no Moderate |
| 11/20 E-central and SE FL | 57 | 36 / 12 / 3 | 9 / 4 | D5-D4 none; D3 S 8 (7), M 1 (1); D2 S 12 (8), M 4 (1); D1 S 13 (11), M 7 (3) |
| 11/21 SE coast | 73 | 0 / 0 / 0 | 0 / 0 | D1 S 2 (0) |
| 11/24 FL Keys and tip | 6 | 0 / 0 / 0 | 0 / 0 | Marginal |
| 11/24 Curry; Del Norte - Humboldt; Mendocino - Marin; south of the Golden Gate | 12; 14; 20; 7 | 0; 0; 8 Marginal; 3 Marginal | 0; 3; 8; 0 UFVS, none warned | D5 S 1 (0) in Del Norte - Humboldt, else Marginal or less |
| 11/25 NC coast and SE VA | 46 | 8 / 38 / 0 | 28 / 15 | D5-D4 none; D3 S 23 (23); D2 S 15 (15); D1 S 31 (31) |
| 11/25 SE FL | 13 | 8 / 5 / 0 | 4 / 0 | D3 S 3 (3); D2 S 4 (4); D1 S 7 (5), M 4 (0) |
| 11/26 DE - NJ - NYC | 28 | 28 / 0 / 0 | 14 / 0 | D4 S 15 (0); D3 S 21 (0); D2 S 19 (0), M 13 (0); D1 S 18 (0), M 8 (0) |
| 12/02 SE Arizona | 35 | 1 / 31 / 3 | 1 / 1 | D5 S 8 (8); D4 S 13 (13); D3 S 12 (12); D2 S 9 (9); D1 none (max .15) |
| 12/12 Louisiana | 90 | 0 / 0 / 0 | 7 / 0 | D2 S 2 (0); D1 S 15 (0) |
| 12/13 Louisiana | 90 | 0 / 0 / 0 | 5 / 0 | D3 S 1 (0); D2 S 19 (0); D1 S 2 (0) |
| 12/14 S and central FL | 36 | 14 / 10 / 0 | 3 / 2 | D5 S 10 (8); D4 S 15 (10); D3 S 14 (10), M 5 (0); D2 S 13 (10), M 2 (0); D1 S 7 (7), M 1 (0) |
| 12/15 S and central FL | 36 | 0 / 0 / 0 | 2 / 0 | Marginal |

- **Questions answered:** the Keys on 11/24 verified on nothing, not even UFVS, so they are no example of coverage without warnings. Nothing verified in Curry County (the trim held); south of the Golden Gate PP has Marginal in 3 of
  7 boxes without UFVS. The SE coast Slight for 11/21 did not verify. 12/12 and 12/13 in Louisiana are below Marginal in PP: our Slights busted, and stayed a day longer. 12/15 in Florida needed no Slight.
- **NJ / NYC, 11/26:** Marginal in every box, no warnings, and we had up to 13 Moderate boxes on Day 2 and 8 on Day 1. Same area as 12/24, also in the cool season: put the two side by side in the storm review.
- **East-central Florida, 11/17-11/20:** Moderates in PP on three days running; nothing from us on Days 4-5 and too little on Day 1.
- **SE Arizona, 12/02:** Slight on Days 5-2, then dropped on Day 1, while PP has Slight or higher in 34 of 35 boxes. Part of the Day 1 loss is in the raw first guess
  (median .20 to .09, max .62 to .46 from Day 2 to Day 1); 4 boxes were still at Slight (max .33) after the impact calibration,
  and the area rules, which drop small areas, removed them. The midday Day 1 update had 6 Slight boxes again (max .39).
- **California, 11/18-11/19:** Slights good at every lead; the Moderates on Day 3 were too large (13 of 25 and 7 of 27 boxes right).

### The same cases with today's chain (2026-12-24; `python -m scripts.s263_fall_cases table`)
The table above is a replay with the chain of 12/22, not what the site showed on the day (NJ / NYC, Day 3 for 11/26: 16 Moderate boxes on the site, none in the replay). "Now" adds the West Coast and REFS steps that went live on 12/24. Caveat: both steps were built with days that include these cases.

| All eleven area-days, Days 1-3 | drawn | right | false | missed | threat score |
|---|---|---|---|---|---|
| Slight or higher: site / 12/22 / now | 639 / 594 / 606 | 473 / 445 / 459 | 166 / 149 / 147 | 439 / 467 / 453 | .439 / .419 / .433 |
| Moderate: site / 12/22 / now | 171 / 142 / 82 | 51 / 51 / 31 | 120 / 91 / 51 | 87 / 87 / 107 | .198 / .223 / .164 |

- **NJ / NYC, 11/26:** Day 3 fixed (16 -> 0). Days 1-2 not: 8 and 13 Moderate boxes, none right. The rain was there (GEFS mean 1.2-1.7 in, 1.8 in fell) with no instability (CAPE under 101); the model reads that rain as a Moderate, and REFS did not (odds over guidance about .15).
- **East-central Florida, 11/18-11/20:** the global models had .1-.3 in on Days 4-5 where up to 6.9-8.8 in fell. No rain forecast to work with, so no step on the finished map can fix that. Days 1-2 have slightly better Slights than before.
- **SE Arizona, 12/02:** not fixed on Day 1. GEFS cut its rain from .94 in (Day 3) to .42 in (Day 1). The small-area rule that removed the last 4 boxes is right in general: in the interior West, October to May, the Slights it removes verify 21% of the time against 52% for those it keeps. Left as it is.
- **California, 11/18-11/19:** the false Day 3 Moderates for 11/19 are gone (27 -> 0), but so are the right ones, and the Day 1 Moderate for 11/18 (20 boxes, 10 right) is lost.
- **NC coast, 11/25:** the REFS step makes the Slights smaller (Day 3 23 -> 10, Day 1 31 -> 25, all right). **Louisiana:** 12/12 Day 1 worse (15 -> 21 false Slights), 12/13 better (Day 2 19 -> 5).
- **With REFS allowed to change Moderates too (not live, VALIDATION 263-264; tables without the scored month):** 143 Moderate boxes, 78 right, against 82 and 31 now; NJ / NYC 13 -> 4 on Day 2 and 8 -> 0 on Day 1; California 11/19 gets 27 of 31 right.
