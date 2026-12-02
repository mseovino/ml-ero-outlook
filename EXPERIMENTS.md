# Experiment log

All numbers: **2025 forward test** (models never saw 2025 in training, early stopping, label calibration or
climatologies), scored against WPC UFVS observations, Brier skill score vs smoothed per-gridpoint monthly
climatology. WPC = 08Z Day 1–3 ERO with each category given its best possible probability (recalibrated in-sample).
Scored days: 2025 days present in the UFVS archive (~93%).

| Model | Day 1 | Day 2 | Day 3 | Notes |
|---|---|---|---|---|
| WPC ERO (best-case calibration) | 0.090 | 0.062 | 0.043 | baseline |
| v2 (31-member GEFS, MRMS labels), clean | 0.097 | 0.080 | 0.057 | labels calibrated Jun–Dec 2024 only |
| v2 + v2 (different seed) | 0.099 | 0.081 | 0.059 | averaging alone helps little (corr 0.965) |
| v3 (ctl + 5-member, Stage IV labels), 2002–2024 | 0.094 | 0.076 | 0.052 | reforecast + operational |
| v3 trained 2021+ only | 0.092 | 0.074 | 0.052 | reforecast years add ~0.002 |
| v2 + v3 (2021+ only) | 0.104 | 0.085 | 0.062 | |
| **v2 + v3 blend (candidate)** | **0.105** | **0.087** | **0.063** | 50/50 fixed in advance |

Candidate robustness (blend − WPC best-case Brier): 30-day block-bootstrap P(better) 99.6% / 100% / 100%;
holds without the 10 biggest event days (98.9% / 100% / 99.95%); wins 10/12, 12/12, 10/12 months; better in both
cool and warm seasons. Warm season BSS 0.072 / 0.049 / 0.029 vs WPC 0.064 / 0.038 / 0.017.

## What we learned

1. **Label definition is the biggest lever.** MRMS labels calibrated to UFVS coverage per region turned a model that
   lost to WPC in the West into one that wins there.
2. **Diversity beats more of the same.** v2 and v3 differ in labels (MRMS vs Stage IV) and features (31-member mean
   vs control + 5 members); blending them beats either alone by ~0.006–0.008 BSS, about 3× what re-seeding gives.
3. **Extra reforecast years help only slightly** on an average year (~0.002 BSS). They may matter more for rare
   MDT/HIGH events, which one test year can't measure.
4. **UFVS archive gaps skew toward big events** (missing days average WPC max category 2.6 vs 1.5). Scored with
   our own labels, the blend's margin over WPC is larger on those days, so the gaps do not appear to favor the ML.
5. **Day 1 is the closest race**, as expected: forecasters have CAMs and observations the GEFS-only model lacks.

## Files

- Predictions: `data/processed/v3/*_pred.parquet`; verification reports: `output/verification_ufvs_*_test2025*.md`;
  robustness: `output/robustness_*_test2025.txt`; case maps: `output/case_blend2025_*.png`.
- Sealed 2026 predictions (not scored): `output/sealed_2026/` (see `SEALED.json`).

## Days 1-5 model (2026-10-07)

v2 + v3 retrained with lead days 1-5 (GEFS extension to f132), 50/50 blend, 2025 forward test, full UFVS truth
(`scripts/score_d15.py`, 14-day block bootstrap):

| Day | BSS Days 1-5 model | WPC best-case | P(model > WPC) | v1.0 (Days 1-3 model) | P(new > v1.0) |
|---|---|---|---|---|---|
| 1 | 0.105 | 0.091 | 100% | 0.108 | 0% |
| 2 | 0.088 | 0.062 | 100% | 0.091 | 0% |
| 3 | 0.065 | 0.043 | 100% | 0.066 | 23% |
| 4 | 0.049 | 0.021 | 100% | | |
| 5 | 0.032 | 0.008 | 100% | | |

Decision: keep v1.0 for Days 1-3 (the Days 1-5 model is slightly but consistently worse there); use the Days 1-5 model
for Days 4-5 only. Caveat: the UFVS archive gaps (63 days, biased to big events) apply here too.

## Forecast antecedent feature (2026-10-07) — NOT adopted

GEFS 5-member forecast QPF for the outlook's earlier days (mean, member max/std, previous day, P>1in, nbhd max) added
to v3; blended 50/50 with unchanged v2; 2025 forward test vs v1.0 (`scripts/eval_ante.py`, VALIDATION.md §10 rules).
Full UFVS: Day 2 0.0910 -> 0.0920 (P 94%), Day 3 0.0660 -> 0.0674 (P 98%), 9/12 months, and it *helped* on the days
GEFS's earlier-day QPF was worst. FFG-only: no change (P 51% / 40%, 6/12 months) -> fails rules 1-2. Gain too small
and not robust to the truth definition. Output in output/ante_eval/.

## UFVS from WPC "Verification Only" images (2026-10-07) — rejected as truth

Digitizer `ero/ufvs_img.py` (Mercator fit < 0.5 px). Against GeoJSON truth on 40 days: IoU 0.80-0.84, SLGT ring FC
error 0.03-0.05 per day (scorer-vs-WPC tolerance is ~0.01-0.02). Overlapping symbols and marker size limit it. Not used
to fill the 63 missing days; usable at most as a rough sensitivity check.

## Underdispersion check (2026-10-07) — `scripts/dispersion_check.py`

Split by GEFS 31-member agreement (share of members > 1 in, 5x5 neighbourhood max), masked full UFVS:
- v1.0 is *under*-confident when members agree (> 70%): forecasts 15-40% verify 41-48%, forecasts 40-70% verify
  82-83% at Days 1-3. When members disagree (<= 30%) its rare 40-70% forecasts verify only 7-29%.
- v1.1-style stack (held-out months, before the isotonic step) removes most of this: in the "agree" group 15-40%
  forecasts verify ~25%; in the "disagree" group 40-70% forecasts verify 41-43% (Days 1-2). Top bins in the "agree"
  group remain somewhat overconfident.
- Candidate for v1.2 (pre-register first): GEFS member agreement as a stacking input.

## Frozen-precip proxy for pre-MRMS training years (2026-10-08) — `scripts/phase_proxy.py`

Graded against MRMS frozen share (> 50%) on 76,412 heavy-rain cells (Stage IV >= 25 mm), Oct-May, 2021-2024.
Chosen rule: frozen if GEFS control 2-m temperature weighted by when its Day 1 precipitation fell is <= +0.5 C:
recall 87%, precision 83%, flags 9.1% of cells vs MRMS 8.7%. Adding 850-mb temperature raises recall but costs more
precision. Use: mask 2002-2020 training labels with this rule; 2021+ uses MRMS directly.

## AI ensembles at Days 4-5, first look (2026-10-08)

Days 1-5 model (2025 forward test) stacked with AIFS ENS + AIGEFS, leave-one-month-out, Jul-Dec 2025 (177 days),
masked full UFVS, continuous probabilities: Day 4 BSS 0.029 -> 0.053, Day 5 0.018 -> 0.034 (6/6 months, P 100%);
WPC best-case 0.006 / -0.009. Small sample; a v1.2 candidate. Also fixed a numpy int8 overflow in day_fhrs that would
have broken Day 5 forecast hours for int8 lead days (ero/config.py, ero/stack.py).

## Florida check (2026-10-08) — `scripts/florida_check.py`

Florida peninsula (S of 30.75N, E of 83.5W), 2025-26, masked full UFVS. WPC MRGL verifies 5-6% (rest of CONUS ~10%),
SLGT 10-16% (rest ~28%); 49-67% of FL flood cells fall outside any WPC area (rest 24-39%), similar for the ML.
ML SLGT verifies 19-31% in FL. Event rate FL 1.3% vs 1.9% elsewhere. Open question: does UFVS under-observe Florida
flooding (high FFG, urban flooding not reported)? Forecasters perceive WPC as conservative over Florida.

## Days 4-5 live (2026-10-08)

Days 4-5 added to the nightly live archive (`scripts/live_d45.py`, called from live_archive; also scored by
score_live, WPC Day 4-5 fetched from IEM). Fair-format 2025 forward test on the masked, recovered truth: Day 4 ML-cat
.056 vs WPC best .039 (wins 64% of days, P 100%); Day 5 .033 vs .024 (64%, P 92%).
Caveat found: the v3 Days 1-5 run used models/pwat_clim3.npz, which by then held the FINAL climatology (through 2025),
so its 2025 test saw a PWAT normalization that includes 2025 (a predictor's monthly mean/std, not labels; expected
effect tiny). The live Days 4-5 use the same file for consistency; the next retrain uses a strictly forward one.

## v1.0m retrain (masked labels + forward climatologies + Days 1-5) — NOT adopted (2026-10-08 07:14)

Fair categorical BSS, 2025 forward test (current -> retrain): full masked UFVS D1 .1216->.1199, D2 .1000->.0982,
D3 .0752->.0732, D4 .0557->.0560, D5 .0332->.0327; FFG-only masked D1 .1102->.1101, D2 .0934->.0906 (P worse 91%),
D3 .0715->.0685 (91%), D4 .0551->.0541, D5 .0330->.0319. Fails section-16 rules 1-2.
Diagnosis: the change bundled the label mask with Days 1-5 joint training; the Days 1-3 loss matches the earlier
cost of Days 1-5 training (~0.002-0.003 vs v1.0), while Days 4-5 (like-for-like vs the old Days 1-5 model) are about
even, so the mask itself looks roughly neutral. Next: masked labels with Days 1-3-only training vs v1.0 (clean ablation).
v1.2 proceeds on the current base (v1.0 for Days 1-3, Days 1-5 model for Days 4-5).

## GEFS vs AI ensembles when they disagree (2026-10-08) — `scripts/ai_vs_gefs_disagreement.py`

Disagreement = 1 - spatial correlation of GEFS P(>1in) vs AIGEFS P(>1in) (5x5 nbhd max), per (init, lead), 694
Days 1-3 / 597 Days 4-5 maps, Jul 2025-Oct 2026, each source isotonic-calibrated (LOMO), fair categorical BSS:
Days 1-3: agree GEFS .031 / AIGEFS .032 / AIFS .039 (AIGEFS wins 51% of days); middle .018/.025/.023 (62%);
strongly disagree .008/.019/.017 (70%). Days 4-5: all near zero, same lean (51-56%).
=> When GEFS and the AI ensembles disagree, the AI ensembles verify better ~70% of the time at Days 1-3. v1.2 weights
AI inputs by a fixed amount, so GEFS placement dominates on such days (e.g. 2026-10-09 Day 2, 25% edge at 32.5N vs AI
~34N). v1.3 candidate: disagreement measure + its interaction with the AI inputs (pre-register first).

## When does GEFS beat the AI ensembles? (2026-10-08, exploratory) — `scripts/when_gefs_wins.py`

Upper-half GEFS-AIGEFS disagreement, Days 1-3 (627 maps; AI wins 65%). Only clear signal: season — warm (May-Sep)
AI wins 69% (n=461), cool (Oct-Apr) 52% (n=166). Day 1 57% / Day 2 71% / Day 3 66%. AI-AI agreement (67 vs 62%), GEFS
confidence (67 vs 63%), AIGEFS spread, TC presence: small/no differences. West n=29 too small.

## v1.3 (disagreement x season weighting) — did NOT pass section 18 (2026-10-08 13:50)

Fit-period LOMO Days 1-3: v1.2 .0964 -> v1.3 .0970 (P better 82% < 90%); upper-half disagreement days .0681 -> .0678
(no gain where intended); Days 4-5 slightly worse on the fit period; held-back mean .0769 -> .0775; reliability fine.
Likely reason: the disagreement measure is one domain-wide number per map, while the useful disagreement is local
(placement of a rain-shield edge). Next attempt (only as a single pre-registered test, ideally with more AI history):
a cell-level AI-minus-GEFS difference and its interaction. v1.2 remains the experimental model.

## v1.2 high-probability bins (2026-10-08) — `scripts/high_bins_v12.py`

Held-back Jul-Oct 2026 (forecast -> observed): Day 1 25-40% .30->.36, 40-55% .46->.47, 55-70% .60->.60 (344 cells /
23 days), 70%+ .78->.76 (33 cells / 5 days). Day 2 40-55% .46->.51, 55-70% .64->.70 (7 days), 70%+ 4 cells / 1 day.
Day 3 55-70% .58->.58 (11 days), 70%+ 6 cells / 3 days .67. Days 4-5: 55%+ almost never issued.
=> Through 55-70% v1.2 is calibrated (mid bins slightly under-confident in the warm season). 70%+ is well supported
only at Day 1; at Days 2-5 it rests on 12-19 fit-period days and is essentially untested out of sample (e.g. the
2026-10-09 Day 2 Panhandle core at 70-78%). Track top-bin hit rates live; any top-end shrinkage needs its own
pre-registered rule.

## v1.4 (rates / local extremity) — passes section 19, candidate only; calibration-tail problem found (2026-10-08)

Fit-period Days 1-3 .0964 -> .0979 (P 100%), no lead worse; held-back Jul-Oct 2026 D1 .1228->.1262, D2 .1022->.1058,
D3 .0738->.0765, D4 .0550->.0554, D5 .0306->.0321; TC days .0694->.0706; held-back 55%+ bin not more overconfident.
Largest new weights (Day 2): AIGEFS mean peak 6-h amount +1.36/in; observed 72-h rain x P(peak 6-h > 1 in) +0.95.
Applied to 00Z 2026-10-08 Day 2: 20 cells >= 70%, max 1.00 (v1.2: 1 cell, max 0.78). Cause of the 1.00: the isotonic
map's top block (raw > ~0.96 -> 1.0, both v1.2 and v1.4) rests on a handful of fit-period cases. Not switched live.
Next: pre-registered tail rule (merge isotonic top blocks supported by < N days), applied to v1.2 and v1.4.

## Calibration tail rule (section 20) — v1.2 keeps uncapped, v1.4 adopts the cap (2026-10-08)

v1.2: capping (tops 0.75/0.71/0.66/0.64/0.49) leaves held-back BSS unchanged but makes the held-back 55%+ bin less
reliable at Days 1-3 (D3 |fc-obs| .011->.076) -> rule says keep uncapped. v1.4: tops 0.80/0.76/0.76/0.64/0.54,
held-back BSS same or better at every lead, 55%+ bin more reliable at Days 1-3 -> `stack_v14c.json`.
00Z 2026-10-08 Day 2 cells >=5/15/25/40/55/70%: v1.2 162/75/40/25/6/1 (max .78); v1.4c 164/71/45/32/25/22 (max .76).
So the cap removes the 1.00 but v1.4c is still much broader in its high end than v1.2 on this case — the rate features
(AIGEFS 6-h peaks x wet soils) push a wide area to the top block. Archived nightly as experimental, scored live.

## Why v1.4c is so high on the 2026-10-09 Day 2 (Isaias) — informal diagnostic (2026-10-08)

Day 2 top block (raw >= .70 -> .76): 44 fit-period days, mostly Dec 2025 / Nov-Feb cool-season events; 1 TC day.
Oct 8 cells >= 70% are pushed mainly by observed 72-h rain x AIGEFS P(peak 6-h > 1 in) (2.6 vs 0.5 typical of
top-block training cells, +2.0 logit) while almost no AIGEFS member exceeds the local 6-h 5-yr ARI.
Training support (Day 2, fit period): wet-soil x rate >= 2 occurred on 8 days, ALL Dec 8-25 2025 (observed .82);
>= 1.5 together with ~no member over local 6-h ARI: 1 cell, did not verify. => v1.4c's Isaias top end is linear
extrapolation from cool-season events; not trustworthy for fast-moving TCs. Fix candidates (need pre-registered
rules): long-history TC calibration via the GEFS-only base; in TC cases do not exceed v1.2 (scripts/why_v14_d2.py,
scripts/ante_rate_support.py).

## Landfalling TCs: how much verifies? (2026-10-09, scripts/tc_coverage.py, scripts/tc_wpc_check.py)

TC days 2021-2026 with the centre over/near CONUS land (HURDAT2 + 2026 b-decks); truth = masked UFVS (Jun 2024+)
or the MRMS stand-in (2021-24). WPC 08Z Day 1 areas on the 31 bigger days: SLGT verified .24 pooled (3164 cells);
MDT .67 pooled (775 cells; 14 of 26 days >= .70; UFVS-only .78 over 11 days); HIGH .93 (186 cells, all 11 days
>= .70). Fast movers verified high too (Idalia 8/30 17.5 kt MDT .81; Beryl 7/8 16.4 kt MDT .85; Helene 9/26 25 kt
MDT .82, HIGH .97; Milton 15.8 kt MDT .71). Exceptions: Claudette .19, Ian 9/28 .06 (MDT ring outside HIGH),
Ian 9/30 .26, Nicholas .46, Francine .59.
=> By the verification metric (exceedance within 40 km), TC cores often verify at >= 70% coverage even under a WPC
MDT. The ML's 70%+ Isaias core is therefore not implausible as a coverage probability; the MDT-vs-HIGH call carries
impact/decision meaning the metric does not measure. Hilary 2023 (EP) shows 0 verified (MRMS stand-in weak in the SW).

## West vs East high-bin reliability, held-back Jul-Oct 2026 (2026-10-09, scripts/west_reliability.py)

Frozen v1.2 / v1.4c on the held-back months (West = west of 105W). v1.2 West is UNDER-confident at Days 1-3:
D1 25-40% fc .30 obs .44 (38 d), 40-55% .45 -> .57 (21 d); D2 25-40% .31 -> .42, 40-55% .46 -> .58 (12 d);
D3 25-40% .32 -> .40 (24 d), 40-55% .44 -> .53 (6 d). East is close to calibrated (e.g. D1 40-55% .47 -> .47).
55%+ in the West at Days 2-5: 0-6 cells, untested. Caveat: held-back = monsoon season; Oct cool-season West
setups barely sampled. User's view (Oct 9): v1.2 too hot out west by Day 3 (57% vs WPC 25%).
WPC's own 08Z categories, observed frequency (masked full UFVS), Jul 2025 - Oct 2026 (scripts/west_wpc_rates.py):
Jun-Sep West ~ East (D1 SLGT .25 vs .27, MDT .46 vs .53). Oct-May the West verifies about twice as often:
D1 MRGL .23 vs .12, SLGT .37 vs .28; D3 MRGL .25 vs .12, SLGT .42 vs .18 (MDT 12 cells, 1.00).
=> In cool-season West setups the truth fires far above WPC's nominal ranges: either WPC is conservative there or
the truth is lenient there (low local ARI thresholds, ST4 in complex terrain). Same pattern as TC cores: forecaster
judgment and the coverage metric diverge in specific regimes. Next: reports-only (LSR/USGS) truth by region/season.

## Reports-only truth (LSR + USGS within 40 km) vs full truth (2026-10-09, scripts/reports_check.py, reports_tc_days.py)

Reports depend on population/gauge density, so the comparable number is reports/full.
- WPC Day 1 categories: Jun-Sep West ratio .03-.10 vs East .12-.21 (desert monsoon: rainfall layers fire, few reports);
  Oct-May West .25-.42 vs East .14-.19 (cool-season West, mostly populated CA, well backed by reports).
- Frozen v1.2 held-back (Jul-Oct 2026) bins: West ratio .03-.09 vs East .13-.16.
- Big TC days 2024-26, WPC Day 1 areas pooled: SLGT .27, MDT .34, HIGH .33 — about twice the non-TC ratio (~.17).
  Reports in WPC MDT areas .25 vs HIGH .31.
=> TC cores: the high coverage is real impacts, not a truth artifact. Summer desert West: the truth is mostly
rainfall-layer exceedance (or under-reported). Cool-season West: backed by reports. The Oct 11-12 Great Basin case
falls in the sparse-report regime.
Correction (2026-10-09): scripts/west_reliability.py and part 2 of scripts/reports_check.py used the live
stack_v12.json, whose logistic was refit on all months incl. the held-back ones (calibration map was out of sample,
the coefficients were not). Redone out of sample in scripts/fit_v12r.py.

## v1.2R regional calibration (section 22) — does NOT pass; v1.2 stays (2026-10-09)

Out of sample (both refit on the fit period). Held-back BSS better at every lead (D1 .1228->.1292, D2 .1020->.1076,
D3 .0740->.0810, D4 .0551->.0603, D5 .0308->.0372; mean .0770->.0831), but fails: 40%+ reliability worse in MDWST
D1 and PLAINS D3, and the early-high-end rule at Day 4 (hits 59 -> 0; regional maps flatten NE/SE/MDWST below 40%).
What the regional split shows about v1.2 (held-back, 40%+ bin, fc vs obs):
  SE overconfident: D1 .52 vs .22 (11 d), D2 .47 vs .24 (8 d), D3 .49 vs .05 (5 d)   <- matches the Florida misses
  NE D1 overconfident .53 vs .44; PLAINS under-confident D1 .53 vs .63, D2 .48 vs .60
  WEST under-confident D1 .52 vs .65 (15 d), D2 .45 vs .54 (8 d), about right D3 .46 vs .47 (4 d)
=> The skill gain comes mostly from cutting SE/NE false alarms; full per-region isotonic maps are too flat on
one year of data. Next candidate (needs its own rules): one logit shift per region group and lead (keeps sharpness).

## v1.2S regional logit shift (section 23) — does NOT pass; v1.2 stays (2026-10-09)

Shifts (logit, shrunk): WEST +0.24..+0.29 (warmer), SE -0.25..-0.31, NE -0.14..-0.25, PLAINS -0.04..-0.09,
MDWST +0.07..+0.09; nearly the same at every lead. Held-back BSS better at every lead (mean .0770 -> .0831, same mean
as v1.2R by coincidence; per-lead values differ). Fails 40%+ reliability in several groups (mostly by .01-.04) and the
early-high-end rule at Day 4 (hits 59 -> 31, false alarms 68 -> 37).
Key: the held-back SE 40%+ bin stays badly overconfident (D1 .49 vs .19, D2 .45 vs .15) because the fit-period SE
shift is mild — the SE problem is a summer (Jul-Oct) one and the fit period has one summer. The West is shifted
WARMER by its own data.
Note on method: two variants have now been tried on the same held-back months; further variants on them would make
that period a tuning set rather than a test. Further regional/seasonal calibration waits for new data (live season
or a fresh held-back period), with rules written first.

## FFG signal diagnostic before v1.5 (2026-10-10, ero/ffg.py, scripts/ffg_signal.py)

WPC 5-km FFG mosaic (00Z of the init day; complete Oct 2024 onward, 364/364 fit-year days) -> 0.5 deg medians.
v1.2 leave-one-month-out predictions on the fit year (held-back months untouched), split by terciles within region.
- 6-h FFG level alone: weak (a few points). Rest: low FFG verifies ~2-5 pts above, high FFG ~2 below.
- AIGEFS mean peak 6-h / 6-h FFG: strong. Low-ratio cells are over-forecast (Rest 25-40%: fc .29 obs .15; SE 15-25%:
  .17 vs .10); high-ratio cells verify at or above forecast (Rest 40%+ .48 vs .48; West 25-40% .32 vs .43, 40%+ .57
  vs .67).
- West: almost all high West forecasts are high-ratio (3918 of ~4000 cells at 40%+) and under-forecast -> an FFG-ratio
  input would make the West hotter on balance, consistent with the truth there (report caveat still applies).
- SE 40%+ over-forecast is NOT explained: high-ratio SE cells at 40%+ verify .33 vs .52. FFG will not fix the
  SE summer high end.
=> v1.5 with FFG ratios should trim low-ratio false alarms (mostly in the 5-40% bins, Rest/SE) and warm high-ratio
West cells; it does not address the SE top end.

## Is the West truth inflated? Stage IV hits vs MRMS FLASH, by region (2026-10-11, scripts/west_truth_check.py)

561 UFVS days (Jun 2024+) with MRMS FLASH day files; Stage IV layers (ST4 > FFG or > 5-yr ARI, frozen-masked) vs MRMS
FLASH ARI >= 5 yr or QPE/FFG >= 100% (>= 5 exceeding 1-km pixels per 0.1-deg box, 40 km).
Share of Stage IV hit cells also flagged by MRMS: Rest 87% / 82% (Jun-Sep / Oct-May), Southeast 85% / 80%,
West 83% / 22%. MRMS-flagged cells that are Stage IV hits: West summer only 21% (MRMS flags 4x more cells).
Reading, with the reports check (2026-10-09): West summer hits are confirmed by an independent analysis (83%) and
the UFVS is if anything more conservative than MRMS there -> low report ratios reflect sparse population, not
artifacts. West cool season: the two QPEs disagree (22%) but reports back those hits at higher rates than the East
(mostly California ARs) -> no clear evidence of inflation either. Not settled for Great Basin cool-season events.
HRRR feasibility (scripts/hrrr_sample.py): 18Z/00Z/06Z extended runs, hourly APCP by byte range: 24 MB and 25 s per
ERO day -> 2021-26 ~44 GB / ~13 h sequential; 2014+ ~107 GB / ~30 h.
HREF capture (scripts/href_capture.py) running nightly from 2026-10-11 (~3.5 MB per cycle after reduction).

## Big days: v1.2 vs WPC 08Z, out of sample (2026-10-11, scripts/big_days.py, output/big_days.txt)

v1.2 leave-one-month-out (fit year) + fit-period model on held-back months; masked full UFVS; WPC best-case = each
category's observed frequency over all days (generous to WPC). Share of days ML Brier < WPC best-case:
all days D1/D2/D3 71/74/78%; WPC MDT+ days 67% (n=61) / 79% (24) / 73% (11); top-10% verified-coverage days
75/77/79%; days with ML >= 55% somewhere 73/71/76%.
High-end verification: ML >= 40% cells 59/62/63% verified on WPC-MDT days vs WPC MDT+ 54/49/59%.
Category disagreement on WPC-MDT days (where WPC said MDT, ML said): SLGT 60/53/58%, MDT 30/39/35%, HIGH 4/2/3%,
MRGL or less 5-6%. Two-category disagreements are rare (<= ~6% of cells in any row). On WPC HIGH cells (Day 1):
ML MDT 72%, HIGH 23%. The ML is hotter than WPC mainly at the MRGL/SLGT level outside WPC's areas, not inside its MDTs.

## v2.0 data pulled and checked (2026-10-11 overnight, scripts/hrrr_pull.py, aifs_pull.py, v2data_qc.py)

HRRR time-lagged Day 1 set (18Z D-1, 00Z, 06Z extended runs; hourly APCP, 0.5-deg mean/max): 1851 days
2021-09-16..2026-10-10, 0 of 133,272 hourly fields missing; 24-h total vs Stage IV r .725 same window vs .275/.207
for the day before/after. AIFS Single 00Z (dynamical.org): 923 inits 2024-04-01..2026-10-10; lead convention
confirmed as rain over the preceding 6 h (r .806 vs .716 'following', better on 95% of days). FFG mosaic: 730 days
2024-10-11..2026-10-10. Events: Helene 2024-09-26 Stage IV 229 mm, HRRR 212-225, AIFS 196; Isaias 2026-10-09
Stage IV 179, HRRR 147-187, AIFS 121. Disk ~2 GB. Watchdog fixed (it declared done at 98% while a job still ran).

## v2.0 (Stage A HRRR + FFG ratios + AIFS Single) — fails section 25 on check 3 only (2026-10-11)

Stage A (LightGBM on the HRRR time-lagged set, 2021-09-16..2025-06-30, labels_2024cal_masked): 4.8 M rows / 1384 days,
725 rounds; top inputs peak 1-h rate (mean/max/5x5), peak 3-h, 24-h total 5x5, longitude, latitude, 72-h antecedent.
Stage B results (output/v20_checks.txt): fair BSS D1 .118 -> .145, D2 .094 -> .106, D3 .075 -> .089 (fit LOMO);
held-back D1 .123 -> .164, D2 .103 -> .116, D3 .074 -> .091. Big days: v2.0 better on 90%/98% (D1 MDT+/top-10%),
71%/95% (D2), 91%/92% (D3) of days. Southeast overconfidence much reduced (D1 40%+ obs .38 -> .45, D2 .29 -> .40,
D3 .24 -> .35 at similar forecast); West high bins slightly cooler at Day 1. Day 1 area >= 40% doubles (9.8 -> 19.1
cells/day) at equal verification (.54 -> .55); early high-end hits Day 1 1656 -> 3410 with false alarms 1587 -> 3047.
Fails check 3 on 0.01-level |fc - obs| differences (no tolerance written). v1.2 stays.

## v2.0 shadow pipeline and first replays (2026-10-11)

2-run variant primary (section 26). Live pipeline (scripts/live_v20.py): live Stage B inputs identical to backtest
inputs (2026-10-05, 29 fields); live AIFS Single (ECMWF open data, tp in kg m-2) vs dynamical.org history max diff
0.3 mm. Replays: Isaias Day 1 (00Z Oct 9) zones as v1.2 (core 71% vs 69% verified; Big Bend 62% vs 24%; inland 36%
vs 55%), 70%+ cells 59% verified (v1.2 53%), CONUS Brier = WPC 08Z (.00695). West, same run: Day 2 S CA v2.0 max 70%,
34 cells >= 40% / 23 >= 55% (v1.2 53%, 9 / 0); Day 3 Great Basin max 75%, 111 / 46 (v1.2 57%, 57 / 6); WPC 2030Z
MDT 40%. Much hotter out west on this cool-season case; verification of Days 2-3 (valid Oct 10-11) will test it.
Shadow switched on (models/ENABLE_V20); live switch held.

## MRMS stand-in vs WPC UFVS by region (2026-10-11, scripts/standin_vs_ufvs.py)

Stand-in (FLASH ARI/FFG, regional box thresholds) verified cells / UFVS masked full cells, Jun 2024+: Plains .80/.75
(Jun-Sep / Oct-May), SE .65/.74, Midwest .58/.62, Northeast .54/.31, West .40/.11 (overlap 23% / 8%). The stand-in
under-counts everywhere and is nearly useless for the cool-season West. Viewer first looks now carry this caution;
the 2026-10-10/11 Southwest first looks (3% / 6% verified) are not evidence about v2.0's western forecasts.

## Model B diagnostic: what separates HIGH days and significant-impact days? (2026-10-11, scripts/modelb_diag.py)

255 Day-1 08Z MDT+ days 2021-2025 (30 with HIGH); inside the MDT+ area: observed Stage IV (cell max) vs Atlas 14
100-yr (ero/atlas14.py; WA/OR missing) and NCEI Storm Events "Flash Flood" entries (significant = >= 1 death/injury
or >= $1M damage; 47 days). Medians HIGH vs MDT-only: max 24-h 10.0 vs 6.0 in; max ratio to 100-yr 1.02 vs 0.67;
area 41 vs 20 cells; 16.5 vs 5 FF reports. Share of days significant: MDT with no cell >= 100-yr 10% (167 d),
MDT with >= 100-yr 33% (58 d); HIGH 36% / 42%. By 100-yr hit and max 24-h amount: hit & 4-6 in 45% significant (11 d,
0% HIGH), hit & 6-9 in 58% (24 d, 17% HIGH), hit & 9+ in 20% (40 d, 38% HIGH); no hit: 2-19%.
Reading: (observed, hindsight) reaching 100-yr somewhere is a strong severity marker (3x); WPC's HIGHs track
absolute magnitude (9+ in) more than local extremity; locally-extreme moderate-amount days were impactful but never
HIGH. Caveats: Storm Events "Flash Flood" type only (tropical/river impacts often logged as other types -> 9+ in days
likely under-counted); small samples; next step needs FORECAST probabilities of >= 100-yr, not observed.

## Model B diagnostic 2: hindsight "should-have-been" candidates (2026-10-11, scripts/modelb_diag2.py)

1008 Day-1 08Z SLGT+ days 2021-2025 (SLGT 753, MDT 225, HIGH 30); top-category area, observed Stage IV vs Atlas 14
100-yr, Storm Events Flash Flood + Flood. Medians SLGT / MDT / HIGH: max 24-h 4.8 / 6.0 / 9.8 in; ratio to 100-yr .63 /
.66 / .98; reports 4 / 6 / 16; share of days with significant impacts 11% / 18% / 40%. Out-of-fold "looks like" scores
(logistic on observed features): 17 of 225 MDT days scored at/above the median HIGH day (top: 2023-01-09 CA AR,
25.6 in, 4 harmed, $10.5M; 2024-09-16 Carolinas 17 in; 2024-06-20 Midwest $36M; 2022-07-27 E Kentucky, 39 harmed;
2024-04-09 Gulf Coast 14.9 in). 82 of 753 SLGT days at/above the median MDT day (top: 2025-07-03 Texas Hill Country,
15 in, 117 harmed, $205M; 2021-01-27 CA, 16.6 in). Caveats: hindsight only (not forecastability); several candidates
have 1-5 cell top areas (noisy); Storm Events attribution varies.

## Model B v0 / v0.1 (2026-10-11, scripts/build_sev_inputs.py, fit_modelb.py; VALIDATION.md sections 27-28)

v0 (target: significant Storm Events impacts within 40 km, 0.02% of cell-days): 2025 AUC D1 .78, D2 .76, D3-5 ~.5;
fails. v0.1 (target: observed Stage IV >= Atlas 14 100-yr within 40 km, 0.05% of cell-days; standardized inputs):
2025 AUC D1 .94 / D2 .92 / D3 .90 / D4 .89 / D5 .88 (vs impacts .93 / .88 / .87 / .85 / .84) — strong ranking —
but over-confident ~5-10x at the top and no tau at D2-3; fails. Next design choice for the user: define HIGH
eligibility by (a) calibrated probability of >= 100-yr rain above a threshold (needs isotonic calibration; 40% may be
unreachable for a 0.05%-frequency event), or (b) severity rank: top X% of cell-days with X matched to WPC's long-run
HIGH frequency (same idea as the area-matched categories).

## Model B v0.2 (2026-10-11, scripts/fit_modelb.py, modelb_loyo_rel.py; VALIDATION.md section 29)

User decision: HIGH on merit, no frequency quota. v0.2 = isotonic calibration on leave-one-year-out predictions; tau =
smallest calibrated severity whose 2021-24 cells hit 100-yr at least as often as cells inside WPC's own HIGH areas
(D1 25.6%, D2 22.3%, D3 8.5%). 2025: AUC .944 / .918 / .901 (pass), tau defined D1-3 (pass), reliability 2-6x hot
(fail). 3 of 5 WPC 2025 Day-1 HIGH days reach tau. Leave-one-year-out reliability swings 0.4x-2.9x by year (both
directions): too few independent 100-yr storms in 4 years to calibrate the top end. Model sha256 a0dce26d...
(models/modelb_v02.json, not used anywhere).

## GEFSv12 reforecast ingest for Model B (2026-10-11, scripts/refcst_pull.py; user OK 2026-10-11)

Why: v0.2's calibration swings 0.4x-2.9x by year (too few 100-yr storms in 4 years). Reforecast 2002-07..2019-12
(5 members c00/p01-p04, 00Z, 6-h buckets ending f18..f132, Days 1-5) from noaa-gefs-retrospective, paired with
Stage IV (IEM 6-h/24-h products; Jan-Sep 2009 exist only as 1-h files there -> those days are skipped rather than
mixing products). 0.25 -> 0.5 deg conversion chosen to reproduce NCEP's own 0.5-deg operational GEFS from its 0.25-deg
files: 3x3 kernel [.15,.70,.15]^2 then subsample — tuned on 2026-10-09 (Isaias), checked on 2026-07-15: MAE .015 mm,
>25 mm bias -0.18/-0.19 mm, p99.9 ratio .998/.992 (plain subsample: MAE .047-.050, heavy-rain bias +0.75/+2.2 mm).
Pilot 2005-08-25..31 (Katrina): 7/7 ok, ~0.45 MB/day; Day 1-2 pattern correlation with Stage IV .88/.84.
Design note for v0.3: live/2021+ severity inputs must be rebuilt from the same 5 members (gec00, gep01-04) so history
and live use identical features; AIGEFS/HRRR have no history this far back (Day 1 HRRR to be stacked later).

## Model B v0.3 gates (2026-10-12, scripts/fit_modelb3.py; VALIDATION.md sections 30, 30a)

Reforecast pull complete: 6385/6386 days 2002-07..2019-12 (2006-09-15 p01 missing on AWS), 2.9 GB. 5-member inputs
for 8501 inits (2002-2019 reforecast + 2021-2026 operational). Observed 100-yr target 2002-2025: 0.044% of cell-days,
95-160 days/yr with some hit (stable; partial 2002/2009). Gate 0 FAIL: reforecast 15-17% wetter in mean QPF, 2-6% in
the upper tail; exceedance-frequency ratios 1.2-2.8 (obs 100-yr rate actually lower in 2015-19, ratio 0.81). Gate 0b
(transfer, reforecast-trained -> operational 2021-24): AUC .949/.945/.928 (excellent) but under-forecast 1.4-1.8x at
Days 1-2 (fail), Day 3 pass. Systematic offset, not noise; fix needs a new pre-registered rule.

## Overnight 2026-10-12: live-model review (VALIDATION.md section 31) and shadows

Prompted by the user ("how do we know there isn't something better?"). Stage B stacks re-fit with only the model
swapped (scripts/stack_alternatives.py, paired: identical subsample, folds, calibration). v1.2 (Days 1-3 fit LOMO
.0957): LR C=0.1 .0957, C=10 .0958, **LightGBM .0994 (FINDING; held-back .0995 -> .1049)**; Days 4-5 LightGBM worse
(fit .0422 -> .0384). v2.0 2-run (fit LOMO .1127): C=0.1 .1136, C=10 .1135 (no finding), **LightGBM .1177 (FINDING;
held-back .1219 -> .1227, Day 1 held-back slightly worse)**. Baseline-reproduction differences vs. recorded scores
are ~.001 (negative-subsample draw) — about the size of the finding bar, which is why P(better) is required too.
User OK -> shadows: v1.2L (LightGBM Days 1-3 + frozen v1.2 Days 4-5) and v2.0L (LightGBM on v2.0 2-run inputs);
frozen, parity-checked (v1.2L Days 4-5 = live v1.2 exactly; Days 1-3 live vs backtest 3e-8; v2.0 unchanged by the
v2.0L hook, max diff 0), enabled from the 2026-10-12 3:15 am archive, backfilled Oct 9-11. Both run hotter at the top
than their parents on Oct 9-11 (e.g. Oct 11 Day 2: v1.2 .36 vs v1.2L .63) — the shadow decides.

## Overnight 2026-10-12: Model B v0.3c/d/e and v0.4 (VALIDATION.md sections 30b, 30c)

All with ~22 years (2002-2019 reforecast + 2021-2024 operational, leave-one-year-out). v0.3c (source flag), v0.3d
(quantile-mapped reforecast QPF), v0.3e (both): calibration now good (pooled and operational 2021-24 bins in range;
Day 1 stability 17-18/22 years vs v0.2's wild swings) but **tau undefined at Days 1-3** — cell-level P(100-yr within
40 km) from 5 GEFS members tops out ~.15-.20, below the .22-.26 rate inside WPC HIGH areas. Selection score
(operational Brier) c/d/e within 0.04% -> simplest (c) by the pre-declared rule. Quantile mapping per member did not
equalize ensemble-max features (Gate 0 D5 ratio 2.76 -> 1.89). v0.4c (target radius 100 km): best calibrated so far
(Day 1 bins .030/.030, .071/.071, .202/.200; 22/22 years stable) — a reliable "chance of 100-yr within 100 km"
product — but WPC HIGH-area rates also rise (D1 .51, D2 .43) and tau is undefined at Days 1-2; **Day 3 passes all
checks** (WPC Day-3 HIGH rate .186, tau .144): Harvey, Florence, SC 2015, Nashville (2nd day), Colorado (2nd day) reach
tau at Day 3. 2025 (fourth look) runs ~2x hot in mid bins for every variant; 2025 inputs and observed rates are normal
(checked), so it is a low-predictability year like 2019, not a data problem. Conclusion so far: GEFS alone cannot
express WPC's day-of HIGH confidence; Days 1-2 need hi-res (HRRR) severity inputs on top of this base.

## Model B v0.4 LightGBM + seed robustness (2026-10-12 early morning; VALIDATION.md 30d)

LightGBM on the 100-km target fixed the calibration ceiling: tau defined at Day 1 (the logistic never got confident
enough). Six fits (inputs c/d x 3 seeds): Day 1 pass 6/6, Day 3 pass 6/6, Day 2 pass 2/6 (top end unstable).
Day 3 reaches tau for Florence (.57/.45), SC 2015 (.73), Harvey, Nashville, Colorado, Louisiana, Ellicott City 2016;
Day 1 is conservative (2025: only WPC's Dec 24 HIGH reaches tau, and it verified). 2025 top bins ~4-5x hot again
(low-predictability year; inputs checked normal). Stopped per rule; summary to user.

## Model B v0.5 bagging (2026-10-12 evening; VALIDATION.md section 32)

5-member bags, inputs c and d, two independent bags each. Day 3 passes in all 4; Day 1 in 3 of 4 (c bag A failed on
the operational top bin — the source-flag problem again); Day 2 in 1 of 4. Verdict FAIL (rule: both bags must pass
Days 1-3). Tally over all ten 100-km LightGBM fits: D1 9/10, D2 3/10, D3 10/10. Model B shadow (v0.4d, HIGH gate on
Days 1 and 3) runs nightly from 2026-10-13.

## Diagnostic: does Model B severity separate good and bad Moderates? (2026-10-13)

User idea: low severity could talk MDTs down too. v1.2 out-of-sample predictions (Jul 2025-Oct 2026; LOMO + held-back)
split by Model B v0.4d severity terciles (Model B trained through 2024, so out-of-sample). v1.2 40-55% cells verify:
low / mid / high severity — D1 42/49/50%, D2 44/36/58%, D3 38/38/55%; 55%+ cells: D1 55/57/78%, D2 72/83/83%,
D3 65/60/83%. Low severity does not bust MDTs (they verify near 40%); high severity marks the over-performers.
Suggests severity as an upgrade signal (upper-MDT/HIGH) more than a downgrade one. Not a rule; revisit after the
evaluation period.

## HREF capture key bug fixed (2026-10-13)

scripts/href_capture.py keyed probability fields by scaledValueOfLowerLimit, which is 0 for HREF's
"probability above upper limit" messages, so eas thresholds (0.1/0.25/0.5/1/2 in) and ffri ARI levels (2/5/10/100-yr)
overwrote each other (only the last kept). ppffg (P > FFG) was unaffected (distinct step ranges; verified identical
for all 158 fields of 00Z Oct 13). Fixed key: threshold from the upper limit when probabilityType == 1 (674 fields per
cycle vs 332). Re-captured 00Z/12Z Oct 12 and 00Z Oct 13 to href_<cycle>_fix.npz (old files kept); 00Z/12Z Oct 11 and
earlier are no longer on NOMADS -> those keep only ppffg + one eas/ARI level per window.

## Early-detection scorecard (2026-10-13; scripts/early_detect.py, VALIDATION.md section 33)

Event-level POD/FAR/CSI by level (5/15/25/40/70%) and lead vs WPC, observed = practically perfect UFVS. ML catches far
more events early (MDT by Day 3: 30% vs WPC 3%; SLGT by Day 5: 42% vs 8%) at ~2-3x WPC's false-alarm ratio. Best first
guess: v2.0 base + Model B HIGH gate (weighted CSI .331 vs current v1.2-based .295, WPC .203). MDT-merit rule: no gain.

## Run-to-run consistency rule for the first guess (2026-10-13; VALIDATION.md 33a) — rejected

Requiring the previous run to have >= 25% / 40% within 100 km (Days 2-4) cut MDT FAR .41 -> .29 but halved Day-3
detection (MDT .30 -> .16, 25% .52 -> .21); weighted CSI -8%. Signals for real events often first appear in a single
run; persistence filtering trades away the early detection the user wants.

## System-based (object) scorecard (2026-10-13; scripts/system_scorecard.py -> output/systems.csv)

User idea: score each weather system separately. Systems = connected (60 km buffer) union of first guess Day 1 >= 5%,
WPC 08Z Day 1 >= MRGL and observed practically perfect >= 5%. 1055 systems / 347 days (2025-26 out-of-sample). Day 1
peak category right: first guess 38% vs WPC 34%; too high 37% vs 12%; too low 24% vs 54%; system Brier better on 59%.
Observed MDT systems (194): first guess had MDT at Day 1 86% / Day 3 43% / Day 5 5% vs WPC 18% / 3% / 0%. HIGH
systems (23): neither (<= 9%). Day 1 systems only WPC drew: 21 (14 verified nothing); only the first guess drew: 261
(141 nothing, 69 MRGL, 46 SLGT, 5 MDT). Significant systems (SLGT+ observed), first guess Brier better: West 83%,
Plains 81%, SE 81%, NE 74%, Midwest 73%. Improvement target identified: the one-category overshoot on systems that
verify MRGL or nothing, and small extra MRGL-only areas. Also: WPC's 16Z/20Z/01Z issuances are now archived nightly
(ero/wpc.py archive_cycles -> data/processed/wpc_cycles/) for future fair comparisons with our own update runs.

## Overshoot breakdown (2026-10-13; output/overshoot_breakdown.txt from output/systems.csv)

Day 1, first-guess peak above the verified (practically perfect) peak on 37% of systems (WPC 12%). 56% of overshoots
are systems where nothing verified (142 drawn MRGL, 66 SLGT, 6 MDT); 24% are verified-SLGT systems drawn MDT (92);
17% verified MRGL drawn SLGT. Size: < 15 cells overshoot 59% vs 200+ cells 25% (small isolated areas = 34% of all
overshoots). Region rate (share): NE 52% (14%), SE 44% (29%), West 41% (37%), Plains 25% (11%), Midwest 22% (9%).
Season: SON 43%, MAM 39%, JJA 35%, DJF 22%; worst cells NE-JJA 58%, West-MAM 63%, SE-SON 53%. Day 3 same ordering
(NE 43%). Caveats: West verification under-detects; peak comparison (forecast cell max vs smoothed observed max) is
slightly biased toward "overshoot". Candidate tests: small-isolated-area rule; NE storm-motion/instability inputs;
SE FFG-ratio emphasis; West deferred until verification there is trustworthy.

## Small-isolated-area rule for the first guess — adopted (2026-10-13; VALIDATION.md 33b)

Remove first-guess groups (60 km buffer) with < 15 cells and peak < 25%. Day 1 MRGL FAR .29 -> .17, POD .83 -> .74,
CSI .63 -> .65; system overshoot 38% -> 23%, peak category right 38% -> 47%; weighted event CSI .331 -> .334.

## Northeast fix (storm motion / CAPE / PWAT / duration inputs) — not adopted (2026-10-13; VALIDATION.md 34)

Cell-level fair BSS up (v2.0i +.0015/+.0031, v2.0Li +.0061/+.0040 fit/held-back), NE system overshoot down a little
(29% -> 26-27%), but v2.0i failed the regional-drop guard on 2 of 35 NE systems and v2.0Li lost 2% weighted event CSI
(more overshoot elsewhere). First guess unchanged. NE case of 2026-10-13 (BTV/ALB/GYX: stable CAD airmass, low rates,
dry soils, no flooding) logged locally as a live test.

## Northeast low-rate analogs (2026-10-13, informal; scripts/ne_analogs.py -> output/ne_analogs.txt)

Why the first guess said ~25% in N New England on 2026-10-13 Day 1. Today's NE cells: HRRR total ~36 mm, peak 1-h
~0.29 x FFG1, peak 3-h ~0.21 x FFG3, Stage A p_hrrr ~3%, GEFS max CAPE ~180, v2.0 18-26%.
- Nationally v2.0 is calibrated conditional on rate/FFG, Stage A and CAPE (v2.0 12-40% cells with rate < .25 FFG1:
  fc .175 obs .172). The stack already uses the rate signal; low-rate cells at that level verify ~18% CONUS-wide.
- The calibration hides a regional split. Day 1, v2.0 >= 12%, Stage A < 10%, rate < .5 FFG1, 3-h < .35 FFG3
  (day-block bootstrap 90% CI): NE fc .187 obs .109 [.090-.129] (147 d; 40% of days any hit); SE .184 / .117;
  MDWST .178 / .160; PLAINS .174 / .176; WEST .194 / .257 (under). NE fit period .191 / .093, held-back .178 / .143
  [.103-.188] (gap smaller, not significant alone). NE not-low-rate cells calibrated (.273 / .269).
  Days 2-3 (AI peak 6-h < .5 FFG6, CAPE < 500), NE: .210 / .151 and .181 / .138.
- => A calibrated value for today's NE cells is ~10-14%, not 25% (and not 5%: 40% of NE analog days had a hit).
- GEFS 0-10 cm soil moisture does not split NE analogs (dry/mid/wet tercile obs .099/.126/.108) and reads 0.33
  (mid-wet) today despite the drought: the top layer is wet from the first rain. A dryness signal would need a long
  window (e.g. 30-60 day Stage IV percent of normal), not built.
- Constraint: sections 22/23 already used the held-back months twice for regional calibration; any regime x region
  correction needs rules first and a fresh test (live season).

## Cool-season West truth: how much is Stage IV > 5-yr ARI only? (2026-10-14, scripts/west_ari_check.py, informal)

Day-1 verified cells (masked UFVS) split by layer: share backed by reports (LSR/USGS) / ST4 > FFG / ARI-only (no FFG
exceedance, no report). Oct-May: NE .24/.82/.04, SE .11/.83/.08, MDWST .39/.76/.02, PLAINS .09/.88/.08, WEST .23/.37/.49;
interior West (36-44N, 104-115W) .07/.28/.67. Jun-Sep ARI-only: 18-29% East, 51% West (63% interior; summer West hits are
MRMS-confirmed, 83%; cool-season only 22%, see 2026-10-11). Interior West Oct-May, v2.0 12-25%: obs .173 full vs .075
without ARI-only; v2.0 25%+: .265 vs .095; today-like (Stage A < 10%, CAPE < 100; 18 days): v2.0 .211, obs .299 full,
.120 without ARI-only. Snow check (GEFS-control cell-mean ptype at verified cells): ARI-only hits are no colder than FFG
or report hits (freezing level ~1.0 km AGL, frozen flag 2%) -> no evidence of unmasked snow at 0.5-deg scale (sub-cell
high terrain not testable without a DEM). => Outside the West, the truth is FFG/report-driven in the cool season; in the
cool-season interior West it is mostly ARI-only hits that neither reports nor MRMS confirm. The ERO's own definition
is rainfall exceeding FFG. Truth-definition change for the West cool season = user decision (labels are frozen,
VALIDATION.md table).

## Impact yardstick: flash flood warnings (2026-10-14; scripts/build_ffw_truth.py, scripts/ffw_yardsticks.py)

IEM storm-based FF.W polygons 2021-09..2026-10 (24,319) -> 0.5-deg cell verifies on an ERO day if a polygon valid in
the window intersects the cell. 352 valid days Jul 2025 - Oct 2026, ours (v2.0 Days 1-3, v1.2 Days 4-5, out of sample)
vs WPC 08Z. MDT+ cells/day ours 22.6 / 10.4 / 8.5 / 3.8 (D1-D4) vs WPC 5.4 / 3.1 / 1.5 / 0.3; masked-UFVS hit rate
ours .53/.52/.53/.50 vs WPC .53/.48/.59/.38; FFW rate ours .32/.28/.28/.19 vs WPC .44/.38/.46/.34. SLGT+ ours 1.5-2.6x
WPC's area, FFW .14-.16 vs .18-.20. Share of warned cells inside MDT+: D1 ours .15 vs WPC .05, D3 .05 vs .01.
Consistency: only ~22% of our D2/D3 MDT+ lies in WPC's eventual D1 MDT+; on days WPC D1 has a MDT our D2 MDT is smaller
(median ratio .73) -> the excess is MDTs on days WPC never draws one. => UFVS-trained probabilities are right per cell
but our MDT is far broader than where offices warn; next: impact (FFW) merit for MDT in Model B (section 37).

## WPC-habit style trade-off (2026-10-14, scripts/habit_tradeoff.py -> output/habit_tradeoff.txt; user decision aid)

Cap cells >= 15% (Days 1-3) at c where H1 = P(WPC >= MRGL) < X (section-38 habit model, LOMO), 403 days. Cap .14:
X .5 gap 1334 -> 1134 (-15%), SLGT+ 126 -> 121 cells/day/lead, Brier +.05% / +.10% (v2w / official), fair BSS .1102 ->
.1096; X .7 gap -27%, SLGT+ 111, Brier +.19% / +.34%, fBSS .1078; X .8 gap -40%, SLGT+ 100, Brier +.37% / +.63%, fBSS
.1058. Cap .05 costs ~3x the Brier. Demoted cells verify ~.19-.20 (v2w) at every X, and the remaining gap cells still
verify ~.27 -> the gap is mostly day-specific forecaster judgment, not predictable habit. Recommendation: off, or X .5.

## Impacts over coverage — confirmed (2026-10-14, scripts/philosophy_test.py -> output/philosophy_test.txt)

403 valid days, Days 1-3 pooled, category-resolution skill (independent of nominal probabilities), ours (v2.0 first-
guess base) vs WPC 08Z: official UFVS .147 vs .096 (WPC 0.66x); v2w .138 vs .097 (0.70x); FFW or reports .099 vs .086
(0.87x); FFW only .086 vs .082 (0.96x; Day 1 1.01x). SLGT+ POD/precision: UFVS ours .47/.26 vs WPC .24/.27; FFW
.49/.15 vs .32/.19. MDT+: UFVS .09/.53 vs .02/.53; FFW .09/.30 vs .03/.43. => WPC's standing rises from 0.66x to ~1x
when the truth moves from coverage to impacts: WPC draws for impacts (precise, small), we for coverage (more
detection). Caveat: FFWs are not fully independent of WPC (EROs/MPDs inform WFOs) and carry office culture.
Implication: trimming can't buy WPC's impact precision cheaply (sections 37-38); show an impact layer alongside.

## Impact layer in the viewer (2026-10-14, display only; scripts/impact_layer.py)

Section-37 impact model (FFW or reports), culture-neutral, refit on all months on the deployed first-guess base; shown
only where the first guess is >= 15%. Out of sample (LOMO) reliability: Day 1 bins .07/.15/.24/.36/.51/.70 -> obs
.10/.14/.24/.34/.47/.60; Days 2-3 top bins hot (.51 -> .39-.42, .67-.68 -> .56-.57). Live after the first guess
(models/ENABLE_IMPACT); backfilled for 2026-10-11..14 in output/impact_shadow/. Oct 14 Day 1: OK/N TX core 40-55%,
W TX 15-25%, NW CO < 5% (first guess 15-32%), N New England none.

## Office-scale categories and displacement (2026-10-15; scripts/office_scale.py, scripts/displacement.py)

Office scale (NWS CWA boundaries w_16ap26, UFVS LSR points, IEM flood watches; 384 days, 115 CWAs; category = highest
in the CWA): Day 1 LSR / watch rate, ours (deployed first guess, out of sample, before the HIGH gate) vs WPC 08Z:
MRGL 4%/6% vs 6%/7%; SLGT 10%/18% vs 17%/42%; MDT 21%/41% vs 39%/96% (Days 2-3 alike). By our CWA peak probability:
.40-.55 -> 20%/40% (= WPC SLGT), .70+ -> 38%/57% (~ WPC MDT on LSRs). => at the office/impact scale our categories run
about one level hot. Caveats: watch rates partly circular for WPC (watches coordinated with the ERO); LSR layer may be
incomplete (absolute rates below the decks' statements). Displacement (SLGT+ objects >= 5 cells vs PP v2w >= 15%):
WPC Day 1-3 median +28/+47/+43 km east (NE region +93 km), as WPC's own verification found; ours +6/+9/+23 km.
Matched objects are similar in size (forecast/observed area ~0.7-0.77 for both), but only 52-56% of our SLGT+ objects
match any verified object within 300 km vs 82-86% of WPC's -> our excess is extra areas where nothing verifies.
Correction (2026-10-15): the office-scale "flash" column is not meaningful — WPC's UFVS LSRFLASH and USGS layers are
byte-identical (all 840 days, confirmed on WPC's server); flash vs flood LSRs would need IEM's LSR archive (typetext).
**Correction (2026-10-16): the numbers above came from a position bug** (groupby positions of the Days 1-3 sub-frame used
on the full cache; VALIDATION.md erratum 2026-10-16). Corrected: Day 1 ours MRGL/SLGT/MDT/HIGH LSR 4/12/27/52% (watch
6/21/55/84%) vs WPC 6/17/39/71%; Days 2-3 ours SLGT 14-15%, MDT 31%, HIGH 53%. By our CWA peak: .40-.55 -> 27%, .55-.70
-> 32%, .70+ -> 53%. => ~half a category hot, not a full level; the excess is mostly count (our MDT CWA-days 3-6x WPC's).
Displacement: 67-70% of our SLGT+ objects match (WPC 82%), ~2x WPC's object count, median offset +7-8 km (near unbiased).
Days 4-5 (correct): ours 6/14/39% (Day 4), 6/14/53% (Day 5) vs WPC 8/22/25% — Days 4-5 discriminate fine; the "no impact
discrimination at Days 4-5" premise of sections 45-46 was the bug. The withdrawn impact-calibrated view (below) also
rested on the buggy rates.

## Impact-calibrated category view — withdrawn (2026-10-15)
View-only mapping MRGL 5-40 / SLGT 40-70 / MDT 70+ (from office-scale LSR rates) drew a Day-1 MDT on 20 of 373 days
(WPC 61, first guess 126) and caught 6% of verified-MDT days (WPC 28%, first guess 30%); it would have shown the OK
2026-10-14 and W TX 2026-10-15 MDTs as SLGT. The office-scale rates mix area size with intensity (bigger areas touch
more CWAs), so raising the MDT line answers a size problem with strictness. Removed from the viewer at the user's
judgment; the size problem (too many / too large areas) stays the target.

## AIFS v2 input shift check (2026-10-19)
ECMWF implemented AIFS Single v2 / AIFS ENS v2 with IFS 50r1 on 2026-05-12 (same resolution/architecture; fine-tuned on
2 more years of operational analysis; W now diagnostic). Our v2.0 / v1.2 AI inputs were fit mostly on v1/v1.1 output.
Check on the frame (land cells, Days 1-3, mean 6-h peak / FFG): AIFS relative to NOAA's AI-GEFS (unaffected by the
ECMWF change) was 0.83 / 0.85 / 0.92 in Jul / Aug / Sep 2025 and 0.93 / 0.93 / 0.95 in 2026 (May before 5/12 0.80,
after 0.85): AIFS rain peaks ~8-10% higher relative to AI-GEFS since v2. Small; not a cause of the 2026-10-21 SoCal
case. Watch the live reliability of v2.0 / v1.2 for drift; no AIFS v3 or AIFS hindcasts announced as of this date.

## ECMWF open-data packing change (2026-10-20 12Z) and 0.1 deg
From the 2026-10-20 12Z run ECMWF open data (0.25 deg, all mirrors) packs fewer bits: precipitation (tp: AIFS Single,
AIFS ENS, IFS HRES) 16 -> 12 bits, mucape 16 -> 10 bits (~10 J/kg steps; 721 distinct values vs ~28,000). Simulated on
the 16-bit 2026-10-20 00Z AIFS Single tp: 6-h amounts change by <= 0.10 mm (99th pct 0.07 mm), wet-cell 6-h peaks by a
median 0.08% — negligible for our inputs (6-h peaks, rate/FFG ratios, CAPE on a log scale with 500/1000 J/kg
thresholds). Some dry cells gain < 0.1 mm. 0.25 deg files continue alongside ECMWF's new 0.1 deg product (not yet at
the ifs/0p1/oper path we tried); our pulls stay on 0.25 deg. Watch: if 0.25 deg is ever discontinued, the AIFS, AIFS
ENS and MUCAPE pulls must move (0.1 deg mucape ~ 6x larger per field).

## West backlog note: California cool-season "no rain signal" probabilities (2026-10-21)
2026-10-21 Day 2 San Joaquin Valley ~0.30 with every ensemble dry (AIGEFS mean 4.7 mm, GEFS 5.2 mm, AIFS ENS P(>=25 mm)
0%). Drivers at the cell: the GEFS base LightGBM's largest contributions are lon (+1.27) and lat (+0.56), then GEFS
CAPE (+0.72) and terrain roughness elev_std5 (+0.45); QPF terms +0.2..0.5 each. In the v1.2 stack, floor-valued
probabilities (0 members exceeding -> logit floor -9.21) times negative coefficients add ~+1.2 logit (aigefs_p50,
gefs_agree, gefs_agree_nmax) - an encoding artifact, absorbed on average by calibration. History (2025-26 out of sample,
CA lon < -117, Oct-May, Days 1-3): first guess >= 0.25 with both AI 6-h peaks < 15% of FFG -> 413 cell-days / 39 days,
mean forecast 0.32, verified official 0.40, v2w 0.28, FFW/reports 0.27 (incl. burn-scar FFWs) - i.e. calibrated on
average; it cannot tell valley floor from foothills / burn scars. File under the West work (doctrine: a SLGT needs an
identifiable threat): candidates are dropping lat/lon from the base, clipped-floor encoding, terrain-relative snow
inputs, and a West significant-impact target.

## Poor man's HREF viability check (2026-10-22; written before any result; scripts/pmhref_check.py)
Question: does adding a CAM ensemble (HRRR 18Z/00Z + NAM nest 12Z/18Z/00Z, the publicly archived half of HREF) add
information beyond the deployed v2.0 Day 1, and does it reduce fragmentation? Exploratory - no live decision; a pass
earns a proper section in VALIDATION.md (refit of Stage A/B with the new columns, standard rules).
Rows: Day 1 cells of the early_detect cache (inits 2025-07-02..2026-10-04, deployed v2.0 out-of-sample p_v20).
Per member, Q = 24-h (12Z-12Z) cell-mean QPF; features: log1p(ensemble-mean Q), fraction of members with Q >= 25.4 mm
and >= 50.8 mm anywhere in the 3x3 cell neighbourhood. Models (logistic on official labels, leave-one-month-out):
M0 = logit(p_v20) only (recalibration control); M1 = M0 + HRRR-only features (2 members); M2 = M0 + HRRR+NAM features
(5 members). Scored as section 49 (fair BSS impact / v2w / official with P(worse); Day 1 weighted CSI, 40% POD and
15% / 40% forecast and false-alarm objects via truth_v2w.builds). Viable if M2 beats M1 on impact and v2w fair BSS with
P(worse) < 10% and M2's weighted CSI >= M1's with fewer false-alarm objects.
**Outcome (2026-10-22, output/pmhref_check.txt): not viable.** 400 Day 1 dates, all 2 HRRR + 3 NAM-nest members present.
Fair BSS impact: v2.0 0.1040, M0 0.1039, M1 0.1037, M2 0.1024 (P(M2 worse than M1) 100%); v2w 0.1406 / 0.1408 / 0.1415
/ 0.1411 (78%); official 0.1482 / 0.1484 / 0.1499 / 0.1499 (52%); Jul-Oct 2026 M2 lowest on every truth (92-98%).
Weighted CSI v2.0 0.3957, M0 0.3944, M1 0.3842, M2 0.3849; 40% forecast / false-alarm objects 345/159, 365/178,
413/215, 422/219 - the ensemble features add 40% areas (POD 0.71 -> 0.77) rather than consolidating them. Reading: v2.0
already carries the HRRR signal; the NAM nest adds no independent skill as a crude 24-h agreement feature, and the
public half of HREF (no HiResW ARW/FV3, no calibrated neighbourhood products) cannot stand in for HREF/REFS. Data kept
(data/processed/namnest, 488 MB, 2021-09-16..2026-10-10) for a possible Stage A refit later; the CAM-ensemble route is
the REFS archive (AWS backfill from 2026-08-13 + nightly capture).

## Forecaster feedback, 2026-10-22 Day 1 (WPC 16Z vs ML 16Z update; output/compare_16z_20261022.png)
WPC desk reasoning (from the user, ERO training): Mogollon Rim MDT considered but judged borderline - less confident
than further north on ARI exceedance and rates (ML had MDT there); California MRGL expanded but SLGT not considered -
"under the upper low, rates don't get that high" (ML had SLGTs: Sierra, central and SoCal coast); NV/OR SLGT added,
which ML had been signalling for a while (location slightly off); larger MRGL = covering bases. To verify on Oct 23:
AZ MDT and UT/W CO MDT extent vs FFWs / reports / MRMS; CA SLGTs vs outcome. Backlog link: West-too-hot - the ML
lacks a rate-limited test for cold-core (upper-low) rain; candidate input: HRRR peak 1-h rate relative to FFG / ARI
in the cool-season West.

## SE Florida Day 3 miss check (init 2026-10-22, valid 12Z Oct 24 - 12Z Oct 25; WPC Day 3 SLGT, ML nothing)
Inputs over the SE FL coast (25.5-27N): AIGEFS (18Z lagged) member 24-h maxima median ~9 mm, 5/31 >= 25 mm, 1/31 >=
50 mm; AIFS ENS P(>=25 mm) <= 9%, P(>=50 mm) 1%; GEFS mean 0.6-0.7 in, no ARI/FFG exceedance (g5_p50/p100 0, peak
6-h QPF/FFG 0.08-0.12); GEFS CAPE max ~700 J/kg, PWAT ~1.5 in. Products: v1.2 ~0.10, v2.0 <= 0.056 -> the small-area
rule removed the isolated 5% strip (< 15 cells) -> nothing shown. Oct 20 Day 5 for the same date had 0.18 (SLGT
cells); guidance then trended drier. WPC reasoning (user): decent instability, onshore easterly flow, coastal
convergence, urban corridor. Gaps: 0.5-deg / global QPF cannot resolve coastal convergence bands; no urban/impervious
input; FL history makes the model conservative (FL SLGT verification 10-16% vs 28% elsewhere, 2026-10-08 check).
Candidates: static NLCD impervious fraction input (scored on impact truth - FFW + reports capture urban flooding
better than UFVS); small-area rule exemption for narrow coastal strips (backlog). Verify Oct 24-25 outcome.

## Desk diagnostics: first-guess HIGH record and SE Florida corridor (2026-10-22; output/high_fl_check.txt)
Out of sample 2025-07-02..2026-10-04 (403 valid days), HIGH rebuilt as the deployed Model B gate on the deployed v2.0.
(A) Day 1 ML HIGH: 1 case (2025-12-24 SoCal, 7 cells, all verified, 100-yr within 100 km, WPC also HIGH). Day 3 ML
HIGH: 6 objects / 5 days, 66 cells: official 0.29, v2w 0.29, impact 0.08, Stage IV 100-yr within 100 km 0.00 (0 of 6
objects) - worse than Day 3 ML MDT (0.56 / 0.51 / 0.39 / 0.09); WPC issued no Day 3 HIGH. The Day 3 tau (0.133) is
far below Day 1's (0.405). Recommendation to the user: Day 3 HIGH off (show MDT), as Day 2 already is.
(B) SE FL corridor (5 coastal land cells): Day 1 impact (FFW/report) days 26/400; ML raw >= 5% on 26/26, after the
small-area rule 19/26, WPC 17/26; on non-impact days ML raw 94, after rule 48, WPC 62. Cell POD of impact cells
inside MRGL+: ML 0.89 corridor vs 0.81 rest of CONUS; WPC 0.64 vs 0.84. Days 2-3 similar (Day 3: ML 22 / 21, WPC
10/25). The base model does not systematically miss the corridor; the misses come from the small-area rule (7/26 Day 1
impact days removed, along with 46 false-alarm days). Candidate (pre-register before testing): coastal-strip / urban
corridor exemption from the small-area rule, scored on impact truth.

## 2026-10-21 Day 1 placement review and West heat check (2026-10-23; scripts/west_heat_check.py)
Case (valid 12Z Oct 21; provisional UFVS 72 cells, 46 in the Four Corners core): Stage IV axis 37.4N 109.1W (core mean
1.11 in). GEFS / AIGEFS / AIFS ENS / AIFS single axes all ~35.5N 110.5-111W (~200 km south); HRRR right (37.2N, core
0.99 in) but its Stage A favoured AZ (higher HRRR peak 1-h rates there, 17 vs 12 mm/h). Base (v1.0) log-odds AZ MDT vs
core +3.0, of which GEFS CAPE +1.5 (cape_mean 490 vs 84 J/kg), lon +0.5, soil +0.35, QPF only +0.25. Outcome: core = 46/46
Stage IV ARI, 10 FFG, 2 FFW cells, 0 reports (mostly ARI-only, discounted by v2w); our AZ MDT (16 cells) = 2 ARI,
0 FFG / FFW / reports - a bust. WPC: SLGT on the core, no MDT; WPC won on coverage (MRGL POD 0.99 vs 0.78, BS 0.0153 vs
0.0172); impact SLGT POD similar (ours 0.80 vs 0.74, SoCal).
Systematic (Days 1-3, 2025-07..2026-10, v2.0 >= 15% cells, forecast vs v2w rate): WEST cool overall 0.344 vs 0.305;
by GEFS CAPE: < 100 J/kg 0.357 vs 0.345 (calibrated), 100-300 0.317 vs 0.218, 300-700 0.290 vs 0.148, 700-1500 0.290 vs
0.158 - holding QPF 0.5-1 in: CAPE < 100 0.331 vs 0.332, 100-300 0.327 vs 0.244. WEST warm is the opposite (CAPE bins
under-forecast, 0.24-0.26 vs 0.27-0.30); rest-of-CONUS cool only mildly hot at CAPE >= 700. Low-QPF heat in the cool
West: GEFS mean < 0.25 in 0.228 vs 0.103, 0.25-0.5 in 0.271 vs 0.195; >= 1 in calibrated. Layer: v1.2 is the hottest
layer in the cool West (mean 0.010 vs base 0.005, v2.0 0.008), largest at low QPF. Note: vs the official UFVS the cool
West is not hot at all (official 0.012 vs v2.0 0.008) - "too hot" is relative to v2w / impact truth.
Reading: two specific, testable causes besides location: (1) cool-season West instability - GEFS CAPE >= 100 J/kg under
cold-core lows doubles our SLGT+ probabilities relative to outcome; the CAPE effect was learned mostly from warm-season
(monsoon) West where it is right; (2) low-QPF heat added by the v1.2 layer (the 2026-10-21 CA "no rain signal" note).
Candidates for a pre-registered test: a cool-season x West x CAPE term (or a CAPE-stratified 36c West cool map), and
a low-QPF guard; separately, more weight on HRRR placement on Day 1 (it had the latitude right on Oct 21).
WPC reasoning for the Four Corners / SW CO SLGT (QPFERD via IEM: Day 3 Oct 19 08Z, Day 2 Oct 20 08Z, Day 1 Oct 21
08Z / 16Z / 01Z): (1) tropical moisture plume (remnant Trudy) - IVT 300-700 kg/m/s, PW 0.75-1.5 in "very high for
October", deep southerly flow into the Four Corners; instability explicitly limited in UT/CO ("mostly stratiform") and
the SLGT kept anyway; (2) "deterministic guidance QPF" and later the hi-res suite / HREF (> 1 in probs > 70% for 00-12Z)
- the CAMs had the northern axis (our HRRR did; our Stage A discounted it); (3) sensitivity - S UT FFG ~0.5 in/h in
canyon country, slot canyons, burn scars (our cell-mean FFG there ~1.2 in/h hides such spots); (4) multi-day framing -
Day 1 stratiform rain priming soils ahead of the Day 2 MDT (SW CO, coordinated with GJT); (5) at 01Z, radar: heaviest
rain N of the Mogollon Rim and through S UT, flash flooding between Zion and Bryce. Model gaps implied: CAPE-weighted
rather than moisture-anomaly / IVT-weighted in cool-season plumes; HRRR placement under-weighted; no sub-cell FFG
minimum; no forecast-antecedent (Day N rain priming Day N+1). Candidate inputs for later tests: cell-minimum FFG,
forecast antecedent from Day N-1 guidance QPF.

## ERD study: WPC's stated reasoning vs the disagreements (2026-10-23; scripts/erd_study.py, scripts/erd_live_sheets.py)
Data: all QPFERD issuances Jun 2025 - Oct 2026 (IEM; data/raw/erd), 08Z issuance per date (502), split into Day 1-3
regional subsections, tagged by states named and 18 reasoning patterns (regex). Disagreement objects at SLGT, Days 1-3,
2025-07..2026-10, joined to subsections by state (87% matched). Crude (state-level matching, keyword tags).
Results: agreed SLGT+ cells verify 0.34 official / 0.26 impact. WPC-only SLGT objects (1,174; 24k cells) verify 0.13 /
0.11; ML-only (3,027; 83k cells) 0.23 / 0.14. No reasoning tag separates good from bad WPC-only areas (all 0.11-0.14
official; soil/antecedent 0.14 vs 0.12, hi-res/CAMs impact 0.12 vs 0.10). By region x season, WPC-only best in the West
warm season (impact 0.15, = ML-only there) and worst in the cool-season South/Southeast (0.08 / 0.06: broad frontal
SLGTs). ML-only cool-season West verifies 0.46 official but 0.17 impact (ARI-only terrain rain); ML-only tagged
snow/freezing level 0.39 / 0.17, IVT/AR 0.34 / 0.11.
Live read (Oct 12-22, 31 lead-days; output/erd_live_sheets.txt): (1) ML ahead on organised high-end events at Days 2-3
(OK/TX MDT Oct 14-15: ML MDT at Days 2-3 verified 40-44 of 75-87 cells; WPC reached MDT on Day 1 with HREF/REFS + Norman
WFO); (2) WPC's broad frontal Ohio Valley SLGT (Oct 14, 120 cells, ML < SLGT) verified 5 cells - ML right; (3) SE FL
coast (Oct 15-17): ML SLGT/MDT verified, WPC held MRGL (coverage, onshore/offshore uncertainty); (4) Four Corners /
San Juans (Oct 21-22): WPC raised on PW/IVT anomaly, orography, ARI magnitude (3-4 in, about a 10-50 yr ARI), prior-day rain
and snowmelt despite low CAPE - ML low; ML's CAPE-driven AZ MDT mixed; (5) NV/OR Oct 22: WPC considered SLGT for
10-25 yr ARI totals but kept MRGL because limited instability -> stratiform; ML SLGT (verify later).
Reading: WPC's extra areas mostly verify below SLGT level (covering bases) except monsoon-season West; the actionable
patterns are case-type ones: low-CAPE deep-moisture orographic plumes (moisture anomaly / IVT + duration should carry the
signal), and multi-day priming (forecast antecedent). Nothing here argues for adding WPC-style generic tags.

## 2026-10-22 Day 1 (Four Corners / Southwest) - first look on NWS flash flood warnings (2026-10-23, before UFVS)
32 FFWs in the 12Z Oct 22 - 12Z Oct 23 window (ABQ 12, FGZ 5, SLC 4, GJT 3, TWC 2, EPZ 2, LOX 2, HNX 1, PSR 1); 14
carry a CONSIDERABLE damage tag (none catastrophic / emergency). Max category over each warning's cells: first guess Day
1 >= SLGT 24/32, >= MDT 13/32; WPC 08Z >= SLGT 29/32, >= MDT 3/32. CONSIDERABLE warnings: both >= SLGT on 14/14; first
guess MDT on 9/14 (Mogollon Rim / Verde Valley x4, Globe, Clifton, Page, SE UT, San Juans x2), WPC MDT on 2/14 (San
Juans). First-guess misses at SLGT: north-central NM (ABQ, 7 warnings at MRGL; WPC SLGT). SW Utah (Zion - St George,
4 CONSIDERABLE): first guess MDT on Day 2 (Oct 21 run), SLGT on Day 1; WPC SLGT throughout. The AZ Mogollon Rim MDT
that WPC judged borderline (desk note 2026-10-22) verified with 4 CONSIDERABLE warnings.
LSRs (IEM, 12Z Oct 22 - 12Z Oct 23; output/lsr_20261022.csv): 58 flood-type (31 FLASH FLOOD, 27 FLOOD; AZ 24, CO 14, UT 12,
NM 5, CA 3). Category at each report's cell, first guess vs WPC 08Z: Day 1 >= SLGT 54 vs 55, MDT 29 vs 14; Day 2 (Oct 21)
MDT 30 vs 8; Day 3 (Oct 20) >= SLGT 45 vs 53, MDT 22 vs 0. Severe reports: Dennehotso AZ (homes flooded, water rescues /
evacuation of 30; FG MDT, WPC SLGT); Wet Beaver Creek swift-water rescue and Oak Creek 5,500 cfs (FG MDT all leads);
Hurricane UT Gould Wash evacuations and Virgin River 400 -> 4,290 cfs (FG MDT Day 2, SLGT Day 1; WPC SLGT); Largo Wash
NM evacuations (both MDT); South Fork CO - Park Creek bridge washed away, evacuations, RVs swept into the Rio Grande,
houses flooded (FG SLGT Day 1 / MRGL Days 2-3, WPC SLGT - edge of both). No first-guess HIGH on Day 1 (Model B severity
max 0.298 < tau 0.405); WPC described it as just below High risk levels. Counterexample to the Day 3 HIGH removal (2026-10-22): the
Oct 20 run's Day 3 HIGH (7 cells, Durango - Pagosa - Ignacio / NW NM) had 8 flood reports inside and 17 within one cell
(road closures and washouts; the South Fork bridge washout one cell east). Keep Day 3 HIGH off (0/6 out-of-sample at
100-yr ARI) but count this case when Stage IV / UFVS are final and revisit with the 2026-27 cases.
Provisional UFVS (posted Oct 23 21:00Z; 103 cells, 52 ARI-only): WPC 08Z beat the first guess - BS 0.0227 vs 0.0245;
SLGT+ coverage POD 0.62 vs 0.51, precision 0.32 vs 0.23; MDT precision 0.60 vs 0.46; impact SLGT+ POD 0.85 vs 0.67.
Our misses 50 cells (NM 18, CA 12, CO 9, OR/NV/ID 9; 15 with FFW/reports, 10 in north-central NM: Gallup, Grants,
Bluewater homes); our SLGT false-alarm cells 180 (AZ 55, UT 45, CA 25, NV 22) vs WPC 137. HFA rerun of the day: SLGT+
210, POD 0.50, BS 0.0248, NM misses 19 - no better. Guidance in the NM misses vs the UT/NV/CA false alarms: GEFS mean
0.71 vs 0.39 in, HRRR 0.59 vs 0.62 in, CAPE ~150 both, PW 0.74 vs 0.67 in, but 1-h FFG 1.70 vs 1.05 in - the model leaned on
FFG (high in NM -> low probability; low in the interior West -> SLGTs that did not verify). The NM impacts were urban
(street flooding, homes) - FFG understates urban runoff. Reconciles with the report-point view: our MDT caught the
high-impact cores (AZ Rim, SE UT, Page), but the SLGT envelope was misplaced. Candidates: urban/impervious input (also
SE FL), and a check of FFG weighting in the cool-season West.

## 2026-10-31: why the 10/31 Day 3 Dakotas/MN cell (45.5N 96.0W) is 59% (descriptive; nothing live changed)
Live v2.0 rerun into scratch reproduces 0.594 exactly. Chain: base GBM blend 25% (v2 25%, v3 28%) -> v1.2 stack 35% ->
**v2.0 stack raw 62%** -> isotonic 59% -> no doctrine change. The amplification is in the v2.0 Stage B logistic stack,
not the base models and not the calibration map. Largest term: AIFS deterministic 24-h total (log1p 1.56", coef +2.60,
+2.45 logits). Counterfactuals (all else fixed): AIFS total 1.32" (GEFS mean) -> 49%, 1.08" (AIGEFS mean) -> 39%, 0.75"
-> 33%; base 10% -> 33%. FFG enters weakly and with an odd sign (l_ffg6 +0.18; 6-h FFG 1.0" instead of 2.12" -> 49%,
lower). Rainfall vs local FFG: AIGEFS 0/31 members reach 6-h FFG anywhere in the 3x3 neighbourhood (wettest member
peak 6-h 1.27" vs FFG 2.1"; 16% reach half of it); AIFS ENS P(24-h >= 2") 4% (12% max in the neighbourhood). Reading:
the stack rewards one deterministic run's 24-h amount additively, without conditioning on how close rain gets to FFG
(forecaster's hypothesis B), on a recent sample with almost no comparable cases (limited calibration support; 59% is
above the sample's 54% maximum). Candidate Layer 1 input for a future pre-registered test: ensemble fraction of members
whose peak 6-h rain reaches the local 6-h FFG (AIGEFS / AIFS ENS), and/or AIFS total relative to FFG instead of alone.

## Open research questions after section 74 (2026-10-31; not pre-registered, nothing run)
**A. Ensemble threshold-exceedance inputs for the v2.0 stack (Layer 1).** Candidate predictors: fraction of valid
AIGEFS (and AIFS ENS where member data exist) members whose peak 6-h rain reaches the local 6-h FFG, plus a companion
fraction reaching the Atlas 14 ARI amounts used by the official target (24-h and 6-h), so the inputs match the target's
FFG-or-ARI definition, 12Z-12Z window and ~40 km neighbourhood (neighbourhood defined explicitly on the native AIGEFS
grid, not the 3x3 0.5-deg box of the diagnosis). Questions: information beyond existing QPF and QPF/FFG columns;
reduced overconfidence in high-probability low-instability cells (10/31 Dakotas: 0/31 members reached FFG, stack 59%);
skill preserved where members genuinely reach FFG; system-blocked evaluation with no feature or threshold selection on
held-out systems. Test as a predictor, not a gate.
**B. Moderate footprint.** Before any area rule, measure: Moderate area per forecast day; number and size of contiguous
Moderate regions; area per independently verified impact event; fraction of Moderate area with observed impacts;
overlap with verified impact footprints; event detection under progressive contraction (peripheral cells first).
First control for resolution: rasterize WPC's Moderate polygons onto the same 0.5-deg grid and recompute the area
ratio, so grid quantization is not mistaken for forecast philosophy. Central question: is the excess mostly peripheral
low-confidence coverage, or meaningful risk WPC chooses not to delineate at Moderate.
**Correction (2026-10-31, after VALIDATION.md section 76):** the "0/31 AIGEFS members reach 6-h FFG" point above is
uninformative - on the 0.5-deg grid members reach the cell FFG on only 0.03% of cell-days, and 40%+ cells with zero
members reaching FFG verify at their forecast rate (.513 vs .512). The stack-attribution findings stand.
**Correction 2 (2026-10-31, after VALIDATION.md section 77):** "the stack overweights the deterministic AIFS total" is
not supported as a class-wide fault: 40%+ cells with an inch-plus AIFS total below the 5-yr ARI verify at their
forecast rate (.553 vs .565 observed, 8,401 rows, 221 days), and re-expressing the term relative to the ARI leaves the
10/31 cell at ~59% (.591 -> .598). The term has leverage (counterfactuals stand) but the 59% is not an artifact of its
form. What remains specific to the case is limited calibration support in the north-central low-instability regime.

## Candidates after section 78 (2026-10-31; descriptive leads, not results; each needs its own pre-registration)
- **Warm-season low-CAPE, long-duration, flat rain:** impact yield 65/205 = .317 over 37 systems vs .53-.70 in the other
  large warm-season bins (section 78 descriptive). The most promising low-yield regime seen so far; regime composition
  (region, tropical vs mid-latitude, season month) must be examined before any test.
- **Exploratory associations (do not act on):** yield lower with higher GEFS member agreement (.60 / .54 / .44) and
  larger run-to-run change (.57 / .50 / .46); possible confounding by regime and forecast difficulty. The a_gefs_prev
  tertile analysis is invalid (tied zeros) and must not be interpreted.
- **Plains / upper-Midwest stratiform:** unsampled (section 78); collected through the live audit population instead.

## Candidate: CAPE-conditional calibration of low-rate cells (after section 82; not started, forecaster 2026-10-31)
Section 82: among low-rate cells the pre-rule score overforecasts progressively the lower the CAPE (plateau ~125-175
J/kg), strongest on impact truth - a possible Layer 1 conditional-calibration weakness, not a category-rule question.
Sequence: (1) 11/02 SD/MN verification; (2) accumulate Plains / upper-Midwest audit cases, especially low-rate,
marginal-CAPE; (3) reassess whether independent storm-system support justifies the complexity - including re-running
scripts/edge82.py unchanged on data after 2026-10-04 as an out-of-sample replication of the gradient once enough
systems exist; (4) only then pre-register. The experiment must: preserve Layer 1 ranking; compare against the
unadjusted model; evaluate FFG and impact separately; require gains in both calibration and overall skill; test a
smooth conditional adjustment against discrete CAPE bands; hold D2b fixed and report the overlap (a calibration that
lowers low-CAPE scores interacts with the rule that already caps them). Relation to section 73 (Southwest
low-instability recalibration, passed and deferred) to be stated.

## Candidate: the consequence axis - exceedance magnitude and duration (forecaster, 2026-11-01; not started)
Hypothesis: once FFG is exceeded, how far and how fast rain overwhelms it (R = Q / FFG by duration, 1 / 3 / 6 h)
separates consequential from marginal exceedances, after accounting for calibrated likelihood. Staged so it can fail
cheaply: (a) physics first, truth only, no model - does OBSERVED Stage IV overshoot relate to impact? Circularity: FFWs
are partly issued on radar QPE vs FFG, so warnings are not an independent outcome for this test; lean on reports /
damage, treat FFW separately with the dependence stated. (b) only if (a) holds: can overshoot be forecast? Expect this
to be hard (deterministic QPF misplaces the core at the 25-mi scale; ensemble members reached FFG on 0.03% of rows in
section 76), so the likely form is P(R >= k | exceedance) rather than a deterministic ratio. Axes are conditional, not
independent; keep two numbers. Not a gate. Pre-register before running; nothing touches section 81.
Review-log use: a separate consequence-oriented reading of REVIEW81.md (likelihood wrong / consequence over- or
under-estimated / footprint wrong / reasonable but different from WPC) - forecaster judgments for doctrine
development, never relabelled as verified impact truth.
Refinements for the Stage A pre-registration (forecaster, 2026-11-01): **hard dependency** - Stage B is not started
unless Stage A establishes the relationship. Stage A tests **dose-response among exceedances**, not exceedance vs
none: within cells where FFG was exceeded, do impacts rise consistently with R_d = Stage IV_d / FFG_d, separately for
d = 1, 3, 6 h (a relationship at one duration or in one region only needs heavy qualification). Outcomes: reports /
damage primary (no recorded impact is not proof of none; reporting varies in space and time); FFW secondary, with the
QPE-vs-FFG circularity stated. Unit: the storm system - uncertainty by system-block resampling, never thousands of
neighbouring cells as independent. Also: (i) feasibility before writing it - which sub-daily Stage IV and 1/3/6-h FFG
archives exist on a common grid and period (the section 79 layers hold exceedance yes/no, not magnitude); (ii) FFG level
as a stratifier / covariate, so "dose" means overshoot, not low-threshold places (wet soils, urban, terrain); (iii)
cell maximum overshoot, not cell mean (0.5-deg cells are much coarser than the FFG grid). Stage B output = conditional
exceedance probabilities P(R >= k | exceedance) or a conditional distribution, not a deterministic ratio. The 11/02 SD/MN
case (forecast near 1.0x FFG) is an illustration for the consequence-oriented review, not Stage A evidence.
Sequence unchanged: qualify the 11/01 nightly; review the 11/02 case on final truth; then pre-register Stage A.
Further Stage A requirements (forecaster, 2026-11-01): **maximum overshoot is an extreme-value statistic** - primary
metric stays the cell's maximum native-grid R_d, with a fixed valid-pixel mask and minimum coverage per cell, the count
of valid native pixels recorded per cell, and a pre-set sensitivity check (an upper percentile, e.g. 90th, and the
fraction of the cell at R_d >= k) to show the result does not rest on one pixel or on coverage differences.
**Spatial matching for storm size** - exposure is tied to the report / damage location through a pre-set neighbourhood
or event footprint, and the relationship is read both within storms and across storms, so "big storms have higher
maxima and more reports" cannot pass as dose-response. Order: feasibility (matching 1 / 3 / 6-h Stage IV and FFG) ->
exposure definition (native-resolution overshoot with FFG level, coverage and storm-size controls) -> Stage A ->
Stage B only if Stage A succeeds; a negative result at any stage stops the line.

## D1a (section 86 Day 1 16Z option (a)) event CSI loss, by level / region / season / size (2026-11-01, descriptive)
output/d1a_diag86.txt (same event scoring as section 86, Day 1). Hits are equal or higher at every level (5%: 884 ->
909 of 1199; 15% 657 -> 665; 25% 416 -> 412; 40% 186 -> 190 of 247). The CSI loss is all false-alarm objects: 25%
305 -> 330, 40% 229 -> 262, concentrated in small objects (< 10 cells: 40% FA 150 -> 181, 25% 193 -> 210), warm season
(40% FA 148 -> 183; warm 40% CSI .418 -> .376, cool .326 -> .367) and MDWST / NE / SE at 40% (FA 39 -> 61, 17 -> 25,
48 -> 58). Large events improve (40% CSI .847 -> .909). Fewer cells >= 15% but more objects: the update fragments into
small warm-season Slight/Moderate spots, the section 49 signature, now from the 06Z inputs. No rule from this.

## REFS / RRFS transition plan (forecaster, 2026-11-04) and RRFS archive assessment
Context: HREF, NAM, HiResW ARW and SREF retired 2026-11-04, replaced by RRFS / REFS; HRRR continues for now but will be
retired with RRFSv2 (not soon). The aim is to preserve and expose REFS's convection-allowing view **without conflating
it with the existing probability model**, then test for genuinely incremental skill once verification has accumulated.
| Priority | Work | Disposition |
|---|---|---|
| 1 | REFS P(> FFG) and P(> 5-yr ARI) map layers | **Done 2026-11-04** (commit 43ee118), display only, Days 1-2 |
| 2 | HREF / REFS overlap comparison | Limited transition study (below); descriptive |
| 3 | RRFS retrospective archive assessment | Begun 2026-11-04 (below) |
| 4 | REFS incremental-input evaluation | After adequate seasonal coverage, ~September 2027; pre-registered |
| 5 | RRFS Day 1 replacement model (for HRRR's retirement) | Only after sufficient retrospective or prospective training data |
| 6 | RRFSv2 adaptation | Design for version changes (relative features, recalibration step, post-upgrade check); implementation deferred |
**Archive assessment (S3 listings only, nothing downloaded, 2026-11-04):**
- `s3://noaa-rrfs-pds/retro_output_final/` - deterministic RRFS retrospectives only, three ~1-month periods: summer
  2023-07-01.. (31 days), winter 2024-01-08.. (32 days), spring 2024-05-02.. (30 days); cycles 00/06/12/18Z; CONUS
  `rrfs.tCCz.prslev.fNNN.conus.grib2` f000-f084 with .idx (byte-range access to APCP possible). About 93 days in
  total, no ensemble: enough for a feature / calibration sanity study, not for training a Day 1 replacement.
- `s3://noaa-rrfs-ops-pds/` - operational archive: `rrfs` and `refs` from 2026-08-12, `rrfsens` from 2026-09-09, to
  today (plus `firewx`). This, with our nightly REFS capture, is the real training history; it grows daily.
- Implication: a Day 1 RRFS replacement (priority 5) cannot be trained on retrospectives alone; it needs the
  operational archive to accumulate (a full warm + cool season, as for priority 4). The retrospectives can still test
  whether RRFS APCP-derived features behave like the HRRR ones the current Day 1 uses (distribution, placement).
**Priority 2, transition study (to be specified before it is run):** the HREF / REFS overlap is the 48 HREF cycles held
locally (2026-10-10 .. 11-03), all with REFS for the same cycles. Descriptive: per cycle and lead, compare REFS and
HREF P(> FFG) and P(> 5-yr ARI) fields (correlation, area >= 10 / 30 / 50%), and their verification on final UFVS (FFG
layer) and impact truth where final, with the first guess as reference. Purpose: document how the replacement differs
(location, magnitude, coverage) for forecasters; no model use. Sample is ~3 weeks, so no skill claims.
