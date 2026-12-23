# Validation protocol

Purpose: decide whether the ML ERO is better than WPC's issued ERO **before** it is shared, using rules fixed in
advance so the result cannot be tuned after the fact.

## 1. What is frozen before scoring 2026

| Item | Frozen value |
|---|---|
| Model | **50/50 blend** of v2 production (`models/ero_lgbm.txt`) and v3 final (`models/ero_v3_final.txt`, trained 2002-07..2025-12), chosen on the 2025 forward test before any 2026 scoring. Hashes in `output/sealed_2026/SEALED.json` |
| Labels for training | definition and per-region scales as committed; no re-calibration using 2026 |
| Climatologies (PWAT, Stage IV ARI) | computed from training years only |
| Truth | WPC UFVS daily observations (ST4>FFG areas, ST4>ARI, flash + regular flood LSRs, USGS) from the WPC ERO verification archive, rasterized with the 40-km rule (`ero/ufvs.py`) |
| Comparison | WPC **08Z/09Z** Day 1–3 EROs (IEM archive, CYCLE=8) vs our **00Z GEFS** run of the same date |
| Period | 2026-01-01 .. latest date with UFVS; all days scored, no cherry-picking |
| Smoothing | Gaussian σ = 1 grid cell on ML probabilities (as in all prior verification) |

Nothing about 2026 (scores, maps, case studies) is looked at before this table is agreed. The 2026 predictions are
already generated and **sealed** (`output/sealed_2026/`, SHA-256 recorded) so they cannot change after review.

## 2. Metrics (computed by `ero/verify.py` + `scripts/robustness.py`)

Primary: **Brier score difference, ML − WPC**, per lead day, against UFVS, with two WPC versions:
- *WPC nominal* — category midpoints (0.02 / 0.10 / 0.27 / 0.55 / 0.80): WPC as issued.
- *WPC recalibrated* — each category mapped to its observed frequency **in the same sample** (WPC's best case).

Secondary (reported, not pass/fail): BSS vs smoothed per-gridpoint monthly climatology, AUC, reliability
diagram, category-ring fractional coverage (as on WPC's site), area per category, per-region BSS, warm season.

## 3. Pass criteria (proposed — edit before scoring)

For Day 2 and Day 3 separately, the ML ERO "beats WPC" if **all** hold:
1. ML − WPC(recalibrated) Brier < 0, with the 95% **30-day block-bootstrap** interval excluding 0.
2. ML wins in ≥ 60% of calendar months.
3. Still < 0 after removing the 10 largest event days.
4. ML category areas verify within or above their lower bound on average (MRGL ≥ 5%, SLGT ≥ 15%).

Day 1: report the same statistics; claim only "comparable" unless criteria 1–3 hold.

## 4. Scorer validation

Our scorer (WPC's 08Z Day 1 ERO + our UFVS rasterization) compared with the category-ring fractional coverage printed
on WPC's own verification images, 12 random 2025 dates with SLGT+ plus 2026-09-28:

| Date | MRGL site / ours | SLGT site / ours | MDT site / ours |
|---|---|---|---|
| 2025-03-13 | 0.368 / 0.500 | 0.713 / 0.800 | |
| 2025-03-15 | 0.143 / 0.151 | 0.732 / 0.747 | 0.957 / 0.955 |
| 2025-05-05 | 0.054 / 0.068 | 0.090 / 0.102 | |
| 2025-06-26 | 0.085 / 0.097 | 0.133 / 0.141 | |
| 2025-07-19 | 0.044 / 0.047 | 0.192 / 0.214 | |
| 2025-08-12 | 0.052 / 0.061 | 0.235 / 0.219 | |
| 2025-08-26 | 0.043 / 0.051 | 0.065 / 0.062 | |
| 2025-09-06 | 0.041 / 0.050 | 0.000 / 0.000 | |
| 2025-10-07 | 0.121 / 0.114 | 0.320 / 0.368 | |
| 2026-09-28 | 0.12 / 0.112 | 0.155 / 0.166 | 0.04 / 0.060 |

Typical agreement ~0.01 (MRGL) and ~0.015 (SLGT); the outlier (2025-03-13) had small risk areas covering only a few of
our 0.5° points. On 2025-12-19/22/23 (Pacific NW atmospheric-river period) WPC's site reports FC = nan for every
category although risk areas were drawn (likely no FFG west of the Cascades); our scorer still scores those days.

## 5. Evidence so far (2025 forward test — nothing from 2025 used in training, tuning, calibration or climatologies)

| BSS vs UFVS (2025) | Day 1 | Day 2 | Day 3 |
|---|---|---|---|
| WPC, best-case recalibrated | 0.090 | 0.062 | 0.043 |
| v2 alone (clean) | 0.097 | 0.080 | 0.057 |
| v3 alone | 0.094 | 0.076 | 0.052 |
| **Blend (candidate)** | **0.105** | **0.087** | **0.063** |
| 30-day block bootstrap P(blend better) | 99.6% | 100% | 100% |
| months won | 10/12 | 12/12 | 10/12 |

Warm season (May–Sep 2025): blend 0.072 / 0.049 / 0.029 vs WPC 0.064 / 0.038 / 0.017.

## 6. Known limitations to state with any result

- **UFVS archive gaps are biased toward big events**: ~7% of days are missing (e.g. 2025-04-03..05,
  2024-09-11..13), and their mean max WPC Day-1 category is 2.62 vs 1.45 on scored days. On the missing 2025 days,
  scored against our own labels instead, the blend beats WPC by a larger margin than on scored days, so the
  exclusion does not appear to flatter the ML — but it should be stated.

- 0.5° grid (~50 km) vs WPC's finer verification grid.
- Moderate/High: too few cases for conclusions.
- Forward test and holdout are backtests; a prospective (live, timestamped) archive is the stronger evidence.
- Not yet compared to CSU-MLP v2022 on the same days.

## 7. Prospective archive

From the day the model is frozen, each daily run is saved to `output/live/<date>/` with the git commit, input
cycle, and a SHA-256 of the forecast grids, written before the verifying day ends. These are scored monthly
with the same code.

## 8. 2026 holdout result (scored once, 2026-10-07, after protocol approval)

Integrity: sealed predictions and both model files matched their SHA-256 in `output/sealed_2026/SEALED.json`.
Period: 00Z cycles 2026-01-01 .. 2026-10-04 (days present in the UFVS archive).

| 2026 | Day 1 | Day 2 | Day 3 |
|---|---|---|---|
| BSS ML blend | 0.082 | 0.058 | 0.042 |
| BSS WPC (best-case recalibrated) | 0.068 | 0.039 | 0.019 |
| (1) 30-day block bootstrap P(ML better) | 100% | 100% | 100% |
| (2) months won | 9/10 | 9/10 | 9/10 |
| (3) minus 10 biggest event days | 98% | 100% | 100% |
| (4) MRGL / SLGT obs freq | 12.8% / 23.8% | 12.0% / 22.3% | 11.0% / 20.5% |

**All pass criteria met for Days 1, 2 and 3.** Warm season (May–Sep): 0.082 / 0.058 / 0.041 vs WPC 0.070 / 0.042 / 0.022.
Reports: `output/verification_ufvs_HOLDOUT2026*.md`, `output/robustness_HOLDOUT2026.txt`.
2026 is now used; later model versions are judged on the prospective live archive (section 7).

## 9. Correction (2026-10-07): UFVS rasterization

Two bugs in `ero/ufvs.py` were found while reviewing case days:
1. The LSR, USGS and ST4 > 5-yr ARI layers are stored by WPC as bare MultiPoint geometries, not FeatureCollections, and
   were silently skipped. All "UFVS" scores above were therefore effectively **ST4 > FFG only**. (The LSRFLASH and
   USGS files on WPC's server are byte-identical; a layer with no observations holds a single (0, 0) placeholder.)
2. The ST4 > FFG layer has two contour bands; the "0.00-0.50" band is the gaps between exceedance areas and was being
   counted as observed (~13% extra area).

Fixed: `ufvs_v2.npz` = full UFVS (all layers), `ufvs_ffg.npz` = ST4 > FFG only; the original build is kept as
`ufvs.npz`. WPC's printed ERO-image fractional coverages match the FFG-only truth (MAE 0.010 MRGL, 0.021 SLGT; r
0.96-0.98) far better than the full set (MAE 0.058/0.084), so the site's score boxes are FFG-only; WPC's own slides show
both "FFG only" and "FFG, ARI, USGS, mPING, LSRs" versions. Re-scored (`scripts/rescore_truths.py`, 14-day block
bootstrap):

| BSS ML / WPC best-case | 2025 D1 | 2025 D2 | 2025 D3 | 2026 D1 | 2026 D2 | 2026 D3 |
|---|---|---|---|---|---|---|
| original truth | .105/.090 | .087/.062 | .063/.043 | .082/.068 | .058/.039 | .042/.019 |
| ST4 > FFG only | .099/.086 | .082/.060 | .059/.042 | .072/.061 | .049/.034 | .035/.016 |
| full UFVS | .108/.090 | .091/.062 | .066/.043 | .087/.072 | .063/.043 | .047/.024 |

P(ML > WPC) >= 98% in every cell. Conclusions unchanged; the ML's margin is largest against the full UFVS.

Known remaining issue: Stage IV counts melted snow/ice, so ST4 > FFG/ARI can fire under heavy frozen precipitation
(e.g. 2026-01-25: every observed cell had GEFS minimum 2-m temperature <= 32F). Roughly 2-4% of observed cells
(15-30% in Dec-Feb) are in sub-freezing air. This affects both WPC's and our truth and our v3 training labels.

## 10. Rules for model changes after v1.0 (written 2026-10-07, before any of these experiments are run)

The 2026 holdout was scored once (v1.0) and is no longer an unseen test. New versions are judged on the 2025 forward
test (full UFVS and FFG-only truths, both reported) and then prospectively on live days from 2026-10-08 onward.

**Forecast antecedent feature** (GEFS forecast QPF for the outlook's earlier days, used for Days 2-5). Adopted only if,
on 2025 against v1.0 (Days 2-3) / the Days 1-5 model (Days 4-5), all of:
1. BSS improves at each lead it is used for, P(better) >= 90% in a 14-day block bootstrap, under both truths.
2. It improves in at least 8 of 12 months.
3. No harm when GEFS was wrong: on days where GEFS's Day 1-2 QPF was badly off (ensemble-mean 24-h QPF vs Stage IV,
   top 20% of days by domain-wide absolute error), the per-day Brier score is not worse (P(worse) < 70%).
4. The 10 days it hurts most are listed and shown as maps for forecaster review before adoption.
If 3 fails, a constrained version (feature used only where GEFS members agree) may be tried once under the same rules.

**Frozen-precipitation mask** (labels and truth). Not a model change but a truth change, so it is applied to every
system (ML, WPC, CSU) at once and all published numbers are re-scored. Its effect is reported separately so it cannot
hide a model regression.

## 11. Frozen-precipitation mask (2026-10-07)

`scripts/frozen_mask.py`: ST4>FFG / ST4>ARI observations removed where MRMS shows the day's precipitation fell mostly
frozen (PrecipFlag snow, or typed precipitation at RAP surface temp <= 0 C; > 50% of the 0.5-degree cell's typed
precipitation). LSR/USGS kept. Removes 795 of 46,968 observed cells (1.7%), all Oct-May. Truths:
`ufvs_v2_masked.npz` (primary from now on) and `ufvs_ffg_masked.npz`.

| BSS ML / WPC best | 2025 D1 | 2025 D2 | 2025 D3 | 2026 D1 | 2026 D2 | 2026 D3 |
|---|---|---|---|---|---|---|
| full UFVS, masked | .111/.093 | .093/.064 | .067/.044 | .088/.074 | .063/.044 | .047/.025 |
| FFG only, masked | .099/.088 | .083/.061 | .059/.043 | .072/.062 | .049/.035 | .035/.016 |

P(ML > WPC) >= 97% everywhere; the ML-WPC gap is unchanged by the mask (both score slightly higher).

Missing-day sensitivity (`scripts/missing_days_check.py`, image-digitized truth on 41 of the 51 missing 2025-26 days):
adding them leaves the ranking unchanged (all days, Day 1: ML .124 vs WPC .112); on the missing (big-event-heavy)
days alone the two are roughly even.

## 12. v1.1 (v1.0 + AI ensembles) — rules written 2026-10-07, before the model is fit

**Model.** Per lead (Days 1-3), logistic stacking of: logit of the smoothed v1.0 probability; AIFS ENS 24-h
exceedance probabilities (>25, >50, >100 mm) and AIGEFS member probabilities (>25, >50 mm) and member-mean QPF, each
also as a 5x5-cell neighbourhood max; plus a missing-input indicator per source (missing values filled with 0).
Only inputs available before 08Z are allowed (GEFS ~04:25Z, AIFS ENS ~05:55Z, AIGEFS ~06:50Z; the 00Z IFS ENS open
data arrives ~08:01Z and is excluded).

**Fit.** All labelled days with AI inputs, inits 2025-07-02 .. 2026-10-06, frozen-masked full UFVS labels. Coefficients
frozen and saved with a hash before any live scoring.

**Out-of-sample estimate (already seen, so not the test):** leave-one-month-out CV gave +0.015-0.017 BSS over
recalibrated v1.0 at Days 1-3 (14-15/16 months), of which ~+0.005 also appears when stacking GEFS's own probabilities
(method effect), so the AI information is ~+0.010-0.012.

**The test is prospective.** v1.1, v1.0 and WPC's 08Z outlook are scored daily from inits 2026-10-08 onward against the
masked full UFVS and masked FFG-only truths (the daily scoring task). Adoption requires, after >= 60 scored days:
1. v1.1 BSS > v1.0 at each of Days 1-3, P >= 90% in a 14-day block bootstrap, under both truths;
2. v1.1 not worse than v1.0 by more than 0.01 BSS in any of the 8 regions at Day 1;
3. v1.1's category areas stay calibrated (observed coverage inside the official range for MRGL and SLGT).
Until then v1.0 remains the reference; v1.1 is shown alongside it, labelled experimental.

**Amendment (2026-10-07, before any live v1.1 forecast was made or scored).** The logistic stack was overconfident in
its tail on held-out months (forecast 70%+ verified 66-68% at Days 1-2; 40-70% verified 41-43%). A final isotonic
calibration map, fitted on the leave-one-month-out predictions only, is applied after the logistic model.
Frozen model: `models/stack_v11.json`, sha256 5a101f429302a54b5ce8f5beca3ad70315dea86a428d879c46782a0c51fa623c
(uncalibrated version kept as `stack_v11_uncalibrated.json`). LOMO BSS v1.0 -> v1.1: Day 1 0.098 -> 0.121,
Day 2 0.075 -> 0.096, Day 3 0.055 -> 0.074 (calibration map in-sample; the prospective test is what counts).

## 13. Missing UFVS days recovered (2026-10-08)

WPC publishes the same UFVS layers under vday2-5 names for each valid day. On 30 dates with vday1 files, the copies
were byte-identical (vday2 30/30, vday3 29/30, vday4 29/29, vday5 28/30); bad copies (e.g. a north-south flipped grid
on 2026-04-10 vday2) put ST4 exceedances over little Stage IV rain. `scripts/fill_ufvs_missing.py` takes the majority
copy per layer and requires a Stage IV plausibility score >= 25 mm: 59 of the 63 missing days filled, 2 rejected
(2025-05-07, 2025-11-03), 2 with no copies (2025-10-29/30). Provenance: data/raw/ufvs/filled_from_vday.json.
Previous truth files kept as *_prefill.npz.

Bulk FC vs WPC's chart (Day 1, 2025-10-07..2026-10-07): FFG-only MRGL 6.2/6.0, SLGT 21.2/20.8, MDT 42.9/45.5 (was
39.9); all layers MRGL 9.8/10.1, SLGT 27.5/27.4, MDT 52.7/68.2 (open question: point-observation radius / mPING).

Re-scored on the filled, frozen-masked truth (BSS ML / WPC best; P(ML>WPC)):
2025: D1 .126/.109 (99.9%), D2 .108/.079, D3 .084/.060. 2026: D1 .099/.089 (93%), D2 .074/.058, D3 .056/.038.
FFG-only masked: 2025 D1 .121/.108 (97%), D2 .104/.080, D3 .083/.062; 2026 D1 .087/.079 (94%), D2 .064/.050,
D3 .048/.030. The ML's 2026 Day 1 lead is now "probable" rather than certain; Days 2-3 unchanged.
Note: v1.1 (section 12) was fitted on the pre-fill truth and stays frozen for its prospective test.

## 14. Fair-format check: the ML drawn as categories (2026-10-08)

The ERO (and CSU on WPC's site) is scored as 4 category areas; the ML had been scored with continuous probabilities,
which carry a built-in Brier-score advantage. `scripts/categorical_check.py` bins the ML at 5/15/40/70% and gives each
category its observed frequency (the same best-case treatment as WPC). Masked full UFVS with recovered days:

| BSS (days ML wins) | ML continuous | ML as categories, best-case | WPC best-case | P(ML-cat > WPC) |
|---|---|---|---|---|
| 2025 D1 | .126 | .122 (43%) | .109 | 97% |
| 2025 D2 | .108 | .100 (60%) | .079 | 100% |
| 2025 D3 | .084 | .075 (62%) | .060 | 100% |
| 2026 D1 | .099 | .093 (42%) | .089 | 70% |
| 2026 D2 | .074 | .069 (55%) | .058 | 98% |
| 2026 D3 | .056 | .047 (59%) | .038 | 94% |

Conclusion: most of the earlier "ML wins 62-75% of days" came from the continuous format. As a categorical first
guess the ML is comparable to WPC at Day 1 and modestly better at Days 2-3. Headline claims use this format from now on.

## 15. Soundness checks (2026-10-08) — `scripts/sanity_checks.py`

1. **Leakage audit (code review):** observation inputs end before the forecast period: MRMS 24/72-h QPE ending 00Z on
   the run date (v2), Stage IV ERO-days ending 12Z the day before the run (v3). No WPC, label or UFVS-derived input in
   any model's feature list.
2. **Dumb baseline** (GEFS P(>1 in) nbhd + mean QPF, isotonic, leave-one-month-out; all systems as best-case
   categories): far below both ML and WPC (2025 D1-3: .051/.044/.023 vs WPC .108/.078/.059 and ML .121/.099/.075;
   2026 ~0). WPC is not a low bar, and the ML's skill is not just calibrated GEFS QPF.
3. **Reports-only truth** (LSRs + USGS, no Stage IV): BSS is near zero for everyone against this sparse truth, but the
   ranking is consistent with section 14: 2025 ML ahead at Days 1-3 (P 100%); 2026 roughly even (D1 WPC slightly
   ahead, P(ML>WPC) 24%; D2 64%; D3 92%). The ML's standing does not depend on Stage IV-based verification.

## 16. Retrain on corrected labels ("v1.0m") — rules written 2026-10-08 04:55 EDT, before training

What changes: training labels with the frozen-precipitation mask (`labels3_masked.npz`, `labels_2024cal_masked.npz`),
a strictly forward PWAT climatology for v3 (fit years only; fixes the section-"Days 4-5" leak), Days 1-5 in one model.
Everything else as v1.0 (same features, same LightGBM settings, same periods: fit 2002-07..2024-05, early stop
2023-06..2024-05, test 2025). Comparison: 50/50 blend vs the current models on the 2025 forward test (Days 1-3 vs v1.0,
Days 4-5 vs the current Days 1-5 model), fair categorical format (VALIDATION section 14), masked full UFVS and masked
FFG-only truths, 14-day block bootstrap.
Adopt if, under both truths: (1) no lead is worse by more than 0.002 BSS with P(worse) >= 90%; and (2) the mean BSS
over Days 1-5 is not lower. (The mask is a correctness fix, so "not worse" is the bar, not "better".) Otherwise keep
the current models and investigate.

## 17. v1.2 (AI ensembles + GEFS member agreement, Days 1-5) — rules written 2026-10-08 07:00 EDT, before fitting

**Base:** v1.0m (section 16) if it is adopted, else v1.0 (Days 1-3) + the Days 1-5 model (Days 4-5); base
probabilities for 2026 come from the same forward models (trained through May 2024), never from models that saw 2026.
**Inputs per lead (Days 1-5), all available before 08Z:** logit of the smoothed base probability; AIFS ENS 24-h
exceedance probabilities > 25/50/100 mm; AIGEFS member probabilities > 25/50 mm, member-mean QPF and member spread
(std of 24-h QPF); GEFS 31-member share > 1 in; each also as a 5x5-cell neighbourhood max; missing-source indicators.
No region or season terms. **Method:** logistic regression per lead, then an isotonic map fitted on out-of-fold
predictions (as v1.1).
**Data:** 00Z inits 2025-07-02 .. 2026-06-30 for fitting/CV; **2026-07-01 .. 2026-10-06 held back, untouched** until
the model is frozen. Truth: frozen-masked full UFVS with recovered days.
**Checks before freezing (all in the fair categorical format, vs the base and vs v1.1 where it exists):**
1. leave-one-month-out on the fit period: better than the base at each lead, P >= 90% (14-day blocks);
2. the held-back Jul-Oct 2026 period: better than the base at Days 1-3 combined and Days 4-5 combined (point
   estimates; this period is short, so it is a sanity check, not a significance test);
3. category reliability: MRGL and SLGT verify inside their ranges; MDT verifies >= 35%.
If 1-3 hold, refit on all data through 2026-10-06, freeze (hash recorded), and archive it nightly next to v1.0/v1.1.
**Adoption** (replacing v1.0/v1.1 as the reference) only after >= 60 scored live days, same criteria as section 12.

**Amendment to section 17 (2026-10-08 07:10 EDT, before any v1.2 fit has run): optional add-ons.**
The section-17 fit now saves a candidate (`models/stack_v12_core.json`) instead of freezing. Two add-on feature
groups are then tested, each against the core with the same data split, and kept only if it passes:
- **A. Precipitation type / snow level:** GEFS control precipitation-weighted 2-m temperature for the day, a frozen
  indicator (T2w <= +0.5 C, graded in EXPERIMENTS.md), and the freezing level above ground (km).
  Keep A if, on the fit period (leave-one-month-out, categorical), (1) cool-season (Oct-Apr) BSS improves over the core
  at Days 1-5 combined, and (2) no lead is worse than the core by more than 0.001 with P(worse) >= 80%.
- **B. NHC official forecast track:** from the operational a-deck (OFCL, the 03Z/06Z advisory available before 08Z):
  distance from each cell to the nearest forecast position valid in the ERO day (km), the forecast maximum wind at that
  position, and a Gaussian rain-shield proxy (intensity x exp(-d^2 / (2 x 250 km)^2)). Atlantic and East Pacific.
  Keep B if (1) on TC-affected days (any land cell within 500 km of a forecast position) BSS improves over the core
  (or core + A) at Days 1-5 combined, and (2) on all other days no lead is worse by more than 0.001.
  Because the sample holds only ~1.5 hurricane seasons, B is judged mainly on whether it helps without harming; a
  pass is a "promising", not a proven, result.
Final v1.2 = core + whichever add-ons pass; then the held-back Jul-Oct 2026 check and freezing as in section 17.

**Section 17 outcome (2026-10-08 07:59).** Base: current models (v1.0m not adopted). Core passed checks 1-3.
Add-on A (precip type / freezing level) KEPT: cool-season BSS 0.1024 -> 0.1096, no lead worse. Add-on B (NHC OFCL
track) DROPPED: on 92 TC-affected days BSS 0.0691 -> 0.0678 on top of core+A (the AI ensembles already carry the track
signal). Final v1.2 = core + A. Held-back Jul-Oct 2026 (fair categorical, base -> v1.2): D1 .1038 -> .1231,
D2 .0770 -> .1017, D3 .0544 -> .0740, D4 .0351 -> .0553, D5 .0176 -> .0313; reliability inside the official ranges at
all leads. Frozen: `models/stack_v12.json`, sha256 d43faef2e3b304862424c8b90d537f61470b19d1d09eefdd8379a20849019a77.
Weights: frozen indicator negative (-0.14..-1.10), T2w positive, freezing level above ground negative -> beyond the
snow/ice correction, A acts as a terrain/rain-efficiency adjustment (largest in the monsoon-season held-back months).
Next: prospective live test (>= 60 scored days) under section 12 criteria; not yet in the nightly archive.

## 18. v1.3 (v1.2 + disagreement-aware AI weighting) — rules written 2026-10-08 13:40 EDT, before fitting

Motivation (EXPERIMENTS.md): when GEFS and the AI ensembles disagree, the AI verifies better ~70% of Days 1-3 in the
warm season and ~50% in the cool season; v1.2 weights AI inputs by a fixed amount.
**Change:** add to the v1.2 design (core + add-on A) a per-map disagreement scalar D = 1 - spatial correlation of GEFS
P(>1 in) and AIGEFS P(>1 in) (5x5 nbhd max, land cells where either > 10%; D = 0 if undefined), a warm-season
indicator W (valid month May-Sep), and interactions D x {base, AIFS ENS p25 nmax, AIGEFS p25 nmax, AIGEFS mean nmax},
W x D, and W x D x {AIFS ENS p25 nmax, AIGEFS p25 nmax}. Same method (logistic + isotonic), same split
(fit .. 2026-06-30, held back 2026-07-01 .. 10-06), same truth, fair categorical format.
**Pass (vs v1.2, same split):** (1) fit-period leave-one-month-out BSS better at Days 1-3 combined, P >= 90% (14-day
blocks); (2) no lead worse than v1.2 by more than 0.001 with P(worse) >= 80%; (3) held-back Jul-Oct 2026: mean BSS over
Days 1-5 >= v1.2's; (4) reliability as section 17. If it passes it is saved as a candidate (`models/stack_v13.json`)
and only goes live after the user's OK; v1.2's live test continues regardless.

## 19. v1.4 (v1.2 + rainfall-rate / local-extremity inputs) — rules written 2026-10-08 16:20 EDT, before fitting

Motivation: v1.2's AI inputs are 24-h totals, so it cannot tell a fast mover (rain spread over the day) from a slow,
intense one, and it has no notion of what is extreme for the location (no FFG archive). Case: 2026-10-09 Day 2.
**Added inputs (per cell, ERO day, all available before 08Z):** for AIGEFS (31 members) and GEFS (31 members):
member-mean peak 6-h amount (in), P(peak 6-h > 1 in), P(peak 6-h > 2 in), concentration = mean(peak 6-h / 24-h total
where total > 0.5 in); P(any 6-h > local Stage IV 5-yr 6-h ARI) and P(24-h > local 5-yr 24-h ARI) (ARI from the
training years' Stage IV, `stage4.build_ari`); and observed 72-h antecedent rain (in) x AIGEFS P(peak 6-h > 1 in).
Each also as a 5x5 neighbourhood max where meaningful. Same method/split/truth/format as sections 17-18.
**Pass (vs v1.2):** (1) fit-period leave-one-month-out BSS better at Days 1-3 combined, P >= 90%; (2) no lead worse
by > 0.001 with P(worse) >= 80%; (3) held-back Jul-Oct 2026 mean BSS over Days 1-5 >= v1.2's; (4) reliability as
section 17, plus the 55%+ bin on the held-back months not more overconfident than v1.2's. Reported, not required:
the TC-affected-days subset. If it passes: candidate `models/stack_v14.json`, live only with the user's OK.

## 20. Calibration tail rule — written 2026-10-08 17:00 EDT, before testing

Problem: the isotonic map's top block can rest on a handful of cases (v1.2 and v1.4 Day 2: raw > ~0.95 -> 1.00).
**Rule:** after fitting the isotonic map on the fit-period out-of-fold predictions, merge the top block into the one
below it (pooled observed frequency) until the top block contains forecasts from at least **30 distinct valid days**;
repeat for every lead. Logistic coefficients unchanged.
**Adopt the capped map (per model) if**, on the held-back Jul-Oct 2026 months: (1) no lead's fair categorical BSS is
worse than uncapped by more than 0.001; and (2) the 55%+ bin's |forecast - observed| is not larger than uncapped at
any lead with >= 20 such cells. If adopted for v1.2, the capped v1.2 replaces the live v1.2 BEFORE its first live run
(2026-10-09 07:15Z) — documented as a pre-live amendment, like v1.1's in section 12.
**Outcome (2026-10-08 17:40 EDT):** v1.2 — check 2 fails at Days 1-3 (55%+ |fc-obs| D1 .001->.009, D2 .023->.025,
D3 .011->.076), so the live v1.2 stays uncapped (`stack_v12.json` unchanged). v1.4 — both checks pass at every lead
(held-back BSS equal or better; 55%+ |fc-obs| D1 .020->.015, D2 .062->.053, D3 .025->.003); capped map adopted as
`models/stack_v14c.json` (sha256 2016bf0a17c2819d7e03ad6b4242754dec9d12ad907211b032763af13c7991e7), tops
0.80/0.76/0.76/0.64/0.54 for Days 1-5. v1.4c is archived nightly next to v1.2 as an experimental product
(`models/ENABLE_V14`) and scored, but v1.2 remains the live first guess.

## 21. Live scoring waits for final UFVS — 2026-10-09

WPC's daybyday UFVS GeoJSONs first appear ~21Z the day after the 12Z-12Z window ends and are regenerated daily
through about valid + 4 days (Last-Modified headers on Sep 15 - Oct 7 2026 files: always valid + 4 days, 20:45-21:55Z).
Live scoring therefore scores a valid day only once it is >= 5 days old, re-downloading any cached file fetched
earlier (old copy kept as *.prelim.geojson). The one row scored on provisional files (init 2026-10-07 Day 1) was
removed and will be re-scored; backup in output/live/scores_v2.before_final_rule.csv. Backtests are unaffected
(their files were downloaded long after they were final).

## 22. Regional calibration for v1.2 (CSU-MLP regions) — rules written 2026-10-09, before fitting

Motivation: one CONUS-wide isotonic map; West/East behave differently (sections in EXPERIMENTS.md, 2026-10-09).
Regions (CSU-MLP figure): PCST lon < -117; ROCK/SW -117..-104 split at 38N; NGP/SGP -104..-95 split at 40N;
MDWST -95..-80.5 north of 36.5N; NE east of -80.5 north of 36.5N; SE east of -95 south of 36.5N. Groups for
calibration: WEST = PCST+ROCK+SW, PLAINS = NGP+SGP, MDWST, NE, SE. (`grid.region_of`, used for MRMS thresholds and
the base model's region feature, is a rougher approximation and is left unchanged.)
**Method (v1.2R):** v1.2 logistic unchanged. Per lead and group: isotonic map on the fit-period (Jul 2025 - Jun 2026)
leave-one-month-out predictions of that group, with the section-20 tail rule (top block >= 30 distinct days); a group
with < 40 distinct days having a positive label at that lead uses the CONUS map. Truth: masked full UFVS (unchanged).
**Adopt (vs live v1.2) only if, on held-back Jul-Oct 2026:** (1) fair categorical BSS not worse than v1.2 by > 0.001
at any lead and mean over Days 1-5 >= v1.2's; (2) in every group with >= 20 cells forecast >= 40%, |fc - obs| of the
40%+ bin not larger than v1.2's; (3) the two goals, reported per lead and required not to get worse together:
"early high end" = cells ML >= 40% that verified where WPC 08Z <= SLGT, and "high-end false alarms" = cells
ML >= 40% that did not verify where WPC 08Z <= SLGT — v1.2R fails if early-high-end hits drop by > 10% while false
alarms do not drop by more. Reported only: West / East 55%+ counts; the 2026-10-09 case.
If adopted: candidate `models/stack_v12r.json`; live switch only with the user's OK.
Clarification (2026-10-09, before fitting): "v1.2" in the held-back comparison means v1.2 refit on the fit period
only (as in section 17); the live stack_v12.json was refit on all months and is not out of sample on Jul-Oct 2026.

## 23. Regional logit shift for v1.2 (v1.2S) — rules written 2026-10-09, before fitting

Motivation: section 22 showed regional biases (SE/NE too hot, PLAINS/WEST too cool at 40%+) but per-region isotonic
maps were too flat. **Method:** v1.2 logistic and CONUS isotonic map unchanged; then per lead and region group
(section-22 groups) p' = sigmoid(logit(p) + b). b = maximum-likelihood shift on the fit-period leave-one-month-out
calibrated predictions of that group, shrunk by n/(n + 30) where n = distinct fit-period days with a positive label
in the group at that lead, and clipped to [-1, 1]. 25 numbers in total. Same split, truth and comparison as
section 22 (v1.2 refit on the fit period only). **Adopt only if** all three section-22 checks pass (held-back BSS per
lead and mean; 40%+ reliability per group with >= 20 cells; early-high-end hits vs false alarms where WPC <= SLGT).
If adopted: candidate `models/stack_v12s.json`; live switch only with the user's OK.

## 24. Full verification audit — 2026-10-11

Scripts: `scripts/audit_site.py`, `audit_bss.py`, `audit_site_20z.py`, `audit_timing.py`, `audit_independent.py`,
`audit_pipelines.py` (outputs in output/audit/).
1. **WPC's printed fractional coverage reproduced** (ST4 > FFG truth, category rings, 339 day-leads, Days 1-3):
   MRGL MAE .010-.016 (r .95-.97), SLGT .021-.035 (r .94-.98), MDT .057 (n=13). Stored truth = fresh re-rasterization
   from raw GeoJSON in 100% of cells. Day 2/3 images come from either the 09Z or the 21Z issuance (title shows which);
   our 08Z matches the 09Z images (e.g. 2026-04-27 D2: .235/.094 vs .237/.103) and our 2030Z fetch matches the 21Z
   ones (2025-11-20 D2 MDT .625 vs .672). Remaining outliers: thin coastal polygons the 0.5-deg grid can't resolve
   (2026-02-16), and 11 days where WPC's image has no outlook drawn although WPC issued one (IEM re-fetch identical
   to ours; e.g. 2025-12-21 MDT in N CA) — a WPC-side gap.
2. **WPC's printed BSS reproduced** by scoring categories at their lower bounds (.05/.15/.40/.70) against a
   climatology reference: r .92, MAE .035 (residual = their 2015-19 climatology on a 10-km grid vs ours). Our
   comparisons give WPC its nominal values or (headline) best-case observed frequencies, both more favourable to WPC.
3. **Timing:** shifting the truth by -2..+2 days, skill peaks at 0 for WPC and the ML at Days 1-3 (Day 1 BSS WPC
   .115 / ML .132 at 0 vs <= .023 at +-1). No off-by-one.
4. **Independent re-implementation** (Albers projection, true 40-km buffers): 0.3% of hit cells differ (edge
   rounding); the stored FFG-masked truth matches exactly; the masked full truth to 0.3%.
5. **Pipelines agree:** live-scoring truth = stored masked truths (0 differing cells, 12 days); viewer provisional =
   stored truth on final days; live v1.2 re-run bit-for-bit identical (Oct 9 and 10, all leads). Brier/fair-BSS unit
   checks pass. **Gap found and fixed:** days whose vday1 UFVS was never posted were recovered for the backtests
   (section 13) but not in live scoring (would have been skipped forever) — score_live now applies the same recovery
   rule (scripts/fill_ufvs_missing.recover_date). The viewer still shows the MRMS stand-in on such days (labelled).
6. **Leakage:** antecedent Stage IV ends 12Z D-1, MRMS ends 00Z init, all model inputs 00Z, labels used only as
   targets, PWAT climatology from analyses only; stacking/calibration fit on out-of-fold predictions.

## 25. v2.0 (hi-res Day 1 + FFG + AIFS Single) — rules written 2026-10-11, before any fitting

**Stage A (long-history hi-res model, Day 1 only).** Inputs per 0.5-deg cell from the HRRR time-lagged set (18Z D-1,
00Z, 06Z extended runs): 24-h totals, peak 1-h and 3-h rates (cell mean and cell max), hours over 1 in/h, run-to-run
agreement (min/mean/max across the 3 runs), 5x5 neighbourhood maxima; observed antecedent Stage IV (24/72 h ending 12Z
D-1); month; location. Labels: `labels_2024cal_masked` (MRMS/Stage IV labels calibrated to UFVS, frozen-masked).
LightGBM, trained on valid days 2021-09-16 .. 2025-06-30 only; it then predicts Jul 2025 onward **forward** (never
trained on the stack's fit or test months). FFG is not used in Stage A (archive starts Oct 2024).
**Stage B (stack).** v1.2's design (core + add-on A) plus: Stage A probability (logit and 5x5 max); FFG ratios
(HRRR peak 1-h / FFG 1-h, HRRR peak 3-h / FFG 3-h, HRRR 24-h / FFG 6-h, AIGEFS mean peak 6-h / FFG 6-h); AIFS Single
Day 1 24-h total and peak 6-h, and their ratios to FFG 6-h. Days 2-3 get the same minus HRRR/Stage A (AIFS Single and
AIGEFS ratios only). Same logistic + isotonic (with the section-20 tail rule) as v1.2; fit Jul 2025 - Jun 2026;
truth = masked full UFVS.
**Pass (vs v1.2, each lead Days 1-3; all must hold):**
1. Fit-period leave-one-month-out fair categorical BSS better (Days 1-3 combined P >= 90%); no lead worse by > 0.001
   with P(worse) >= 80%.
2. Held-back Jul-Oct 2026 BSS mean >= v1.2's. (These months have informed earlier decisions and are reported as a
   **reused** check; the real out-of-sample test is the shadow run, below.)
3. Not overboard: 40%+ and 55%+ bins no more overconfident (|fc - obs| no larger) than v1.2's, CONUS and separately in
   WEST and SE (bins with >= 20 cells); mean daily area >= 40% at most 1.25x v1.2's unless its 40%+ verifies at
   least as well.
4. Early-high-end rule as section 22 (hits ML >= 40% with WPC <= SLGT may not drop > 10% unless false alarms drop more).
5. Big days (as scripts/big_days.py): on WPC MDT+ days and top-10% verified-coverage days, mean Brier not worse than
   v1.2's (fit-period LOMO + held-back).
6. Reported, not required: Isaias (2026-10-09) zone breakdown; West/SE reliability tables.
**If all pass:** candidate `models/stack_v20.json`, run nightly in **shadow** next to v1.2 for >= 4 weeks (scored live,
viewer row); live switch only with the user's OK. If any fails: v1.2 stays; findings recorded.
**Outcome (2026-10-11): v2.0 does NOT pass section 25; v1.2 stays.** Checks 1, 2, 4 and 5 pass by wide margins (fit LOMO
BSS Days 1-3 .0960 -> .1136, P 100%, D1 .1184 -> .1454; held-back (reused) .0998 -> .1238, D1 .1226 -> .1644; big days
better on 71-98% of days at every lead). Check 3 fails on four bins where |fc - obs| grew by 0.01 (e.g. Day 1 CONUS
40%+: fc .54 obs .54 -> fc .54 obs .55; Day 2 55%+: .68/.68 -> .65/.64; Day 3 40%+: .52/.52 -> .54/.54) — i.e. the
"no larger" criterion had no tolerance and fails on rounding-level differences, not on overconfidence. Per the
pre-registration this is a fail; the rule is NOT being changed after seeing the result. Any amended criterion
(e.g. overconfidence = fc - obs > 0.02) must be written first and judged on new data (a shadow run).

## 26. v2.0 path to live — written 2026-10-11, after the section-25 result (user decision recorded)

The section-25 fail is kept on record. User decision (2026-10-11): proceed toward live, with these conditions written
before any further data is examined:
1. **Amended criterion** (applies from here on, judged on new data only): a bin is "more overconfident" only if
   fc - obs exceeds v1.2's fc - obs by more than 0.02 (bins with >= 20 cells). Checks 1, 2, 4, 5 of section 25 unchanged.
2. **HRRR availability variants:** the 06Z HRRR hours needed post ~07:28Z. A 2-run variant (18Z D-1 + 00Z D, both
   available by ~01:35Z) is trained the same way (Stage A and Stage B). If its fit-period LOMO Day 1 fair BSS is within
   0.005 of the 3-run version, the 2-run version becomes the primary (no schedule change); otherwise the 3-run version
   runs at ~07:35Z and the 2-run version is its fallback whenever an 06Z hour is missing.
3. **Shadow run:** the chosen v2.0 runs nightly next to v1.2 (archived, scored, viewer) for >= 2 weeks, mainly to
   prove the live pipeline reproduces the backtest pipeline (live AIFS Single from ECMWF open data checked against
   the dynamical.org history on overlapping dates). Switch to live after that with the user's OK unless the shadow
   shows a pipeline problem or a clear failure of the amended criterion.
4. The model frozen for the shadow run: Stage B logistic refit on all Jul 2025 - Oct 2026 rows with fit-period maps
   (as for v1.2), saved as `models/stack_v20_shadow.json`, sha256 recorded.
**Section 26 variant decision (2026-10-11):** fit-period LOMO Day 1 fair BSS 3-run .1454, 2-run (18Z D-1 + 00Z HRRR)
.1442 (difference .0012 < .005) -> the 2-run variant is primary (models/V20_VARIANT = 2run); no schedule change.
2-run Stage B results (data/fit_v20_2run.log): Days 1-3 fit LOMO .0960 -> .1132 (D1 .1184 -> .1442), held-back
(reused) .0998 -> .1225; same check-3 pattern as the 3-run (0.01-level).

## 27. Model B v0 (category guidance with a severity layer) — rules written 2026-10-11, before fitting

Purpose (user): practical WPC-style categories that still surface high-end events at Days 1-3+ and on the day. Model A
(v1.2 / v2.x) is untouched and never sees WPC outlooks (memory: model-a-b-separation).
**Severity inputs** (`scripts/build_sev_inputs.py`), per 00Z init 2021-01-01 .. 2026-10-10, Days 1-5, 0.5-deg cell,
against NOAA Atlas 14 100-yr amounts (`ero/atlas14.py`; WA/OR missing -> flagged): from GEFS 31 members — share of
members with 24-h >= 50% / 100% of the 100-yr 24-h amount and with peak 6-h >= 50% / 100% of the 100-yr 6-h amount,
max-member ratios, member-mean 24-h (in); from AIGEFS 31 members (Jun 2025+, else missing flag) the same; Day 1 from
the HRRR 2-run set (18Z D-1 + 00Z): 24-h and peak 6-h cell-mean ratios and an hourly-cell-max 24-h ratio; 5x5
neighbourhood maxima of the main ratios.
**Severity model:** logistic regression (inputs above + missing flags), target = a significant flash flood within
40 km that ERO day (NCEI Storm Events "Flash Flood" or "Flood", >= 1 death/injury or >= $1M damage, 12Z-12Z),
per lead. Fit on valid days 2021-01-01 .. 2024-12-31; test 2025 only (Storm Events 2026 not yet available).
**Category rule (v0):** MRGL/SLGT/MDT from Model A as in the viewer's hybrid view; HIGH only where Model A >= 0.70 AND
severity probability >= tau AND >= 3 connected land cells. tau per lead = the smallest value whose cells reached a
significant-impact rate >= 0.40 (WPC HIGH-day rate, section 25 diagnostic) on 2021-2024.
**Reported on 2025 (out of sample):** severity model AUC and reliability vs climatology; for WPC's 2025 HIGH days and
the hindsight candidates (output/modelb_diag2.csv) — whether severity >= tau in their area at Days 1-3; number of
days with any cell severity >= tau and no significant impact (false-alarm days). Model A's history only exists from
Jul 2025, so the full category rule is evaluated live in shadow; the severity layer is evaluated on 2025 alone.
**Adopt into the viewer (shadow row "Model B v0")** if the 2025 severity AUC > 0.80 and false-alarm days <= 2x WPC's
2025 HIGH-day count; otherwise report and revise with new rules.
**Outcome v0 (2026-10-11): does NOT pass.** 2025 AUC D1 .779, D2 .761, D3-5 .45-.53; severely miscalibrated (2025
cells at 40-100% verified 1.4-1.6%); no tau reachable. Target too rare/noisy (significant Storm Events within 40 km:
0.02% of cell-days) and inputs were not standardized.

## 28. Model B v0.1 — rules written 2026-10-11, after the v0 failure (2025 is now a second look)

Changes only: (1) target = observed Stage IV reaching the local Atlas 14 100-yr amount (24-h cell max >= A24 or
6-h cell max >= A6) within 40 km — WPC's own HIGH criterion, spatially complete; Storm Events significant impacts become
a reported validation (AUC of the severity probability against them); (2) inputs standardized (scaler + logistic).
Same inputs, split (fit 2021-2024, test 2025), tau definition (smallest severity probability whose fit-period cells
reach a target rate >= 0.40) and reports as section 27. **Pass:** 2025 AUC vs the 100-yr target >= 0.85 at Days 1-2
and >= 0.80 at Day 3; 2025 reliability within a factor 1.5 in bins with >= 200 cells; tau defined at Days 1-3.
2025 being a second look is recorded; the decisive test is the live shadow run.
**Outcome v0.1 (2026-10-11): does NOT pass** (reliability and tau). Discrimination is strong: 2025 AUC vs the 100-yr
target D1 .944, D2 .918, D3 .902, D4 .888, D5 .880; vs significant Storm Events impacts (validation) .928 / .884 / .870 /
.848 / .837. But badly over-confident (2025 D1 cells at 40-100% verified 6.5%, 15-40% verified 4%), and tau (target
rate >= 0.40) is reached only at D1 (.926, never in 2025) and D5; undefined at D2-3. WPC's 2025 HIGH days score high
relative to other days (max severity in MDT+ area .30-.56 except 2025-04-03 .09); hindsight candidates mostly low
(2022-07-27 Kentucky .018; 2023-01-09 California .59). No further variants on 2025 without the user's input on how
HIGH eligibility should be defined (see EXPERIMENTS.md).

## 29. Model B v0.2 — rules written 2026-10-11 after user decision (no quota; 2025 = third look)

User: "if there should be a high risk there should be a high risk. Not because of some high risk quota." Changes from
v0.1: (1) severity probability calibrated with isotonic regression on leave-one-year-out (2021-2024) predictions;
(2) tau per lead = the smallest calibrated severity probability whose fit-period cells (2021-2024) have a 100-yr-target
rate >= the rate observed inside WPC's own Day-d HIGH areas over 2021-2024 ("as dangerous as a typical WPC HIGH"),
requiring >= 50 such cells; no frequency matching. HIGH eligibility = severity >= tau AND Model A >= 0.70 AND >= 3
connected land cells. Same inputs, target, split and reports as section 28. **Pass:** 2025 AUC >= 0.85 (D1-2), >= 0.80
(D3); 2025 reliability within a factor 1.5 in bins with >= 200 cells; tau defined at Days 1-3. Third look at 2025
recorded; the decisive test is the live shadow run.

**Outcome v0.2 (2026-10-11): does NOT pass** (reliability). AUC passes (D1 .944, D2 .918, D3 .901) and tau is defined
at Days 1-3 (D1 .173, D2 .125, D3 .052; WPC HIGH-area 100-yr rates 2021-2024: D1 .256, D2 .223, D3 .085), but 2025 is
over-forecast 2-6x in bins with >= 200 cells (D1 .05-.15: fc .071 obs .034; D2 .02-.05: .034/.012; D3 .02-.05:
.030/.005). Implementation fix during the run: candidate tau values were first rounded to 4 decimals, which could
lift tau above the calibrated level it was chosen from (Day 1 tau .1727 > top level .17266); the rule says "smallest
calibrated severity", so the run was stopped and repeated with exact values (partial log kept:
output/modelb_v02_run_rounding_bug.log). With exact tau, 3 of 5 WPC 2025 Day-1 HIGH days reach tau in their MDT+ area
(Feb 15, Apr 4, Apr 5; not Apr 3, Dec 24); 10 2025 days have some cell >= tau (Model A >= 70% and 3-cell rule not
applied in this count), 1 with observed 100-yr rain under it.
Diagnostic (scripts/modelb_loyo_rel.py, output/modelb_v02_loyo.log): leave-one-year-out reliability 2021-2025 shows the
mid/top bins swing by year in BOTH directions — Day 1 .05-.15 bin obs/fc: 2021 2.9x (cold), 2022 0.4x, 2023 1.2x, 2024
1.3x, 2025 0.5x; Days 2-3 similar (2021/2023 cold, 2022/2025 hot). Cause: cell-level 100-yr exceedance (0.05% of
cell-days) comes from a handful of storm systems per year, so 4 fit years cannot pin down calibration at the top.
Recalibration on 2025 would only chase noise. Next lever: more years of the same model (GEFSv12 reforecast 2002-2019,
5 members, with Stage IV) — not pursued without the user's OK.

## 30. Model B v0.3 — rules written 2026-10-11, before any v0.3 inputs were computed

Purpose: fix v0.2's unstable calibration with ~20 years of the same model. **Inputs** (per lead Days 1-5): GEFS
5-member features (members c00/p01-p04 = gec00/gep01-04) with the section 27 definitions (p50/p100 24 h and 6 h,
rmax24, rmax6, mean24, 5x5 maxima of rmax24/rmax6) + missing flag + a14_missing + season. History = GEFSv12
reforecast 2002-07..2019-12 (scripts/refcst_pull.py); 2021+ = operational GEFS, same 5 members. No AIGEFS/HRRR (no
history; Day 1 HRRR may be stacked later as a separate pre-registered step). **Target** as section 28. Stage IV days
missing at IEM (Jan-Sep 2009) are dropped. **Method** as section 29 (logistic + isotonic on leave-one-year-out
predictions). **Evaluation:** leave-one-year-out over every year 2003-2024 (each year predicted by a model and
calibration that never saw it); 2025 reported separately (fourth look; not decisive).
**Gate 0 (data consistency, checked before fitting):** per-cell-day frequency of member-max 24-h >= 100-yr and of
p50_24 >= 0.4 in reforecast 2015-2019 vs operational 2021-2025 (land cells, Atlas 14 covered) within a factor 1.3;
otherwise stop and report.
**Pass (Days 1-3):** (1) pooled LOYO AUC >= 0.85 (D1-2), >= 0.80 (D3); (2) pooled LOYO reliability within a factor
1.5 in every bin with >= 200 cells; (3) stability: in the >= 0.05 bin, observed/forecast within 0.5-2.0 in at least
75% of years that have >= 100 cells in that bin; (4) tau (section 29 definition, WPC HIGH areas 2021-2024, using LOYO
predictions) defined at Days 1-3.

**Gate 0 outcome (2026-10-12 ~04Z): FAIL** (output/modelb_v03_gate0.txt). Reforecast 2015-19 vs operational 2021-25
frequency ratios: rmax24 >= 1: D1 1.25, D2 1.64, D3 1.21, D4 2.08, D5 2.76; p50_24 >= 0.4: 1.30 / 1.27 / 1.33 / 1.58 /
1.65. Diagnostic (output/modelb_v03_gate0_diag.txt): observed 100-yr rate was LOWER in 2015-19 (ratio 0.81), so the
difference is the model, not the weather: reforecast member-mean 24-h QPF is 15-17% higher at every lead, rmax24
quantiles q99/q99.9/q99.99 only 2-6% higher (13% at D5 q99.99); the gate thresholds sit beyond q99.99 where small
shifts multiply frequencies. Regrid ruled out (validated against NCEP's own 0.5-deg files, mean bias ~0).
Per the rule, v0.3 fitting stopped here.

### 30a. Amendment (written 2026-10-12 before running): Gate 0b transfer test

What matters is whether the reforecast-learned relationship holds for operational GEFS. **Gate 0b:** per lead Days
1-3, fit the section 30 model on reforecast years only (2002-2019; isotonic on leave-one-year-out predictions within
2002-2019), apply it unchanged to operational 2021-2024 (never seen). **Pass:** operational reliability within a
factor 1.5 in every bin with >= 200 cells, and operational AUC >= 0.85 (D1-2) / >= 0.80 (D3). If 0b passes, the
section 30 fit proceeds as written (pooled 2002-2024, no correction); if it fails, stop and report — no input
correction is attempted without a new pre-registered rule. 2025 is not used in Gate 0b.

**Gate 0b outcome (2026-10-12 ~04Z): FAIL at Days 1-2, PASS at Day 3** (output/modelb_v03_gate0b.log). Reforecast-
trained model on operational 2021-2024: AUC D1 .949, D2 .945, D3 .928 (higher than within the reforecast: .920 /
.913 / .899). Reliability: D1 .02-.05 fc .031 obs .043 (1.39x ok), .05-.15 fc .074 obs .132 (1.78x OUT); D2 .02-.05
.028/.050 (1.79x OUT), .05-.15 .072/.108 (1.50x OUT); D3 .029/.037 and .077/.093 (ok). The error is one-directional
(operational outcomes 1.2-1.8x more frequent than forecast), consistent with the reforecast's wetter QPF: the same
feature values mean more in operational GEFS. Unlike v0.2's year-to-year swings this is a systematic offset.
Per the rule, stopped; no correction attempted. Candidate next step (needs its own rule): pooled 2002-2024 fit with
a source indicator (reforecast/operational), or quantile-mapping reforecast QPF to operational per lead.

### 30b. Overnight chain (written 2026-10-12 ~04:30Z, before any of these runs; user OK to proceed while away)

Run in order; stop at the first variant that passes; if all fail, stop and report (no further variants tonight).
- **v0.3c:** section 30 pooled 2002-2024 fit + one input `src_reforecast` (1 for reforecast inits, 0 for operational).
  Live forecasts always use 0.
- **v0.3d:** no indicator; reforecast member 6-h QPF quantile-mapped to operational, per lead day (1-5) and season
  (DJF/MAM/JJA/SON), pooled over Atlas-14-covered land cells; reference distributions reforecast 2002-2019 vs
  operational 2021-2024 (2025 excluded); 1000 quantiles, values above the top quantile scaled by the top-quantile
  ratio; zeros stay zero. Features rebuilt from mapped QPF (data/processed/sev5q_inputs); operational unchanged.
- **v0.3e:** v0.3d inputs + the v0.3c indicator.
**Evaluation (each variant):** section 30 LOYO over 2002-2024 (Jan-Sep 2009 dropped). **Pass (Days 1-3)** = all of:
(1) pooled LOYO AUC >= 0.85 (D1-2) / 0.80 (D3); (2) pooled LOYO reliability within 1.5x in every bin with >= 200
cells; (3) **operational years 2021-2024 LOYO reliability within 1.5x in every bin with >= 200 cells** (what live
uses; added because of Gate 0b); (4) stability: >= 0.05 bin obs/fc within 0.5-2.0 in >= 75% of years with >= 100
cells; (5) tau (section 29 definition) defined. Days 4-5 reported only. 2025 reported (fourth look, not decisive).
A passing variant becomes "Model B v0.3" for a shadow run only (no live use without the user's OK).
**30b amendment (2026-10-12, before any c/d/e run; prompted by the user asking "how do we know there isn't something
better?"):** do NOT stop at the first pass — run all three variants (c, d, e) through the identical evaluation. Among
variants that pass all checks, select by **operational-years (2021-2024) LOYO Brier score averaged over Days 1-3**
(what live uses); if within 1% of the best, prefer the simpler (c < d < e). If none passes, report all three. The
selected variant still has had its choice made on 2002-2024; the untouched test is the live shadow run.
**30b amendment 2 (2026-10-12, before any c/d/e result; user asked what else was "first pass and move on"):**
(f) **Model family:** after c/d/e, the input variant with the best operational-years Brier (pass or not) is also fit
with LightGBM in place of the logistic regression (same LOYO + isotonic evaluation, same checks; params fixed now:
binary, learning_rate 0.05, num_leaves 15, min_data_in_leaf 2000, 300 rounds, feature_fraction 0.8, bagging 0.8/1,
monotone non-decreasing in the 9 QPF features). It joins the selection set (simplicity order c < d < e < LightGBM).
(g) **Subsample stability:** the selected configuration is refit with negative-subsample seeds 101 and 202
(Days 1-3). If any other candidate within the seed range (max - min of the selected one's operational Brier) of the
selected one is simpler, the simpler one is selected instead.
Backlog (not tonight): v2.0 Stage A hyperparameters never compared (do as part of v2.1, so the shadow is not reset);
v2.0's section-26 tolerance was added after seeing results — the go-live review must say so; viewer MIN_CELLS = 3 is
a judgment call.

## 31. Live-model "stopped because it worked" review — rules written 2026-10-12 ~04Z, before any run (user request)

Purpose: test choices in v1.2 / v2.0 that were set once and never compared. **Nothing live or in shadow changes
tonight;** a finding becomes a proposal for the user (and would still need the held-back check and a shadow run).
**Candidates (Stage B stacks, same inputs, same calibration as the frozen models: v1.2 isotonic, v2.0 capped map):**
(i) logistic C = 0.1 and C = 10 (current: 1.0); (ii) LightGBM stack (binary, learning_rate 0.05, num_leaves 15,
min_data_in_leaf 2000, 300 rounds, feature_fraction 0.8, bagging 0.8/1, no monotone constraints; same negative
subsample and weights as the logistic fit). v1.2 inputs: Days 1-5; v2.0 inputs: Days 1-3.
**Evaluation:** fit-period (Jul 2025 - Jun 2026) leave-one-month-out fair categorical BSS, exactly as sections 17/25
(scripts/fit_v12.py `fit` replaced, everything else reused); held-back Jul-Oct 2026 reported (reused data).
**A finding** = a candidate better than the frozen configuration by >= 0.002 BSS on the lead group (Days 1-3; and
Days 4-5 for v1.2) with block-bootstrap P(better) >= 90%, no lead worse by > 0.001 with P(worse) >= 80%, and the
held-back point estimate not worse. Otherwise the frozen choice stands (and is now a compared choice).
**Not tonight (cost):** v2.0 Stage A hyperparameters (each config needs Stage A retraining + forward predictions +
Stage B rebuild, several hours each) — proposed for v2.1.

**Section 31 outcome, v1.2 (2026-10-12 ~04:30Z; output/stack_alternatives.txt).** Baseline reproduces the recorded
v1.2 (held-back D1-3 .1222/.1018/.0739 vs .1231/.1017/.0740 in section 17; the 0.001-level differences are the
negative-subsample draw). LR C=0.1 and C=10: no finding (|gain| <= .0003). **LightGBM stack: FINDING for Days 1-3**
(fit LOMO .0957 -> .0994, +.0037, P(better) 100%, no lead worse; held-back .0995 -> .1049); Days 4-5 no finding
(fit LOMO .0422 -> .0384, both leads worse; held-back .0424 -> .0446 — mixed).

### 31a. v1.2L shadow (user OK 2026-10-12 ~04Z: "Go ahead with the 1.2 shadow run change")
v1.2L = v1.2 inputs + LightGBM stack Days 1-3 (section 31 settings), frozen v1.2 logistic for Days 4-5 (the per-lead
split was chosen after seeing section 31, so it is a selection the shadow must confirm). Frozen by v1.2's procedure
(scripts/fit_v12l.py: fit-period LOMO -> isotonic; final refit on all rows through 2026-10-06). Runs nightly next to
v1.2 (scripts/live_v12l.py, switch models/ENABLE_V12L), scored (bs_v12l), viewer row "v1.2L (shadow)". Live v1.2 is
unchanged. **Go-live criteria (judged on new data only):** >= 2 weeks (target 4) of final-UFVS-scored days; Days 1-3
mean Brier (and fair categorical BSS) not worse than v1.2's; no 40%+/55%+ bin more overconfident than v1.2's by
> 0.02 (fc - obs, bins >= 20 cells, CONUS); live/backtest parity check passes; then the user's OK.

**Section 31 outcome, v2.0 2-run (2026-10-12).** Baseline fit LOMO D1-3 .1428/.1057/.0889 (section 26 recorded D1
.1442; subsample-level difference). LR C=0.1 and C=10: +.0008 each (P 100%) but below the .002 bar and held-back
mixed -> no finding. **LightGBM stack: FINDING** (fit LOMO .1127 -> .1177, +.0050, P(better) 99%, no lead worse;
held-back .1219 -> .1227; Day 1 held-back .1600 -> .1572 slightly worse, Days 2-3 better).

### 31b. Shadows built and checked (2026-10-12 ~04-05Z, user OK: "Go ahead with the 1.2 shadow run change ...
run any shadow run changes for 2.0 as well")
- **v1.2L** frozen (scripts/fit_v12l.py; models/stack_v12l.json sha256 119728f5...; Days 1-3 fit LOMO .0990, held-back
  .1040). Parity: live script Days 4-5 identical to archived live v1.2 (Oct 11 init, max diff 0); Days 1-3 live vs
  backtest pipeline on a held-back init (Oct 1) max diff 2.8e-8. One Day-4 cell (v1.2's own unchanged logistic path)
  differs by 0.013 (mean 5e-6): an isotonic step-edge in v1.2 itself, pre-existing, logged. Switch models/ENABLE_V12L;
  backfilled output/v12l_shadow/2026100{9,10,11}.
- **v2.0L** frozen (scripts/fit_v20l.py; models/stack_v20l_shadow_2run.json sha256 24085aff...; fit LOMO .1167,
  held-back .1224). Computed inside scripts/live_v20.py from the identical v2.0 inputs, guarded so it cannot alter v2.0:
  v2.0 rerun for Oct 9/10/11 identical to the archived v2.0 (max diff 0); v2.0L backfilled only for those dates.
  Switch models/ENABLE_V20L. Go-live criteria for v2.0L: as section 31a, relative to v2.0 and to v1.2.
- Both are hotter than their parents at the top end on the Oct 9-11 inits (e.g. Oct 11 Day 2 max v1.2 .36 vs v1.2L
  .63; v2.0 .43 vs v2.0L .60); the overconfidence criterion in 31a is what the shadow must clear.

### 30c. Model B v0.4 rule (written 2026-10-12 ~05Z, before any v0.4 run)
v0.3c showed that a cell-level "100-yr within 40 km" probability from 5 GEFS members never reaches the WPC HIGH-area
rate (tau undefined at Days 1-3; max calibrated values ~.15-.20 vs .22-.26 needed). WPC's criterion is about the
AREA. **v0.4 = target "Stage IV >= Atlas 14 100-yr within 100 km"** (radius chosen from WPC HIGH-area rates computed
2026-10-12 — 40 km .24, 100 km .41, 150 km .53 of HIGH cells; base rate .0021 at 100 km — not from any model result),
derived from the raw-hit cache (verified: rebuilding 40 km from it matches the existing target on all 8324 days).
Inputs: the section-30b selected input variant (or, if none passes, the one with the best operational Brier). Same
LOYO evaluation, checks and tau definition (WPC HIGH-area rate at 100 km). Then (f) LightGBM and (g) seeds apply to
the best of v0.3/v0.4 as written in 30b.

**30b/30c outcomes (2026-10-12 ~05:30Z).** v0.3c/d/e all FAIL (tau undefined Days 1-3); selection scores
(operational Brier, Days 1-3 mean) c 5.0812e-4, d 5.0803e-4, e 5.0811e-4 -> within 1% -> c. v0.4c (logistic,
100 km): Day 3 PASS, Days 1-2 FAIL (tau undefined; WPC HIGH-area rates D1 .510, D2 .432). (f) v0.4c LightGBM:
**Day 1 PASS** (all bins in range incl. .40+ fc .561 obs .407; 22/22 years; tau .435), **Day 2 FAIL** (tau undefined;
the 158 cells >= .40 are all operational-year cells and verify at .070), **Day 3 PASS** (tau .129). (g) not
triggered (no passing configuration).

### 30d. Rule (written 2026-10-12 ~05:35Z, before running): v0.4d LightGBM + seed robustness
The Day-2 top bin (all operational-year cells) suggests a source-flag interaction learned by the trees. (h) Run v0.4d
(quantile-mapped inputs, no flag) with LightGBM, same everything else. (i) Refit v0.4c LightGBM with seeds 101 and 202
(Days 1-3) to see whether its Day 1/3 passes survive a different negative subsample. A configuration counts as
passing only if it passes Days 1-3 with its default seed AND its Day-1/Day-3 passes hold for both other seeds.
If v0.4d LightGBM passes Days 1-3, run (i) for it too. Selection between passing ones by operational Brier, then
simplicity (c < d). If nothing passes: stop and report (Model B goes to the user as "Day 1 and Day 3 achievable,
Day 2 not yet").

**30d outcome (2026-10-12 ~07Z): no configuration passes Days 1-3 robustly -> stop (per rule).** LightGBM, 100 km
target, six fits (inputs c and d x seeds 7/101/202): **Day 1 passes 6/6** (all bins in range incl. .40+, e.g. d
default fc .546 obs .518; 21-22/22 years; tau .30-.43 depending on the draw); **Day 3 passes 6/6** (tau ~.13);
**Day 2 passes 2/6** (c-s101, d-default; the others: tau undefined or the .40+ bin out of range — Day 2's top end
rests on ~100-600 cells and flips with the negative subsample). v0.4d default (models/modelb_v04d_r100_lgbm.json,
sha256 c3e8c410...) is the best single fit (selection score D1 2.8537e-3; only one 2025 Day-1 day >= tau: WPC's own
HIGH of 2025-12-24, verified). Result for the user: a calibrated "chance of >= 100-yr rain within 100 km" product
(Days 1-5) is achieved, with an absolute HIGH-eligibility bar that is robust at Days 1 and 3 but not yet at Day 2.
Not adopted, not in shadow (no robust pass); decision on next steps is the user's.

## 32. Model B v0.5 (bagging) + Model B shadow — rules written 2026-10-12 17:20 EDT, before any v0.5 run

User: "whatever you think, go ahead". **Why:** section 30d showed the Day-2 verdict flips with the negative-
subsample draw (2/6 passes); averaging several fits is the standard remedy for that kind of variance.
**v0.5 = v0.4 LightGBM (100-km target, same params) bagged:** 5 members, each with its own 10% negative subsample and
LightGBM seed; prediction = mean of the 5 raw probabilities; LOYO and isotonic exactly as section 30. Inputs c and d
both run. **Robustness built in:** each variant is run twice with disjoint member seeds (bag A: base seed 1, bag B:
base seed 2). **Pass (per variant):** bag A AND bag B each pass all section-30b checks at Days 1, 2 and 3. Selection
between passing variants: operational Brier (bag A, Days 1-3 mean), 1% tie -> simpler (c < d). If neither passes,
v0.4d (default seed) remains the best single fit.
**Model B shadow (built now, judged on new days only; no live use):** per 00Z init, Days 1-3:
severity = selected model (v0.5 if it passes, else v0.4d default) P(>= 100-yr within 100 km);
categories = v1.2 (live) probabilities as usual, except HIGH (>= 70%) is kept only where severity >= that day's tau
AND the HIGH area is >= 3 connected land cells; elsewhere a v1.2 >= 70% cell is shown as MDT. A HIGH may also be
suggested where severity >= tau, v1.2 >= 40% and the area has >= 3 connected cells (WPC practice: "high confidence in
>= 100-yr" with MDT-level coverage). Day 2 HIGH eligibility is OFF unless the selected model passed Day 2 robustly.
Output day{N}_modelb.npz (severity, category) + map; viewer rows; scored like the others.
**Section 32 shadow built (2026-10-12 evening).** scripts/live_modelb.py; config models/modelb_shadow.json (v0.4d
default fit, HIGH eligible Days 1 and 3; Day 2 off); switch models/ENABLE_MODELB; archive hook after v1.2; scored
(bs_modelb); viewer row "Model B (shadow): v1.2 + HIGH gate"; backfilled output/modelb_shadow/2026100{9..12}.
Input parity: live design vs training table for a 2024 init, Days 1-3, max diff 0. First cases: Oct 9 Day 1 (Isaias,
FL Panhandle) v1.2 had 15 cells >= 70%; severity max .30 < tau .41 -> gated to MDT; Stage IV: no cell in that area
had 100-yr within 100 km (max 24-h cell max 10.1 in). Oct 9 Day 3 (valid Oct 11) upgraded 10 cells to HIGH in
central Nevada (v1.2 .57, severity .24 vs tau .13) — post-TC Rachel; to be judged when Stage IV/UFVS post.
**Section 32 v0.5 outcome (2026-10-12 22:00 EDT): does NOT pass; shadow stays on v0.4d (Day 2 HIGH off).**
Bagged (5 members) LightGBM, 100-km target. c bag A: D1 FAIL (operational .40+ bin fc .574 obs .340), D2 FAIL, D3
PASS; c bag B: PASS D1-3; d bag A: D1 PASS, D2 FAIL (tau undefined: top cells verify .413 vs WPC Day-2 rate .432),
D3 PASS; d bag B: D1 PASS, D2 FAIL, D3 PASS. Across all ten LightGBM 100-km fits tonight (6 single + 4 bagged):
**Day 3 passes 10/10, Day 1 9/10, Day 2 3/10.** Bagging did not settle Day 2: it sits at the edge of what 5-member
GEFS can support (and WPC's own Day-2 HIGH sample is only 148 cells). Next lever for Day 2 is hi-res input (v2.1 era).
**First guess definition (2026-10-12, user: "a first guess field ... look at and put down, then tweak").** The Model
B shadow is the first-guess product: v1.2 categories with the HIGH gate; extended to Days 4-5 (no severity model:
HIGH capped at MDT); cells whose HIGH is removed are shown at 69% (was .699, which rounded to "70%" in the viewer).
Days 1-3 categories unchanged by the extension (checked bit-for-bit on Oct 9-12). Viewer reorganized around it.
**First guess B (2026-10-13, user OK).** Same Model B HIGH gate applied to v2.0 (FFG-aware; Days 1-3, Days 4-5 from
v1.2): day{N}_modelb20.npz, scored as bs_modelb20, viewer row "First guess B". Runs nightly next to the v1.2-based
first guess; backfilled Oct 9-13. Which becomes THE first guess is decided at the ~Oct 26 checkpoint by the scores.
Reason (user discussion): v1.2 has no flash-flood-guidance input (e.g. Plains Oct 14: high-confidence 1-2 in rain over
dry soils, FFG 6 h ~4 in).

## 33. Early-detection scorecard — written 2026-10-13 evening, before any of it was computed

User goal: "capturing something earlier than WPC does, AND being confident AND accurate about it" at every level
(MRGL 5%, SLGT 15%, 25%, MDT 40%, HIGH 70%; MDT/HIGH matter most), with severity still deciding how high to go.
Cell-level Brier does not measure this, so this event-level scorecard is the basis for choosing ONE first guess.
**Observed events:** practically perfect field = UFVS (masked full) smoothed with a 2.5-cell Gaussian (scripts/
report_data.py); for level L, connected (8-neighbour) land areas with PP >= L and >= 3 cells.
**Forecast areas:** cells >= L (WPC: category >= the level; WPC has no public 25% level -> n/a), patches >= 3 cells.
**Per valid day, level and lead (Days 1-5):** an observed event is DETECTED if any forecast cell >= L lies within
100 km of it; a forecast area is a FALSE ALARM if no observed PP >= L lies within 100 km. POD, FAR, CSI (by area
counts). **Early detection:** per observed event, the earliest lead detected (and the earliest lead from which it is
detected at every shorter lead = "held"); compared with WPC.
**Sample:** out-of-sample 2025-26 (inits 2025-07-02 .. 2026-10-06; v1.2's fit-period leave-one-month-out + held-back
predictions; Model B v0.4d severity is out-of-sample from 2025). **Candidates:** v1.2 (Days 1-5), v2.0, v1.2L, v2.0L
(Days 1-3), blend4 = mean of the four (Days 1-3; Days 4-5 = v1.2), each with the Model B HIGH gate (Days 1, 3; others
capped), plus one MDT-merit variant on the best base: MDT needs >= 55% or (>= 40% and severity >= 0.025; the cut is
taken from the 2026-10-13 diagnostic on the same data, so this variant is optimistic). WPC D1-5 (08Z) for comparison.
**Selection:** weighted event CSI over Days 1-3 (weights 5%:1, 15%:1, 25%:1, 40%:2, 70%:2; levels with < 10 observed
events reported but not weighted); within 1% -> simpler (single model < blend; no MDT rule < MDT rule). Reported in
full; the user decides which becomes the first guess.
**Section 33 outcome (2026-10-13 13:40 EDT; output/early_detect.txt).** Weighted event CSI, Days 1-3: FG-v20 .331
(best), FG-blend4 .322, FG-v20l .322, FG-v12l .301, FG-v12 .295, WPC .203; FG-v20 + MDT merit .328 (no gain -> not
used). Early detection vs WPC (observed PP events, 2025-26 out-of-sample): SLGT POD D1/D3/D5 .79/.67/.42 (v2.0; D5
v1.2) vs WPC .45/.25/.08, FAR ~.31-.33 vs .11-.17; MDT POD D1/D3/D4 .71/.30/.16 vs WPC .16/.03/.01, FAR ~.40-.43 vs
.18-.33; MDT events detected by Day 3: v2.0 30% vs WPC 3%. HIGH-level PP events (21): nobody detects (<= 10%).
Recommendation to the user: First guess = FG-v20 ("First guess B"); next test = run-to-run consistency rule for
Days 2-5 to cut false alarms (the "confident" part).

### 33a. Run-to-run consistency rule — written 2026-10-13 ~14:00 EDT, before running (user OK)
First guess = "FGB": v2.0 base + Model B HIGH gate for Days 1-3, v1.2-based for Days 4-5 (as in the viewer).
**Rule (Days 2-4; Day 5 has no earlier run, Day 1 unchanged):** a cell >= 40% at lead d is lowered to 39% unless the
previous day's run (lead d+1, same valid day) had >= 40% within 100 km; then the same for 25% (lowered to 24%).
**Adopt** if the weighted event CSI (Days 1-3, section 33 weights) is within 1% of FGB's or better AND the MDT (40%)
false-alarm ratio averaged over Days 2-4 drops. Reported with POD changes and the detection/hold statistics.
**33a outcome (2026-10-13 ~14:40 EDT): do NOT adopt** (output/early_detect_consistency.txt). MDT FAR Days 2-4 .411 ->
.293, but POD fell (MDT D2 .37 -> .30, D3 .30 -> .16; 25% D3 .52 -> .21) and weighted CSI .3309 -> .3049 (-8%). Many
real early events first appear in one run without nearby support from the previous run, so a persistence filter
removes real detections with the noise. First guess unchanged (FGB). Possible display-only alternative (no scoring
effect): hatch >= 25% areas that are new this run.

### 33b. Small-isolated-area rule — written 2026-10-13 evening, before running (user OK)
**Rule (all leads):** group the first guess's >= 5% cells with a 60 km buffer (as the system definition); any group
with < 15 cells whose peak is < 25% is removed (set below 5%). Thresholds come from the overshoot breakdown on the same
2025-26 data (systems < 15 cells overshoot 59%), so the result is optimistic. **Scored** with the section-33 event
scorecard and the system scorecard (fixed footprints). **Adopt** if MRGL event CSI (Days 1-3 mean) improves AND the
weighted event CSI (Days 1-3) is within 1% or better; report POD/FAR, system overshoot, peak-right and system Brier.
**33b outcome (2026-10-13 evening): ADOPT** (output/early_detect_smallarea.txt). MRGL event CSI (Days 1-3) .614 -> .634;
weighted CSI .3309 -> .3338. MRGL D1 POD .83 -> .74, FAR .29 -> .17 (WPC .72/.14); detected by Day 5 72% -> 64% (WPC
52%). Systems Day 1: overshoot 37.9% -> 22.6%, peak right 37.8% -> 46.9%, mean system Brier .09072 -> .09042; Day 3
overshoot 26.7% -> 18.8%. Levels >= 25% unaffected by construction. Applied in scripts/live_modelb.py after the HIGH
gate (identical to the tested rule, checked); backfill Oct 9-13 regenerated.

## 34. Northeast fix: storm-motion / instability / duration inputs — written 2026-10-13 evening, before building
Motivation: system scorecard (Day 1 overshoot NE 52%, worst NE-JJA 58%) and the WPC D1 forecaster's reasoning on
2026-10-13 ("progressive motions and limited instability"). **Inputs added to the v2.0 2-run Stage B matrix, per lead
Days 1-3, from the GEFS 0.5-deg ensemble mean of the same 00Z cycle:** cloud-layer wind speed (vector mean of
700/500/300 hPa winds, averaged over the day's 18Z and 06Z samples), 850-hPa wind speed (mean of the day's four 6-h
times), Corfidi-type magnitude |V_cloud - V_850|, day-max CAPE (GEFS 180-0 mb), day-mean PWAT, peakiness = max 6-h /
24-h member-mean QPF (0 when 24-h < 1 mm), rain-to-motion = log1p(24-h member-mean QPF mm / max(cloud-layer speed,
3 m/s)). **Candidates:** v2.0i = v2.0 logistic stack + these (capped map, as v2.0); v2.0Li = LightGBM stack + these
(section-31 settings). **Evaluation (out-of-sample as sections 25/33):** fair categorical BSS (fit-period LOMO + held-
back) vs v2.0; then each as first-guess base (Model B HIGH gate + small-area rule) in the event scorecard and the
system scorecard. **Adopt a candidate as the first-guess base only if all hold:** (1) NE Day-1 system overshoot rate
drops vs the current first guess; (2) weighted event CSI (Days 1-3) >= 0.99 x current; (3) fair BSS Days 1-3 not worse
than v2.0 by > 0.001 with P(worse) >= 80%; (4) no region's Day-1 peak-right rate on systems observed SLGT+ drops by
> 5 points. If both pass: higher weighted CSI, then simpler (v2.0i < v2.0Li). Otherwise nothing changes.
**Section 34 outcome (2026-10-13 ~17:15 EDT): no candidate passes; first guess unchanged** (output/ne_fix.txt).
Fair BSS Days 1-3 (fit LOMO / held-back): v2.0 .1134/.1221 -> v2.0i .1149/.1253 (P(worse) 0%) -> v2.0Li .1195/.1262
(P(worse) 0%/2%). Systems Day 1 (current first guess's footprints): NE overshoot 29.1% -> 26.4% (v2.0i) / 27.3%
(v2.0Li); overall 22.6% -> 23.5% / 28.6%. v2.0i fails (4): NE peak-right on SLGT+ systems 51% -> 46% (n=35, = 2
systems). v2.0Li fails (2): weighted CSI .3338 -> .3268. Note: the small-area rule (33b) had already cut NE overshoot
from 52% to 29%. The ingredients clearly improve cell-level skill; proposed: v2.0i as a shadow (not first guess).

## 35. Low-rate regional recalibration of the first-guess base — written 2026-10-14 07:47 EDT (commit 51877c1), before fitting
Motivation: output/ne_analogs.txt (EXPERIMENTS 2026-10-13): Day-1 low-rate cells (v2.0 12-40%) verify ~11% in the NE
and SE vs v2.0 ~19%, while the Plains are calibrated and the West verifies more. User goal (2026-10-14): a first guess
that is less hot overall, beats WPC at Days 2-3, and still goes MDT/HIGH on robust Day-1 setups.
**Regime (fixed):** Day 1: Stage A p_hrrr < 0.10 and HRRR peak 1-h < 0.5 x FFG1 and peak 3-h < 0.35 x FFG3; Days 2-3:
AIGEFS and AIFS peak 6-h < 0.5 x FFG6 and GEFS day-max CAPE < 500 J/kg. Missing inputs -> not in regime (unchanged).
Only cells with v2.0 >= 5% are fitted/corrected. **Map:** per lead and region group (fit_v12r.group_of), Platt
p' = sigmoid(a + b logit p) fitted on regime cells; a and b shrunk toward (0, 1) by n_days / (n_days + 30).
**Candidates:** R-east = NE, SE, MDWST only and p' = min(p, mapped) (can only lower); R-all = all five groups, may raise.
**Out-of-sample:** leave-one-month-out over all months Jul 2025 - Oct 2026 (each month corrected by maps fitted on
the other months), applied to the cached out-of-sample v2.0; first guess = corrected v2.0 + Model B HIGH gate +
small-area rule, as now. (Sections 22/23 used the held-back months for regional calibration; this test therefore does
not treat Jul-Oct 2026 as an untouched hold-back, and live verification from 2026-10-14 is the confirmation.)
**Adopt if all hold:** (1) NE Day-1 system overshoot drops vs the current first guess; (2) weighted event CSI Days 1-3
>= current (no 1% allowance: the map must not cost event skill); (3) fair categorical BSS Days 1-3 not worse than v2.0
by > 0.001 with P(worse) >= 80%; (4) no region's Day-1 peak-right on systems observed SLGT+ drops by more than
max(5 points, 2 systems); (5) Day-1 event hits at the 40% and 70% levels each >= current minus max(1, 2%).
If both pass: higher weighted CSI; tie (< 0.0005) -> R-east. Otherwise nothing changes.

## 36. Truth v2w (cool-season West without ARI-only hits) and the v2.0 refit — written 2026-10-14 07:58 EDT (commit e5a514f), before fitting
**Truth decision (user, 2026-10-14):** in region group WEST, valid months Oct-May, a masked-UFVS hit counts only if it
is also ST4 > FFG (masked) or in the reports layers (LSR flash/regular, USGS); scripts/build_truth_v2w.py ->
ufvs_v2w_masked.npz (drops 2,506 of 14,292 West verified cell-days; CONUS 53,696 -> 51,190). This replaces the frozen
label definition for training and for the primary internal scores; official masked UFVS scores stay reported alongside.
**Refit:** the v2.0 Stage B stack (logistic, capped map), same design, folds and seeds as sections 25/33, on v2w labels.
Stage A (HRRR), the v1.0 base and Model B are not refit (noted limitation). If section 35 adopts a map, the candidate
is refit + that map with the maps refit leave-one-month-out on the refit's predictions; otherwise the refit alone.
First guess = candidate base + Model B HIGH gate + small-area rule.
**Adopt if all hold (scored on v2w):** (1) fair BSS Days 1-3 not worse than the current first-guess base by > 0.001 with
P(worse) >= 80%; (2) weighted event CSI Days 1-3 >= current; (3) no non-West region's Day-1 peak-right on systems
observed SLGT+ drops by more than max(5 points, 2 systems); (4) West Oct-May Day-1 first-guess area >= 25% that does
not verify (cell count, 40 km) drops. Reported, not a rule: the same scores on official masked UFVS, and the
"philosophy gap" — first-guess cells >= 25% where WPC 08Z had no risk area, count and verified fraction, by region.
**Section 35 outcome (2026-10-14 08:08 EDT, report file and commit 26f0dd3): R-all passes, R-east fails (2); adopt R-all** (output/lowrate_cal.txt).
Fair BSS Days 1-3 (all months, LOMO): v2.0 .1161 -> R-east .1172 / R-all .1183 (P(worse) 0%); held-back .1221 ->
.1230 / .1231. Weighted event CSI .3338 -> R-east .3329 (fails, no allowance) / R-all .3350. Day-1 regime cells
obs vs fc: NE .069 vs .105 -> .073; SE .073 vs .097 -> .075; WEST .141 vs .107 -> .138 (R-all). Systems Day 1: NE
overshoot 29.1% -> 22.7% (both); West 24.3% -> 26.0% (R-all). Day-1 40%/70% hits 188/1 -> 189/1. Not yet live:
section 36 refits the maps on truth v2w before deployment (its West map is fitted on the official truth here).
**Section 36 outcome (2026-10-14 08:50 EDT, report file; commit 1912103 08:51): refit NOT adopted (fails 2)** (output/truth_v2w.txt). On v2w: fair BSS
.1075 -> .1075 (P(worse) 55%); weighted event CSI .3244 -> .3221 (fails, no allowance); Day-1 system overshoot 24.8% ->
22.5% (West 33.1 -> 27.3, NE 23.6 -> 20.9), peak right 47.0 -> 48.0; West Oct-May unverified >= 25% cells 1823 -> 1053;
WPC-no-risk >= 25% cells West 915 (23% verified) -> 499 (30%). Official truth fair BSS .1198 -> .1144 (P(worse) 100%).
Bug: the two "official" event-CSI lines are NOT official (worker processes re-imported the script, which forced
ERO_TRUTH = v2w); rules used v2w as intended, so the verdict stands; fixed before 36b.

## 36b. Low-rate maps on truth v2w over the unchanged v2.0 — written 2026-10-14 08:51 EDT (commit 1912103), before fitting
The national refit shifted skill outside the West. **Candidates:** (a) cached v2.0 (unchanged stack) + R-all maps refit
leave-one-month-out with v2w labels; (b) cached v2.0 + R-east maps (East groups, lower only; East labels identical in
both truths). Current = the section-35 first guess on official-truth maps (R-all), as in section 36. **Rules: section
36's four, scored on v2w.** If both pass: higher weighted CSI; tie (< 0.0005) -> (b). Official-truth event scores
reported (correctly this time). If neither passes, the live first guess stays as it is (section 35 maps not deployed,
since their West map was fitted on the superseded truth).
**Section 36b outcome (2026-10-14 09:34 EDT, report file): both pass; adopt (b) R-east (higher weighted CSI)** (output/truth_v2w_maps.txt).
On v2w vs the section-35 R-all: weighted CSI .3244 -> (a) .3249 / (b) .3258; fair BSS .1075 -> .1076 / .1084 (P(worse)
1%); Day-1 40%/70% hits 176/1 -> 175/1 / 176/1. Official: CSI .3350 -> .3312 / .3329, fair BSS .1198 -> .1176 / .1187.
Caveats: (b) leaves the West as plain v2.0, so its West "improvement" is only relative to R-all's West raise; vs the
plain v2.0 that was live, R-east is -.0009 weighted CSI on official (section 35) and +.0011 fair BSS. (a)'s West map
(all months) barely lowers the West: summer West low-rate cells verify often and offset the cool season.
**Deployed 2026-10-14 09:35 EDT** (scripts/deploy_v2w.py): models/lowrate_cal.json R-east, live: true. Replays Day 1:
2026-10-13 N New England max .26 -> .18 (cells >= 15%: 16 -> 6); 2026-10-14 NW CO unchanged (.37).

## 36c. Cool-season West low-rate map on truth v2w — written 2026-10-14 09:36 EDT (commit 3681595), before fitting
**Candidate:** the deployed R-east plus, for region WEST and valid months Oct-May only, the section-35 Platt map on the
same low-rate regime, fitted leave-one-month-out on v2w labels (Oct-May West regime cells only), shrunk as before, lower
only (p' = min(p, mapped)). Current = deployed R-east. **Adopt if all hold (v2w):** (1) fair BSS Days 1-3 not worse by
> 0.001 with P(worse) >= 80%; (2) weighted event CSI Days 1-3 >= current; (3) West Day-1 peak-right on systems observed
SLGT+ does not drop by more than max(5 points, 2 systems); (4) West Oct-May unverified >= 25% first-guess cells drop.
Official-truth scores reported. If it fails, nothing changes.
**Section 36c first run (report 2026-10-14 10:13 EDT) INVALID:** current and candidate caches were written to the same
file (name from the key's first letter: "current"/"cand"), so both first-guess builds scored the candidate (identical
event/system numbers). The fair-BSS lines (computed from arrays) are valid: v2w .1084 -> .1094 (P(worse) 0%), official
.1187 -> .1164. Kept as output/truth_v2w_cool_INVALID.txt; rerun with distinct files, rules unchanged.

## 37. Impact merit for MDT (Model B) — written 2026-10-14 (time in the commit), before fitting
Motivation: output/ffw_yardsticks.txt — our MDT+ is 3-13x WPC's area; per-cell UFVS hit rate equal (~.53), FFW rate
.28-.32 vs WPC .38-.46. User (2026-10-14): first guess, not practically perfect; some UFVS cost acceptable. Warning
culture differs by region (official-truth cells warned: NE 46%, SE ex-FL 40%, MDWST 36%, PLAINS 29%, FL 24%, WEST 17%).
**Impact truth:** cell verifies if an NWS FF.W polygon valid in the 12Z-12Z window intersects it
(data/processed/ffw_truth.npz) OR the UFVS reports layers (LSR flash/regular, USGS) hit it. Not WPC-derived.
**Impact model (per lead, Days 1-3):** logistic regression on cells with v2.0 >= 15%: [logit v2.0, log1p(FFG6), GEFS
day-max CAPE (log1p/8), PWAT/50, peak fraction, cloud-layer speed/20, Day 1 only: logit Stage A, HRRR peak 1-h/FFG1,
peak 3-h/FFG3; Days 2-3: AIFS and AIGEFS peak 6-h/FFG6 (missing -> 0 + indicator)] + region-group indicators; fitted
leave-one-month-out (all months Jul 2025 - Oct 2026) on the impact truth. **Candidates:** A = predictions as fitted
(region terms as fitted, office culture included); B = predictions with every cell's region terms set to the
cell-weighted national average (culture-neutral). **Gate:** a first-guess cell >= 40% (Days 1-3) keeps its value only
if P(impact) >= tau_d, else it is set to 0.39; tau_d is the smallest value making our gated MDT's impact rate >= WPC's
MDT impact rate at that lead over the fit period (Jul 2025 - Jun 2026), applied unchanged to the held-back months.
HIGH cells (gate passed) are exempt. Base = the deployed first guess (v2.0 + R-east + HIGH gate + small-area rule).
**Adopt a candidate if all hold:** (1) held-back (Jul-Oct 2026) MDT impact rate rises by >= 0.05 at Days 1-3 pooled;
(2) weighted event CSI Days 1-3 on official masked UFVS >= 0.98 x current (allowance per user); (3) 40%-level event
POD Days 1-3 on official UFVS drops by <= 10% (relative); (4) no region's Day-1 peak-right on systems observed SLGT+
drops by more than max(5 points, 2 systems). If both pass: B unless A's held-back MDT impact rate gain is >= 0.03
larger. Reported: FL separately, MDT cells/day vs WPC, FFW-only and reports-only rates.
**Section 36c outcome (rerun; report 2026-10-14 10:57 EDT): PASS, adopted and deployed** (output/truth_v2w_cool.txt).
On v2w: weighted CSI .3258 -> .3290; fair BSS .1084 -> .1094 (P(worse) 0%); Day-1 systems overshoot 24.5% -> 22.8%
(West 32.0 -> 27.0), peak right 47.1 -> 48.3; West peak-right on SLGT+ systems 57% -> 55% (within 2 systems); West
Oct-May unverified >= 25% cells 1586 -> 1276. Official: CSI .3329 = .3329, fair BSS .1187 -> .1164. Deployed by
scripts/deploy_s36c.py ("seasonal" WEST Oct-May maps in models/lowrate_cal.json). Replays Day 1: 2026-10-14 NW CO max
.37 -> .32, cells >= 25% 15 -> 2, >= 15% 24 -> 15; 2026-10-13 N New England .26 -> .18; Oklahoma unchanged.
**Section 37 outcome (report 2026-10-14 10:58 EDT): no candidate passes** (output/impact_gate.txt). Matching WPC's MDT
impact rate needs tau A/B Day 1 .415/.485, Day 2 .310/.445, Day 3 .360/.510. Held-back MDT impact .425 -> A .515 / B
.559 (WPC .41-.49), MDT+ cells/day 15.7 -> 8.2 / 4.2; weighted CSI .3329 -> .3158 / .2834; 40% event POD .458 -> .318 /
.177; Day-1 40% hits 188 -> 119 / 77; peak-right PLAINS 62% -> 52/51%, NE 53% -> 47/41%. Reading: at WPC's precision our
MDT must be WPC-sized or smaller and then detects far fewer events -> WPC places MDTs better per area; our breadth is
how our model buys its detection. A first run (10:31) crashed before any result (builds() needed ERO_TRUTH); fixed.

## 38. WPC-habit layer in Model B (idea 1) — written 2026-10-14 (time in the commit), before fitting
Model A stays WPC-free. Model B learns WPC's historical drawing habits; no current WPC issuance is used at run time.
**Habit models (per lead, Days 1-3; LightGBM, 15 leaves, 200 rounds, lr 0.05):** on cells with our base >= 5%, labels =
WPC 08Z category at that lead for that valid day: H1 = P(WPC >= MRGL), H2 = P(WPC >= SLGT). Inputs: logit base, 5x5
neighbourhood max of base, 7x7 share of cells >= 15%, log1p(CONUS cells >= 40% that day), region group (categorical),
month sin/cos, log1p(FFG6), GEFS day-max CAPE, PWAT, peak fraction, cloud-layer speed; Day 1: Stage A, HRRR peak
1-h/FFG1, 3-h/FFG3; Days 2-3: AIFS / AIGEFS peak 6-h/FFG6. Fitted leave-one-month-out over Jul 2025 - Oct 2026.
**Trims (base = deployed first guess: v2.0 + R-east + 36c West map, out of sample):** (T1) cells >= 15% with H1 < t1_d
-> 0.14; (T2) cells >= 40% with H2 < t2_d -> 0.39 (Model B HIGH candidates exempt). t1_d (t2_d) = the largest value
on the grid 0.00..0.95 (step 0.01) for which the fit-period (Jul 2025 - Jun 2026) cells that would be demoted verify
(truth v2w) below 0.15 (0.40) — demote only what our own truth says was over-forecast. Applied unchanged to held-back.
**Candidates:** T1 only; T1 + T2. **Adopt if all hold:** (1) weighted event CSI Days 1-3 on v2w >= 0.99 x current;
(2) 40%-level event POD Days 1-3 (v2w) drops by <= 5% (relative); (3) the "philosophy gap" (Day-1 first-guess cells
>= 25% where WPC 08Z had no risk area) drops by >= 25% (cells); (4) no region's Day-1 peak-right on systems observed
SLGT+ drops by more than max(5 points, 2 systems). If both pass: higher weighted CSI; tie (< 0.0005) -> T1 only.
Reported: official-truth scores, MDT and SLGT cells/day vs WPC, FFW impact rates, FL and WEST separately.
**Section 38 outcome (report 2026-10-14 11:45 EDT): no candidate passes (rule 3)** (output/habit_layer.txt). Habit
models calibrated (Day 1 WPC MRGL+ rate .773 vs mean H1 .763; SLGT+ .241 vs .226). Thresholds bind early: t1 Day 1-3
= .18/.34/.26 (fit-period demoted cells 157/985/630 verify .146/.142/.146 on v2w), t2 = .20/.02/.00. Effects tiny: gap
1130 -> 1114 cells (fails >= 25%), v2w CSI .3290 -> .3293 / .3300, POD unchanged. Key finding: Day-1 first-guess cells
>= 25% where WPC 08Z had no risk area verify 29% (v2w) — as a class, "our 25% vs WPC nothing" is not over-forecast by
the truth; closing it is a style choice with a skill cost (user decision; trade-off table proposed).

## 39. AIGEFS-missing fallback — written 2026-10-14 (time in the commit), before testing
Motivation: NOAA never posted the 00Z 2026-10-14 AIGEFS; the missing indicator shrank the Day-1 first-guess MDT (Oct 13
AIGEFS restored: 40 -> 51 cells >= 40%). **Fallback:** when an init's AIGEFS is missing, use the previous 00Z init's
AIGEFS inputs for lead day+1 (same valid day): v1.2 fields aigefs_p25/p50/mean/std and their _nmax, v2.0 r_ag_pk6,
with aigefs_missing = 0; Day 5 (no day 6 the day before) stays missing. **Test (held-back Jul-Oct 2026, Days 1-3,
v2.0 stack fitted on the fit period with its capped map, official masked UFVS):** rows where both the init's and the
previous init's AIGEFS exist; three input variants: TRUE, MISSING (simulated outage: AIGEFS fields NaN, indicator 1,
r_ag_pk6 NaN), FALLBACK. **Adopt (live, in the shared v1.2-field builder) if:** (1) Brier(FALLBACK) < Brier(MISSING)
with day-block (14-day) bootstrap P(worse) < 20%; (2) fair categorical BSS(FALLBACK) >= fair BSS(MISSING) - 0.001.
Reported: share of the MISSING-vs-TRUE Brier gap closed, cells >= 40% per day vs TRUE, mean |p - p_TRUE|.
**Section 39 deviation (2026-10-14, before any result was seen):** the stored v2.0 inputs stop at Day 3, so there is no
previous-init Day-4 r_ag_pk6; for Day 3 the fallback uses the previous init's Day-4 v1.2 AIGEFS fields and leaves
r_ag_pk6 missing (0), as in a live outage. Days 1-2 as written. (A first run stopped at Day 3 on this gap.)
**Section 39 outcome (2026-10-14): fallback NOT adopted** (output/aigefs_fallback.txt). 967,293 held-back rows, 96 days.
Brier TRUE .026387 / MISSING .026400 / FALLBACK .026422; fair BSS .1186 / .1181 / .1167; cells >= 40% per day 44.1 /
54.2 / 45.9; P(FALLBACK worse than MISSING) 64%. The missing-indicator design already handles outages (Brier +0.05%);
yesterday's AIGEFS is worse than none. On average an outage ENLARGES the MDT (+23%); the Oct 14 shrink was case-specific.

## 40. Dryness and snow-fraction inputs for v2.0 — written 2026-10-15 (time in the commit), before building
Motivation: BTV/OUN discussions (drought soils absorbing rain, 2026-10-13/14) and the cool-season West / snow cases
(EXPERIMENTS 2026-10-14). **D (dryness):** per 0.5-deg cell, Stage IV 24-h totals (data/processed/stage4, IEM archive)
averaged over the cell's HRAP pixels and summed over the 30 and 60 ERO days ending 12Z on (init - 1 day); inputs
log((sum + 5 mm) / (normal + 5 mm)), normal = mean of the same day-of-year windows (+-15 days) over 2002-2024. Missing
days are skipped and the sum rescaled; < 80% of days present -> input missing (0, with an indicator). **S (snow
fraction):** per lead day, fraction of the cell's ETOPO1 area above (GEFS-control freezing level MSL - 300 m), freezing
level from the precip-type add-on (v12_addons ptype_fzl_agl_km + psfc-based model elevation). **Candidates:** v2.0+D,
v2.0+S, v2.0+D+S: the v2.0 logistic stack refitted with the extra columns, same folds/seeds (LOMO over all months
Jul 2025 - Oct 2026), capped map, on truth v2w (current internal truth). **Stage 1 (screen):** fair categorical BSS
Days 1-3 on v2w vs v2.0 (same folds); candidates with a point gain >= 0 and P(worse) < 50% go on; the one with the
highest fair BSS goes to stage 2 (tie < 0.0005 -> fewer inputs). **Stage 2:** first guess = candidate + R-east + 36c
West map (both refitted LOMO on the candidate's predictions, v2w labels) + HIGH gate + small-area rule vs the
deployed first guess (same construction from v2.0). **Adopt if all hold (v2w):** (1) weighted event CSI Days 1-3 >=
current; (2) 40%-level event POD Days 1-3 >= 0.98 x current; (3) fair BSS not worse by > 0.001 with P(worse) >= 80%;
(4) no region's Day-1 peak-right on systems observed SLGT+ drops by more than max(5 points, 2 systems). Reported:
official-truth scores, the two-truth (impact) view, NE low-rate cool-season and West Oct-May reliability, case replays
(2026-10-13 N New England, 2026-10-14 NW CO / OK).

## 41. Low-impact marginal cap — written 2026-10-15 (time in the commit), before building
Motivation (user, 2026-10-15): on minor-impact low-rate days (2026-10-13 N New England: some ST4 > FFG, no alerts or
reports; 2026-10-14 NW CO: one flood LSR, an advisory, a debris flow) the first guess should print a MRGL (< 15%),
not SLGT; SLGT+ needs evidence of more than isolated impacts. **Rule:** a first-guess cell >= 15% (Days 1-3) is set to
0.14 if it is in the low-rate regime AND the impact layer (culture-neutral P(FFW or report), scripts/impact_layer.py;
leave-one-month-out in the backtest) is below tau_d. Regime as section 35 (Day 1: Stage A < 0.10, HRRR peak 1-h <
0.5 x FFG1, peak 3-h < 0.35 x FFG3; Days 2-3: AIGEFS and AIFS peak 6-h < 0.5 x FFG6 and CAPE < 500 J/kg), except that
when AIGEFS is missing the Days 2-3 test uses the AIFS ratio alone (outage robustness). Model B HIGH candidates are
exempt. **tau_d** = the largest value on 0.01..0.50 (step 0.01) for which the fit-period (Jul 2025 - Jun 2026) cells
that would be capped have an impact rate (FFW or reports) below 0.05 ("isolated at most"); applied unchanged to
held-back. Base = the first guess deployed when the test runs (section 40's outcome included if adopted).
**Adopt if all hold:** (1) Days 1-3 first-guess cells >= 15% in the low-rate regime drop by >= 30%; (2) fair BSS Days
1-3 on the impact truth not worse by > 0.001 with P(worse) >= 80%; (3) weighted event CSI Days 1-3 on v2w >= 0.98 x
current and 40%-level event POD >= 0.99 x current; (4) no region's Day-1 peak-right on systems observed SLGT+ drops by
more than max(5 points, 2 systems). Reported: official-truth scores, held-back alone, capped cells' coverage and impact
rates, case replays (2026-10-13 N New England, 2026-10-14 NW CO incl. the Parachute cell, the S MO-WV corridor and OK,
which must be unchanged), the two-truth view.

## 42. Doctrine prerequisite gate — written 2026-10-15 (time in the commit), before building
Source: WPC ERO training material shared by the user (output/notes/wpc_ero_training_deck.md): a risk area needs some
flash-flood risk — non-zero CAPE, rates near/above 0.5 in/h, PWAT rarely < 0.75 in and almost never < 0.50 in.
Thresholds are taken from the doctrine, not fitted. Base = the first guess deployed when the test runs.
**G-conv:** a cell >= 15% (Days 1-3) is set to 0.14 if GEFS day-max CAPE < 50 J/kg ("trivial"; GEFS ensemble-mean
CAPE runs low) AND the rate signal is below the doctrine: Day 1 HRRR peak 1-h < 12.7 mm; Days 2-3 the larger of AIFS and
AIGEFS peak 6-h < 25.4 mm (AIGEFS from r_ag_pk6 x FFG6 when present). **G-moist:** GEFS day-mean PWAT < 12.7 mm -> cell
capped at 0.049 (no area); 12.7-19.05 mm -> capped at 0.14. **Exceptions:** WEST cells west of 117W (Pacific
atmospheric rivers) are exempt from G-conv; Model B HIGH candidates exempt. Rain-on-snow / frozen ground cannot be
identified with current inputs (no snow-cover field): not implemented; East Dec-Apr cells reported separately.
**Candidates:** G-conv; G-conv + G-moist. **Adopt if all hold:** (1) fair BSS Days 1-3 on the impact truth (FFW or
reports) not worse by > 0.001 with P(worse) >= 80%; (2) weighted event CSI Days 1-3 on v2w >= 0.98 x current;
(3) 40%-level event POD (v2w) >= 0.99 x current; (4) no region's Day-1 peak-right on systems observed SLGT+ drops by
more than max(5 points, 2 systems); (5) WEST Jun-Sep (monsoon) 15%-level event POD Days 1-3 (v2w) >= 0.95 x current.
If both pass: higher impact-truth fair BSS; tie (< 0.0005) -> G-conv. Reported: capped cells by region/season,
official-truth scores, case replays.

## 43. WPC-weighted truth (practically-perfect weights) and the v2.0 refit — written 2026-10-15 (time in the commit), before building
Source: WPC decks (2023-2024): PP weights reports/USGS 1, Stage IV > FFG 0.35-0.6, Stage IV > 5-yr ARI 0.35-0.6.
**Truth W (cell value in {0, 0.5, 1}):** 1 if a report layer hits the cell (UFVS 40-km rasterization), else 0.5 if
Stage IV > FFG or > ARI hits (frozen-masked, as the masked truth), else 0; the v2w decision is kept (WEST Oct-May
ARI-only hits -> 0). **Variants:** W-eq: LSR flash, LSR regular-flood and USGS all weight 1 (WPC's configuration);
W-flash: regular-flood LSRs weight 0.5 (flood vs flash caveat, 2023 deck). **Refit:** the v2.0 stack (logistic, capped
map) with soft labels (fractional rows split into a y=1 row of weight w and a y=0 row of weight 1-w), same design,
folds and seeds; first guess = refit + R-east + 36c West map (both refitted LOMO on the refit's predictions, labels W)
+ HIGH gate + small-area rule; current = the deployed first guess. **Adopt a variant if all hold:** (1) fair BSS Days
1-3 on its own truth W >= current (point) and not worse with P(worse) >= 80%; (2) fair BSS on the impact truth not worse
by > 0.001 with P(worse) >= 80%; (3) weighted event CSI Days 1-3 on official masked UFVS >= 0.97 x current (coverage
cost allowed, user philosophy); (4) 40%-level event POD (official) >= 0.95 x current; (5) no region's Day-1 peak-right
on systems observed SLGT+ (v2w) drops by more than max(5 points, 2 systems). If both pass: higher impact-truth fair
BSS; tie (< 0.0005) -> W-eq. Reported: scores on all truths, MDT/SLGT sizes vs WPC, the two-truth view, case replays.
**Section 40 outcome (report 2026-10-15 09:49 EDT): not adopted** (output/inputs_ds.txt). Stage 1 (v2w refits, fair BSS
Days 1-3): base .1072, +D .1084 (+.0013, P(worse) 0%), +S .1072, +D+S .1082 -> +D to stage 2. Stage 2 vs the deployed
first guess (live v2.0 on official labels): v2w CSI .3290 -> .3238 (fail), 40% POD .447 -> .436 (fail); impact-truth
fair BSS .0796 -> .0842; the refit-base (v2w refit, no new input) alone: CSI .3222, POD .416, impact .0818 -> the loss
is the v2w refit (as section 36); +D recovers part of it. Design flaw noted: input and truth refit were confounded.
Snow fraction missing on 38.7% of rows (to check). Follow-up proposed: 40b = +D on the official-label stack (as live).
**Section 41 outcome (report 2026-10-15 10:29 EDT): not adopted (fails 1)** (output/lowimpact_cap.txt). tau Day 1/2/3 =
.05/.03/.03; regime cells >= 15% 39,681 -> 37,596 (-5%, rule needs -30%). Otherwise neutral-to-positive: impact-truth
fair BSS .0796 -> .0801 (P(worse) 0%), v2w CSI .3290 -> .3293, POD unchanged, Day-1 system overshoot 23.0% -> 22.6%,
peak right 47.8% -> 48.2%; capped cells: impact rate .044, v2w coverage .169. Replays (Day 1, deployed corrections):
NW CO 10/14 14 of 15 cells >= 15% capped (one non-regime cell at .32 stays); N New England 10/13 none capped (impact
layer .07 > .05); OK and the S MO-WV corridor untouched. Section 40 note: the 38.7% "snow missing" were Day 4-5 rows
of the shared table (not used); Days 1-3 complete -> the snow test stands.
**Section 43 amendment (2026-10-15, before any section-43 result):** WPC's daybyday UFVS files ALL_LSRFLASH_* and
ALL_USGS_* are byte-identical on all 840 days we hold and on WPC's server (checked 2025-07-01: same 69-byte file, md5
734aa2da). Flash vs regular-flood LSRs cannot be distinguished from this feed, so variant W-flash is withdrawn; section
43 runs W-eq only (WPC's configuration). The selection rule reduces to W-eq's own pass/fail. Also invalidates the
"flash" column of output/office_scale.txt (any-LSR and watch columns unaffected).

## 40b. Dryness on the live (official-label) v2.0 stack — written 2026-10-15 (time in the commit), AFTER seeing section 40
Follow-up variant to remove section 40's confound (input vs truth refit), user OK 2026-10-15. Because it was designed
after seeing section 40's results, passing it does not adopt it directly: it runs as a shadow in the viewer and enters
the first guess only after >= 21 live days in which its two-truth scorecard (coverage and impacts) is not worse than
the first guess's. **Candidate:** the v2.0 stack refitted exactly as the cached live v2.0 (official masked UFVS labels,
lr_fit(1.0), capped map, same folds/seeds) with the section-40 dryness columns (d30, d60, d_missing) added; a refit
without them must reproduce the cached v2.0 (max abs difference < 1e-6), else the test stops. First guess = candidate
+ R-east + 36c West map (as deployed: R-east on official labels, 36c on v2w) + HIGH gate + small-area rule, vs the
deployed first guess. **Pass if all hold:** (1) weighted event CSI Days 1-3 on v2w >= current; (2) 40%-level event POD
>= 0.98 x current; (3) fair BSS Days 1-3 (v2w) not worse by > 0.001 with P(worse) >= 80%; (4) no region's Day-1
peak-right on systems observed SLGT+ drops by more than max(5 points, 2 systems). Reported: official and impact truths.
**Section 42 outcome (report 2026-10-15 13:13 EDT): G-conv PASSES and is adopted; G-conv+G-moist fails (1, 3, 5)**
(output/doctrine_gate.txt). G-conv gates 2.3% of >= 15% rows (impact rate .035, v2w coverage .183). Impact-truth fair
BSS .0796 -> .0810 (P(worse) 0%); v2w CSI .3290 -> .3302; official .3329 -> .3334; 40% POD .447 = .447; WEST Jun-Sep
POD .293 = .293; Day-1 system overshoot 23.0% -> 22.7%, peak right 47.8% -> 48.1%; official fair BSS .1164 -> .1157
(P(worse) 95%, coverage cost as expected). G-moist (PWAT caps) hurts the monsoon West (.293 -> .274) and impacts.
**Deployed 2026-10-15 (first live run 2026-10-16 03:15):** scripts/live_modelb.doctrine, models/doctrine_gate.json
(live: true), after the low-rate maps, before the HIGH gate. Replays Day 1: 2026-10-14 NW CO cells >= 15% 15 -> 1
(one cell with CAPE or rate above the thresholds stays .32); 2026-10-13 N New England unchanged (CAPE ~180, non-zero);
OK, the MO-WV corridor and W TX unchanged.

## Standing evaluation standard for first-guess changes (from section 44 on) — written 2026-10-15 (time in the commit)
User decision (2026-10-15): impacts matter more than coverage; some coverage cost is acceptable; early detection must
be protected. Applies to every test pre-registered after this entry unless it states otherwise; sections <= 43 keep
their own rules and verdicts. **Primary (at least one must improve, point estimate):** (a) fair BSS Days 1-3 on the
impact truth (FFW or UFVS reports); (b) office-scale calibration gap = sum over MRGL/SLGT/MDT, Days 1-3, of |our CWA
LSR rate - WPC 08Z's CWA LSR rate for the same category| (scripts/office_scale.py method). **Guards (all must hold):**
(G1 detection) 40%-level event POD Days 1-3 (v2w) >= 0.97 x current and Day 2-3 40% event hits >= 0.95 x current;
(G2 coverage cost) weighted event CSI Days 1-3 (v2w) >= 0.97 x current and official fair BSS not worse by > 0.005;
(G3 impacts) impact-truth fair BSS not worse by > 0.001 with P(worse) >= 80%; (G4 regions) no region's Day-1
peak-right on systems observed SLGT+ drops by more than max(5 points, 2 systems); (G5 monsoon) WEST Jun-Sep
15%-level event POD Days 1-3 (v2w) >= 0.95 x current. Post-hoc variants additionally need >= 21 live days not worse on
the two-truth scorecard before entering the first guess.
**Section 40b outcome (report 2026-10-15 ~13:30 EDT): not adopted (fails 1 by .0007)** (output/inputs_d_official.txt).
Reproduction exact (max |diff| 0). +D vs deployed: fair BSS v2w .1094 -> .1107, official .1164 -> .1178, impact .0796 ->
.0823 (all P(worse) 0%); 40% event POD v2w .447 -> .487, official .452 -> .497; weighted CSI v2w .3290 -> .3283 (rule 1
needs >= current), official .3329 -> .3338; Day-1 system overshoot 23.0% -> 24.1%, peak right 47.8% -> 47.4%
(PLAINS 61 -> 59, SE 54 -> 52). Verdict stands under its own rules (not re-judged under the newer standard).
**Section 40b shadow (2026-10-15, user OK):** models/stack_v20_dry_2run.json (scripts/fit_v20d.py; official labels, as
the live v2.0, + d30/d60/d_missing), live from the 2026-10-16 03:15 run (switch models/ENABLE_V20D): scripts/live_v20.py
writes day{N}_v20d.npz (dryness from scripts/build_dryness.dryness_for), scripts/live_modelb.py --base v20d builds
day{N}_modelb20d.npz with the same maps/gates; viewer row "First guess + dryness (shadow, section 40b)". End-to-end
test on the 2026-10-15 run: v2.0 reproduced to 3e-8; Day 1 max .85 -> .82 (26 = 26 cells >= 40%). Enters the first
guess only after >= 21 live days not worse on the two-truth scorecard (standing standard).
**Section 40b noise check (2026-10-15 ~14:00 EDT, user OK; output/noise_40b.txt):** weighted event CSI difference
(+D - current, v2w) 14-day block bootstrap 90% interval [-0.0053, +0.0032], SD 0.0026, P(+D worse) 63% -> the -0.0007
that failed 40b's rule 1 is noise (~0.3 SD). Standing-standard G5: WEST Jun-Sep 15% POD .293 -> .286 (pass). Under the
standing standard +D passes all guards; as a post-hoc variant it follows the shadow path (live from 2026-10-16).
**Section 43 outcome (report 2026-10-15 14:02 EDT): W-eq not adopted (fails all five)** (output/truth_w.txt). W-eq label
mean .0123 (v2w .0216): the soft truth halves the base rate, the refit predicts ~half the probability everywhere and the
fixed category lines collapse: cells >= 15% / >= 40% per day-lead 236 / 21.6 -> 78 / 3.1; official 40% POD .452 -> .164,
weighted CSI .3329 -> .2230; Day-1 overshoot 23.0% -> 8.1%, peak right 47.8% -> 42.4%; fair BSS lower even on its own
truth (.1206 -> .1113: category resolution lost) and on impacts (.0796 -> .0755). Reading: WPC's PP weights are applied
to a smoothed verification field judged against categories, not usable as a cell-level probability target on the same
category lines; using them would require redefining the category thresholds.

## 44. Days 4-5: cool-season West map and doctrine gate on the v1.2 base — written 2026-10-16 (time in the commit), before building
Motivation: 2026-10-16 Day 5 first guess drew 113 cells >= 5% (2 >= 15%) over the desert Southwest from GEFS QPF of
0.14 in median; attribution: the v1.0 base (~3%) amplified by v1.2's Day-5 calibration; the Days 1-3 fixes (36c,
42) do not reach Days 4-5. Base = the first guess Days 4-5 (v1.2 out of sample + Model B cap + small-area rule).
Inputs per init: GEFS extended day-max CAPE (ensemble mean) and peak 6-h QPF (AIGEFS ag_peak6, GEFS gf_peak6, from the
v1.4 inputs). **W:** WEST, valid Oct-May, cells >= 5% with day-max CAPE < 500 J/kg: Platt map fitted leave-one-month-out
on truth v2w (Oct-May months), shrunk as section 35, lower only. **G:** cells >= 15% with day-max CAPE < 50 J/kg and
max(AIGEFS, GEFS peak 6-h) < 25.4 mm -> 0.14; WEST west of 117W exempt. **Candidates:** W, G, W+G. **Standing standard
on Days 4-5:** primary (a) impact-truth fair BSS Days 4-5 or (b) office-scale calibration gap Days 4-5 improves;
G1: 15%-level event POD Days 4-5 (v2w) >= 0.97 x current (few MDT at these leads); G2: weighted event CSI Days 4-5
(v2w, the scorecard's level weights) >= 0.97 x current and official fair BSS Days 4-5 not worse by > 0.005; G3:
impact fair BSS Days 4-5 not worse by > 0.001 with P(worse) >= 80%; G4: not applicable (Day 1 untouched); G5: WEST
Jun-Sep 15%-level event POD Days 4-5 >= 0.95 x current. Passing candidates: best primary (a); tie (< 0.0005) -> fewer
components (G or W before W+G; G before W).
**Section 44 outcome (report 2026-10-16 08:03 EDT): W, G and W+G all pass; G adopted (tie rule: W+G impact .0307 vs G
.0305, < .0005)** (output/d45_fixes.txt). Days 4-5: impact fair BSS .0298 -> G .0305 (P(worse) 0%), W .0301, W+G .0307;
official fair BSS .0433 -> G .0435, W .0411 (P(worse) 100%); weighted CSI .1797 -> G .1794, W .1771; 15% POD .471 ->
.467; WEST Jun-Sep POD .141 -> .139. W lowers WEST Oct-May regime cells .156-.160 -> .118-.121 (obs v2w .104-.110).
Office scale Days 4-5: our CWA LSR rates MRGL/SLGT/MDT 3%/4%/2% vs WPC 8%/21%/25% (little impact discrimination at
these leads). **Deployed 2026-10-16** (scripts/live_modelb.doctrine45, models/d45_fixes.json live: true; first run
2026-10-17). Replay 2026-10-16 Day 5 desert SW: 0 cells capped (GEFS-mean CAPE ~150 J/kg > 50 at the two >= 15% cells;
peak 6-h ~0.12-0.15 in) -> G does not address that case; W would trim the MRGL area.
**Section 44 deployment changed to W+G (user decision 2026-10-16, among passing candidates; W+G had the highest impact
fair BSS .0307, G won only the simplicity tie-break):** models/d45_fixes.json candidate W+G; live step applies W (WEST,
Oct-May, >= 5%, CAPE < 500, full-data maps, lower only) then G. Replay 2026-10-16 Day 5 desert SW: cells >= 5% 113 -> 92,
>= 15% 2 -> 0, max .16 -> .12. First live run 2026-10-17.

## 45. Days 4-5 base: v1.2 + AI/GEFS rate inputs (V14 logistic, V14L LightGBM) — written 2026-10-16 (time in the commit), before fitting
Motivation: at Days 4-5 our categories barely separate impacts at the office scale (CWA LSR rate MRGL/SLGT/MDT 3/4/2% vs
WPC 8/21/25%; section 44), and the GEFS-based v1.2 base produced the 2026-10-16 desert-SW Day-5 MRGL from ~0.15 in.
**Candidates (Days 4-5 only):** V14 = v1.2 design + add-on A + the v1.4 rate inputs (scripts/build_v14_inputs FEATS
and nmax; AIGEFS/GEFS peak 6-h, 6-h > 1/2 in and ARI exceedance probabilities, concentration, antecedent x rate),
logistic lr_fit(1.0), isotonic map, fitted exactly as the cached v1.2 (official masked UFVS labels, leave-one-month-out
on the fit period, fit-period model on held-back, same seeds); a v1.2 refit with the same code must reproduce the
cached v1.2 Days 4-5 (max |diff| < 1e-6) or the test stops. V14L = same inputs, LightGBM stack (section-31 settings).
First guess Days 4-5 = candidate + W (WEST Oct-May map refitted LOMO on the candidate's predictions, v2w) + G (doctrine)
+ Model B cap + small-area rule; current = the deployed Days 4-5 (v1.2 + W + G, out of sample). **Standing standard on
Days 4-5** (as section 44): primary impact fair BSS or office-scale gap; G1 15% POD >= 0.97x; G2 weighted CSI >= 0.97x
and official fair BSS not worse by > 0.005; G3 impact not worse; G4 n/a; G5 WEST Jun-Sep 15% POD >= 0.95x. Passing
candidates: best impact fair BSS; tie (< 0.0005) -> V14. Reported: office-scale LSR rates by category (the motivating
weakness), v2w fair BSS, 2026-10-16 Day-5 replay if adopted.

**Outcome (2026-10-16 12:47, output/d45_base.txt): not adopted; nothing changes.** Reproduction exact (max |diff| 0).
Both candidates fail the primary: impact fair BSS 0.0307 -> V14 0.0305 / V14L 0.0305 (P(worse) 64% / 54%), office-scale
gap 0.452 -> 0.453 / 0.454; CWA LSR rate MRGL/SLGT/MDT unchanged (3/3/2% vs WPC 8/21/25%). G1-G3, G5 passed: official
fair BSS +0.0009 both, v2w +0.0004 / +0.0014, weighted CSI 0.1768 -> 0.1770 / 0.1793, 15% POD 0.464 -> 0.458 / 0.463,
WEST Jun-Sep 15% POD 0.139 -> 0.141 / 0.133. Reading: the AI/GEFS rate inputs add a little general skill against the
official truth but no impact discrimination at Days 4-5; the Days 4-5 weakness is not missing rate inputs to the stack.

## 46. Days 4-5 SLGT object rule (Model B layer) — written 2026-10-16 (time in the commit), before any verification
Motivation: section 45 showed the Days 4-5 weakness is not the base model. Design scan (no verification used; current
deployed Days 4-5 = v1.2 + W + G, 743 maps 2025-07..2026-10): we have SLGT+ on 81% of Day 4-5 maps vs WPC 29%; 2,097
SLGT+ objects (8-connected land cells >= 15%), median 3 cells, median object peak 0.163; WPC 231 objects, median 58
cells; total SLGT+ cells 60,196 vs 18,234. So the over-issuance is many small, barely-15% objects (each flags a CWA),
not over-large cores; core trimming is therefore not tested. **Rule family** (per Day 4-5 map, after W+G, land objects
of >= 15% cells, 8-neighbour; cells of a removed object -> 0.14, i.e. MRGL; MDT/HIGH logic otherwise unchanged):
S = remove objects with < 10 cells and peak < 0.25 (WPC's 25th-percentile object is 35 cells); P = remove objects with
peak < 0.20; SP = keep an object only if peak >= 0.20 and (>= 10 cells or peak >= 0.25). Parameters fixed here, no
fitting. **Judged** against the deployed Days 4-5 (v1.2 + W + G) by the standing standard on Days 4-5 exactly as section
45 (primary impact fair BSS or office-scale gap; G1 15% POD >= 0.97x; G2 weighted CSI (v2w) >= 0.97x and official fair
BSS not worse by > 0.005; G3 impact not worse; G4 n/a; G5 WEST Jun-Sep 15% POD >= 0.95x). **Selection among passing:**
lowest office-scale gap (the motivating weakness); tie (< 0.01) -> order S, P, SP. Reported: CWA LSR rates by category,
share of maps with SLGT+, removed objects/cells, the 2026-10-16 Day-5 replay if adopted. Live: if adopted, applied in
scripts/live_modelb.py after doctrine45 and before the Model B gate / small-area rule; the viewer shows it from the next run.

**Outcome (2026-10-16 14:03, output/d45_slgt.txt): not adopted; nothing changes.** All three fail the primary and G1/G2/G5.
Maps with SLGT+ 81% -> S 68% / P 57% / SP 56%, but CWA-days at SLGT only 5,884 -> 5,531 / 5,235 / 5,228 (WPC 1,495) and
CWA LSR rates unchanged (3/3-4/2% vs WPC 8/21/25%); gap 0.452 -> 0.453-0.454. Impact fair BSS 0.0307 -> 0.0306 / 0.0291 /
0.0292 (P(worse) 89-100%); 15% POD 0.464 -> 0.375 / 0.293 / 0.291; weighted CSI 0.1768 -> 0.1712 / 0.1613 / 0.1613; WEST
Jun-Sep POD 0.139 -> 0.111. Reading: the small, barely-15% objects carry real detection, and the office-scale SLGT count
comes from the large objects, so removing small ones does not move the office-scale rates.

## Erratum 2026-10-16: sub-frame groupby position bug (found 14:15, fixed in commit after 0852b3c)
`df[mask].groupby(...).indices` returns positions within the filtered frame; six evaluation sites used them on the full
(day-interleaved) cache arrays, so they scored the wrong cells. Affected: (a) the cache's Model B severity column
(early_detect phase A, since 2026-10-13): every evaluation that applied the HIGH gate or used severity as an input
(sections 33, 37, 38, 41, 42 exemption, and the HIGH level of all event scoring since); (b) office_scale.py (Days 1-3
office-scale check), (c) displacement.py, (d) doctrine_gate.west_summer_pod (G5, section 42), (e) d45_fixes.gap45 and
west_summer_pod45 (sections 44-46 primary office-scale gap and G5). Not affected: the live first guess (computes
severity itself), fair BSS, the event scoring of probability levels below HIGH, frame-based gates and maps. Fix: index-safe
positions at all six sites; cache severity recomputed (scripts/repair_sev.py; 3.78M of 6.65M rows changed; old cache kept
as early_detect_preds_sevbug.npz). Reruns (reports overwritten; old versions in git history):
- Office-scale Days 1-3 (output/office_scale.txt): first guess CWA LSR rate MRGL/SLGT/MDT/HIGH Day 1 4/12/27/52% (was
  4/10/21/37%), Day 2 5/14/31/53%, Day 3 5/15/31/53%; WPC Day 1-3 MRGL 6-8%, SLGT 17-21%, MDT 34-42%. Ours ~half a
  category hot (not a full one); our MDT CWA-days 3-6x WPC's. LSR rate rises monotonically with our CWA peak (4% at 5-15%
  to 53% at >= 70%).
- Displacement (output/displacement.txt): first-guess SLGT+ objects matched 67-70% (was 52-56%; WPC 82%), ~2x WPC's object
  count, median offset +7-8 km east (near unbiased); WPC +28 km east bias unchanged.
- Days 4-5 office-scale (correct): ours Day 4 6/14/39%, Day 5 6/14/53% vs WPC 8/22/25%, 9/19/-% — the section 44-46
  premise "no impact discrimination at Days 4-5" was an artifact of the bug and is withdrawn.
- Section 44 rerun (output/d45_fixes.txt): W, G, W+G all still PASS (rule pick G; deployed W+G = user's choice among
  passing, stands). Corrected gap current 0.263 -> W+G 0.238; WEST Jun-Sep POD 0.349 for all.
- Section 42 rerun (output/doctrine_gate.txt): G-conv still PASS (deployed, stands); WEST Jun-Sep POD current 0.668 ->
  G-conv 0.664; weighted CSI unchanged to 4 decimals (severity scramble had no visible effect on event CSI here).
Queued (output/rerun_queue.log, models/ writes redirected to output/rerun_models/): 45, 46, 33 scorecard, 37, 41, 38.
Queue reruns after the erratum (finished 2026-10-17 22:44; machine slept 10-16 21:13 to 10-17 22:34): no verdict changes.
- 45 (output/d45_base.txt): still not adopted. Corrected gap current 0.238, V14 0.347, V14L 0.242; WEST Jun-Sep POD
  0.349 / 0.363 / 0.416 (V14L's West summer gain is a lead for a future test).
- 46 (output/d45_slgt.txt): still not adopted. Primary now passes (gap 0.238 -> 0.222-0.229) but G1/G2/G5 fail (WEST
  Jun-Sep POD 0.349 -> 0.208-0.233).
- 33 scorecard (output/early_detect.txt): FG-v20 0.3309 and WPC 0.2032 unchanged; MDT-merit 0.3278 -> 0.3198 (still rejected).
- 37 (output/impact_gate.txt): still no candidate passes (impact rates moved <= 0.014).
- 41 (output/lowimpact_cap.txt): still not adopted (one Day-3 count 8504 -> 8481).
- 38 (output/habit_layer.txt): still no candidate passes (one Day-3 eligible count 1999 -> 1976).
Sections not rerun (35, 36/36c, 40, 40b, 43): they touch severity only through the HIGH gate in event scoring, which the
33 rerun shows is unchanged to 4 decimals.

## 47. West cool-season top end on impacts (coverage-type MDT/HIGH without rates or instability) — written 2026-10-19 (time in the commit), before building
Motivation (2026-10-19, user): Day 3 of the 2026-10-19 run had 69% (base v2.0 75%) over coastal Southern California
where WPC had MRGL for burn scars; GEFS CAPE ~170 J/kg, AIFS 6-h rates ~0.2-0.3 of FFG. Out of sample (2025-26) our
SoCal cool-season categories are calibrated on coverage, and WPC's SoCal categories verify about one category above
nominal, but on impacts our SoCal MDT-level cells verify ~33% (a high-end SLGT by WPC's CONUS impact rates) and the
HIGH-level verifications come from the big atmospheric rivers. Question: should a West cool-season cell above 40% in
the low-rate regime stay above 40% on an impact basis? The 2026-10-21 case is not in the test data (truth ends
2026-10-13) and will be reported separately as an extra look, not used for the decision.
**Step C first (diagnostic, no decision):** split the FFW impact truth into burn-scar warnings (product text mentions
burn scar / burn area / debris flow) and the rest (scripts/ffw_burnscar.py -> data/processed/ffw_truth_noburn.npz);
report the burn-only share of WEST Oct-May impact cells and of our >= 40% West cool-season cells' impact hits.
**Current** = deployed first guess Days 1-3 (v2.0 + R-east + 36c West map + section 42 G-conv; HIGH gate and
small-area rule in event scoring, as section 42). Scope of all candidates: region WEST (fit_v12r.group_of), valid
month Oct-May, Days 1-3, cells in the low-rate regime of scripts/lowrate_cal.regime (Day 1: HRRR P < 0.10, peak 1-h
ratio < 0.5, peak 3-h ratio < 0.35; Days 2-3: AIGEFS and AIFS peak 6-h ratio < 0.5 and GEFS day-max CAPE < 500).
**Candidates:** (A) cells >= 0.40 -> 0.39, except cells whose Model B severity >= that day's HIGH bar (Days 1 and 3:
the live tau; Day 2 has no HIGH decision, so no exemption); (A-strict) same without the severity exemption;
(B) two-sided logistic remap (lowrate_cal fit_map/apply_map, lower_only False) of the current probability fit on the
impact truth over regime cells >= 0.05, per day, leave-one-month-out on the frame; applied to regime cells >= 0.05.
**Rules (standing standard):** primary (a) impact-truth fair BSS Days 1-3 improves (point estimate); guards G1-G5 as
written before section 44; plus (G6 atmospheric rivers) on WEST Oct-May valid days in the top decile of impact-verified
West cells, the share of impact-verified West cells inside MDT+ (Day 1, after the HIGH gate) >= 0.90 x current; (G7
burn scars) fair BSS on the impact truth without burn-only cells not worse by > 0.001 with P(worse) >= 80%. Also
reported, no decision: West cool-season-only impact fair BSS, impact rate of the changed cells.
**Selection:** among passing candidates the highest impact fair BSS; within 0.0005 the simpler (A < A-strict < B).
Nothing changes live without the user's OK; an adopted rule enters live as a shadow first only if the user asks
(standing standard's post-hoc path does not apply: this is pre-registered).

**Section 47 outcome (report 2026-10-19, output/west_topend.txt): not adopted; nothing changes.** Step C: burn-scar-only
FFW cells are 4.1% of WEST Oct-May Days 1-3 impact cells (1,525 of 6,962 West FFWs since 2021-09 mention a burn scar /
debris flow). The 1,181 scope rows >= 40% verified on impacts at 0.412 (0.395 without burn-only; v2w 0.577), i.e. at
MDT-level impact rates, so capping them loses skill: A / A-strict (identical: no West cool-season cell reached the
HIGH severity bar) impact fair BSS 0.0810 -> 0.0796 (P(worse) 99%), West cool-season impact BSS 0.1647 -> 0.1350, 40% POD
0.447 -> 0.418 (fail primary, G1, G3, G7). B (two-sided impact remap) 0.0810 -> 0.0806 (fails primary only); G6 AR days
(Oct 11/13, Nov 15, Dec 24/25, Feb 16) MDT+ coverage of impacts 0.71 -> 0.70 for all.
Post-hoc breakdown of the scope rows (diagnostic, not part of the rules): SoCal 293 rows / 13 days impact 0.55 (reports
alone 0.42; burn-only FFW 0.22); NorCal-Sierra 698 / 23 days 0.41; Pacific NW 137 / 10 days 0.20; interior West 144 / 10
days 0.15 (mean forecast 0.51-0.64 throughout). Reading: the hypothesis behind section 47 (SoCal top end inflated by
low thresholds / burn-scar FFWs) is not supported; the West cool-season top end that is too hot on impacts is the
Pacific NW and interior West, a smaller sample (10 days each) that would need its own pre-registration.

## 48. ECMWF instability alongside GEFS — written 2026-10-20 (time in the commit), before any ECMWF data was downloaded
Motivation (user request 2026-10-20): in the 2026-10-18..23 Southwest event WPC's discussions cited RAP / ECMWF / AIFS
MU CAPE of 1000-3000 J/kg where the GEFS day-max CAPE our gates and maps use was ~100-300 J/kg (output/live
20261018-20261020); several of our misses vs WPC trace to instability. AIFS has no CAPE field (only 13-14 pressure
levels); the physics IFS HRES has `mucape` on ECMWF open data from cycle 49r1 (present 2024-11-15, absent 2024-06-01),
covering the whole test frame (inits 2025-07-02 .. 2026-10-04). Input: IFS HRES 00Z `mucape`, 3-hourly steps inside each
ERO day window (Day d: steps 12+24(d-1) .. 36+24(d-1)), day-max per 0.25 deg point, then per 0.5 deg cell the max
(`ec_cape_max`) and mean (`ec_cape_mean`) of its points (scripts/ecmwf_cape.py -> data/processed/ec_cape/<init>.npz).
Missing ECMWF data -> the cell keeps today's behaviour (GEFS only). The ENS (51 members, ~850 GB) is out of scope.
**Candidates.** (G-ec) every gate / map regime that today tests GEFS CAPE uses max(GEFS day-max CAPE, ec_cape_max)
instead, so a cell is treated as weakly unstable only when both sources say so — Days 1-3: section 42 G-conv
(CAPE < 50) and the low-rate regime of the R-east / 36c maps (CAPE < 500, Days 2-3); Days 4-5: section 44 W (CAPE < 500)
and G (CAPE < 50). No refit. (F-ec) v2.0 Days 1-3 refit exactly as scripts/fit_v20.py (leave-one-month-out on the fit
period, fit-period model on the held-back months) with two added inputs: log1p(ec_cape_max) and its 40-km neighbourhood
max; Days 4-5 unchanged. (G-ec+F-ec) both.
**Rules.** Days 1-3: the standing standard (primary (a) impact fair BSS or (b) office-scale gap; guards G1-G5), base =
deployed first guess (v2.0 + R-east + 36c + G-conv). Days 4-5 (G-ec only): the section 44 rule set as implemented in
scripts/d45_fixes.py, base = deployed W+G. Selection among passing Days 1-3 candidates: highest impact fair BSS; within
0.0005 the simpler (G-ec < F-ec < G-ec+F-ec). Reported, no decision: West cool-season and Southwest Jun-Sep impact BSS,
the number of cells whose gate/map status changes, and the 2026-10-20..23 Southwest event as an extra look.
**Deployment constraint (checked before any adoption):** the 00Z HRES must be on open data before the cloud run
(07:05Z); if it is not, the live run uses the previous 12Z HRES shifted by 12 h, and that variant must be what is tested.
**48b amendment (2026-10-20, user request, before any section 48 result; only the 2026-10-20 HRES values were looked at,
for a grid-orientation check).** Adds the IFS ENS (50 perturbed + control) `mucape`, 6-hourly steps of the previous
12Z run (same window rule as HRES; 6-hourly because 3-hourly doubles a ~4-5 h download), each member's day max reduced
on arrival to our 0.5-deg cells (3x3 point max) -> data/processed/ec_ens_cape/<init>.npz: "<d>_ens_mean" (member mean
of day-max), "<d>_ens_p500", "<d>_ens_p1000" (fraction of members >= 500 / >= 1000 J/kg). AIFS ENS has no CAPE field
(14 pressure levels only) and is not used. Extra candidates: (G-ens) as G-ec with ec_cape_max replaced by ens_mean;
(F-ens) as F-ec with inputs log1p(ens_mean) and ens_p1000; (G-ens+F-ens). Same rules; selection among all passing
candidates by impact fair BSS, within 0.0005 the simpler (G-ec < G-ens < F-ec < F-ens < combinations).

**Section 48 / 48b outcome (report 2026-10-20 ~13:40 EDT, output/ec_instability.txt; first run discarded: its refit
read v2w labels via ERO_TRUTH and failed reproduction, max |diff| 0.395 — kept as output/ec_instability_badlabels.txt;
fixed to the official labels, reproduction exact 0.00e+00).** ECMWF MUCAPE vs GEFS day-max CAPE on frame rows: median
177 vs 27 J/kg; ECMWF >= 2x GEFS on 64% (HRES) / 68% (ENS) of rows. Days 1-3: G-ec / G-ens FAIL (G-conv gated rows
3499 -> 668 / 559; impact fair BSS 0.0810 -> 0.0802 / 0.0803, P(worse) 100%; office gap 0.139 -> 0.148 / 0.147).
F-ec PASS (impact 0.0814, P(worse) 14%; v2w 0.1092 -> 0.1108; official 0.1157 -> 0.1176; CSI 0.3302 -> 0.3313; 40% POD
0.447 -> 0.451; office gap 0.137; cells >= 40% +1%). F-ens PASS (impact 0.0821, P(worse) 1%; v2w 0.1114; official
0.1183; CSI 0.3318; 40% POD 0.463; office gap 0.146 (worse); cells >= 40% +10%; WEST Jun-Sep POD 0.664 -> 0.645; WEST
Oct-May impact BSS 0.1647 -> 0.1615). G-ec+F-ec FAIL; G-ens+F-ens PASS (0.0814). **Rule selection: F-ens.** Days 4-5
(G only): G-ec / G-ens FAIL (impact 0.0307 -> 0.0302, P(worse) 100%; gap 0.238 -> 0.242 / 0.241). Reading: ECMWF
instability helps as a learned input, not as a substitute in GEFS-scale gate thresholds. Nothing changes live without
the user's OK; proposed path: F-ens and F-ec as viewer shadows, decision after >= 21 live nights.
**Section 48 shadows (2026-10-20, user OK):** F-ec (models/stack_v20_ec_2run.json, sha256 b70e0cb4...) and F-ens
(models/stack_v20_ens_2run.json, sha256 fd7785ae...) fitted as the live v2.0 (scripts/fit_v20ec.py); live from the
2026-10-21 run (switches models/ENABLE_V20EC / ENABLE_V20ENS; scripts/live_v20.py -> day{N}_v20ec/v20ens, Model B
pipeline -> day{N}_modelb20ec/modelb20ens; viewer rows). End-to-end test on 2026-10-20: v2.0 unchanged (max diff 0).
On that run the shadows were cooler where the first guess most exceeded WPC (Day 2 SoCal peak 0.70 -> 0.58 / 0.50,
Day 3 S Utah 0.63 -> 0.60 / 0.52) and kept the Day 3 Four Corners HIGH; Day 1 S AZ stayed ~3%. Decision after >= 21
live nights on the two-truth scorecard and office-scale check; F-ec is the candidate, F-ens for comparison.

## Erratum / fix 2026-10-21: one missing AI feed switched the low-rate maps off (live only)
2026-10-21 00Z: NOAA did not produce the AIGEFS 00Z run (bucket empty all day) and ECMWF posted the AIFS ENS ep files at
08:23Z (after both runs). scripts/lowrate_cal.regime treats a NaN rate as "not in the regime", so with AIGEFS missing no
Day 2-3 cell qualified and the R-east / 36c West maps did nothing (Day 2: "0 regime cells"). Fix (user OK): regime(...,
partial=True), used only by the live pipeline (scripts/live_modelb.py), ignores one missing AI rate when the other is
present (both missing -> unchanged). With both inputs present it is identical (checked on 2026-10-18..20 Days 2-3);
backtests keep partial=False, so all recorded results stand. Rerun of 2026-10-21 (output/fix_20261021, same archived
inputs): Day 2 CA/NV/OR/ID cells >= 15% 188 -> 72, >= 25% 46 -> 25; CONUS >= 15% 440 -> 278, >= 40% 57 -> 38; peaks
unchanged (SW Colorado 0.70); Days 1 and 3 essentially unchanged. Re-adding the late AIFS ENS (AIGEFS still missing)
made the run slightly hotter, so the late AIFS ENS was not the cause. Open item: the v1.2 stack's aigefs_missing /
aifsens_missing coefficients (+0.80 / +0.55 logit) were learned partly from periods before the AI feeds existed; a
missing feed raises probabilities. Worth a test of imputing instead of flagging.
**Follow-up (2026-10-21, user OK): lagged substitutes for a missing AI feed (live).** ero/aiens.py download_aigefs(...,
lag) / download_aigefs_fallback (18Z, 12Z, 06Z of the day before) and download_ep(..., lag=12) / download_ep_fallback
(previous 12Z run, steps shifted by 12 h); scripts/live_archive.py uses the fallbacks; files record "lagged_from".
Check on 2026-10-18..20 (both feeds present): lagged AIGEFS member-mean QPF vs the real 00Z corr 0.84-0.98; v1.2 Days 1-3
built from lagged inputs vs real changed 0-118 cells' category (max |diff| <= 0.17), vs 0-294 (max 0.43) with the feeds
marked missing; SLGT coverage on active days 212/215, 344/326, 157/164 (lagged/real) vs 261, 197, 108 (missing).
2026-10-21 rebuilt end to end (laptop worktree; stale per-run caches kept as *.pre_aigefs_fix) with the AIFS ENS 00Z
(late) and AIGEFS 18Z lagged: Day 2 CONUS >= 15% 440 issued -> 244, >= 40% 57 -> 31; CA/NV/OR/ID >= 15% 188 -> 63; SW
Colorado 0.70 unchanged; San Joaquin Valley 0.39 -> 0.30 (all ensembles show little QPF there: AIGEFS mean 4.7 mm,
GEFS 5.2 mm, AIFS ENS P(>= 25 mm) 0% -> the remaining ~0.30 is the West moisture-anomaly bias, not the outage). Shown
on the site as corrected reruns (scripts/live_fixes.py + "fixes" release); scoring keeps the issued grids. When no
lagged run exists either, the missing flags still apply (open item above).

## 49. Day 1 16Z update (trained) — written 2026-10-21 (time in the commit), before any data was pulled
Goal (user, 2026-10-21): a real Day 1 update for WPC's 16Z issuance, run ~14:30Z. Inputs available then (measured
2026-10-20/21): 06Z + 12Z HRRR (12Z f24 ~13:20-13:30Z), MRMS MultiSensor QPE 01H Pass1 for the hours ending 13Z and 14Z
(posted HH:15Z), plus everything the 00Z run used. The informal update (scripts/live_update.py, 00Z-trained models on
06Z/12Z HRRR) is the reference, not a candidate for adoption.
**Data.** 12Z HRRR hourly APCP for Day 1 windows 2021-09-16 onward (scripts/hrrr_pull.py, 12Z only, merged with the
archived 06Z run); MRMS Pass1 01H at 13Z and 14Z each valid day reduced to 0.5 deg cell mean/max.
**Candidates.** (U-noobs) Stage A' = the v2.0 Stage A LightGBM retrained exactly as scripts/fit_v2a.py (valid days
2021-09-16..2025-06-30, early stopping on 2025-01..06, labels_2024cal_masked) on 06Z + 12Z HRRR features; Stage B = the
v2.0 Day 1 logistic stack refit exactly as the live v2.0 (official masked UFVS labels, lr_fit(1.0), capped map,
leave-one-month-out on the fit period <= 2026-06-30, fit-period model on the held-back months) with its HRRR columns and
Stage A probability computed from 06Z + 12Z. (U) = U-noobs + observed-so-far columns: max 1-h QPE over 13Z/14Z (cell
max), 2-h total (cell mean and max), 2-h total / 1-h FFG (cell max), and the 3x3-cell max of the max 1-h QPE. Both then
run through the deployed Day 1 pipeline unchanged (R-east + 36c maps, G-conv, Model B HIGH gate, small-area rule).
**Comparison and truth.** Against our deployed Day 1 00Z first guess on the same valid days (frame 2025-07..2026-10,
out of sample as above); WPC 16Z Day 1 issuance reported alongside (no decision). Truth = the full 12Z-12Z Day 1 window,
as WPC's 16Z update is verified (the observed 12-14Z hours are part of it for every product scored).
**Adopt as the 16Z update product (replacing the informal one) if, vs the 00Z first guess:** (1) impact-truth fair BSS
Day 1 improves (point estimate); (2) weighted event CSI Day 1 (v2w) >= 1.00x; (3) 40%-level event POD Day 1 (v2w) >=
0.97x; (4) Day 1 office-scale gap not worse by > 0.02; (5) WEST Jun-Sep 15%-level event POD Day 1 >= 0.95x. Selection:
the passing candidate with the higher impact fair BSS; within 0.0005 the simpler (U-noobs). Live fallback: if both MRMS
hours are missing, U falls back to U-noobs. The 00Z first guess stays the archived/scored Day 1; the update is scored
separately against WPC's 16Z.
**49b amendment (2026-10-21, user request, before any data pulled or result):** third candidate (U+06) = U with the
GEFS-based base (v1.0 halves and v1.2 design, same frozen models, Day 1 window = f06-f30) and the AI inputs from the
06Z cycle instead of 00Z: 06Z GEFS, 06Z AIGEFS, 06Z AIFS Single, and the 06Z AIFS ENS ep probabilities (its nearest
24-h window to the Day 1 12Z-12Z window is steps 12-36 = 18Z-18Z, used as the Day 1 window). Stage B refit as for U.
Selection among the three: highest impact fair BSS that passes; within 0.0005 the simpler (U-noobs < U < U+06).
History: all of these exist from 2025-07 (AIGEFS 06Z/12Z from 2025-06; ECMWF AIFS open data at least 2025-07).

## 50. Days 2-5 2030Z update (trained) — written 2026-10-21 (time in the commit), before any data pulled
Goal (user, 2026-10-21): updates for WPC's 2030Z Days 2-5 issuance, run ~19:25Z. Inputs available then (measured
2026-10-20/21): 12Z GEFS (16:44Z), 12Z AIFS Single (18:24Z), 12Z AIGEFS (19:17Z), 12Z HRRR f25-f48 for Day 2 (13:54Z),
12Z FFG (17:38Z). Not in time: 12Z AIFS ENS (20:23Z; the 06Z run's ep windows are used, nearest 24-h windows to each
12Z-12Z day = steps 30->36..60 etc., i.e. 18Z-18Z, offset 6 h), 12Z ECMWF MUCAPE (shadows keep the 00Z-based inputs).
**Candidates per day.** Days 2-3 (W2): the frozen v1.0/v1.2 GEFS base applied to the 12Z cycle (each day's window =
the 00Z window shifted 12 h earlier), v2.0-style Stage B refit on the 12Z-cycle inputs exactly as the live v2.0
(official labels, lr_fit(1.0), capped map, LOMO on the fit period <= 2026-06-30, fit-period model on held-back); for
Day 2 the 12Z HRRR f25-f48 columns enter as the Day 1 HRRR columns do (Stage A' = the v2.0 Stage A refit on those
hours, as in 49). Days 4-5 (W45): the v1.2 Days 4-5 stack refit on 12Z-cycle inputs (12Z GEFS incl. the extended
range, 12Z AIGEFS, 06Z AIFS ENS), then the deployed W+G. All then through the deployed pipeline (maps, gates, Model B,
small-area rule). Comparison: our 00Z Days 2-5 first guess, same valid days, frame 2025-07..2026-10; WPC 20Z reported.
**Adopt (per lead block) if, vs our 00Z first guess for the same valid day and day number:** (1) impact fair BSS
improves; (2) weighted event CSI (v2w) >= 1.00x; (3) 40%-level event POD >= 0.97x (Days 4-5: 15%-level POD); (4)
office-scale gap not worse by > 0.02; (5) WEST Jun-Sep POD >= 0.95x. Days 2-3 and Days 4-5 decided separately.

**Section 49 / 49b outcome (2026-10-22 ~07:45 EDT, output/update16_test.txt): no candidate passes; the informal 16Z
update stays informal.** Reproduction exact (0.00e+00). Day 1 vs the 00Z first guess (0.1040 impact / 0.1406 v2w fair
BSS; weighted CSI 0.3957; 40% POD 0.713; office gap 0.174): U-noobs 0.1103 / 0.1480, CSI 0.3754, POD 0.777, gap 0.215;
U 0.1176 / 0.1552, CSI 0.3722, POD 0.781, gap 0.206; U+06 0.1171 / 0.1564, CSI 0.3705, POD 0.761, gap 0.206 (all P(worse)
0% on fair BSS). All fail (2) weighted CSI and (4) office gap. WPC 16Z on its 370 update days: impact 0.1030, v2w 0.1035
(00Z first guess on those days 0.1033 / 0.1403; U 0.1170 / 0.1548). Cells >= 15% / >= 40%: current 54,446 / 7,895;
U-noobs 57,334 / 10,253; U 58,944 / 9,071; U+06 54,010 / 8,872. Reading: the 16Z information (06Z+12Z HRRR, observed
rain, 06Z GEFS/AI) clearly raises cell-level skill, but event CSI and office calibration drop; diagnosis by level next.
**Section 49 diagnosis (2026-10-22, by level, v2w events, Day 1):** forecast objects 00Z -> U: 15% 946 -> 1140 (false
alarms 323 -> 428), 40% 345 -> 469 (false alarms 159 -> 258); POD 15% 0.79 -> 0.83, 40% 0.71 -> 0.78. The update is not
hotter overall (U+06 >= 15% cells 54,010 vs 54,446) but fragments: hi-res HRRR + observed rain add many small separate
SLGT/MDT spots, mostly false alarms. Long-term remedy: HREF/REFS neighbourhood probabilities as inputs once the capture
archive is long enough (00Z HREF/REFS usable by 14:30Z and by the nightly; 12Z arrive 15:14Z / 15:35Z).

## 49c. Consolidating the 16Z update's areas — written 2026-10-22 (time in the commit), before any 49c result
Base = candidate U of section 49 (its saved Day 1 grids, output of the deployed pipeline). Applied to each Day 1
(init) grid, then scored exactly as section 49 (HIGH gate and small-area rule inside event scoring as before).
(A1) Gaussian smoothing, sigma 1.0 cell, land-normalised (as verify.smooth_oof), of the final Day 1 probabilities;
(A2) the same with sigma 1.5 cells; (B) minimum areas: 8-connected objects >= 0.15 with < 6 cells and no cell >= 0.40
-> capped at 0.14; objects >= 0.40 with < 4 cells -> capped at 0.39; (A1+B) A1 then B. Rules and comparison as section
49 (vs the 00Z Day 1 first guess: impact fair BSS improves; weighted CSI >= 1.00x; 40% POD >= 0.97x; office gap not
worse by > 0.02; WEST Jun-Sep POD >= 0.95x). Selection: highest impact fair BSS among passing; within 0.0005 the
simpler (B < A1 < A2 < A1+B). Diagnostic only (no decision here): B applied to the 00Z first guess itself.
**Section 49c outcome (2026-10-22, output/update16_consol.txt): no candidate passes; the informal 16Z update stays.**
Day 1 vs the 00Z first guess (impact fair BSS 0.1040; weighted CSI 0.3957; 40% POD 0.713; office gap 0.174; WEST
Jun-Sep POD 0.664): A1 0.1128, CSI 0.3917, POD 0.599, gap 0.118, West 0.631; A2 0.1059, 0.3811, 0.466, 0.067, 0.609;
B 0.1164, 0.3646, 0.636, 0.164, 0.643; A1+B 0.1127, 0.3807, 0.534, 0.107, 0.615 (U unconsolidated: 0.1176, 0.3722,
0.781, 0.206, 0.668). All fail (2) CSI and (3) 40% POD; A1/A2/A1+B also (5). Diagnostic 00Z + B: impact 0.1038, CSI
0.3780, 40% POD lower - minimum areas hurt the 00Z too. Reading: smoothing cuts false-alarm objects (15%: 1140 -> 807
A1) and fixes office calibration, but flattens the 40% peaks (POD 0.78 -> 0.60); the small 40% spots the update adds
are hits often enough that removing them costs more than it saves. Post-processing the final grid cannot buy back
event CSI without losing POD; the remedy has to come from inputs (CAM-ensemble agreement: REFS backfill / HRRR+NAM-nest
time-lagged ensemble, proposed 2026-10-22).

**Live change 2026-10-22 (user OK): Day 3 HIGH off.** models/modelb_shadow.json high_days [1, 3] -> [1]; Day 3 cells that
would have been HIGH are shown MDT (as Day 2 since section 32). Evidence (EXPERIMENTS.md desk diagnostics,
output/high_fl_check.txt): out of sample 2025-07..2026-10, 0 of 6 Day 3 HIGH areas had Stage IV 100-yr within 100 km;
official / impact verification 0.29 / 0.08 vs Day 3 MDT 0.56 / 0.39. Static bundle re-uploaded the same day.

## 51. Coastal-strip exemption from the small-area rule — written 2026-10-22 (time in the commit), before any 51 result
Motivation: desk feedback (SE Florida urban corridor) and the 2026-10-22 diagnostic - the base first guess had >= 5% on
26/26 Day 1 corridor impact days, the small-area rule (section 33b: >= 5% groups, 60 km buffer, < 15 cells and peak <
25% -> capped at 4.9%) removed 7 of them (and 46 non-impact days). **Coastal cell:** a CONUS land cell (grid.land_mask)
whose 0.5-degree box is >= 10% ocean, or with an 8-neighbour box >= 50% ocean; ocean = outside Natural Earth 50 m land
polygons (ocean and Gulf; Great Lakes count as land), sampled on a 0.05-degree subgrid. **Candidates** (the rule is
otherwise unchanged): (C-half) a group that would be removed is kept if >= 50% of its >= 5% cells are coastal; (C-all)
kept only if all its >= 5% cells are coastal. **Data:** deployed Day 1-3 first-guess probabilities of section 49
("current", early_detect_preds_s49_current.npz), out of sample 2025-07-02..2026-10-04, the HIGH gate as deployed at
scoring time (Days 1 and 3 as in section 49 for comparability). **Compared with** the current rule, Days 1-3 pooled and
per lead: (1) primary - MRGL-level cell CSI on impact truth (FFW + UFVS reports), cells >= 5% vs impact labels, must
improve; (2) weighted event CSI (v2w, truth_v2w.builds) >= 0.995x current; (3) fair BSS on impact and v2w truth not
lower by more than 0.0005; (4) office-scale gap (Day 1) not worse by > 0.02. Selection: highest (1) among passing;
within 0.002 the stricter C-all. Reported, no decision: SE FL corridor impact-day POD and non-impact MRGL days;
exempted groups per year and their verification; Gulf coast and Atlantic coast split. Live change only with the
user's OK.
**Section 51 outcome (2026-10-22, output/coastal_small.txt): no candidate passes; the small-area rule stays.**
286 coastal cells (SE FL corridor 5/5). Exempted: C-half 641 groups / 3,012 cells, C-all 440 / 1,574; their cells
verified 0.02 impact / 0.05 official (Atlantic 0.03, Gulf 0.01, Pacific 0.00 impact). (1) MRGL cell CSI on impact,
Days 1-3: current 0.0967, C-half 0.0962, C-all 0.0964 (a few more hits, many more false alarms) - fails. (2) weighted
event CSI 0.3302 / 0.3284 (fails) / 0.3292. (3) fair BSS within 0.0005 (but lower, P(worse) 98-100% on impact Days
2-3). (4) office gap 0.173 / 0.173 / 0.172. Reported: SE FL corridor Day 1 impact days 19/26 -> 26/26 (C-half) / 25/26
(C-all), non-impact MRGL days 48 -> 94 / 76. Post-hoc (not a decision): exempted groups touching the corridor (130):
corridor cells verify 0.049 impact - borderline MRGL calibration - while the same groups' cells elsewhere and coastal
groups in general verify far below 5%. A corridor-specific exemption would be hand-picked from this sample; revisit
only with new data (e.g. an urban input) and a fresh pre-registration.

## 52. Cool-season West instability / low-QPF recalibration — written 2026-10-23 (time in the commit), before any 52 result
Motivation: EXPERIMENTS.md "2026-10-21 Day 1 placement review and West heat check" and the ERD study - in the
cool-season West, first-guess SLGT+ cells with GEFS CAPE >= 100 J/kg verify at about half their forecast, and cells
with GEFS mean QPF < 0.5 in are hot; WPC carries low-CAPE deep-moisture plumes on moisture/IVT instead. **Rows:** the
deployed Day 1-3 first-guess probabilities (section 49 "current"), out of sample 2025-07-02..2026-10-04; only rows in
region group WEST (scripts/fit_v12r.group_of) with valid month Oct-May are changed, all others are left as they are.
**Inputs per row:** GEFS CAPE max (ingr_inputs <day>_cape_max), GEFS 5-member mean 24-h QPF (sev5_inputs
<day>_g5_mean24_in), GEFS mean PW (ingr_inputs <day>_pwat_mean). **Candidates** (logistic on v2w labels, fitted on
the cool-season West rows only, leave-one-month-out; p clipped to [1e-4, 1-1e-4]): (W1) logit(p) + log1p(CAPE);
(W2) W1 + log1p(QPF); (W3) W2 + PW. **Compared with** current: (1) primary - cool-season West impact fair BSS (Days
1-3 pooled) improves with P(worse) < 20%; (2) cool-season West v2w fair BSS not lower; (3) CONUS impact fair BSS per
day (1-3) not lower by more than 0.0005; (4) weighted event CSI (v2w, Days 1-3, truth_v2w.builds) >= 0.995x current;
(5) cool-season West cell POD at 15% (v2w) >= 0.90x current. Selection: highest (1) among passing; within 0.0005 the
simpler (W1 < W2 < W3). Reported: cool-season West SLGT+ reliability by CAPE and QPF bin (as the heat check);
official-truth scores. Live change only with the user's OK.
**Section 52 outcome (2026-10-23, output/west_cool_recal.txt): no candidate passes.** Cool-season West impact fair BSS
0.1647 -> W1 0.1686 (P(worse) 3%), W2 0.1649 (40%), W3 0.1682 (6%); v2w 0.1973 -> 0.1979 / 0.1988 / 0.1962; CONUS impact
per day and event CSI unchanged or slightly better (0.3302 -> 0.3306 / 0.3304 / 0.3301); cool-West 15% POD 0.589 ->
0.527 / 0.531 / 0.533. W1 fails (5) POD (0.527 < 0.530), W2 fails (1), W3 fails (2). Diagnosis: the CAPE coefficient is
~0 (W1 -0.013 per log1p J/kg); the gain is a uniform sharpening (logit slope 1.18), and the CAPE-bin heat remains
(SLGT+ at CAPE 100-300: 0.357 forecast vs 0.260 observed; 300-700: 0.312 vs 0.166) - an additive CAPE term cannot fix
heat that lives only in the high-probability cells.

## 52b. Cool-season West recalibration with CAPE / QPF slope terms — written 2026-10-23 (time in the commit), after the
section 52 result (second look on the same data; the design change is motivated by 52's diagnosis)
Same rows, inputs, labels, folds and rules (1)-(5) and selection as section 52, vs the same current. Candidates add
interactions so the logit slope depends on the inputs: (X1) logit(p), log1p(CAPE), logit(p) x log1p(CAPE); (X2) X1 +
log1p(QPF), logit(p) x log1p(QPF); (X3) X2 + PW, logit(p) x PW. Simpler order X1 < X2 < X3. Because this is a second
look, a pass is provisional: adoption also needs the cool season of 2026-27 live (shadow) to agree, reported monthly.
**Section 52b outcome (2026-10-23, output/west_cool_recal_b.txt): no candidate passes** - all worse than current on
cool-West impact (0.1647 -> 0.1604 / 0.1538 / 0.1514) and v2w; slope terms overfit across months. Follow-up diagnostic
(descriptive): the cool-season West SLGT+ cells with GEFS CAPE >= 100 J/kg (2,216) come from 46 valid days, 77% from 10
days; Oct 10-13 2025 alone = 902 cells (forecast ~0.25, v2w 0.07, official 0.12). Outside Oct 2025 the official truth
verifies at or above forecast (Nov 0.36 vs 0.39, Dec 0.62 vs 0.47, Apr 0.32 vs 0.30, May 0.40 vs 0.27); the v2w gap there
comes from the cool-season ARI-only rule (e.g. 2026-05-28: v2w 0.08, official 0.42). Reading: the "CAPE heat" is mostly
one October tropical-remnant event plus the v2w rule in spring convection - not a stable effect a one-year fit can learn
(leave-one-month-out cannot see October from other months). Section 52 line closed; revisit with more seasons or a
regime-specific study (October tropical-remnant moisture into the Southwest: Oct 2025 and Oct 2026 both hot in AZ).

## 53. Season boundary of the v2w cool-season rule — written 2026-10-23 (time in the commit), before any 53 result
Context: section 52b's diagnostic - outside Oct 2025, the cool-season West "heat" is mostly the v2w rule removing
ARI-only hits in spring convection. The user delegated the call to a data rule (2026-10-23: "whatever you think").
**Question:** in which months do WEST ARI-only UFVS hits (masked full UFVS, not ST4 > FFG, not in the report layers)
behave like warm-season ones? **Measure:** corroboration rate = share of ARI-only hit cells with an NWS FFW
(ffw_truth.npz) in the cell or an 8-neighbour cell on the same ERO day, by calendar month, WEST, all UFVS days
2024-06-15..2026-10-04. **Rule:** reference = the Jun-Sep pooled rate R. A month counts as warm (ARI-only hits kept) if
its rate >= 0.8 R and it has >= 100 ARI-only hit cells; months with fewer cells keep the current setting. Only
contiguous extensions of Jun-Sep are accepted (May, then April; October, then November), so the cool season stays one
block. If the warm block grows, truth v2w2 is built (same as v2w with the new months) and the v2.0 Stage B refit on v2w2
is a separate, pre-registered step - nothing live changes from this section alone. Reported: per-year rates (stability).
**Section 53 outcome (2026-10-23, output/v2w_season.txt): v2w unchanged.** WEST ARI-only hits corroborated by an FFW
(cell or neighbour): Jun-Sep R = 0.351 (Jun 0.31, Jul 0.42, Aug 0.32, Sep 0.32); May 0.11, Apr 0.01, Oct 0.19, Nov 0.06
- no month reaches 0.8 R = 0.281. Spring West ARI-only hits are mostly not impactful, so the 52b reading "the spring gap
is a truth artifact" is withdrawn: relative to impacts the spring heat is real (small sample).

## 54. New Stage B inputs: HRRR placement, low-end FFG, forecast antecedent — written 2026-10-23 (time in the commit), before any 54 data was built
Motivation: the 2026-10-21 placement review and the ERD study (WPC used hi-res placement, sub-cell FFG sensitivity
and multi-day priming). **Refit** of the v2.0 Stage B (same design, folds, seeds, labels and capped map as sections
25/33/49; leave-one-month-out on the fit period, fit-period model on held-back), with extra columns per candidate:
(H, Day 1 only) HRRR placement: l_hrrr_tot_n3 = log1p of the 3x3-cell max of HRRR 24-h total (in); d_hrrr_gefs =
log1p(HRRR total, in) - log1p(GEFS 5-member mean 24-h QPF, in) and its 3x3 max.
(F, Days 1-3) low-end FFG: per-cell 5th percentile of the 5-km 1-h and 3-h FFG (00Z mosaic of the init date; built from
the archived raw GRIB, same cell assignment as ero/ffg.py) as log1p(in), and r_aifs_pk6_q05 = AIFS peak 6-h / 6-h FFG
5th percentile (clipped 0-5); Day 1 also r_hrrr_pk1_q05 = HRRR peak 1-h / 1-h FFG 5th percentile.
(A, Days 2-3) forecast antecedent: log1p(GEFS 5-member mean 24-h QPF of the previous lead day, in), its 3x3 max, and
log1p(AIFS 24-h total of the previous lead day, in); Day 1 columns zero.
(HFA) all three. Missing inputs -> 0 with the existing missing flags.
**Pipeline:** each candidate's probabilities replace v2.0 on the days it touches and go through the deployed chain
(ec_instability.deployed + with_gconv, as section 49); compared with the current first guess (section 49 "current").
Reproduction check first: the refit without extra columns must reproduce the cached v2.0 (max |diff| < 1e-6).
**Rules (Days 1-3 pooled unless noted):** (1) primary - impact fair BSS improves on every day the candidate touches,
P(worse) < 20% pooled; (2) weighted event CSI (v2w) >= 1.00x current; (3) 40%-level event POD >= 0.97x; (4) Day 1
office-scale gap not worse by > 0.02; (5) WEST Jun-Sep 15% event POD >= 0.95x. Selection: highest pooled impact fair
BSS among passing; within 0.0005 the simpler (single inputs before HFA; then H < F < A). Reported: v2w and official
scores; the 2026-10-21 case is outside the data (cache ends 2026-10-04). Live change only with the user's OK.
**Section 54 outcome (2026-10-23, output/new_inputs54.txt): HFA passes (A also passes; selection = highest pooled
impact BSS).** Reproduction exact (0.00e+00). Impact fair BSS Day 1 / 2 / 3 / pooled: current 0.1040 / 0.0752 / 0.0634 /
0.0810; H 0.1052 / - / - / 0.0814; F 0.1091 / 0.0793 / 0.0663 / 0.0850; A - / 0.0799 / 0.0650 / 0.0831; HFA 0.1095 /
0.0820 / 0.0679 / 0.0865 (all P(worse) <= 1%); v2w and official agree (HFA pooled v2w 0.1092 -> 0.1137, official 0.1157
-> 0.1201). Weighted CSI / 40% POD: current 0.3302 / 0.447, H 0.3263 / 0.444 (fails CSI), F 0.3317 / 0.497, A 0.3342 /
0.472, HFA 0.3327 / 0.484. Day 1 office gap 0.174 -> H 0.171, F 0.194 (fails, > 0.194 limit by rounding: 0.194 >
0.174+0.02 at full precision), A 0.174, HFA 0.187. WEST Jun-Sep POD 0.664 -> HFA 0.694. Note: part of F's gain may come
from the truth definition (the UFVS FFG layer verifies more easily where sub-cell FFG is low), but impact truth (FFW +
reports) improves as much. Live change needs the user's OK and new live plumbing (FFG 5th percentile from the 00Z
mosaic, GEFS previous-day QPF, HRRR 3x3 max) with a parity check; recommended as a shadow first.
**Section 54 double checks and live change (2026-10-23, user OK: "if you're confident it's better ... double check
things then just plug it in", no shadow).** output/hfa_checks.txt: seeds 0/1/2 pooled impact fair BSS 0.0810 ->
0.0865, 0.0812 -> 0.0865, 0.0806 -> 0.0870 (all P(worse) 0%); 16/16 months better; held-back Jul-Oct 2026 impact
0.0924 -> 0.0981, v2w and official 0.1230 -> 0.1275; every region group x season better (smallest: PLAINS cool,
P(worse) 20%); reliability kept (40-70% bin fc 0.507 / v2w 0.480; >= 70% fc 0.781 / 0.750). Inputs all available at
run time (00Z FFG mosaic ~05:30Z, reflects rain before 00Z; GEFS / AIFS / HRRR as already used). Shared transforms in
scripts/hfa.py (identical to the section 54 columns, max |diff| 0). Final fit models/stack_v20_hfa_2run.json (sha256
80fc65ed...; official labels, lr_fit(1.0), capped map, as the live v2.0); live maps refit on the HFA out-of-sample
v2.0 exactly as sections 36b/36c (models/lowrate_cal_hfa.json -> lowrate_cal.json; old kept as lowrate_cal_pre_hfa.json).
Live: models/V20_STACK = stack_v20_hfa_2run.json (scripts/live_v20.py appends the HFA columns; the F-ec / F-ens /
dryness / v2.0L shadows keep the pre-HFA base design; if no FFG at all, that day falls back to stack_v20_shadow_2run).
Live test 2026-10-23 00Z (scratch): all inputs ok, Day 1-3 max 0.38 / 0.54 / 0.49 vs issued v2.0 0.37 / 0.70 / 0.45,
correlation 0.97-0.99. Static bundle re-uploaded 16:53Z; first live run 2026-10-24 07:05Z (and the 14:30Z update).
Rollback: delete models/V20_STACK and restore lowrate_cal_pre_hfa.json, re-upload static.
**Shadows retired 2026-10-23 (user OK):** old first guess (v1.2 base; now needs models/ENABLE_MODELB_V12), v1.2L,
v2.0L, v1.4c, first guess + dryness (40b), F-ec / F-ens (48) - switches moved to models/retired/ (scripts and models
kept). Reason: built on the pre-HFA v2.0 design, so their live comparison is no longer against the first guess. The
ECMWF instability question is re-tested offline on top of HFA (section 55). Viewer: retired rows removed; "v2.0 (shadow)"
shown as "v2.0 base (before maps / gates)" under other versions; About notes list the model changes.

## 55. ECMWF instability on top of v2.0 HFA — written 2026-10-23 (time in the commit), before any 55 result
Replaces the retired F-ec / F-ens live shadows (section 48, which passed on the pre-HFA design). **Current** = the
deployed first guess chain on the HFA out-of-sample v2.0 (data/processed/hfa_oof.npz; ec_instability.deployed +
with_gconv). **Candidates:** the HFA Stage B refit (same design, folds, seeds, labels, capped map) plus the section 48
columns (scripts/fit_v20ec.extra): (F-ec) HRES day-max MUCAPE and its 3x3 max; (F-ens) ENS member-mean day-max MUCAPE
and ENS P(>= 1000 J/kg); Days 1-3. Reproduction check first: the HFA refit must reproduce hfa_oof (max |diff| < 1e-6).
**Rules** as section 54 vs current: (1) impact fair BSS improves on each of Days 1-3, P(worse) < 20% pooled; (2)
weighted event CSI (v2w) >= 1.00x; (3) 40% event POD >= 0.97x; (4) Day 1 office gap not worse by > 0.02; (5) WEST
Jun-Sep 15% event POD >= 0.95x. Reported: WEST Oct-May impact BSS (48 showed F-ens hurt it). Selection: highest pooled
impact BSS among passing; within 0.0005 the simpler F-ec. If one passes: the section 54 double checks (seeds,
months, held-back, region x season, reliability, live run) before asking to deploy; no live shadow.
**Section 55 outcome (2026-10-23, output/ec_on_hfa55.txt): F-ens passes the rules; NOT deployed after the double checks.**
Reproduction exact. Impact fair BSS pooled HFA 0.0865 -> F-ec 0.0867 (fails Day 1) / F-ens 0.0878 (P(worse) 2%); v2w
0.1137 -> 0.1160; official 0.1201 -> 0.1224; CSI 0.3327 -> 0.3372; 40% POD 0.484 -> 0.513; office gap 0.187 -> 0.196;
West summer POD 0.694 -> 0.698. Double checks (output/ens_checks.txt): seeds 0/1/2 pooled P(worse) 2% / 5% / 17% (seed
2 Day 1 worse); 7/16 months better (gains May-Oct 2026, Nov-Apr slightly worse); held-back Jul-Oct 2026 0.0981 -> 0.1019;
warm season better in every region; cool season WEST 0.1752 -> 0.1649 and PLAINS 0.1058 -> 0.1018 (both P(worse) 99%);
40-70% cells +10% and >= 70% cells +50% with slightly lower verification. Reading: ECMWF ENS instability is a
warm-season convective signal that hurts the cool season (as in section 48). Not deployed going into the cool season;
proposed: a pre-registered warm-season-only variant (55b).

## 55b. ECMWF ENS instability keyed to the airmass, not the calendar — written 2026-10-23 (time in the commit), after section 55
Second look motivated by section 55's double checks (F-ens helps the warm season, hurts the cool-season West and Plains).
User point (2026-10-23): a calendar cut-off does not follow real seasons (late cool seasons, convective Aprils).
**Current** = deployed HFA first guess (as section 55). **Candidates** (Days 1-3, same refit, folds, seeds, labels, map):
(S-fzl, preferred) HFA + the two F-ens columns + each F-ens column x the v1.2 add-on forecast freezing level
(A_fzl_km), so the weight of ECMWF instability is learned as a function of airmass warmth; (S-cal, reference) the
section 55 F-ens probabilities on Jun-Sep valid days, HFA otherwise. **Rules** (1)-(5) as section 55, plus (6) cool
season (Oct-May) impact fair BSS for region groups WEST and PLAINS each not worse than current (P(worse) < 50%).
Selection: S-fzl if it passes; S-cal only if S-fzl fails (and then flagged as calendar-bound). A pass still needs the
section 54 double checks (seeds 0-2, months, held-back, region x season, reliability) before asking to deploy.
**Section 55b outcome (2026-10-23, output/ens_season55b.txt): S-fzl fails (6); only S-cal passes (calendar-bound).**
Reproduction exact. Impact fair BSS pooled HFA 0.0865 -> S-fzl 0.0872 (P(worse) 15%) / S-cal 0.0885 (0%); v2w 0.1137 ->
0.1159 / 0.1158; official 0.1201 -> 0.1222 / 0.1218; CSI 0.3327 -> 0.3374 / 0.3370; 40% POD 0.484 -> 0.503 / 0.506;
office gap 0.187 -> 0.197 / 0.192; West summer POD 0.694 -> 0.705 / 0.698. S-fzl cool season: WEST 0.1752 -> 0.1670
(P(worse) 98%), PLAINS 0.1058 -> 0.1024 (97%), NE 0.0921 -> 0.0907; MDWST cool improves (0.0614 -> 0.0664). Reading: the
cool-season harm is not a cold-airmass effect a freezing-level weight can remove - it sits in warm-airmass cool-season
events (October tropical-remnant plumes in the West, cool-season Plains), where ECMWF instability is high but the
flooding outcome is not. S-cal (F-ens on Jun-Sep valid days, HFA otherwise) is identical to HFA outside Jun-Sep by
construction; deployment would need the section 54 double checks and the user's OK (dormant until June).
**Section 55b double checks and dormant deployment (2026-10-23, user OK: "go ahead with the double checks and the
switch").** output/scal_checks.txt: seeds 0/1/2 pooled impact 0.0865 -> 0.0885 / 0.0881 / 0.0879 (P(worse) 0% / 0% /
2%; seed 2 Day 1 flat); held-back Jul-Oct 2026 impact 0.0981 -> 0.1018, v2w / official 0.1275 -> 0.1315; warm season
better in every region group, cool season identical by construction; reliability as HFA. Flag: Jun-Sep 2026 better in
4/4 months (+0.002..+0.004) but Jul-Sep 2025 slightly worse (-0.001..-0.002) - the gain comes from 2026 (possible
ECMWF system change between summers, or noise); recheck before activation. Final fit models/stack_v20_hfa_ens_2run.json
(sha256 231b5869...) and maps models/lowrate_cal_hfa_ens.json (refit on its out-of-sample v2.0). Switch
models/V20_SEASONAL.json (months 6-9, by valid date per Day 1-3): scripts/live_v20.py uses the seasonal stack on those
days (falls back to plain HFA if ECMWF ENS is unavailable), records the stack in day{N}_v20.npz; live_modelb.py and
impact_layer.py pick the matching maps. Live test with the switch forced to October (2026-10-23 00Z, scratch): all three
days on the seasonal stack with its maps, correlation 0.99 with HFA. Dormant until 2027-06-01; rollback: delete
models/V20_SEASONAL.json.
**Incident 2026-10-24 (first live HFA night):** (1) the GEFS sev5 inputs were not built inside live_v20 (Atlas 14 grids
not initialised) -> H (HRRR vs GEFS) and A columns zero on Days 1-3; fixed (scripts/hfa.live_columns), cold-start
rebuild verified identical; corrected rerun published (live_fixes "20261024", fixes release): Day 1 SLGT+ 64 -> 75,
MDT+ 13 -> 16, max 0.57 -> 0.69; Day 2 SLGT+ 66 -> 59. (2) The retired dryness shadow still ran in the cloud: models/
ENABLE_V20D was tracked in git and the checkout restored it; untracked (models/lowrate_cal.json, also tracked, now holds
the HFA maps; the static bundle had already overwritten it at run time, so live maps were right).

## 56. Urban input — written 2026-10-24 (time in the commit), before any 56 data was built
Motivation: urban runoff misses the model cannot see (SE FL corridor, section 51 / EXPERIMENTS; Gallup / Grants / Bluewater
on 2026-10-22 under high FFG). **Data:** US Census 2020 Urban Areas (cartographic boundary file cb_2020_us_ua20_500k);
per 0.5-degree cell the fraction of the cell inside an urban area (sampled on a 0.025-degree subgrid), static.
**Current** = deployed HFA first guess (as section 55). **Candidates** (HFA Stage B refit, same design, folds, seeds,
labels, map; Days 1-3): (U1) + u_frac and its 3x3-cell max; (U2) U1 + u_frac x r_aifs_pk6 and u_frac x r_ag_pk6 (urban
weight on the AI peak 6-h rain / FFG ratios already in v2.0), so urban cells can respond more to heavy rain.
**Rules** (1)-(6) as section 55b (impact fair BSS better on each of Days 1-3 with P(worse) < 20% pooled; weighted
CSI >= 1.00x; 40% POD >= 0.97x; Day 1 office gap not worse by > 0.02; WEST Jun-Sep POD >= 0.95x; cool-season WEST and
PLAINS not worse). Caveat stated in advance: reports concentrate where people are, so impact truth favours urban
cells; the coverage truths (v2w, official) are reported and (7) v2w fair BSS pooled must not be lower. Selection:
highest pooled impact BSS among passing; within 0.0005 the simpler U1. A pass gets the section 54 double checks
(seeds, months, held-back, region x season, reliability, live run) before asking to deploy. Reported: SE FL corridor
and the 2026-10-22 New Mexico cells (not in the backtest period; descriptive rerun).
**Section 56 outcome (2026-10-24, output/urban56.txt): U2 passes (U1 fails CSI).** Reproduction exact. Impact fair BSS
pooled HFA 0.0865 -> U1 0.0885 / U2 0.0887 (P(worse) 0%; every day better); v2w 0.1137 -> 0.1141 / 0.1147; official
0.1201 -> 0.1204 / 0.1209; CSI 0.3327 -> 0.3323 / 0.3359; 40% POD 0.484 -> 0.486 / 0.516; office gap 0.187 -> 0.184 /
0.193; West summer POD 0.694 -> 0.689 / 0.682; cool-season WEST 0.1752 -> 0.1789 / 0.1784, PLAINS 0.1058 -> 0.1085 /
0.1084. Every region x season better or flat (WEST warm +0.0001, P(worse) 42%). SE FL corridor impact days caught at
SLGT+ 34/76 -> 42/76, non-impact SLGT+ days 73 -> 86. Coverage truths improve too, so the gain is not only report
density. Double checks next.
**Section 56 double checks (2026-10-24, output/urban_checks.txt):** seeds 0/1/2 pooled impact 0.0865 -> 0.0887 /
0.0887 / 0.0887 (all P(worse) 0%); 14/16 months better (Jan, May flat); held-back Jul-Oct 2026 impact 0.0981 -> 0.0999,
v2w / official 0.1275 -> 0.1280 (P(worse) 0%); every region group x season better or flat (WEST warm +0.0001);
reliability: 5-70% bins unchanged, >= 70% cells 1282 -> 2058 verifying v2w 0.710 at fc 0.741 (current 0.750 at 0.781).
Final fit HFA + U2: models/stack_v20_hfa_u_2run.json (sha256 26e3f5e6...; first attempt discarded - the urban columns
were appended after the fitting loop, so coefficients (49) did not match the 53 feature names; caught by the live test,
fixed, and hfa.fit now asserts the count) and maps models/lowrate_cal_hfa_u.json. Live test 2026-10-24 00Z (scratch):
inputs ok, Day 1-3 SLGT+ 78 / 60 / 0 vs HFA 75 / 59 / 0, correlation 0.996-0.999 (little urban signal that day).
Seasonal (55b) days keep the HFA + ENS stack without urban columns (as tested). Awaiting the user's OK to deploy.
**Live change 2026-10-24 (user OK: "yes go ahead"): first guess = v2.0 HFA + urban (section 56).** models/V20_STACK ->
stack_v20_hfa_u_2run.json; models/lowrate_cal.json <- lowrate_cal_hfa_u.json (previous kept as lowrate_cal_hfa_pre_u.json);
data/processed/urban_frac.npz added to the static bundle; if the urban grid is unavailable a day falls back to plain HFA
(meta hfa_inputs.urban). Final live test with the deployed switch identical to the scratch test. First live run
2026-10-25 07:05Z. Rollback: V20_STACK -> stack_v20_hfa_2run.json and restore lowrate_cal_hfa_pre_u.json.
**Section 56 review notes (2026-10-24, external review pasted by the user):** (1) u_frac is the fraction of the whole
0.5-degree box, so coastal and border metros read low relative to inland ones (Miami 0.26, New York 0.49, San Diego
0.16, San Francisco 0.23 vs ~1.0 / ~1.0 / 0.46 / 0.38 per US land; Phoenix 0.70) - consistent between training and live,
but a design weakness; candidate 56b: u_frac per US land area. (2) Missing AI ratio fields fall back to 0 as in training
(AIGEFS ratio absent on 14 of 466 backtest inits) - now surfaced: scripts/live_v20.py records input_coverage and
input_warnings (feed coverage < 50% of land cells; any HFA / urban / seasonal fallback), shown in STATUS.txt and on the
site's first-guess note (replay on the 2026-10-24 run: "Day 1-3: sev5 missing" would have been flagged). (3) The dormant
section 55b summer stack has no urban columns - summer days would lose the urban gain; refit + retest of HFA + urban +
ECMWF ENS required before 2027-06-01 (ticket). (4) Linear u x ratio terms vs threshold-like drainage failure; SE FL
non-impact SLGT days 73 -> 86 - candidate 56b variant u x max(ratio - 1, 0); watch for nuisance-ponding SLGTs. (5)
"Office gap" = office-scale calibration difference to WPC's categories (sum over MRGL/SLGT/MDT of |our CWA report rate -
WPC's|), 0.187 -> 0.193. (6) Census 2020 vintage misses post-2020 sprawl; NLCD impervious (newer vintage) is a later
candidate.

## Code audit review (2026-10-24, external audit pasted by the user; each claim checked)
(F1) ero/labels3._label_day drops a whole day when Stage IV is missing, even with reports - CONFIRMED, scope: 225 report
days (4.4% of 5,152 report days, 9,304 reports) in 2002-07..2024-05, all Jan-Sep 2009 (IEM Stage IV gap); v3 is half
of the deployed v1.0 base blend. Dropping is also the conservative choice (report-only days would mark unmeasured
ST4 exceedance as negative); fix candidate for the next base retrain: keep report positives with negatives masked.
(F2) PWAT climatology accumulated by INIT month (ero/dataset.py, dataset3.py, features*.py) but applied by VALID month -
CONFIRMED in both base halves; consistent between training and live (no leak), affects month-boundary Days 2-5; fix at
the next base retrain. (F3) Stage IV cache: an existing file is never re-validated and load_day returns None on a read
error - behaviour CONFIRMED, but writes are atomic (.partial -> replace) and a scan found 0 unreadable files of 8,623.
(F14) live archive written to a temp folder and renamed - incomplete archives unlikely. (F10) the first guess already
keeps the raw v2.0 probability (day{N}_v20), Model B severity and the category (cat) separately; decision tests use
categorical fair BSS. (F5, F6, F8, F11, F12, F7, F13) fair methodological points: base-era ensemble-size shift (the
v1.2 / v2.0 stacks are fitted only on the operational era, which re-calibrates the base), neighbourhood / smoothing
sensitivity, LOMO is not forward (the held-back months are the forward check, already reused - noted), a per-date
verification coverage report, frozen-mask sensitivity, storm-motion inputs, per-run health status (input warnings added
2026-10-24; optional-component failures not yet in it).

**Reliability changes 2026-10-24 (audit step 1; no forecast change):** (a) ero/stage4.py: a cached day that does not
read back is quarantined (data/processed/stage4/quarantine/, logged in data/processed/stage4_quarantine.log, never
deleted) and re-downloaded, at most 3 times per day; regression test passed (note: the first test overwrote the real
2026-10-01 cache file and its re-download differs from the deleted original, likely an IEM revision; tests now use
copies). (b) scripts/run_health.py + live_archive: components ok / failed / skipped, input warnings and AI-feed lags ->
COMPLETE / DEGRADED / INVALID in meta.json "health" and output/live/run_health.json; the site shows a banner (red
STALE when today's run is missing after 09Z, with its age). (c) Approved-release manifest models/MANIFEST.json (190
files incl. static data, written at deployment): in the cloud (ERO_ENFORCE_MANIFEST=1) a missing, changed or
unexpected file blocks the archive (the site keeps the last good run, marked stale); on the laptop it only warns.
Cloud check of the uploaded bundle: manifest OK. West gate for the base ablation fixed by the user: margin 0.005 West
Days 1-3 impact fair BSS, 7-day-block paired bootstrap exceedance rate < 10% (20% reported), no offsetting credit.
**Reliability follow-up 2026-10-24 (second review):** (1) INVALID runs are no longer promoted: live_archive.finalize
moves the attempt to output/failed_runs/<init>-<attempt> and raises, so the last good run stays the newest archive
(the workflow continues: viewer / state / site show the STALE + INVALID banner); tested on temporary folders (INVALID
-> blocked, DEGRADED -> promoted). (2) Required components = v2.0 and Model B (v2.0 base) only (the Day 1-3 first
guess) and must be explicitly "ok" (missing or skipped -> INVALID); v1.2, Days 4-5 and the impact layer are optional
(failure -> DEGRADED). (3) Unique temp folder per attempt (.<init>.partial-<UTC stamp>); leftovers of crashed attempts
are moved to output/failed_runs/ at the start of a run, never reused. (4) Cloud state keeps the Stage IV quarantine
folder and log; quarantine events are also printed to the run log.

## Base ablation step 2: retrain timing, reproducibility, recursive stack evaluation (2026-10-24)
**Reproducibility:** the deployed v1.0 base (v10_13) retrained from the saved tables reproduces bit for bit: v3
(data/processed/v3/train+valid, sha256 8564be4a... / 287ad964...) -> models/ero_v3_forward.txt identical (sha256
22acd8eb...), twice; v2 (dataset_2024cal.parquet) identical only with the Oct 7 parameters - scripts/v2_forward.py
gained explicit seed / bagging_seed / feature_fraction_seed on Oct 7 after the deployed file was trained, and an
explicit seed also changes LightGBM's bin-construction sample (different bins, 365 vs 507 trees, max |dprob| 0.47 on the
2025 test, same BSS 0.14044). The ablation therefore trains every v2 half with the Oct 7 parameters
(ERO_V2_OCT7_PARAMS=1, scripts/time_retrain.py). 2025 base = 0.5 x (v2 + v3) exactly (max difference 0).
**Cost (12 threads, 31 GB laptop):** v2 3.9 min, peak working set 8.7 GB; v3 35.4 min (early stop 1506, refit 1581
trees, predict 83 s), peak 14.3 GB; table rebuilds from the archived GEFS caches (53 GB, all 4,076 / 366 / 365 cycles
present) about 6 min (v2) and 6-10 min (v3) per earlier logs. One configuration ~1 h incl. 2026 predictions; configs
must run one at a time (memory); 5 configurations ~5-6 h -> no staged design needed. Disk ~7 GB per rebuilt config.
**Recursive stack evaluation (scripts/recursive_stack.py):** the deployed HFA + urban design reproduces the live
coefficients exactly when fitted on everything (max |coef difference| 0 on Days 1-3). Per scored init month M: cutoff =
first init - 6 days on the valid date (UFVS final at valid + 5); stack fitted on valid <= cutoff; capped calibration map
fitted on this run's own earlier recursive raw predictions only (valid <= cutoff); low-rate maps (R-east, WEST Oct-May on
v2w) fitted on the earlier recursive raw predictions passed through that calibration map. Burn-in Jul-Dec 2025 (stack
training only); Jan-Mar 2026 seed the calibration (not scored); scored Apr 2026 - Oct 4 2026. Chronology asserted for
every month and lead. Leak tests: labels after 2026-04-26 replaced by noise -> Apr and May predictions bit-identical
(raw, calibrated, final); positive control with noise after 2026-04-01 -> April identical, May changes (max 0.68 raw),
so the test can detect a leak. Limitation: fixed rule constants (regime thresholds, HIGH gate, G-conv, small-area rule)
were chosen on data overlapping the scored months - identical for every configuration.

## 57. Base ablation (v1.0 base, Days 1-3) — written 2026-10-24, FROZEN with the amendments below (time in the commit), before any ablation table was built
**Configurations** (both halves retrained exactly as the deployed v10_13: same periods - train <= 2023-05-31, early stop
2023-06-01..2024-05-31, refit on both - same parameters (v2 with the Oct 7 parameters), same sampling, same 50/50 blend):
(C0) baseline = deployed (reproduced bit for bit). (C1) PWAT climatology by VALID month: each lead day's mean PWAT
accumulated into its valid month (both halves; audit F2). (C2) 2009 labels: on Stage IV-missing days with flood reports
(225 days, Jan-Sep 2009) keep the report-positive cells and mask that day's negatives (excluded from the training loss;
early stopping set unaffected; v3 half only; audit F1). (C3) no lat / lon features (both halves; doy and the other
inputs kept). (C4) C1 + C2 + C3.
**Level 1 (base, forward):** 2025 test (never used for training, early stopping or label calibration of v3; the v2
MRMS label thresholds overlap 2025 - known, identical for all configs), Days 1-3, fair categorical BSS on official
masked UFVS and impact truth, CONUS and per region, day bootstrap. Reported; it decides only through the West gate.
**Level 2 (stack, decides):** each config's base -> 2025 + 2026 base predictions -> recursive stack evaluation as
above, scored Apr - Oct 4 2026, first guess built exactly as live (HIGH gate, G-conv, small-area rule). Rules (as
sections 55b / 56): (1) impact fair BSS better on each of Days 1-3 with P(worse) < 20% pooled; (2) weighted CSI >=
1.00x; (3) 40% POD >= 0.97x; (4) Day 1 office gap not worse by > 0.02; (5) WEST Jun-Sep POD >= 0.95x; (6) v2w fair BSS
pooled not lower. **West gate (fixed by the user):** West Days 1-3 impact fair BSS may not fall below C0 by more than
0.005; 7-day-block paired bootstrap, exceedance rate P(C0 - Ck > 0.005) < 10% (20% reported; 0.0025 / 0.01
sensitivity reported); evaluated at Level 2 AND at Level 1 (the 2025 test is the only full cool season available -
the recursive scored window holds just Apr, May and Oct 1-4 of the cool season); no offsetting credit from other
regions. **Selection:** highest pooled Level 2 impact BSS among passing configs; within 0.0005 the simpler (C0 beats
any tie). **Double checks for a pass:** seeds 1 and 2 (C0 and the winner both retrained with ERO_SEED=1/2), months,
region x season, reliability, sensitivity with the in-window LOMO calibration (cal=window, scored Jan - Oct 2026,
which adds Jan-May cool season), live test. **Diagnostics reported, not decisive:** (a) C1: fraction of Day 2-3 rows
whose PWAT anomaly changes, mean |change|, by month boundary; (b) C2: region and reporting-pattern check - 2009 report
positives by region and per-day report counts vs 2008 / 2010 and the 2002-2024 mean.
**Prospective confirmation (required before any forecast change; winning the retrospective comparison alone changes
nothing):** the candidate is frozen (sha256 of every model file recorded here) and scored against the incumbent on
identical valid dates AFTER the freeze: >= 90 days, >= 40 verified SLGT event days, >= 15 distinct systems (system =
scripts/system_scorecard.systems_for footprint per valid day; footprints on consecutive valid days that overlap are one
system; verified SLGT = observed peak >= SLGT on impact truth), >= 3 of 5 region groups with >= 5 verified SLGT event
days each; conclusions per season (a cool-season-only sample confirms cool-season use only); no early stopping. Nothing
on the public site: the candidate's forecasts are computed privately, either nightly or in batches from the inputs
archived at run time - forecasts for post-freeze valid dates are prospective either way. Parity control: the incumbent
recomputed from the same archived inputs must reproduce the live archive's first guess (else the batch is invalid).
Replay of pre-freeze dates is a reproducibility check only, never confirmation. Input retention: the GEFS / AI caches
for the confirmation period must be kept (laptop data/gefs today; the cloud state keeps only a short rolling window).

**Amendments at freezing (2026-10-24, external review pasted by the user, checked):** (A1) all comparisons are candidate
minus incumbent (Ck - C0); an exceedance is a decline greater than the margin, i.e. Ck - C0 < -0.005. (A2) West gate
bootstrap: contiguous fixed 7-day calendar blocks (Level 2 from 2026-04-01, Level 1 from 2025-01-01); missing dates
are simply absent, no block bridges two separate periods (the Level 2 window is continuous Apr 1 - Oct 4 2026, 182
scored valid days, missing 4/16, 5/4, 5/13-15; its cool-season subset Apr-May + Oct 1-4 is two periods and is blocked
within each). Reported with the gate: usable blocks, West valid days with verified SLGT, distinct West systems. If
fewer than 10 usable blocks or fewer than 5 distinct West systems contribute, the Level 2 West result is recorded as
INCONCLUSIVE (not as evidence of safety) and the config fails the gate. (A3) The 2025 Level 1 West test is a
predeclared regional safety veto, not independent evidence of superiority (the 2025 test has been used repeatedly);
both Level 1 and Level 2 must satisfy margin 0.005 with exceedance rate < 10% (20% reported as sensitivity). (A4)
cal=window (scored Jan - Oct 2026) is a labelled sensitivity check only, never a second chance to pass.
**Section 57 clarification (2026-10-28, before any C1-C4 table was built): pseudo-elevation train/serve mismatch found
by the C0chk table rebuild.** Rebuilding the deployed recipe reproduced climatologies, labels, schema, row order and
counts exactly, but five columns differed (elev, elev_std5, slope, upslope_mflux_max, warm_cloud_depth; up to 233 in
upslope flux). Cause: these come from the cycle's time-mean surface pressure over ALL its forecast hours; on 2026-10-08
(commit 7917567, Days 4-5 extension) gefs3.load_ext / gefs.load_cycle began appending hours 90-132, so the deployed v1.0
base (tables built 2026-10-07 from hours 18-84) has been served since then - 2026 base predictions, the live base, the
stack's 2026 sample - with the 18-132 h mean. Effect on the 2025 test (deployed models, 18-84 h vs 18-132 h features):
blend |dprob| mean 0.00015, max 0.10, 99.9th percentile 0.012; 4,451 of 3,785,964 cells cross 5/15/40%; BSS 0.12008 ->
0.12005 (v3 0.11796 -> 0.11798, v2 0.14044 -> 0.14033). Negligible for skill, but a real inconsistency: fix at the next
base retrain (one convention for training and serving). Ablation handling: ero.features.ELEV_MAX_FH (env
ERO_ELEV_MAX_FH=84) reproduces the training convention in every rebuilt table (C0chk must then match the deployed
tables exactly); 2026 predictions of every config keep the live convention, exactly as C0's base_2026_v10, so each
config differs from C0 only by its own change.

## 58. Moisture-anomaly exemption from the doctrine gates (G-AR) — written 2026-10-28 (time in the commit), before building
Motivation (2026-10-28 run, forecaster feedback): Day 5 central AZ v1.2 0.35 -> W map 0.26 -> G capped to 0.14 (GEFS
CAPE 32-45 J/kg, peak 6-h < 1 in) while WPC issued a Slight (internal 25%) for a record-PW, strongly forced, orographic,
primed-soil setup ("flooding appears likely even without significant convective enhancement"). The G gates exempt only
WEST west of 117W (Pacific ARs); interior moisture plumes are not exempt. **Anomaly:** GEFS day-mean PW (ensemble mean
over the lead day's window, as the ingredient input pwat_mean; Days 4-5 from the extension hours) standardized with
models/pwat_clim_2024cal.npz (mean / std of the same GEFS ensemble-mean PW) for the VALID month. **Candidates:** (X2)
cells with anomaly >= 2.0 exempt from G-conv (Days 1-3) and from the Days 4-5 G cap, in addition to the existing
exemptions; (X15) the same with anomaly >= 1.5. Thresholds fixed here, not fitted. Base = the deployed first guess.
**Rules:** Days 1-3 as section 42 (1)-(5) with current = deployed G-conv; Days 4-5 as section 44's standing standard
(primary impact fair BSS Days 4-5 or office gap Days 4-5; G1-G3, G5). Each day range is decided separately (a candidate
may pass on one and not the other). Selection: higher impact fair BSS; within 0.0005 the stricter X2 (fewer exempt
cells). Reported: exempt cells by region / season and their impact / v2w hit rates vs the capped cells' rates,
2026-10-28 Day 5 replay (outside the scored period - descriptive), counts of capped cells that the exemption releases.

## 59. Urban 56b: land-normalized fraction and threshold interactions — written 2026-10-28 (time in the commit), before building
Motivation: section 56 review notes (1) and (4); 2026-10-28 Day 3 Phoenix cell 0.49 -> 0.75 with u_frac x coef 0.77
contributing +0.54 logit while AI peak 6-h / FFG was 0.17 (nuisance-ponding concern). Incumbent = deployed HFA + U2
(stack_v20_hfa_u_2run.json). **Candidates** (same design, folds, seeds, labels, maps as section 56): (U2L) U2 with
u_frac and u_frac_n3 divided by the cell's US land fraction (capped at 1; cells with land < 5% keep the raw value);
(U3) U2 with the two interactions replaced by u_frac x max(r - 0.5, 0) for r = r_aifs_pk6 and r_ag_pk6 (urban weight
only when the AI peak 6-h rain is at least half of FFG), main terms kept; (U3x) U3 without the main u_frac / u_frac_n3
terms (urban acts only with rain). **Rules** as section 56 (1)-(7) against the incumbent (impact fair BSS better on each
of Days 1-3 with P(worse) < 20% pooled; weighted CSI >= 1.00x; 40% POD >= 0.97x; Day 1 office gap not worse by > 0.02;
WEST Jun-Sep POD >= 0.95x; cool-season WEST and PLAINS not worse; v2w pooled not lower). Selection: highest pooled
impact BSS among passing; within 0.0005 the incumbent stays. Reported: SLGT+ cells in urban cells (u_frac >= 0.25) with
r < 0.25 and their impact hit rate ("nuisance" cells), SE FL corridor, Phoenix / Las Vegas / Tucson cells. Method note:
LOMO on the fit period + held-back Jul-Oct 2026, as section 56 (comparable to the incumbent's evidence).

## 60. Cool-season West high end — written 2026-10-28 (time in the commit), before building
Motivation: 2026-10-28 Day 3 central AZ: v1.0 0.26 -> v1.2 0.42 -> v2.0 0.75 -> first guess 0.69 (MDT, 8 cells)
driven by AIFS 24-h totals (~27 mm) and ensemble agreement with AI peak 6-h ~12 mm vs FFG 43-64 mm and GEFS CAPE ~540;
WPC Slight. The 36c West map's regime requires CAPE < 500 (Days 2-3), so these cells were barely touched. **Candidates**
(base = deployed first guess; WEST, valid Oct-May, Days 1-3): (W1k) the 36c map with the Days 2-3 regime CAPE limit
raised to 1000 J/kg (Day 1 regime unchanged), refit leave-one-month-out on v2w as 36c; (Wr) the 36c map with the Days
2-3 regime defined by the rate conditions only (no CAPE limit), refit likewise; (Gm) doctrine-style MDT prerequisite:
WEST Oct-May cells >= 0.40 capped to 0.39 unless the rate signal reaches the doctrine (Day 1 HRRR peak 1-h >= 12.7 mm;
Days 2-3 max AIFS / AIGEFS peak 6-h >= 25.4 mm); Model B HIGH candidates exempt. **Rules:** as section 56 (1)-(7)
against the deployed first guess, plus (8) WEST Oct-May reliability: the >= 40% bin's observed v2w frequency moves
toward its forecast (reported with counts). Selection: highest pooled impact fair BSS among passing; within 0.0005 the
simpler (Gm, then W1k, then Wr). Reported: WEST Oct-May MDT cell counts and hit rates, the 2026-10-28 Day 3 replay.

## 61. Burn-scar input — written 2026-10-28 (time in the commit), before any burn data was downloaded
Motivation: 2026-10-28 Day 3 WPC Slight over SW New Mexico terrain citing burn scars and wet soils; our first guess had
nothing there (v2.0 0.08); the model has no burn-scar input. **Data (pending the user's OK for the download):** public
interagency wildfire perimeters (NIFC WFIGS, plus MTBS for history), fires >= 1,000 acres. **Input:** per 0.5-degree
cell and valid date, the fraction of the cell burned by fires contained within the previous 3 years (b_frac) and
b_frac x r_aifs_pk6, b_frac x r_ag_pk6; static-in-time per fire, strictly past-dated (perimeter date < valid date).
**Candidate (B1):** incumbent + those three columns (Stage B refit as section 56). **Gate before testing:** coverage
report (fires per year 2021-2026 in the source, burned cells per region) - if 2025-26 perimeters are missing or the
backtest period holds < 30 burned-cell event days, the test is reported as not testable rather than run. **Rules** as
section 59. Reported: burned-cell event days, hit rates, NM / AZ / CA burn-scar cases in the period.
**Section 57 outcome (2026-10-28, output/ablation57.txt): no configuration passes; C0 (deployed base) stays.** All
inputs verified before scoring: C0chk rebuild identical to the deployed tables (with ELEV_MAX_FH=84); C1 tables differ
from C0 only in pwat_anom (up to 1.5 sd); C2 labels add exactly the 225 Jan-Oct 2009 report-only days (existing days
byte-identical), train +9,085 positive rows, valid / test unchanged, C2's v2 half byte-identical to the deployed file;
the 2026 prediction path reproduces base_2026_v10 exactly (12 inits, 124,812 rows). Level 2 (recursive stack, Apr 1 -
Oct 4 2026, 182 days; Ck - C0, P(worse)): pooled impact fair BSS C0 .0932 | C1 -.0015 (99%), C2 -.0002 (68%), C3 -.0005
(84%), C4 -.0004 (77%); v2w C0 .1178 | -.0005 / +.0002 / -.0001 / +.0001; weighted event CSI C0 .4830 vs .4771 / .4798 /
.4788 / .4723 (all fail rule 2); 40% POD .502 vs .475 / .494 / .481 / .465. West gate Level 2: 27 blocks, 73 West
verified-SLGT days, 38 distinct West systems (conclusive); all pass (Ck - C0 +.0000 / +.0002 / +.0013 / +.0002).
Level 1 (2025 base test) West impact veto: C1 -.0020 (exceedance 0.9%, pass), C2 -.0007 (pass), C3 -.0207 (98.9%,
FAIL), C4 -.0229 (99.4%, FAIL); Level 1 pooled impact C3 -.0056 / C4 -.0063 (P(worse) 100%). Reading: (a) lat / lon
carry real skill in the base, mostly in the West (C3's 2025 West impact BSS drops .021); the stack recovers most of it
downstream but not the event scores; (b) the PWAT valid-month "fix" is slightly worse at both levels - keep the
deployed convention (consistent between training and live, no leak); (c) the 2009 label fix is neutral (within noise
everywhere, fails CSI) - not worth a base retrain on its own. The cal=window sensitivity and seed checks are only
required for a pass and were not run. Ablation artifacts kept in data/processed/ablation/ (~21 GB, regenerable).
**Section 61 deferred (2026-10-28, user: "burn scars are tough ... not too sure about our philosophy"):** nothing
downloaded; the pre-registration stays on file. Reasons recorded: single scars are far below the 0.5-degree cell,
few burned-cell rain events in the backtest, debris-flow reports would bias the truth toward scars, forecasters know
the scars; open options: forecaster judgment (current), a display-only perimeter overlay, or the section 61 test.
**Section 58 outcome (2026-10-28, output/gar58.txt): X2 and X15 formally pass both day ranges; recommendation NOT to
deploy (pending the user's decision).** PW consistency exact (0.000 mm on 4.08 M rows). Days 1-3: G-conv rows 3,394;
X2 exempts 1,345 (WEST 729); exempted cells' impact rate .046 vs still-capped .037; impact fair BSS .0881 -> X2 .0876
(P(worse) 100%; passes only because rule (1) allows a decline up to .001), v2w .1139 -> .1140, official .1202 -> .1207;
CSI .3339 -> .3335; 40% POD and peak-right unchanged. Days 4-5: G rows 1,448, X2 exempts 488 (impact rate .053 vs .017);
impact .0307 -> .0305 (P(worse) 100%), v2w .0362 -> .0361; primary passes via office gap .238 -> .236. Reading: high-PW,
low-CAPE, low-rate cells verify at MRGL level on impact truth (~5%), so the 0.14 cap is closer to their observed rate
than releasing them to >= 15%; the 2026-10-28 Day 5 AZ case is not representative of the backtest. The promised
2026-10-28 Day 5 replay was not produced by the script - to be added with the scoring of that event.
**Section 59 outcome (2026-10-28, output/urban59.txt, output/urban59_cities.txt): no candidate passes; incumbent U2
stays.** Reproduction: U2 refit vs hfa_u_oof max |diff| 0.00e+00 (after building U2 with the deployed
hfa.urban_columns - float32 products; see the step-map note below). Pooled impact fair BSS .0881 -> U2L .0883 (19%),
U3 .0888 (P(worse) 0%), U3x .0868 (100%). U2L fails rule (1) (Day 2 .0837 -> .0834); U3 passes (1)-(5) and (7) but
fails (6): PLAINS cool .1079 -> .1073 (P(worse) 84%) and WEST cool .1783 -> .1781 (56%); U3x fails (1), (2), (6), (7).
Nuisance urban SLGT+ cells with r < 0.25: current 7,829 (impact hit .308), U2L 7,528 (.314), U3 7,990 (.304), U3x 6,061
(.344) - U3, the best scorer, does not reduce them. SE FL corridor: current 44/76 caught, 86 non-impact SLGT+ days;
U3x 36/76 and 71. City cells (Days 1-3, eval set): Phoenix SLGT+ 124 (impact hit .31), MDT+ 23; U3x 88 (.38), MDT+ 13 -
removing the main urban term is cleaner at Phoenix but costs skill elsewhere. Las Vegas and Tucson nearly unchanged.
Reading: the 2026-10-28 Phoenix concern is real at the cell (U3x raises the hit rate) but no variant improves the whole
system; U3's gain (+.0007) sits just above the selection margin and comes with a cool-season PLAINS loss. Not deployed.
**Section 60 outcome (2026-10-28, output/west60.txt, output/west60_extra.txt): no candidate passes.** Reproduction:
rebuilt 36c (CAPE < 500) vs the deployed chain max |diff| 0.00e+00 and full-data refit = the deployed map parameters
exactly (Days 1-3). Gm (cap WEST Oct-May >= 40% to .39 without the rate signal; 1,490 rows): pooled impact .0881 ->
.0864 (P(worse) 99%), WEST cool .1783 -> .1422 (100%), 40% POD .505 -> .484, rule (8) moves the wrong way (obs .535 ->
.520); fails (1)-(3), (6)-(8). W1k / Wr: pooled impact .0881 unchanged, v2w .1139 -> .1138 (P(worse) 100%) - fail (1),
(7). WEST Oct-May >= 40% (Days 1-3): current 2,859 cell-days, v2w hit .535 (forecast .590), impact hit .372; the
cool-season West MDT is near-calibrated in the backtest. 2026-10-28 replay (live inputs; replayed current matches the
live first guess except the 2 + 5 cells the Model B gate and small-area rule changed): Day 3 AZ, 9 cells >= 40% in v2.0,
CAPE 351-617, AI peak 6-h 9-12 mm, all in the rate regime; current max .75 with 8 MDT cells, W1k / Wr .74 with 8 (the
36c map is steep, b ~1.23, so it lowers low probabilities and barely touches .75), Gm .39 with 0. Reading: only a
doctrine cap removes that MDT, and in the backtest the same cap removes MDTs that verify 52% (v2w) / 34% (impact) - a
large skill loss. The 2026-10-28 Day 3 MDT is to be scored when UFVS is final (valid Oct 30; ~Nov 4).
**Step-map sensitivity (2026-10-28, scripts/step_sens.py):** perturbing the last two stack columns by 3e-8 (the
float32 vs float64 product difference) and refitting the leave-one-month-out stack + capped isotonic map moves
out-of-sample Days 1-3 predictions: |diff| > .001 on 16-21% of rows, > .01 on 0.9-2.0%, > .05 on 0.03-0.06% (max .23 /
.14 / .26), 8-11 k category flips per day out of ~1.35-1.39 M rows. The large moves sit at p .05-.85, where the
isotonic step function's breakpoints shift when the logistic stack moves a hair. Consequences: (a) every candidate
must be built bit-identical to the deployed design (now checked by an exact reproduction line in each test);
(b) differences in the 3rd decimal of BSS between candidates are partly this noise - the paired bootstrap and the
0.0005 / 0.001 margins absorb it, but a smoother map (e.g. an interpolated isotonic map) would reduce the jitter in
live grids when the stack is refit; logged as a possible future test, not pre-registered.
**Section 58 addendum (2026-10-28 evening): the promised 2026-10-28 Day 5 replay and an exploratory anomaly binning.**
Replay (scripts/gar58_replay.py, output/gar58_replay1028.txt; replayed current = live first guess exactly): Day 5 SW
(AZ / UT / NM box) v1.2 max .35 -> W .26 -> G caps all 27 cells >= 15% to .14 (GEFS PW anomaly 3.0-5.0 sd, max 6.3;
CAPE 12-46; peak 6-h .30-.76 in). X2 and X15 exempt all 27: SW max .26, 27 cells >= 15%, 2 >= 25%. WPC's 20Z Day 5
(issued after our run) has a large Slight (internal 25%) there and mentions possible Moderate upgrades. Day 4 has no
SW cells >= 15% after W. EXPLORATORY (post hoc, scripts/gar58_bins.py, output/gar58_bins.txt): G-capped cells by
anomaly - Days 4-5 WEST: < 2 sd 79 rows / 14 days, impact hit .051; 2-3 sd 120 / 11, .092; 3-4 sd 49 / 5, .102;
>= 4 sd 17 / 2, .059. Days 1-3 WEST >= 4 sd: 132 rows / 11 days, .030. Reading: record-moisture cases like 2026-10-28
are nearly absent from the backtest (Days 4-5: 7 valid days >= 3 sd in the West), so the section 58 verdict says
little about them either way; no rule can be validated on that sample. Recent Days 3-5 vs WPC (scripts/vs_wpc_recent.py,
08Z issuances 10/11-10/27): similar SLGT+ totals at Day 5 (227 vs 251 cells) but only 12% of WPC's Day 5 SLGT+ cells
(25% at Day 4) are SLGT+ in ours - placement disagreement, cold in the West (W map and G), warm in the SE.

## 62. Consolidation: one learned recalibration layer in place of the hand-built post-processing rules — written 2026-10-28 (time in the commit), before building
Motivation (user, 2026-10-28: "we're gonna have too many rules ... how do we differentiate these cases?"): the
post-processing is a hand-built decision tree - Days 1-3: R-east map, 36c WEST Oct-May map, G-conv cap; Days 4-5: W
map, G cap. Each rule corrects the average of a regime defined by a few variables and cannot use what the model knows
(2026-10-28 Day 5 SW: v1.2 .35 -> W .26 -> G .14 under a 3-6 sd PW anomaly). Aim: equal skill with fewer rules, and
a layer that can separate regimes by the variables that matter. **Candidates (per day, out of sample by leave-one-
calendar-month-out over the whole cache, fit on v2w truth, applied to rows with base >= .05; rows < .05 unchanged;
two-sided - may raise as well as lower):**
(K-lin) logistic regression (L2, C = 1, standardized inputs): logit(base); 10 region x season (Oct-May / Jun-Sep)
indicators and their products with logit(base); log1p(CAPE) and CAPE < 50 flag; AI / AIGEFS peak 6-h ratios to FFG
(clipped 0-3), log1p(max AI peak 6-h, mm) and < 25.4 mm flag (Days 1-3; Days 4-5: max(AIGEFS, GEFS peak 6-h, in) and
< 1.0 in flag); Day 1 adds p_hrrr, HRRR peak 1-h / 3-h ratios and log1p(HRRR peak 1-h, mm) with < 12.7 mm flag;
west-of-117W flag; GEFS PW anomaly (section 58 definition, clipped -3..6) and its product with logit(base); missing
inputs imputed 0 after standardizing, with a missing flag per input group.
(K-gbm) LightGBM binary on the same raw inputs (NaN native; region as category), monotone increasing in logit(base),
num_leaves 15, min_data_in_leaf 2000, learning_rate .05, 300 rounds, lambda_l2 10, deterministic, no bagging. Seed
robustness: 3 extra fits with bagging_fraction .8 (seeds 1-3) must each pass rules (1) and (7) / the Days 4-5 primary,
or K-gbm fails.
Base: Days 1-3 the deployed HFA + U2 v2.0 out-of-sample predictions (hfa_u_oof), Days 4-5 v1.2. Current = the
deployed chain (R-east + 36c + G-conv; W + G), as sections 58-60, reproduced exactly first (else void).
**Rules - Days 1-3 (non-inferiority, because the goal is fewer rules at equal skill; fixed here):** (1) pooled impact
fair BSS >= current - .0005 and each of Days 1-3 >= current - .001; (2) weighted event CSI (v2w) >= 0.99x; (3) 40% POD
>= 0.97x; (4) Day 1 office gap not worse by > .02; (5) WEST Jun-Sep 15% event POD >= 0.95x; (6) cool-season WEST and
PLAINS impact fair BSS each not worse by > .005; (7) v2w pooled fair BSS >= current - .0005; (8) WEST Oct-May >= 40% bin
|forecast - observed v2w| not larger than current's by > .02 (if the bin has < 300 cell-days, reported only).
**Rules - Days 4-5:** the section 44 standing standard as implemented in section 58 (primary: impact fair BSS >= current
or office gap better; G1 15% POD >= 0.97x; G2 weighted CSI >= 0.97x and official fair BSS not worse by > .005; G3
impact not worse by > .001 with P(worse) >= 80%; G5 WEST Jun-Sep 15% POD >= 0.95x). Each day range decided separately.
**Selection:** if both pass, higher pooled impact fair BSS; within .0005 K-lin (simpler, smooth). A pass means the
candidate replaces those rules (Days 1-3: R-east, 36c, G-conv; Days 4-5: W, G); the Model B HIGH gate and the
small-area rule stay. Deployment only after double checks and the user's OK. **Reported (not rules):** cells raised /
lowered by >= 1 category vs current; WEST cells with PW anomaly >= 3 sd (current vs candidate, hit rates); Model B HIGH
candidates (Day 1) a candidate lowers below .40; K-lin coefficients; 2026-10-28 Day 3 AZ and Day 5 SW replays
(all-months fit applied to the live inputs; descriptive, outside the scored period). Known limit, stated in advance:
record-moisture cases are rare in the cache (section 58 addendum), so any learned layer will still shrink them; the
test can show whether the layer keeps the model's ranking, not whether it gets the rarest events right.

## 63. Held-down-signal flag (display only) — written 2026-10-28 (time in the commit), before building
Motivation: show forecasters when the model had a strong signal that post-processing removed, instead of adding an
exemption the backtest cannot validate. **Flag:** land cells where the base (Days 1-3 v2.0, Days 4-5 v1.2) >= .25 and
the final first guess < .15; the note names the step that removed it (map, gate, consolidation layer) and the GEFS PW
anomaly. Computed against whatever post-processing is live (the section 62 layer if adopted). No probability changes;
drawn as an outline on the first guess maps plus a line in meta. **Condition for showing it (fixed here):** in the
backtest, flagged cells' impact hit rate must be >= that of unflagged cells with final .05-.15 (otherwise the flag
would mislead); reported: flag cell-days and map-days per month by day and region, flagged-cell impact / v2w hit rates
vs unflagged .05-.15 and vs final SLGT cells. Display change needs the user's OK.
**Section 62 outcome (2026-10-28, output/consol62.txt, double checks output/dc62.txt): Days 1-3 no pass (current rules
stay); Days 4-5 K-lin formally passes but is NOT recommended for deployment - the double checks show it is worse in
the cool season.** Reproductions exact (Days 1-3 and Days 4-5 current chains = sections 60 / 58, diff 0). Days 1-3:
pooled impact .0881 -> K-lin .0872 / K-gbm .0847 (rule (1) fails both; K-gbm also fails (6) and the seed check);
K-lin improves v2w (.1139 -> .1149), CSI (.3339 -> .3393), 40% POD (.505 -> .525) and WEST Jun-Sep POD (.682 -> .789)
but loses impact skill, mostly in the cool season (NE cool .0951 -> .0653, SE cool .0544 -> .0473). Days 4-5: impact
.0307 -> K-lin .0329 (P(worse) 1%) / K-gbm .0317; v2w .0362 -> .0399; official .0413 -> .0445; CSI .1768 -> .2017;
15% POD .464 -> .516; all section 44 gates pass; selection K-lin. Double checks: determinism exact; forward split (fit
< 2026-04, test Apr-Oct 2026, W map refit forward too) impact .0324 -> .0349 (P(worse) 9%) BUT cool months (Apr-May,
Oct) .0213 -> .0184 (P(worse) 99%); LOMO by season: warm .0310 -> .0328 (3%), cool .0423 -> .0390 (P(worse) 100%),
worse in every cool-season region (WEST .1031 -> .0974, SE .0263 -> .0192, MDWST .0062 -> -.0043). The pooled gain is
the warm season plus seasonal level shifts. Maps: SLGT+ on 86% of Day 4-5 maps for both (WPC 29%), K-lin +17% SLGT+
cells and +10% objects (median 4 cells; WPC 58); office gap .238 -> .246. Recent live runs (10/17-10/28): K-lin draws
fewer SLGT+ cells than current and overlaps WPC slightly less (17% vs 20% of WPC 08Z SLGT+ cells). 2026-10-28 Day 5 SW
replay: K-lin max .20 (7 SLGT cells), K-gbm .31 (13) vs live .14. Reading: one learned layer on these inputs does not
beat the hand-built cool-season rules; the rules carry real cool-season skill. A warm-season-only replacement could
be pre-registered later (new test; not run here).
**Section 63 outcome (same run): the flag is NOT shown with the current rules (condition fails).** Days 1-3 current:
1,751 flagged cell-days (WEST 1,062) on 106 days; impact hit .051 vs unflagged .05-.15 cells .058 (vs SLGT+ .183); on
v2w the flagged cells verify .256 (SLGT-like) vs .091. Days 4-5 current: 357 cell-days, impact .045 vs .060 (v2w .104
vs .092). Reading: where the current rules remove a >= 25% base signal, heavy rain often still occurs (v2w) but impacts
are rarer than in ordinary MRGL cells - on impact truth the rules are right on average. (With K-lin the flag condition
would pass - .141 / .132 - but K-lin is not deployed.)

## 64. Long-history check: do the cool-season West corrections erase a real moisture-anomaly signal? — written 2026-10-29 (time in the commit), before building
Motivation: the cool-season West corrections (Days 1-3 36c map + G-conv; Days 4-5 W map + G) were fit on 16 months
(about one cool season), are blind to how anomalous the moisture is, and on 2026-10-28 Day 5 took central AZ from 0.35
to 0.14 on a record-PW day. Section 58 X2 (exempt PW anomaly >= 2 from the G caps) formally passed but was not
recommended because the 16 months hold only ~7 high-anomaly cool-season West days. This section asks the longer record.
**Data.** Out-of-sample GEFS-only probabilities: Days 1-3 = data/processed/oof.parquet (v1.0 v2 model, 5-fold
GroupKFold on 14-day init blocks, 2021-2025; row-aligned with dataset.parquet - checked before use); Days 4-5 = a new
OOF built the same way (ero.model PARAMS, NEG_KEEP, 14-day blocks, 5 folds, seed 0) on the Days 4-5 rows of
dataset_d15m.parquet only (compute; documented deviation from the Days 1-5 model). Inputs from the same datasets:
pwat_anom (the model's own GEFS day-mean PW anomaly, sd), cape_max, qpf_mean6max (GEFS ensemble-mean peak 6-h, mm).
**Truth:** primary = FFW (data/processed/ffw_truth.npz, from 2021-09-01; the FFW half of the impact truth - reports
exist only from 2024-06, so FFW keeps the record consistent); secondary = the official UFVS label in the datasets.
**Rows:** WEST (fit_v12r.group_of), land, valid Oct-May, valid 2021-10-01 .. 2025-06-30 (four cool seasons 2021-22 ..
2024-25; ends before the deployed rules' fit window 2025-07 .. 2026-10, so the test is independent of it).
**Regimes (GEFS stand-ins for the live rules, fixed here):** R-W (W / 36c analogue): base >= 0.05 and cape_max < 500,
all WEST. R-G (G analogue): base >= 0.15, cape_max < 50, qpf_mean6max < 25.4 mm, WEST east of 117W (the live G exempts
west of 117W). Anomaly bins: < 1, 1-2, 2-3, >= 3 sd; "high" = >= 2 (section 58 X2 threshold).
**Measure:** in each regime, an anomaly-blind recalibration q = sigmoid(a + b logit p) fitted leave-one-season-out
(as the live corrections are anomaly-blind); O/E = sum(truth) / sum(q) per anomaly bin. O/E > 1 at high anomaly means
an anomaly-blind regime correction under-forecasts the high-anomaly cells.
**Pass (per regime and day range; Days 1-3 pooled, Days 4-5 pooled), all of:** (P1) FFW O/E(high) >= 1.25 and the 5th
percentile of a 7-day-valid-block bootstrap (2000 draws) > 1.0; (P2) in every season with >= 5 valid days carrying
high-anomaly regime cells, FFW O/E(high) > 1 in at least 3 of 4 such seasons (fewer than 3 qualifying seasons = fail,
"insufficient"); (P3) official-label O/E(high) >= 1.0; (P4) dropping the 7-day block with the most high-anomaly FFW
hits leaves FFW O/E(high) >= 1.1.
**Consequences fixed here:** R-G passes for a day range -> the data gap behind the section 58 recommendation is
closed and X2 (already formally passed on the 16 months) is recommended for that day range, pending the user's OK.
R-W passes -> a new candidate W-X2 (the 36c / W maps not applied where PW anomaly >= 2) is tested on the 16-month set
by the standing rules (Days 1-3 section 56 (1)-(7); Days 4-5 section 44), reported before any deployment. Neither
passes -> the anomaly-blind corrections stand. Nothing live changes in this section.
**Reported (descriptive, not decisive):** counts (cells, valid days, seasons) per bin; O/E per season; the same
tables on bins of ivt_max and of 72-h antecedent rain (ante_q72_mean) within the regimes; WPC SLGT+ (wpc_cat >= 2)
FFW hit rate in WEST cool-season high-anomaly vs other cells (comparison only; never a model input); the list of
high-anomaly regime days; Oct-Dec 2025 (inside the rule fit window) reported separately.

## 65. ECMWF ENS (EPS) at Days 4-5 — written 2026-10-29 (time in the commit), before any EPS result
Motivation: user request (2026-10-29): add EPS at Days 4-5; section 64 shows the GEFS-only base under-uses moisture
anomaly in the cool-season West. Timing: the 00Z EPS posts ~08:01Z, too late for the 0830Z deadline, so the night run
uses the previous day's 12Z EPS (posts by ~20Z), steps 24-48 .. 120-144 (= the same 12Z-12Z days). **Data:**
scripts/eps12_pull.py -> data/ai/ifsens_ep12_<init>.npz (24-h exceedance probabilities >= 1/5/10/20/25/50/100 mm, 51
members, 0.4-deg beta before 2024-02, 0.25-deg after), 00Z inits 2023-01-18 onward (download approved by the user).
**EPS block (per row, Days 4-5):** logit of the EPS probabilities >= 20, 25, 50, 100 mm and their 5x5-cell maxima
(stack.logit), plus eps_missing (missing -> 0, as the v1.2 AI inputs).
**Candidates (Days 4-5 only):**
(E) the v1.2 design + add-on A (section 45's X12) + the EPS block, logistic lr_fit(1.0) + isotonic, fitted exactly as
the cached v1.2 (official masked labels, leave-one-month-out on the fit period <= 2026-06-30, fit-period model on the
held-back Jul-Oct 2026); the v1.2 refit with the same code must reproduce the cached v1.2 (max |diff| < 1e-6) or stop.
(E-cal) the same, with the EPS block replaced by logit(p_eps) and its 5x5 maximum, where p_eps is a long-history
EPS model fitted ONCE on Days 4-5 rows of 00Z inits 2023-01-18 .. 2025-07-01 (before the v1.2 sample starts; official
UFVS labels from dataset_d15m): logistic regression (standardized, C = 1) on the EPS block + lead day + region x season
(cool Oct-May / warm) indicators + GEFS PW anomaly (section 58 definition, gar58.pw_anomaly) and PW anomaly x
cool-season-WEST and PW anomaly x cool season; frozen and applied to the v1.2 sample (fully out of sample there).
Each candidate then gets the deployed Days 4-5 fixes (W map refitted LOMO on its own predictions, then G), as section 45.
**Rules:** the Days 4-5 standing standard as section 45 (primary impact fair BSS or office-scale gap; G1 15% POD >=
0.97x; G2 weighted CSI (v2w) >= 0.97x and official fair BSS not worse by > 0.005; G3 impact not worse by > 0.001 with
P(worse) >= 80%; G5 WEST Jun-Sep 15% POD >= 0.95x), plus, from the section 62 lesson, (G6) impact fair BSS Days 4-5 in
the cool season (Oct-May valid) and in the warm season each not worse by > 0.001 with P(worse) >= 80%, and (G7) the
held-back Jul-Oct 2026 impact fair BSS not worse by > 0.001 with P(worse) >= 80%. Selection: highest impact fair BSS
among passing; within 0.0005 -> E (one model, no frozen side model). A pass gets the section 54-style double checks
(seeds, region x season, reliability, recent live runs vs WPC) and the user's OK before deployment; live use would need
the nightly 12Z EPS pull added to the 07:05Z run.
**Reported (descriptive):** p_eps vs the GEFS-only Days 4-5 OOF (section 64) over 2023-01 .. 2025-06, leave-one-
quarter-out for p_eps, fair BSS on official and FFW truth, all and WEST cool season; region x season table; the
2026-10-28 Day 5 SW replay (outside the sample).
**Section 64 outcome (2026-10-30, output/longhist64.txt; follow-ups output/wx64_d13.txt, output/wx64_d45.txt): the
long-history signal is real (R-W passes both day ranges; R-G does not), but the pre-registered follow-up W-X2 fails on
the 16-month live set for both day ranges - nothing changes.** Data checks: OOF row-aligned with the datasets (both day
ranges); Days 1-3 result identical on rerun. Days 1-3 R-W (39,279 cell-days, 538 days, four cool seasons 2021-22 ..
2024-25): FFW O/E by PW anomaly < 1 / 1-2 / 2-3 / >= 3 sd = 0.47 / 0.89 / 1.57 / 1.92; high (>= 2 sd) 1.70 (bootstrap
5th pct 1.27), per season 1.37 / 1.80 / 1.91 / 1.32 (4/4), official O/E high 1.04, without the 2023-03-10 week 1.63 ->
PASS. Days 4-5 R-W (25,002 cell-days): 0.51 / 0.78 / 1.71 / 2.21; high 1.85 (5th pct 1.32), seasons 2.18 / 2.08 / 2.13 /
0.85 (3/4), official 1.18, without 2023-03-10 week 1.67 -> PASS. R-G (cap analogue) no pass both: Days 1-3 high O/E 4.60
but 186 cells / 16 FFW hits / 33 days (5th pct 0.96); Days 4-5 53 cells / 6 hits (one qualifying season); low-anomaly
capped cells verify far below the anomaly-blind expectation (Days 1-3 O/E 0.31, Days 4-5 0.24), confirming G's premise
on ordinary days. Descriptive: within R-W, O/E falls with 72-h antecedent rain (the base already uses antecedent rain)
and is flat with IVT; WPC SLGT+ in WEST cool season verify FFW 0.120 (Days 1-3) / 0.229 (Days 4-5) at PW >= 2 sd vs
0.071 / 0.087 below - forecasters already separate these days. Follow-up W-X2 (maps not applied at PW >= 2 sd), 16-month
set: Days 1-3 impact 0.0881 -> 0.0875 (P(worse) 100%, worse every day), v2w 0.1139 -> 0.1131, official 0.1202 -> 0.1210,
CSI 0.3339 -> 0.3316, WEST cool impact 0.1783 -> 0.1766 (P(worse) 80%); rules (1), (2), (6), (7) fail; released rows
now >= 15%: 4,390 at mean 0.29 with impact hit 0.122. Days 4-5 impact 0.0307 -> 0.0304 (P(worse) 90%), office gap
0.238 -> 0.241 -> primary fails (G1-G5 pass). Reading: the GEFS-only base under-uses moisture anomaly in the
cool-season West regime, but the live stacks (HRRR / AI-ensemble QPF) already raise these days, so removing the map
over-shoots; the right correction lies between "map on" and "map off" and needs the live stack's own history. The PW
anomaly belongs as an input wherever the West correction is next learned (and in section 65's long-history EPS model).
**Section 65 outcome (2026-10-30, output/eps65.txt): E and E-cal both FAIL (G6: worse in the cool season) - nothing
changes.** Data: 12Z-lagged EPS for 1,353 00Z inits 2023-01-18 .. 2026-10-29 (gaps: Feb 2024 - not on any mirror, as
for our 00Z files; 2025-10-02 - source file incomplete); 2023 0.4-deg files read from the Microsoft Planetary Computer
mirror (ECMWF's AWS bucket throttled to ~8 min per run); grid / lead alignment checked against GEFS 24-h QPF (corr
0.78-0.88 at the matching day). Reproduction exact (v1.2 refit max |diff| 0); EPS missing on 1 sample init. Days 4-5,
16-month set: impact 0.0307 -> E 0.0309 (P(worse) 26%) / E-cal 0.0309 (32%); v2w 0.0362 -> 0.0369 / 0.0376; official
0.0413 -> 0.0416 / 0.0421; weighted CSI 0.1768 -> 0.1841 / 0.1812; 15% POD 0.464 -> 0.464 / 0.484; office gap 0.238 ->
0.217 / 0.188 (CWA LSR MDT rate 40% -> 38% / 34%, WPC 25%); WEST Jun-Sep POD 0.349 -> 0.363 / 0.374. BUT impact by
season: warm 0.0310 -> 0.0314 / 0.0313 (P(worse) 20% / 19%), cool 0.0423 -> 0.0411 (98%) / 0.0399 (100%) -> G6 fails;
held-back Jul-Oct 2026 0.0345 -> 0.0348 / 0.0345. Cool-season regions: WEST 0.1031 -> 0.1018 / 0.0958, PLAINS 0.0608 ->
0.0588 / 0.0592, SE 0.0263 -> 0.0251 / 0.0264; warm gains in PLAINS (0.0480 -> 0.0490 / 0.0494) and WEST (0.0259 ->
0.0287 / 0.0263). Long-history descriptive (2023-01 .. 2025-06, leave-one-quarter-out, each recalibrated): the linear
p_eps (EPS >= 20/25/50/100 mm + indicators + PW anomaly) is far weaker than the GEFS-only LightGBM OOF (official BSS
0.046 vs 0.088; FFW 0.037 vs 0.066; WEST cool FFW 0.0001 vs 0.014) - a design limit (high thresholds are ~0 in most
cool-season West cells; linear model vs a 90-input tree model), not evidence that EPS is a worse ensemble. Reading: as
with section 62's K-lin, changes to the Days 4-5 stack help the warm season and event / office-scale measures but cost
impact skill in the one cool season we can evaluate. Possible next tests (new pre-registrations, not run): EPS with the
low thresholds (1/5/10 mm) and a tree model for the long-history part; a warm-season-only switch (Jun-Sep) judged
prospectively, as the section 55b switch.

## 66. EPS at Days 4-5, redesigned (low thresholds; tree model for the long-history part) — written 2026-10-30 (time in the commit), before building
Motivation: section 65's EPS block used only >= 20/25/50/100 mm, which are ~0 in most cool-season West cells, and its
long-history part was linear (far weaker than the GEFS-only tree model). Data as section 65 (12Z-lagged EPS, 2023-01-18
onward). **EPS block v2 (per row, Days 4-5):** logits (stack.logit) of the EPS probabilities >= 1, 5, 10, 20, 25, 50,
100 mm, the 5x5-cell maxima of >= 10, 25, 50 mm, and eps_missing (12 columns; missing -> 0).
**Candidates (Days 4-5 only):** (E2) section 65's E with EPS block v2 (v1.2 design + add-on A + block, lr_fit(1.0) +
isotonic, fitted exactly as the cached v1.2; reproduction check first). (E2-cal) the same with logit(p_eps2) and its
5x5 maximum in place of the block, where p_eps2 is a LightGBM model fitted ONCE on Days 4-5 rows of 00Z inits
2023-01-18 .. 2025-07-01 (official UFVS labels from dataset_d15m) on: the EPS block v2 probabilities (percent, not
logits), GEFS PW anomaly (section 58 definition), lat, lon, elev, doy_sin, doy_cos, lead day; parameters fixed here:
objective binary, num_leaves 31, min_data_in_leaf 2000, learning_rate 0.05, feature_fraction 0.8, bagging_fraction 0.8
(freq 1), lambda_l2 10, 400 rounds, seed 0, deterministic; non-events subsampled 25% with weight 4. Frozen and applied
to the v1.2 sample (out of sample there). Each candidate then gets W (refitted LOMO on its predictions) and G.
**Rules:** exactly section 65 (standing Days 4-5 standard + G6 cool / warm season and G7 held-back months). Selection:
highest impact fair BSS among passing; within 0.0005 -> E2. **Seed check (E2-cal only, if it passes):** p_eps2 refitted
with seeds 1-3 must each keep the pass. **Reported:** long-history p_eps2 (leave-one-quarter-out, same settings) vs the
GEFS-only OOF, as section 65; region x season table; office-scale rates; SLGT+ counts.
**Section 66 outcome (2026-10-30, output/eps66.txt): E2 PASSES all pre-registered rules; E2-cal fails G1 - double checks
next, then the user's OK.** Reproduction exact; EPS missing 0.27% of sample rows. Days 4-5, 16-month set, E2 / E2-cal:
impact 0.0307 -> 0.0327 (P(worse) 0%) / 0.0320 (0%); v2w 0.0362 -> 0.0385 / 0.0378; official 0.0413 -> 0.0426 / 0.0426;
cool 0.0423 -> 0.0415 (76%; within the 0.001 tolerance) / 0.0429 (23%); warm 0.0310 -> 0.0336 (0%) / 0.0325 (0%);
held-back Jul-Oct 2026 0.0345 -> 0.0376 (0%) / 0.0362 (0%); weighted CSI 0.1768 -> 0.1817 / 0.1731; 15% POD 0.464 ->
0.486 / 0.447 (E2-cal < 0.97x -> G1 fails); WEST Jun-Sep POD 0.349 -> 0.377 / 0.332; office gap 0.238 -> 0.242 / 0.241;
SLGT+ cell-days 60,196 -> 64,788 / 58,918. Region x season impact: WEST cool 0.1031 -> E2 0.0983 (P(worse) 94%) /
E2-cal 0.1091 (1%); PLAINS cool 0.0608 -> 0.0591 (88%) / 0.0595; SE cool 0.0263 -> 0.0275 / 0.0251 (98%); warm gains in
WEST (0.0259 -> 0.0313), MDWST, PLAINS, NE (E2). Long history (2023-01 .. 2025-06, leave-one-quarter-out): the tree
p_eps2 beats the linear p_eps everywhere and the GEFS-only OOF on WEST cool-season FFW (0.0167 vs 0.0143), still behind
elsewhere (official all 0.063 vs 0.088). Flag for the double checks: E2 is worse in the WEST cool season, the regime
that motivated this work; E2-cal is better there but fails the 15% POD gate.
**Section 66 double checks (2026-10-30, output/dc66.txt):** rebuild exact. (1) Seeds 1-3: pooled impact 0.0328 / 0.0328 /
0.0328 (P(worse) 0%), cool 0.0412 / 0.0418 / 0.0414 (P(worse) 83 / 67 / 74%; seed 1 just past the 0.001 tolerance),
warm 0.0337-0.0338, WEST cool 0.0969 / 0.0980 / 0.0966 (P(worse) 94-97%) - the WEST cool-season loss is consistent.
(2) Reliability (final first guess, Days 4-5): essentially unchanged (SLGT bin fc 0.189 vs impact 0.150; MDT bin fc
0.547 vs 0.317, as current); WEST cool slightly better in the MRGL bin. (3) Forward split (both stacks and the W maps
fitted on valid months < 2026-04, tested Apr-Oct 2026): impact 0.0319 -> 0.0351 (0%), v2w 0.0369 -> 0.0398; cool test
months 0.0209 -> 0.0216 (31%); warm 0.0389 -> 0.0425 (0%); WEST cool test 0.0851 -> 0.0867 (25%). (4) Live replay
10/17-10/29 with frozen models (current v1.2 reproduced to <= 5e-8 except 10/21, when the live run used the lagged
AIGEFS fallback): E2 draws fewer SLGT+ cells on most days (e.g. 10/28 Day 4 51 -> 14, Day 5 41 -> 20); overlap with WPC
08Z SLGT+ 0.21 vs 0.24 (current). 2026-10-28 Day 5 SW box: raw v1.2 0.35 vs E2 0.27, both 0.14 after the G cap - E2
does not change that case. Reading: E2 is a robust overall Days 4-5 gain (impact +0.002 to +0.003 across seeds,
held-back months and the forward split), mostly warm season; the cool season is neutral (LOMO slightly worse, forward
slightly better); the WEST cool season is worse on the leave-one-month-out set (consistent across seeds) but slightly
better on the forward split. Deployment would need: the nightly 12Z EPS pull in the cloud run, a fallback to v1.2
when the EPS file is missing (the eps_missing coefficient rests on one training init), a frozen E2 model and W maps
refitted on E2, then the run-health manifest + static bundle steps. Awaiting the user's decision.
**Section 66 deployment (user decision 2026-10-30: "if it's a better model I think we should deploy it"):** E2 frozen by
scripts/freeze_e2.py -> models/stack_e2.json (v1.2 convention: logistic refitted on all rows of the day, isotonic from
the fit-period LOMO map) and models/d45_fixes.json "w_maps_e2" (4: -0.4214 / 1.0157, 5: -0.3566 / 0.9912; the same map
code reproduces the deployed v1.2 w_maps exactly) + "e2": {"live": true}. Live: scripts/live_archive.py pulls the
previous day's 12Z EPS (scripts/eps12_pull.pull; failure -> input warning, run DEGRADED); scripts/live_v12.py writes
day{4,5}_v12e.npz when stack_e2.json and the EPS file exist; scripts/live_modelb.py uses it for Days 4-5 with w_maps_e2,
else the v1.2 grid with w_maps (fallback). Tests on copies (2026-10-29 init): Days 1-3 first guess identical to live;
fallback Days 4-5 identical to live; E2 Days 4-5: Day 4 SLGT+ 60 -> 51 (max 0.48 -> 0.44), Day 5 102 -> 141 (max 0.24
-> 0.23). Live-path vs training-matrix check (2026-03-09, 2026-09-27): EPS block identical (0 diff); the existing v1.2
live path already differs from its training rows by up to 0.011 (base / input recomputation), which E2 carries (up to
0.024) - pre-existing, not E2-specific.

## 67. Ingredient-based exemption from the low-CAPE caps — written 2026-10-30 (time in the commit), before building
Motivation (user, 2026-10-30): why is a record-PW late-October day different from a moderately active monsoon day? The
PW anomaly is a seasonal stand-in; the physical difference is forced, transport-driven rain (strong moisture transport,
dynamic lift, terrain, many hours, wet soils) flooding by accumulation rather than by convective rate. The caps (Days
1-3 G-conv; Days 4-5 G: >= 15% -> 0.14 where GEFS mean lowest-180-mb CAPE < 50 and peak rates are low) encode the
convective paradigm only. Hypothesis source (already seen, so not evidence): section 64 descriptive tables - in capped
cells FFW O/E rose with GEFS IVT (< 250: 0.42 / 0.33; 250-500: 1.93 / 1.49, Days 1-3 / 4-5).
**Ingredients (GEFS, the dataset definitions in ero.features):** ivt_max (day max of the ensemble-mean IVT),
upslope_mflux_max (day max of the upslope moisture flux), qpf_mean24 (ensemble-mean 24-h QPF, mm). For 2025 rows from
dataset_d15m; for 2026 inits recomputed with the same code (ero.features.day_features); the recomputation must
reproduce dataset_d15m on a 2025 init (max |diff| < 1e-3) or the test stops. Thresholds fixed here by physics / not
fitted: IVT >= 250 kg m-1 s-1 (the usual AR threshold); 24-h QPF >= 12.7 mm (0.5 in, an accumulation signal);
upslope flux >= 200 (about the 95th percentile of WEST cool-season cells, distribution checked without outcomes).
**Candidates (cells otherwise capped are left uncapped):** (I) IVT >= 250; (IQ) IVT >= 250 and 24-h QPF >= 12.7 mm;
(IUQ) (IVT >= 250 or upslope >= 200) and 24-h QPF >= 12.7 mm. Everything else as deployed: Days 1-3 = v2.0 HFA + urban
out of sample + R-east + 36c maps + G-conv with its existing exemptions; Days 4-5 = the deployed E2 chain (section 66
E2 out of sample + W refitted on E2 + G). Applied CONUS-wide wherever the caps apply (as section 58).
**Rules:** Days 1-3 as section 42 (1)-(5) (as section 58) plus (6) cool-season (Oct-May) impact fair BSS not worse by >
0.001 with P(worse) >= 80% and (7) WEST cool-season impact the same; Days 4-5 the standing standard (section 44) plus
section 65's G6 (cool / warm) and G7 (held-back Jul-Oct 2026). Each day range decided separately. Selection: highest
impact fair BSS among passing; within 0.0005 the candidate exempting fewest cells.
**Reported:** exempted cells by region / season and their impact / v2w hit rates vs still-capped cells and vs ordinary
SLGT cells; the 2021-2025 long-history O/E of each candidate's exempt vs capped cells in the R-G analogue (hypothesis-
consistency, descriptive); replays of the 2026-10-28 Day 5 and 2026-10-29 Day 4 Southwest (outside the sample).

## 68. Long-history (2007-2019 reforecast) test of a West forced-transport exemption from the cap — written 2026-10-30 (time in the commit), before any reforecast result
Motivation: section 67 (IVT nationally) fails on the 16-month set; exploratory look (not a test) at the 16-month capped
cells: impacts happen almost only where heavy rain verifies (17% of v2w-positive capped cells vs < 1%), IVT does not
separate nationally (AUC 0.50), and in the cool-season WEST the "forced transport into terrain" ingredients separate
weakly (cloud-layer speed AUC 0.70, IVT 0.65, upslope 0.63) on only 43 hits from 6 days. Hypothesis H: in the
cool-season WEST, capped cells under strongly forced moisture transport into terrain flood far more often than the
model's probability implies, and other capped cells far less. Independent data: GEFSv12 reforecast 2007-10 .. 2019-05.
**Data.** Control member c00, f18 .. f126 every 12 h (scripts/refcst_ingr_pull.py; CAPE is SURFACE CAPE - the
reforecast has no 180-0 mb CAPE); 5-member 6-h APCP (data/processed/gefs_refcst, as Model B). Truth: FFW polygons
(data/processed/ffw_truth_hist.npz, IEM, built with scripts/build_ffw_truth.py). Per ERO day d (12Z-12Z, f12+24(d-1)
.. f36+24(d-1)): ingredients from the two 12-hourly times inside the window (f18+24(d-1), f30+24(d-1); the live
ingredient times): IVT as ero.features (850/700/500 layers) day max; cloud-layer speed = |mean of 700/500/300 winds|
averaged; upslope flux as ero.features (850 q and wind on the static cell elevation of section 66) day max; CAPE day
max; PW mean; APCP: 5-member mean 24-h, member max 24-h, member-mean peak 6-h, fraction of members >= 25.4 mm.
**Base probability (reforecast-only, FFW target):** LightGBM (section 66 PARAMS, 300 rounds, non-events 25% weight 4)
on the APCP block + the ingredients above + lat, lon, static elevation, doy sin / cos, lead day, fitted CONUS-wide on
Oct-May rows, leave-one-cool-season-out (each season predicted by a model that never saw it). Days 1-3 and 4-5 pooled
separately.
**Regime (the cap analogue):** WEST east of 117W (the live cap exempts west of 117W), Oct-May, base probability in the
top 3% of WEST Oct-May cell-days of its day range (about the share our live WEST cool SLGT+ covers), day-max CAPE < 50,
member-mean peak 6-h APCP < 25.4 mm.
**Candidates (thresholds fixed here, physical):** (F1) cloud-layer speed >= 20 m/s and IVT >= 250 (strongly forced
transport); (F2) F1 and upslope flux >= 200 (into terrain); reported alongside: IVT >= 250 alone, and the same F1 / F2
outside the WEST (expected to fail there).
**Measure and pass (per candidate, per day range):** ingredient-blind recalibration q = sigmoid(a + b logit p) of the
regime, leave-one-season-out; O/E = sum FFW / sum q. Pass needs all of: (P1) O/E(candidate) >= 1.25 with 7-day-block
bootstrap 5th percentile > 1.0; (P2) O/E(candidate) > 1 in >= 75% of seasons with >= 5 candidate days, at least 4 such
seasons; (P3) candidate FFW rate >= 2x the non-candidate regime rate; (P4) without the week holding the most candidate
hits, O/E >= 1.1. Consequence: a pass for a day range -> a pre-registered live candidate "WEST-only cap exemption by
F1 / F2" (live ingredients: GEFS ensemble mean, with the same thresholds) tested on the 16-month set by section 67's
rules (noting the 16 months helped form H, so the reforecast is the independent evidence). No pass -> the cap stands.
**Reported:** counts (cells, days, seasons) for regime / candidates; per-season O/E; the top candidate days (dates,
hits); base-model skill (BSS on FFW) by day range; distribution of the control-member ingredients vs the live ensemble
mean in WEST cool (control is noisier - context for the fixed thresholds).
**Section 67 outcome (2026-10-30, output/cap67.txt): no candidate passes for either day range - nothing changes.**
Ingredient recomputation reproduces dataset_d15m exactly; reproductions exact (Days 1-3 = section 60 current; Days 4-5
= section 66 E2). Days 1-3 (3,394 capped rows): I / IQ / IUQ release 2,067 / 1,614 / 1,674 (NE 644 / 576 / 585, WEST
703 / 511 / 560); released cells' impact hit 0.038 / 0.039 / 0.039 vs still capped 0.044 / 0.042 / 0.042 vs ordinary
SLGT+ 0.183 (v2w 0.18-0.20 vs 0.21-0.23 vs 0.26); impact 0.0881 -> 0.0873 / 0.0874 / 0.0874 (P(worse) 100%), cool
0.0964 -> 0.0950-0.0952, WEST cool 0.1783 -> 0.1764-0.1769 (94-97%) -> (6)+(7) fail; rules (1)-(5) pass; v2w and
official slightly better. Days 4-5 (1,453 capped rows): released 1,045 / 838 / 849 (NE 637 / 543 / 549, WEST 185 /
150 / 153); impact hit released 0.035 / 0.043 / 0.042 vs still capped 0.029 / 0.021 / 0.022 vs ordinary SLGT+ 0.153;
impact 0.0327 -> 0.0323 / 0.0324 / 0.0324 (P(worse) 100%), office gap 0.242 -> 0.242 / 0.244 / 0.244 -> primary fails;
WEST cool unchanged (0.0983 -> 0.0982-0.0985). Long history (2021-09 .. 2025-06, descriptive): Days 1-3 released O/E
1.18-1.31 vs capped 0.25-0.75 overall but WEST cool released 0.45-0.63; Days 4-5 WEST cool released 1.12 / 1.80 / 1.52
(16-19 hits). Replays (outside the sample): 2026-10-28 Day 5 SW box (E2 raw 0.37, after W 0.29, 21 capped cells, IVT
max 361, 24-h QPF max 17 mm): current max 0.14 / 0 SLGT; I 0.29 / 13; IQ and IUQ 0.29 / 7. 2026-10-29 Day 4 SW box (E2
raw 0.55, 40 capped, IVT max 563, 24-h QPF max 34 mm): current 0.44 / 5 SLGT; I 42; IQ 29; IUQ 31. Reading: nationally
the released cells are mostly cool-season Northeast / Midwest stratiform transport, where the cap is right; even where
the condition doubles the hit rate (Days 4-5 IQ 0.043 vs 0.021), released cells verify far below Slight. Section 68
tests the West-only forced-transport version on independent reforecast years.
**Section 68 outcome (2026-10-30, output/refcst68.txt): no pass (F1, F2, both day ranges) - the cap stands.** Data: 2,917
of 2,918 reforecast days (2016-04-05 incomplete at the source; 3.7 GB kept); FFW 2007-10 .. 2019-12 (45,781 polygons);
50.2M Oct-May rows; base LOSO BSS on FFW: Days 1-3 0.117 (WEST 0.069), Days 4-5 0.074 (WEST 0.052). Control-member
WEST Oct-May IVT q50/q90/q99 89 / 231 / 445 (similar to the live mean), cloud-layer speed 17 / 29 / 38 m/s. WEST east of
117W regime (top 3% base, CAPE < 50, peak 6-h < 25.4 mm): Days 1-3 80,902 cell-days on 1,199 days, FFW rate 0.014.
F1 Days 1-3: FFW rate 0.024 vs 0.009 (P3 passes) but O/E 1.09 (5th pct 0.64), 4/12 seasons > 1, 0.92 without the
2010-01-18 week; F2 0.87; Days 4-5 F1 O/E 1.22 (0.73), 4/12 seasons, 1.12 without that week; F2 1.05. Per-season O/E
is bimodal: high in 2007-08, 2009-10, 2010-11, 2018-19 (1.4-3.4) and near 0 in most other seasons; the top candidate
days are 2010-01-21 (152 FFW cells), 2019-02-14, 2010-12-20/22, 2019-03-06. Outside the WEST the candidates add
nothing (O/E 0.98-1.06). Reading: forced-transport capped cells in the West do flood 2-3x more often than other capped
cells, but the model's own probability already carries that (O/E ~ 1); the ingredients add no reliable signal beyond
it, and the excess flooding comes from a handful of seasons (several El Nino winters) rather than from the setup itself.
What the flat 0.14 cap does erase is the model's own ranking inside the regime - a possible next test is a regime map
(scale, not flatten) fitted on the long history; not pre-registered.

## 69. Scale, not flatten: a regime map in place of the flat 0.14 cap — written 2026-10-30 (time in the commit), before building
Motivation: section 68 - inside the cap regime the model's own probability already ranks the forced-transport cells
(their FFW rate is 2-3x the rest at O/E ~ 1), but the cap sets every regime cell to 0.14 and erases that ranking.
Live case (2026-10-30 run, Day 3 valid 11/01, Arizona box 114 cells): before the maps and cap the model had 106 cells
>= 15% and 43 >= 40% (close to WPC's 0552Z Day 3 25% / MDT); after them 18 >= 15% (13 >= 40%) and 65 cells capped to
0.14. **Candidates (all else as deployed):** the cells the caps now flatten (Days 1-3: G-conv cells incl. its existing
exemptions; Days 4-5: the G cells on the deployed E2 chain) get q = min(p, sigmoid(a + b logit p)) instead of 0.14,
with (a, b) per lead day from scripts/lowrate_cal.fit_map (the shrunk Platt map of the deployed maps) fitted
leave-one-month-out on that day's regime rows: (S-v2w) labels v2w (as the deployed maps); (S-imp) labels = impact
truth. **Rules:** exactly section 67 (Days 1-3 section 42 (1)-(5) + (6) cool season + (7) WEST cool season; Days 4-5
standing standard + G6 / G7). Selection: highest impact fair BSS among passing; within 0.0005 -> S-v2w (the deployed
maps' label). **Reported:** fitted (a, b) per day; regime cells' final probabilities and impact / v2w hit rates by
bin (current 0.14 vs candidate); within-regime AUC of the model probability for impact (16-month) and FFW (2021-25
long history, descriptive); replays with full-sample maps: 2026-10-30 Day 3 (Arizona / New Mexico boxes), 2026-10-29
Day 4 and 2026-10-28 Day 5 Southwest.
**Section 69 outcome (2026-10-30, output/cap69.txt): S-imp formally passes both day ranges but is practically the same
as the cap - NOT recommended; S-v2w fails (Days 1-3 cool / WEST cool impact; Days 4-5 primary).** Within the capped
regime the model probability ranks heavy rain but hardly impacts: 16-month AUC for impact 0.55 (Days 1-3) / 0.55 (Days
4-5), for v2w 0.65 / 0.55; long history 2021-25 FFW AUC 0.62 / 0.66 overall but 0.52 / 0.51 in the WEST cool season (30
/ 19 hits). S-v2w (maps keep most regime cells >= 0.15; v2w-fitted): Days 1-3 impact 0.0881 -> 0.0873 (P(worse) 100%),
cool 0.0951, WEST cool 0.1760 (98%); v2w 0.1139 -> 0.1147 (4%), official 0.1202 -> 0.1213 (0%); Days 4-5 impact 0.0327
-> 0.0326. S-imp (impact-fitted maps, a ~ -2.1, b ~ 0.5 on Days 1-3) puts 2,849 of 3,394 regime rows in 0.05-0.15 and
482 below 0.05 - i.e. about where the cap puts them: Days 1-3 impact 0.0881 -> 0.0881 (P(worse) 100%, inside the 0.001
tolerance), v2w / official unchanged; Days 4-5 impact 0.0327 -> 0.0327 (37%); all rules pass by tie. Mapped-bin impact
hit rates do not rise with the mapped level (Days 1-3 S-imp: < 0.05 bin 0.062, 0.05-0.15 0.037, >= 0.15 0.016). Replay
2026-10-30 Day 3 (rebuilt chain within 0.06 of the archived laptop run): Arizona >= 15% current 18 / S-v2w 71 / S-imp
26 (>= 40% 13 / 22 / 13); New Mexico 0 / 1 / 0. Reading: on impact truth the flat cap's level is right - the model's
ranking inside the regime is a heavy-rain ranking, not a flooding ranking; on the ERO's literal definition (v2w,
official) keeping the ranking helps. Which truth governs this regime is the user's call; nothing changes.

## 70. Wet-antecedent exemption from the low-CAPE caps — written 2026-10-30 (time in the commit), before building
Motivation (user, 2026-10-30): the 2026-10-30 run's Day 3 (valid 11/01). Before the West map and the cap the model had
every WPC 20Z MDT cell >= 15% (Arizona / Utah MDT median 0.55); the cap set 35 of those 49 cells and 17 of the 23 San
Juan MDT cells to 0.14. WPC's stated reasons are ARI 5-25 yr QPF and saturated soils from back-to-back events; the cap
cells had 30-day Stage IV 3.0x normal (WPC MDT 3.4-3.5x). Section 68 found WEST cool-season flooding in the capped
regime concentrated in a few wet seasons. Hypothesis W: capped cells on very wet ground (30-day observed rain well above
normal) flood more often than the model's probability implies; the cap's "low CAPE and low rate -> no flooding" logic
ignores soil state. (The live stack sees FFG, which RFCs lower over wet soils, but the cap overrides the stack.) The
hypothesis comes from one case seen before writing this plus the section 68 season pattern; the 2007-2019 reforecast
and the 16-month set were not inspected for wetness.
**Wetness (fixed here, not fitted):** scripts/build_dryness.Dryness (section 40): 30-day Stage IV cell-mean sum ending
12Z on init - 1 (last day init - 2, rescaled when >= 80% of days present) and its +-15-day day-of-year normal over
2002-2024. WET = s30 >= 2 x normal30 and s30 >= 25.4 mm (a floor so a trace on a dry normal does not count); missing ->
not WET. Same grids for every lead day of an init (known at forecast time). Reported only: 60-day >= 2x and 30-day >= 3x.
**Part A - long history (2007-10 .. 2019-05 reforecast, independent years):** exactly section 68's base model (LOSO
LightGBM on reforecast inputs, FFW truth), regimes (WEST east of 117W; outside WEST - each: top 3% of the base within
its area and day range, day-max CAPE < 50, member-mean peak 6-h APCP < 25.4 mm), wetness-blind leave-one-season-out
recalibration and measures. The rebuild must reproduce section 68's Days 1-3 WEST regime count (80,902 cell-days on
1,199 days) or the test stops. Candidate cells = WET regime cells. Pass per area and day range = section 68 (P1) O/E
>= 1.25 with 7-day-block bootstrap 5th percentile > 1.0; (P2) O/E > 1 in >= 75% of seasons with >= 5 candidate days,
at least 4 such seasons; (P3) WET FFW rate >= 2x the non-WET regime rate; (P4) without the week holding the most WET
hits, O/E >= 1.1.
**Part B - 16-month live set (2025-07-02 .. 2026-10-04), section 67 machinery:** Days 1-3 = v2.0 HFA + urban OOF +
R-east + 36c maps + G-conv with its exemptions; Days 4-5 = deployed E2 chain (E2 OOF + W on E2 + G). Candidates (capped
cells that are WET): (W-un) keep their pre-cap probability; (W-map) get the section 69 v2w regime map (leave-one-month-
out, shrunk Platt, lower only) instead of 0.14. Each in two areas: CONUS (wherever the cap applies) and WEST only
(suffix -W). Reproductions must match section 67 current (Days 1-3 section 60 current, Days 4-5 section 66 E2).
Rules: section 67 (Days 1-3 section 42 (1)-(5) + (6) cool + (7) WEST cool impact; Days 4-5 standing standard + G6 /
G7), per day range.
**Adoption:** a candidate is adoptable for a day range only if Part B passes AND Part A passes in every area the
candidate covers (WEST-only needs the WEST long-history pass; CONUS needs both areas). Among adoptable: highest impact
fair BSS; within 0.0005 the candidate changing fewest cells. Adoptable -> double checks, then the user's OK. None ->
the cap stands.
**Reported:** WET share of capped cells by region / season; impact and v2w hit rates of WET vs non-WET capped cells vs
ordinary SLGT+ (16 months); per-season O/E and top WET days (long history); 2021-09 .. 2025-06 GEFS-only OOF analogue
(descriptive O/E, as section 67); the 60-day / 3x variants (descriptive); replays outside the sample - 2026-10-30 Day 3
(Arizona box and WPC 20Z MDT cells), 2026-10-29 Day 4 and 2026-10-28 Day 5 Southwest - with wetness from Stage IV
through 10/28 computed in memory (the cached daily file is not rewritten).
**Section 70 outcome (2026-10-30, output/cap70.txt): no candidate adoptable for either day range - the cap stands.**
Part A (reforecast; section 68 reproduction exact: 80,902 cell-days on 1,199 days) fails in every area / day range.
WEST east of 117W: WET is 11-12% of the regime; Days 1-3 O/E 1.16 (5th pct 0.61), FFW rate 0.017 vs 0.014, 0.92
without the 2019-03-04 week, 3/12 seasons > 1; Days 4-5 O/E 1.09 (0.52); WET3x below 1 (0.89 / 0.48). Outside WEST:
Days 1-3 O/E 1.70 (5th pct 1.12), FFW rate 0.173 vs 0.094 (1.8x, P3 needs 2x), 1.44 without the top week, 7/12 seasons
> 1 (P2 fails); Days 4-5 O/E 1.59 (0.98), 7/12. 2021-25 analogue (descriptive): WET capped cells O/E 0.30 (Days 1-3) /
0.26 (Days 4-5); WEST cool WET 109 cells, 0 hits. Part B (16 months; reproductions exact) PASSES for all four
candidates on both day ranges: WET is 318 of 3,394 capped rows on Days 1-3 (WEST 170, cool 147) and 41 of 1,453 on Days
4-5; Days 1-3 impact 0.0881 -> 0.0880 (P(worse) 95-99%, inside tolerance), v2w 0.1139 -> 0.1141, official 0.1202 ->
0.1204, cool / WEST cool impact unchanged; Days 4-5 all scores unchanged to 4 decimals. WET vs not-WET capped impact hit
rate: Days 1-3 0.050 vs 0.039 (WEST cool 0.086 vs 0.054, n=58); Days 4-5 0.171 vs 0.030 (n=41). Replays: 2026-10-30
Day 3 (126 of 148 capped cells WET; 30-day Stage IV median 68 mm vs normal 20): WPC 20Z MDT cells >= 15% current 16/72,
W-un 68/72 (>= 40% 15 -> 35), W-map 59/72; Arizona >= 15% 18 -> 79 (W-un) / 67 (W-map); 2026-10-28 Day 5 SW 0 -> 21 /
2; 2026-10-29 Day 4 SW 5 -> 44 / 12. Reading: wetness is a real signal outside the West in the long history but not
consistent enough to pass, absent in the West, reversed in 2021-25 - not a proven improvement; on the 16-month set it
is close to free. Whether to adopt it as a forecaster-owned doctrine rule (non-inferiority standard) is the user's call
(output/doctrine_draft.md, not committed).
**Truth-gap check (descriptive, after section 70; IEM areal Flood Warnings FA.W 2007-2026, user OK 2026-10-30, 5.9 MB;
scripts/build_ffw_truth.py fa -> data/processed/fa_truth(_hist).npz).** 16 months, Days 1-3: capped cells impact 0.040,
FA.W 0.037, either 0.062 (FA-only 35% of flooded cells) vs ordinary SLGT+ 0.183 / 0.055 / 0.198 (FA-only 7%); capped
WET either 0.119 (FA-only 58%). Reforecast regime (section 68 definitions), FFW / FA / either: WEST Days 1-3 capped
0.014 / 0.027 / 0.037 (FA-only 63%) vs uncapped top-3% 0.019 / 0.014 / 0.031 (40%); outside WEST 0.099 / 0.117 / 0.169
(41%) vs 0.138 / 0.077 / 0.168 (18%); Days 4-5 similar. Reading: the flooding in the cap regime is largely warned as
areal Flood Warnings (slow-rise), which the impact truth (FFW + flash flood reports) and UFVS leave out; with FA.W
counted, capped cells flood about as often as the uncapped high-probability cells of the same areas. Whether FA.W
belongs in the ERO's truth is a definitional question for the doctrine; nothing changes.

## 71. Doctrine D2b (+ D3(a)) non-inferiority check — written 2026-10-30 (time in the commit), before building
First check under DOCTRINE.md (forecaster's direction 2026-10-30): doctrine rules are accepted on non-inferiority, not
proven improvement. **Candidates (everything else as deployed; Days 1-3 G-conv cells, Days 4-5 G cells):** (D2b) capped
cells get min(pre-cap probability, 0.39) instead of 0.14; (D2b+a) the same, but cells WET by section 70's definition
keep their pre-cap probability (no limit). **Acceptance per day range:** Days 1-3 - impact fair BSS not worse by >
0.001 overall and > 0.002 in the cool season and in the WEST cool season (worse = beyond the margin with P(worse) >=
80%), section 42 (2) event CSI >= 0.98x, (3) 40% POD >= 0.99x, (4) Day-1 systems, (5) WEST Jun-Sep POD >= 0.95x;
Days 4-5 - impact not worse by > 0.001 overall, > 0.002 in the cool season and the held-back Jul-Oct 2026, G1, G2, G5
(no improvement requirement). **Selection:** D2b+a if it passes, else D2b if it passes, else nothing changes.
**Reported:** v2w, official and FA.W-sensitivity (impact or areal Flood Warning) fair BSS; changed cells and their hit
rates on each truth; replays 2026-10-30 Day 3 (Arizona, WPC 20Z MDT), 2026-10-29 Day 4, 2026-10-28 Day 5. Expectation
noted before running: section 69's v2w map (similar effect) lost 0.0013 / 0.0023 in the cool / WEST cool season, so
D2b may fail the 0.002 WEST cool margin. (Selection superseded by the amendment below.)
**Section 71 amendment (forecaster's review, 2026-10-30, written before the test was run - no section 71 result exists):**
(i) only D2b is a candidate for adoption; D2b + D3(a) is reported only (D3(a) stays experimental and accumulates
cases). (ii) D2b is a categorical ceiling, not a probability correction: the pre-cap probability stays visible and
unchanged on the map. (iii) Failure criterion per stratum = P(delta < -m) >= 80%, delta = fair BSS(doctrine) - fair
BSS(current), m = 0.001 overall and 0.002 cool / WEST cool (Days 4-5: overall / cool / held-back), from a 14-day block
bootstrap (2,000 draws); delta, its 5/50/95% quantiles, P(delta < -m), valid days and blocks are reported for every
stratum (a pass is a screening result, not proof of no harm). (iv) Firing frequency reported: cells raised from 14%,
their share of rows >= 5% and of the resulting SLGT+ rows, valid days affected. (v) Three verification views for the
capped cells by pre-cap bin (0.15-0.25, 0.25-0.40, 0.40-0.55, >= 0.55, i.e. what the 0.39 ceiling acts on) and for
ordinary SLGT+: primary (FFW + flash flood reports), expanded (+ FA.W), and a breakdown FFW-only / FA.W-only / both /
reports / reports without any warning; region x season coverage of the capped cells.
**Section 71 outcome (2026-10-30, output/cap71.txt). No adoption decision is recorded here; adoption is the forecaster's
separate decision after this record.** Reproductions exact (Days 1-3 = section 60 current; Days 4-5 = section 66 E2).
The script's closing line, quoted as the output of the pre-registered screening rule (not a recommendation): "VERDICT
Days 1-3 / Days 4-5: D2b passes non-inferiority - doctrine (not validated)".

*Statistical (each frozen criterion, with its truth):*

| Day range | Criterion (truth) | Threshold | Current -> D2b | Result |
|---|---|---|---|---|
| 1-3 | Fair BSS, all (primary impact: FFW + flash flood reports) | fail if P(delta < -0.001) >= 80% | 0.0881 -> 0.0873; delta -0.0008 (5/95% -0.0012 / -0.0005); P 24%; 403 days, 29 blocks | PASS |
| 1-3 | Fair BSS, cool season (primary impact) | P(delta < -0.002) >= 80% | 0.0964 -> 0.0948; delta -0.0016 (-0.0021 / -0.0011); P 10%; 190 days, 14 blocks | PASS |
| 1-3 | Fair BSS, WEST cool season (primary impact) | P(delta < -0.002) >= 80% | 0.1783 -> 0.1770; delta -0.0013 (-0.0028 / +0.0002); P 20%; 190 days, 14 blocks | PASS |
| 1-3 | (2) Weighted event CSI (v2w) | >= 0.98x | 0.3339 -> 0.3333 | PASS |
| 1-3 | (3) 40% event POD (v2w) | >= 0.99x | 0.505 -> 0.505 | PASS |
| 1-3 | (4) Day-1 system peak-right, per region (v2w) | no drop > max(5 pts, 2 systems) | MDWST 63/63 (n=99), NE 41/41 (n=34), PLAINS 60/60 (n=98), SE 56/56 (n=113), WEST 57/58 (n=150) | PASS (inconclusive for NE: n = 34 systems) |
| 1-3 | (5) WEST Jun-Sep 15% POD (v2w) | >= 0.95x | 0.682 -> 0.687 (n=563) | PASS |
| 4-5 | Fair BSS, all (primary impact) | P(delta < -0.001) >= 80% | 0.0327 -> 0.0322; delta -0.0005 (-0.0009 / -0.0002); P 3%; 385 days, 28 blocks | PASS |
| 4-5 | Fair BSS, cool season (primary impact) | P(delta < -0.002) >= 80% | 0.0415 -> 0.0401; delta -0.0014 (-0.0022 / -0.0007); P 11%; 177 days, 13 blocks | PASS |
| 4-5 | Fair BSS, held-back Jul-Oct 2026 (primary impact) | P(delta < -0.002) >= 80% | 0.0376 -> 0.0375; delta -0.0001; P 0%; 93 days, 7 blocks | PASS (inconclusive: 7 blocks, mostly warm season, little cap activity) |
| 4-5 | G1 15% event POD (v2w) | >= 0.97x | 0.486 -> 0.490 | PASS |
| 4-5 | G2 weighted CSI (v2w) and official fair BSS (official UFVS) | CSI >= 0.97x; official not worse by > 0.005 | CSI 0.1817 -> 0.1815; official 0.0426 -> 0.0423 | PASS |
| 4-5 | G5 WEST Jun-Sep 15% POD (v2w) | >= 0.95x | 0.377 -> 0.377 (n=361; ratio 1.00; values recomputed from the saved section 71 predictions, the script printed only the flag) | PASS |

*Empirical (what the results show; no verdict):*
- Primary impact truth: a small, consistent loss in every stratum (Days 1-3 5-95% interval entirely negative overall and
  in the cool season; Days 4-5 overall and cool likewise). Relative to the skill level the loss is larger on Days 4-5
  (cool -0.0014 of 0.0415, ~3.4%) than Days 1-3 (cool ~1.7%).
- Expanded flooding truth (+ FA.W) does not reverse it: Days 1-3 0.0874 -> 0.0867, Days 4-5 0.0307 -> 0.0301 (P(worse)
  100% both). The loss is not an artifact of excluding areal Flood Warnings.
- Rainfall-threshold truths split by lead: Days 1-3 improve (v2w 0.1139 -> 0.1144, official 0.1202 -> 0.1210); Days 4-5
  worsen (v2w 0.0385 -> 0.0381, P(worse) 99%; official 0.0426 -> 0.0423, 93%). Days 4-5 capped cells exceed the
  rainfall threshold only 8.6% of the time (v2w), below Slight even by the ERO's literal definition.
- Capped cells by pre-cap probability, Days 1-3 (n cells / days; primary / expanded / v2w): 0.15-0.25 2,378 / 141;
  0.037 / 0.059 / 0.150. 0.25-0.40 699 / 74; 0.043 / 0.064 / 0.250. 0.40-0.55 213 / 27; 0.038 / 0.066 / 0.484 (FFW 0.5%,
  FA.W-only 4.2%). >= 0.55 104 / 17; 0.096 / 0.115 / 0.529 (FFW 7.7%). Ordinary SLGT+ 0.183 / 0.198 / 0.263. Rainfall-
  threshold exceedance rises with probability; impacts mostly do not; the >= 0.55 subset has real flash-flood activity
  but below ordinary Slight, on a thin sample. Days 4-5 bins >= 0.40: 26 cells on 8 days (uninformative).
- Firing frequency: Days 1-3 3,394 cells raised from 14% (0.7% of rows >= 5%, 2.2% of resulting SLGT+ rows) on 143 of
  403 valid days; Days 4-5 1,453 cells (0.4% of rows >= 5%) on 61 days. Coverage (Days 1-3, cool / warm): NE 653/162,
  SE 167/39, MDWST 334/105, PLAINS 149/250, WEST 756/779.
- Replays (outside the sample): 2026-10-30 Day 3 (valid 11/01) Arizona >= 15% 18 -> 83 of 114 (>= 40% unchanged 13);
  WPC 20Z MDT cells >= 15% 16 -> 68 of 72, WPC SLGT+ 36 -> 166 of 241 (WPC grid from the copy saved 2026-10-30, the
  run's IEM fetch failed on DNS; this replay omits the Model B HIGH-gate step and matches the archived grid to 0.06 with
  identical 15% / 40% counts - the full-chain rerun of that day reproduced the archive exactly); 2026-10-28 Day 5 SW 0
  -> 21; 2026-10-29 Day 4 SW 5 -> 45.
- D2b + D3(a) (reported only): numbers nearly identical to D2b on every stratum; no evidence that the wet-ground
  exception changes the cost.

*Doctrinal (rationale and trade-offs; for the forecaster's decision):*
D2b raises cells held at 14% into Slight while keeping the uncapped model from taking them to Moderate or higher. For
Days 1-3: the forecaster accepts a small, consistent loss in flash-flood impact skill and expanded flooding skill in
exchange for representing meaningful probabilities of FFG exceedance as Slight. This choice is supported by improved
verification against rainfall-based FFG-exceedance truth. Low-instability cells are held at Slight rather than Moderate
or higher because their observed flash-flood impact rates remain below those of ordinary Slight cells, including in the
higher-probability subset, although that subset has limited sample size. For Days 4-5 that rationale does not hold:
D2b loses on all four truths, including the rainfall-based ones, so the case for raising Days 4-5 capped cells rests
on the frozen gates alone.

*D3(a) (antecedent precipitation wetness; reported only):* WET is an antecedent precipitation anomaly proxy, not a
measurement of soil saturation or runoff potential. WET describes observed precipitation conditions through
approximately 12 hours before initialization; it does not account for rainfall forecast before the valid period, so it
can miss ground that becomes wet during Days 1-4 and can overstate wetness where conditions have since dried out (an
observed-plus-forecast rule would be a new rule needing its own evaluation). Historical evidence, separately:
2007-2019 outside the West - positive average signal (O/E 1.70; bootstrap 5th percentile 1.12) but failed the
seasonal-consistency and 2x criteria; 2007-2019 West - no supporting signal; 2021-2025 analogue - opposite direction.
The recent (section 70 Part B, section 71) results establish only non-inferiority, which does not overcome the absence
of consistent historical support. D3(a) remains experimental.
**Section 71 decision (forecaster, 2026-10-30, after the completed record):** D2b ADOPTED for Days 1-3; NOT adopted for
Days 4-5 (existing behavior kept); D3(a) remains experimental and is not bundled. A lead-dependent doctrine decision,
not an endorsement of D2b as a universally valid low-instability rule, and not a claim that the model's probabilities
improved or that the rule has demonstrated prospective skill. Days 1-3: all frozen criteria passed; the impact-skill
cost is real (expanded truth confirms it) but inside the margins; both rainfall-based truths improve; capped cells'
impact rates stay below ordinary Slight even at high probability. The ERO's stated target includes rainfall exceeding
FFG, so trading a bounded loss in observed impact skill for a better representation of that hazard is a forecast
philosophy, not a statistical accommodation. Days 4-5: D2b loses on all four truths, capped cells exceed the rainfall
threshold only 8.6% of the time, and the held-back period is thin - passing the gates is necessary but not sufficient
when the empirical results point the wrong way. Implementation keeps the architecture: D2b is a categorical ceiling at
Slight; Layer 1 probabilities unchanged; the map marks the cells the rule governs and shows the model probability; the
impact cost stays documented and monitored. The larger Slight+ footprint (11/01 replay: Arizona 18 -> 83 cells) is an
intended consequence that changes workload and map signal - to be monitored as an operational consequence, not read as
evidence of improved skill.

## 72. Reliability of high model probabilities when instability is low and rain is well below FFG — written 2026-10-31 (time in the commit), before any result

**Question (descriptive; nothing live changes).** On the 10/31 run the forecaster judged these too hot, in priority
order: (1) Day 3, mostly the Dakotas/MN core (59%); (2) Day 1 California Moderate (50%); (3) Day 1 Arizona (57%);
(4) Day 2 Florida Moderate (67%); (5) Day 2 too hot overall. All but Florida are low-CAPE cells where rain is well below
FFG; Florida is unstable but far below FFG. Is the model overconfident there historically (a Layer 1 calibration fault,
fixable and testable), or are its probabilities about right (so lowering them is a doctrine choice with a known cost)?
A rule cut on CAPE and the FFG ratio alone would also remove 46 of 53 Moderate cells in the Day 2 Southwest that the
forecaster judged about right, so the thresholds are not chosen from the 10/31 cases.

**Sample.** The section 71 Days 1-3 set (out-of-sample deployed first guess before any low-instability rule, the
probability shown on the map as "model before rule"; valid 2025-07 .. 2026-10). Cool season = Oct-May (primary;
the 10/31 cases are cool season), warm reported.

**Regimes (pre-declared).** CAPE = GEFS max CAPE (as the D2b gate); FFG ratio = max(AIFS, AIGEFS) peak 6-h / 6-h FFG.
- **R** (low instability, rain well below FFG): CAPE < 250 and ratio < 0.5. Reported split CAPE < 50 (D2b's domain,
  pre-rule) and 50-250.
- **F** (unstable, far below FFG; the Florida question): CAPE >= 500 and ratio < 0.25.
- Everything else: reference.

**Rows, in the forecaster's priority order:** (1) Day 3 and north-central 40-49N, 104-89W; (1b) Day 3 all CONUS;
(2) Day 1 California (WEST, west of 117W); (3) Day 1 interior Southwest (31-42N, 117-102W); (4) Day 2 Florida peninsula
and Gulf coast (24.5-31N, 88-79.5W; regime F, and R reported); (5) Day 2 all CONUS (all regimes; reliability only).
Each row also reported pooled over Days 1-3 for the same area (more sample, since the lead was not why the forecaster
objected).

**Bins** of the model probability: 5-15, 15-25, 25-40, 40-55, 55+% (and 40%+ pooled). Per bin: cells, valid days,
mean forecast, observed frequency, and its 5-95% interval from a 14-day block bootstrap over valid dates (2000 draws).

**Truths (each verdict names its truth).** Official UFVS (the model's training target; governs the Layer 1 reading);
v2w; primary impact (FFW + flash flood reports); expanded (impact + FA.W). For comparison only: what WPC issued in the
same cells (Model A never uses it).

**Verdict per row x truth, on the 40%+ bin (and separately 25-40%):**
- **OVERCONFIDENT** if the 95th percentile of observed frequency < mean forecast - 0.10;
- **CONSISTENT** if the 5-95% interval reaches mean forecast - 0.10 and the 5th percentile <= mean forecast + 0.10;
- **UNDERCONFIDENT** if the 5th percentile > mean forecast + 0.10;
- **INSUFFICIENT** if fewer than 30 cells or 5 valid days, whatever the numbers;
- otherwise **INCONCLUSIVE**.

**What each outcome leads to (declared now; any change still needs its own pre-registered test and the user's OK):**
- Overconfident on official UFVS in R (or F) -> Layer 1 calibration fault: pre-register a regime-aware calibration
  (fit leave-one-month-out, improvement test, guardrails as section 42). This would lower the probability itself.
- Consistent on official but overconfident on impact -> the model is right about rainfall exceeding FFG but those cells
  rarely produce flash-flood impacts: a categorical (doctrine) ceiling like D2b/D2c, with its cost recorded, labeled
  "doctrine (not validated)".
- Consistent on both -> history supports the model's numbers; no rule proposed from this check.
- Insufficient / inconclusive -> say so; no rule justified by this check.

**Limits stated in advance.** About one and a half cool seasons; cells within a day are correlated (hence day blocks);
the north-central cool-season sample may be thin; dry soils (the forecaster's point for the Plains) are not measured by
any input and are not tested here.

**Amendment (2026-10-31, before running; time in the commit).** As written, CONSISTENT covered every interval that was
not clearly over/under, so a very wide interval would have read as support. Replaced: **CONSISTENT** only if the whole
5-95% interval lies within mean forecast +/- 0.15; an interval that is neither OVERCONFIDENT, UNDERCONFIDENT nor
CONSISTENT is **INCONCLUSIVE**. Other rules unchanged.

**Section 72 outcome (2026-10-31; scripts/rel72.py, output/rel72.txt).** Sample: 4.08 M Days 1-3 rows, valid
2025-07-02 .. 2026-10-04 (1.88 M cool season). Cool season, model probability before any low-instability rule, 40%+
bin (cells, valid days, mean forecast; observed [5-95%] -> verdict, per truth):

*Statistical (each row names its truth):*
| Row | n / days / fc | Official UFVS | v2w | Impact (FFW+reports) | Expanded (+FA.W) | WPC issued SLGT+ / MDT+ |
|---|---|---|---|---|---|---|
| (1) Day 3 north-central, R | 2 / 1 / .43 | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | 1.00 / .00 |
| (1) Days 1-3 north-central, R | 11 / 1 / .46 | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | 1.00 / .00 |
| (1) same, 25-40% bin | 168 / 9 / .31 | .17 [.10,.33] INCONCLUSIVE | .17 INCONCLUSIVE | .11 [.00,.14] OVERCONFIDENT | .29 INCONCLUSIVE | .63 / .00 |
| (1b) Day 3 CONUS, R | 790 / 50 / .60 | .70 [.65,.74] CONSISTENT | .54 [.47,.60] CONSISTENT | .37 [.29,.42] OVERCONFIDENT | .42 OVERCONFIDENT | .39 / .00 |
| (2) Day 1 California, R | 1008 / 45 / .57 | .74 [.68,.78] UNDERCONFIDENT | .53 [.40,.61] INCONCLUSIVE | .33 [.26,.38] OVERCONFIDENT | .37 OVERCONFIDENT | .35 / .04 |
| (2) Days 1-3 California, R | 2240 / 48 / .59 | .76 [.71,.79] UNDERCONFIDENT | .58 [.46,.65] CONSISTENT | .38 [.31,.43] OVERCONFIDENT | .43 OVERCONFIDENT | .37 / .03 |
| (3) Day 1 interior SW, R | 145 / 16 / .52 | .30 [.19,.36] OVERCONFIDENT | .15 [.08,.20] OVERCONFIDENT | .20 [.12,.28] OVERCONFIDENT | .25 OVERCONFIDENT | .75 / .10 |
| (3) Days 1-3 interior SW, R | 273 / 17 / .55 | .30 [.22,.34] OVERCONFIDENT | .18 [.10,.21] OVERCONFIDENT | .19 [.12,.24] OVERCONFIDENT | .22 OVERCONFIDENT | .68 / .05 |
| (4) Day 2 Florida, F | 5 / 2 / .47 | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | .00 / .00 |
| (4) Days 1-3 Florida, F | 36 / 9 / .52 | .31 [.16,.50] INCONCLUSIVE | .31 INCONCLUSIVE | .28 [.10,.44] INCONCLUSIVE | .28 INCONCLUSIVE | .31 / .00 |
| (5) Day 2 CONUS, all | 1494 / 82 / .55 | .57 [.46,.66] CONSISTENT | .51 [.41,.58] CONSISTENT | .34 [.26,.40] OVERCONFIDENT | .36 OVERCONFIDENT | .53 / .06 |
| (ref) Days 1-3 CONUS outside R and F | 1425 / 65 / .55 | .54 [.46,.62] CONSISTENT | .51 [.45,.58] CONSISTENT | .33 [.24,.41] OVERCONFIDENT | .35 OVERCONFIDENT | .65 / .05 |
Interior SW holds in both CAPE splits (< 50 and 50-250; Days 1-3 official .29 / .31). Official and v2w differ only in
the cool-season West (v2w drops ARI-only hits), which is why they separate in California and the interior SW.

*Empirical:* (a) Impact-truth overconfidence is general, not regional: in the reference set the 40%+ cells verify .33 on
impact against .55 forecast, and California (.33 vs .57), Day 3 R (.37 vs .60) and Day 2 overall (.34 vs .55) show the
same ratio (about 0.6). The model is calibrated to its rainfall target; flash-flood impacts occur in roughly 60% of
those cells everywhere. (b) The interior Southwest is the one regime where the model is overconfident on its own target:
40%+ verifies about .30 official / .15-.19 v2w, and the impact ratio (.19/.55 = 0.35) is also worse than the reference.
(c) North-central low-CAPE 40%+ forecasts essentially never occurred in the sample (11 cells, one day): the 10/31 Day 3
59% is outside the model's verified experience there, so the check cannot say whether it is right. (d) California's
40%+ low-CAPE cells exceed the official truth more often than forecast (largely ARI-only hits), match v2w, and verify on
impact at the same ratio as everywhere else.

*Declared consequences:* (3) interior SW meets "overconfident on official in R" -> a regime-aware Layer 1 calibration
may be pre-registered (improvement test, guardrails as section 42). (2) California: official underconfident, v2w
consistent - no Layer 1 lowering is supported; its impact gap is the general one. (1), (4): insufficient /
inconclusive - no rule is justified by this check. (5) Day 2 overall: consistent on both rainfall truths. No live
change; doctrinal conclusions are the forecaster's.

## 73. Southwest low-instability recalibration (Layer 1) — written 2026-10-31 (time in the commit), before building

**Why:** section 72 (3): in the interior Southwest, low-instability cells the model put at 40%+ verified about .30 on
official UFVS (.15-.19 v2w, ~.20 impact), in both CAPE splits. Forecaster's authorization (2026-10-31): develop and
evaluate only; no live change without a separate decision.

**Population (frozen):** interior Southwest box 31-42N, 117-102W; regime R (GEFS max CAPE < 250 J/kg and max(AIFS,
AIGEFS) peak 6-h < 0.5 x 6-h FFG); cool season (Oct-May, where the fault was found); Days 1-3; model probability before
any low-instability rule (section 72's p) >= 0.05. Cells outside the population are never changed.

**Target:** official UFVS (the model's training target). v2w is a diagnostic, never the fitting target.

**Candidates** (each fitted by maximum likelihood on official labels of the training systems only):
- **C0** incumbent (no change).
- **C1** logit shift: logit q = logit p + a.
- **C2** slope + intercept: logit q = a + b logit p.
- **C3** tail-only: q = p below 0.25; above it q = 0.25 + b (p - 0.25), b in [0, 1.5] (continuous at 0.25).

**Holdout unit = weather system:** runs of the population's valid dates with gaps of at most one day (as the section 72
flag). No system is split across fitting and evaluation.

**Selection (nested, so choosing among three does not flatter the winner):** outer leave-one-system-out. Within each
outer training set, an inner leave-one-system-out picks the candidate (C0-C3) with the lowest inner Brier on official;
that candidate is refitted on the whole outer training set and predicts the held-out system. The resulting
out-of-sample predictions ("the procedure") are what the verdict judges. Each fixed candidate's own leave-one-system-out
predictions are reported for description only.

**Pass (all required; otherwise the no-change default applies):**
1. Brier (official, population, Days 1-3 pooled): procedure better than C0, with P(better) >= 90% in a bootstrap that
   resamples whole systems (2000 draws).
2. The cells C0 put at 40%+: |mean procedure probability - observed| < |mean C0 probability - observed| (official).
3. Guardrails, primary impact (FFW + reports) and expanded (+FA.W) truth: not worse - fails if P(Brier worse by more
   than 0.002) >= 80% (system bootstrap).
4. No single lead (Day 1, 2, 3) with procedure Brier worse than C0 by more than 0.005 (official).
5. Selection stability: the inner selection picks the same candidate in >= 70% of outer folds; >= 8 systems in the
   population.
**Inconclusive / fail -> no change:** existing probabilities stay; the Southwest low-instability population goes on the
live audit list. An inconclusive result is not permission to pick the least-bad transformation.

**Reported:** Days 1, 2, 3 separately and pooled; CAPE < 50 and 50-250 separately; v2w; reliability bins (5-15, 15-25,
25-40, 40%+); the chosen candidate per fold and its parameters; D2b interaction (governed cells in the population and how
many would sit below the 0.39 ceiling after recalibration) - reported only; if a recalibration passes, D2b's Southwest
footprint is re-evaluated separately, not removed preemptively.

**Section 73 outcome (2026-10-31; scripts/recal73.py, output/recal73.txt). Statistical verdict: PASS on all five
pre-registered criteria.** Population 3,622 cells, 59 valid days, 25 systems (official base rate .132, mean C0 .165).
Nested selection chose C3 (tail-only) in 23/25 folds (C2 in 2); all-data C3 slope b = 0.172, so above 25% the
recalibrated probability is 0.25 + 0.172 (p - 0.25): at most ~0.38, i.e. these cells never reach 40%.
| Criterion | Truth | Result |
|---|---|---|
| (1) Brier, procedure vs C0 | official UFVS | .11671 -> .11302 (5/50/95% -.0077 / -.0035 / +.0019); P(better) 91% -> PASS |
| (2) C0 40%+ cells (273, 17 days) | official UFVS | observed .300; C0 .547 -> procedure .293 -> PASS |
| (3) guardrail | impact (FFW+reports) | .09060 -> .07851; P(worse by > .002) 0% -> PASS |
| (3) guardrail | expanded (+FA.W) | .09857 -> .08799; 0% -> PASS |
| (4) per lead | official UFVS | Day 1 .12345 -> .11869; Day 2 .11909 -> .11586; Day 3 .10794 -> .10487 -> PASS |
| (5) selection stability, systems | - | C3 92%; 25 systems -> PASS |
Reported: CAPE < 50 .14230 -> .13868, 50-250 .10208 -> .09834; v2w .07112 -> .05980; D2b-governed cells in the
population 372, of which above 0.39: 67 before, 5 after.

*Fragility (reported, not pre-registered; it does not change the verdict but bears on the decision):* the tail map only
touches cells C0 put at 25%+, which occur in 9 of the 25 systems; 16 systems are unchanged by construction. Of the 9:
6 better, 3 worse. Two systems (2025-10-09..16, 1,536 cells; 2025-11-13..22, 954 cells) hold 69% of the cells; without
the largest P(better) is 80%, without both 54%. Criterion 5 counted all 25 systems, including the 16 the candidate
cannot change - a weakness of this pre-registration. The evidence is a real, consistent direction (criterion 2: 40%+
cells verified .30 against .55 forecast) resting on few independent affected systems.
**No live change.** Deployment is the forecaster's decision.

**Section 73 decision (forecaster, 2026-10-31):** passed the pre-registered numerical criteria, but **deployment
deferred** because effective-system support is inadequate (9 affected systems, 6 better / 3 worse; two systems hold 69%
of affected cells) and the selection-stability criterion was insufficiently discriminating (16 of its 25 folds held no
cell the transform changes). Not a failure; no live probability changes. The Southwest low-instability population
(section 73 population) stays on the live audit list.

**Section 73 follow-up, frozen now (before any new case is examined):** transform (C3 tail-only map) and the nested,
system-blocked selection procedure unchanged; population, target (official UFVS) and system definition unchanged.
Reconsideration once the sample holds >= 15 **affected systems** (systems with at least one population cell at C0 >= 25%)
- a minimum, not a guarantee of adequacy. Then report: (a) counts and results over affected systems only, with
unaffected systems reported separately; (b) Brier (official) and both impact guardrails (primary, expanded) as section
73's criteria 1 and 3, computed over affected systems; (c) leave-one-affected-system-out sensitivity (Brier delta and
P(better) with each affected system removed, and the largest single-system share of affected cells); (d) selection
stability counted over affected-system folds only (>= 70%). Deployment remains a separate forecaster decision.

## 74-pre. Provenance audit of Model B severity and the impact layer — 2026-10-31 (before section 74 is written)
Forecaster's order: complete this audit and establish which severity / impact predictions are valid out-of-sample
inputs before pre-registering the Moderate doctrine test. Sources: models/modelb_shadow.json, models/
modelb_v04d_r100_lgbm.json, scripts/fit_modelb3.py, scripts/live_modelb.py, scripts/early_detect.py, scripts/
repair_sev.py, scripts/impact_layer.py, sections 27-32, 37, 38, 41.

**Model B severity (live = v0.4d, LightGBM, not v0.2):**
1. *v0 -> v0.4d changes.* Target: v0 NCEI Storm Events significant floods within 40 km (failed) -> v0.1-v0.3 Stage IV
   >= Atlas 14 100-yr within 40 km -> v0.4 within 100 km (radius chosen from WPC HIGH-area rates, before any model
   result). Inputs: v0-v0.2 GEFS 31 + AIGEFS + HRRR -> v0.3+ GEFS 5-member features (p50/p100 24 h and 6 h vs Atlas 14,
   max-member ratios, member mean, 5x5 maxima), missing / a14_missing flags, season sin/cos; v0.4d = reforecast QPF
   quantile-mapped to operational (per lead and season). Method: standardized logistic -> LightGBM (fixed params,
   monotone in QPF features), isotonic calibration on leave-one-year-out predictions. Training: GEFSv12 reforecast
   2002-2019 + operational 2021-2024 (final fit 2002-2024, FINAL_FIT_END = 20241231). Selection among variants:
   operational-years 2021-2024 LOYO Brier.
2. *Impact-label information in predictors:* none. Inputs are GEFS QPF relative to Atlas 14 plus flags and season; the
   target is observed Stage IV vs Atlas 14 (rainfall), not FFW or reports. Storm Events impacts were only a reported
   validation (v0.1). Severity and impact truth are correlated physically (extreme rain causes impacts), not by
   construction.
3. *Out-of-sample reconstruction for 2025-26:* yes. The cached severity (early_detect_preds.npz "sev") is the frozen
   v0.4d model applied through the live design() to each init (row alignment repaired and cell-checked by
   repair_sev.py). Nothing in the model or its calibration was fitted on 2025 or later. Caveat: 2025 was looked at
   during design iterations (v0.1-v0.2 "second/third look"; v0.3+ "fourth look", reported, not used for selection), so
   2025 is temporally out of sample for fitting but not pristine for design choices; Jan-Oct 2026 is clean.
4. *Temporal separation:* fit ends 2024-12-31; the section 74 sample starts 2025-07-02 - a six-month gap, no shared
   systems.
5. *WPC-derived threshold:* tau (per lead) = the smallest calibrated severity whose 2021-2024 cells reach the 100-yr
   rate observed inside WPC's own HIGH areas (D1 .405, D2 .40, D3 .133). It affects only the HIGH gate (whether a >= 40%
   cell may be HIGH), not the severity probability itself (severity() returns the isotonic probability; tau is applied
   separately in gate()). Day 3 HIGH eligibility was switched off 2026-10-22 on the live out-of-sample record - an
   eligibility decision, not a change to severity. Disclosure for section 74: severity is an independent rainfall-
   extremity probability; any severity *threshold* tied to tau carries a WPC-derived calibration choice.
   Scale: severity is a rare-event probability (base rate .0021 at 100 km); on 10/31 the Dakotas cell had .063.

**Impact layer (live, display only):**
- Target = primary impact truth itself (FFW polygon or flash-flood report in the cell, 12Z-12Z) - circular for
  section 74 unless strictly out of sample. Inputs: logit v2.0 first-guess base, log1p 6-h FFG, GEFS CAPE, PWAT, peak
  fraction, cloud-layer speed, Day 1 Stage A / HRRR rate-FFG ratios, Days 2-3 AIFS / AIGEFS peak 6-h / FFG6, region
  indicators (set to the national average = "culture-neutral"). No WPC information.
- The live coefficients (models/impact_layer.json) are fitted on ALL months Jul 2025 - Oct 2026, so the live layer is
  in-sample for the whole section 74 sample. Only refits that exclude the evaluated period are valid. The existing
  leave-one-month-out procedure leaks across month boundaries (a system spanning the 31st/1st sits on both sides);
  section 74 must use system-blocked refits (leave-one-system-out, or month blocks with a buffer).
- Not live as a category rule anywhere (section 41 low-impact cap: not adopted, models/lowimpact_cap.json live false).

**Precedents section 74 must account for:** section 37 (2026-10-14) already tested "MDT needs impact merit" with the
same impact model, threshold set so our MDT impact rate matched WPC's MDT impact rate - no candidate passed (held-back
MDT impact rate .425 -> .515/.559 but weighted CSI .333 -> .316/.283, 40% event POD .458 -> .318/.177). Section 38
(WPC-habit layer, labels = WPC categories) was not adopted and is not live. The early-detection "MDT-merit" variant
(sev >= 0.025) took its cut from a diagnostic on the same data and was labelled optimistic - section 74 must not reuse
that cut.

**Valid out-of-sample inputs for section 74:** v2.0 first guess (cached out-of-sample deployed base, as sections
71-73); Model B severity (frozen v0.4d; 2026 clean, 2025 with the design-look caveat, reported separately); impact layer
only via system-blocked refits within the section 74 evaluation. Thresholds for either signal must be fixed from data
outside the evaluated systems (fit folds) or from a stated external definition, never chosen on the evaluated cells.

**74-pre addendum (2026-10-31): severity base rate re-derived.** The ".0021 at 100 km" in section 30c does not hold for
the target as defined: observed frequency of Stage IV >= Atlas 14 100-yr within 100 km over Atlas-14-covered land
cell-days (3,270 cells, scripts/fit_modelb3.targets_from_raw) is .0028 for 2002-2024 (.0032 for 2021-2024), .0015 in
Oct-May, .0054 in Jun-Sep (regions .0018-.0037). A 2% severity is therefore ~7x the annual rate (~14x cool season, ~4x
warm season), not "10x"; section 74 uses 2% as a stated operational cutoff, with those multiples disclosed.

## 74. Moderate requires impact and/or severity support (Layer 2 doctrine) — written 2026-10-31 (time in the commit), before building

**Question.** Should a Moderate-or-higher category require evidence of impacts or rainfall severity in addition to the
model probability? Forecaster's decision (2026-10-31): fixed, stated thresholds (option b) as the primary test; no
threshold fitted in the evaluation folds; no Brier-maximized cutoffs. Prior expectation, stated now: section 37 found
that requiring impact merit raises the impact rate of Moderate cells but costs substantial event detection; this test
quantifies that trade-off rather than assuming its outcome. Layer 1 probabilities are never changed by the outcome;
adoption is the forecaster's separate decision.

**Base (C0, current doctrine):** the Days 1-3 first guess as deployed since 2026-10-31 - out-of-sample v2.0 deployed
base, D2b (ceiling .39) and the Model B HIGH gate, built exactly as section 71's D2b array.

**Rule form (all candidates):** a C0 cell >= 40% keeps its value only if its support condition holds; otherwise it is
set to 0.39 (top of Slight). Cells that passed the live Model B HIGH gate are exempt (disclosure: that gate uses tau,
a WPC-derived threshold - the HIGH-area 100-yr rate in WPC's 2021-2024 HIGH areas; it affects eligibility only).

**Signals and fixed thresholds:**
- *Impact layer* (P(FFW or flash-flood report in the cell), the section 37 / impact_layer.py model, culture-neutral):
  primary threshold **0.40**. Values must be out of sample: refitted for each test month with every valid day within
  10 days of that month excluded from training (so no system up to 10 days long sits on both sides; the live layer's
  coefficients are never used). The refit is the whole model (logistic regression; no separate calibration step).
- *Model B severity* (frozen v0.4d, P(Stage IV >= Atlas 14 100-yr within 100 km), fit 2002-2024): primary threshold
  **0.02** (a stated cutoff; ~7x the observed annual rate, see addendum).
**Candidates:** C0; **I** impact >= .40; **S** severity >= .02; **E** either; **B** both.
**Sensitivity (fixed now, reported only, never selected):** the same four with impact >= **.33** (the observed impact
rate of current 40%+ cells outside regimes R/F in section 72's reference - "at least as impact-likely as a typical
current Moderate cell") and severity >= **.01**.

**Gate 0 (impact-layer reliability, checked before any candidate is scored):** on C0 cells >= 40%, out-of-sample impact
layer bins .25-.40 and >= .40 (each with >= 200 cells and >= 10 valid days): observed impact rate within +/- 0.10 of the
bin's mean forecast. If Gate 0 fails, I / E / B are reported but not eligible; S proceeds.

**Evaluation populations:** primary = valid Jan-Oct 2026 (severity clean); valid Jul-Dec 2025 reported separately
(severity versions were chosen after looking at 2025). Days 1-3, CONUS.

**Pass (each candidate, primary population, all required):**
1. Impact truth (FFW + reports) fair categorical BSS Days 1-3 better than C0 with P(better) >= 80% (14-day block
   bootstrap).
2. Official UFVS safeguard: fair categorical BSS not worse - fails if P(delta < -0.002) >= 80%.
3. Event detection: 40%-level event POD (events and detection as section 33/71, within 100 km) >= 0.90 x C0 on both
   official UFVS and impact truth.
4. No lead (Day 1, 2, 3) with impact fair BSS worse than C0 by more than 0.002 (point).
Among passing candidates: highest impact fair BSS; within 0.0005 -> the one removing less Moderate area.
**No candidate passes -> current doctrine stays** (no "least-bad" choice).

**Reported for every candidate (both thresholds, both populations):** Moderate cells removed per day and share of C0
Moderate area; impact events retained / missed by the Moderate level; impact rate of remaining Moderate cells;
probability-level Brier (impact, official, v2w, expanded +FA.W); warning-type breakdown of removed cells; by lead,
region (NE, SE, MDWST, PLAINS, WEST), regime (R / F / other, section 72 definitions) and the Florida-like stratum (regime
F in 24.5-31N, 88-79.5W; sample limitations stated); case replays 10/31 Days 1-3.

**Section 74 outcome (2026-10-31; scripts/mdt74.py, output/mdt74.txt). Statistical verdict: no candidate passes ->
current doctrine stays.** Reproduction: C0 = section 71 D2b array, max |diff| 0. C0 Moderate+ rows: 11,671 on 173
days (primary, valid 2026-01-01..10-04), 4,818 on 120 days (2025). HIGH-gate exempt rows: 7. Gate 0 PASS (out-of-sample
impact layer on C0 Moderate+ rows: .25-.40 fc .325 obs .355; >= .40 fc .512 obs .467; primary and 2025 bins also within
0.10), so impact candidates were eligible.

*Statistical (primary thresholds, primary population; C0 impact fair BSS .0923, official .1231, 40% event POD official
312/567, impact 208/357):*
| Candidate | Moderate+ demoted | (1) impact fair BSS delta, P(better) | (2) official delta, P(< -.002) | (3) 40% POD official / impact (x C0) | (4) worst lead | Verdict |
|---|---|---|---|---|---|---|
| I impact >= .40 | 66% | -.0045, 0% | -.0082, 100% | .54 / .63 | D1 -.0072 | FAIL (1-4) |
| S severity >= .02 | 44% | -.0064, 0% | -.0056, 100% | .65 / .67 | D1 -.0101 | FAIL (1-4) |
| E either | 31% | -.0029, 0% | -.0038, 97% | .78 / .80 | D1 -.0050 | FAIL (1-4) |
| B both | 79% | -.0079, 0% | -.0097, 100% | .38 / .47 | D1 -.0120 | FAIL (1-4) |
Sensitivity (impact >= .33, severity >= .01): all fail criterion 1 (impact deltas -.0008 to -.0028; E: -.0008, P(better)
10%, the only one passing 2 and 3, demoting 12%). 2025 (reported): all candidates fail at both threshold sets.

*Empirical:* (a) The impact layer discriminates (primary, I: kept Moderate cells verify impact .481 vs demoted .338),
but the demoted cells still verify impacts about a third of the time and official UFVS about half (.49) - well above
a typical Slight - so setting them to .39 loses resolution on every truth, impact included. (b) Severity alone barely
separates impact outcomes (kept .391 vs demoted .380): 100-yr-rain likelihood is a poor proxy for whether a Moderate
cell produces warnings/reports. (c) C0's Moderate+ impact rate is .386 (primary) / .351 (2025), near WPC's Moderate
impact rate (.41-.49, section 37) - the per-cell difference from WPC's Moderate is smaller than the earlier semantic
reading suggested; the larger difference is area (section 37: our Moderate+ area 3-13x WPC's). (d) Every candidate
cuts 40%-level event detection by 20-60%, as section 37 anticipated. (e) 10/31 replay (live impact layer, fitted
through 2026-10-04, and live severity): CA Day 1 6 Moderate cells -> 0 under every candidate (impact max .15, severity
max .008); AZ Day 1 9 -> I 0, S 9; Day 2 SW 53 -> I 10, S 34; FL Day 2 8 -> I 8, S 0; Dakotas/MN Day 3 7 -> I 0, S 7.
The rules reproduce several of the forecaster's case judgments on 10/31 while losing skill over 173 days of history -
one night's agreement is not evidence for a rule.
No live change.

## 75. Moderate footprint diagnostics, beginning with a grid-resolution control — written 2026-10-31 (time in the commit), before building

**Purpose (forecaster, 2026-10-31):** research sequencing - quantify how much of the Moderate-area discrepancy with
WPC is a measurement artifact before treating it as a forecast-philosophy difference. Measurement only: no verdict
changes anything, no area cap or contraction rule follows from this section. Background to state up front: the "3-13x"
(output/ffw_yardsticks.txt, 2026-10-14) compared the pre-D2b first guess with WPC polygons already rasterized onto
the same 0.5-deg grid by a cell-centre rule; Days 1-3 ratios were 3.4-5.7x, the 13x was Day 4.

**Sample:** valid 2025-07-02 .. 2026-10-04, Days 1-3; ours = C0 (current doctrine, out of sample; section 74's array,
Moderate+ = >= 40%); WPC = 08Z issuance (the existing comparison cycle), MDT and HIGH CATEGORICAL polygons from the
raw IEM archive (data/raw/wpc_ero_*_d15.zip, union per valid day and lead, made valid). Domain for every area: our
land cells (land-mask cell squares); WPC polygons clipped to it. Areas in km^2 on an equal-area projection (EPSG:5070,
CONUS Albers); each 0.5-deg cell has its own area.

**Part 1 - resolution control.** For each (valid day, lead): WPC true Moderate+ area (clipped polygon); WPC rasterized
to our cells by three pre-specified overlap rules - (a) cell centre inside (the existing grids; primary), (b) any
overlap, (c) >= 50% of the cell's area covered - each as summed cell areas; ours = summed C0 Moderate+ cell areas.
Report per lead: mean and median area per day for each; ratios ours / WPC-true and ours / WPC-(a/b/c), pooled
(sum/sum) and median over days when both have Moderate+; the share of WPC Moderate+ outlooks with no cell under (a)
("vanished"); WPC polygons smaller than one cell; the share of our Moderate+ area in patches of 1-2 cells (grid-forced
minimum units). **Decomposition:** ours/WPC-true = (ours/WPC-a) x (WPC-a/WPC-true); the second factor is the
rasterization (resolution) contribution. **Reading, declared now:** if WPC-a/WPC-true lies within 0.8-1.25 (pooled,
each lead), rasterization is not a material contributor and the residual ratio is the footprint difference to study;
otherwise the factor is reported as the resolution share and Part 2 is read with it.

**Part 2 - footprint diagnostics** (ours and WPC-(a); (b)/(c) as sensitivity; truths: primary impact (FFW + reports)
and official UFVS, as section 74):
1. Moderate+ area per day (mean, median, 90th pct) and days with any Moderate+.
2. Contiguous regions (8-neighbour) per Moderate+ day; region size distribution (cells, km^2).
3. Area per verified event: Moderate+ area divided by the number of 40%-level events detected by Moderate+ (events
   and detection as section 74: practically-perfect components >= 0.40, >= 3 cells, any Moderate+ cell within 100 km).
4. Observed-impact fraction: share of Moderate+ area (km^2-weighted) whose cell verified (impact; official).
5. Overlap with verified footprints (practically-perfect >= 0.40 areas): share of Moderate+ area inside them and share
   of them covered by Moderate+.
6. Progressive contraction of ours: (i) probability-ranked - keep C0 >= t for t = .40, .45, .50, .55, .60, .70;
   (ii) geometric - erode Moderate+ patches by one and two cell rings (remove cells with any non-Moderate+ 8-neighbour).
   At each step: area per day, events detected (impact, official), impact fraction of the remaining area; and the
   step at which our area first falls to or below WPC-(a)'s, with both detection rates there.
**Part 3 - interpretation, declared now.** Peripheral vs meaningful: the impact rate of the cells removed by the first
erosion ring (the periphery) is compared with (i) WPC-(a) Moderate+ impact rate and (ii) our own 15-40% (Slight)
impact rate, both from this sample. Ring rate >= (i): "the excess includes meaningful risk WPC does not delineate at
Moderate"; ring rate <= (ii): "the excess is mainly low-confidence periphery"; between: "mixed". Reported per lead and
region (NE, SE, MDWST, PLAINS, WEST). Official UFVS reported alongside. Limitations stated in the outcome: WPC areas
reflect forecaster judgment and drawing conventions, not only risk; 08Z cycle only; Days 4-5 not covered (C0 sample is
Days 1-3).

**Section 75 outcome (2026-10-31; scripts/foot75.py, output/foot75.txt). Measurement only; nothing changes.**
Reproductions: C0 = section 71 D2b array (max |diff| 0); WPC rule (a) = the existing grids on all 1,093 (valid, lead)
pairs. Cells 2,014-2,807 km^2 (median 2,387).

*Part 1 - resolution control:*
| Lead | days | WPC Moderate+ days / ours | WPC true km^2/day | (a) centre | (b) any | (c) >= 50% | ours | rasterization factor (a) / (b) / (c) | ours / WPC-true pooled | median ratio on days both have Moderate+ |
|---|---|---|---|---|---|---|---|---|---|---|
| Day 1 | 373 | 61 / 285 | 12,903 | 13,001 | 18,842 | 12,835 | 63,335 | 1.01 / 1.46 / 0.99 | 4.91 | 2.12 (n=61) |
| Day 2 | 361 | 24 / 209 | 7,642 | 7,650 | 10,584 | 7,587 | 29,319 | 1.00 / 1.39 / 0.99 | 3.84 | 1.52 (n=24) |
| Day 3 | 359 | 11 / 148 | 3,734 | 3,742 | 5,107 | 3,735 | 15,969 | 1.00 / 1.37 / 1.00 | 4.28 | 1.03 (n=10) |
Reading (declared): rasterization is **not a material contributor** at any lead (rule a factor 1.00-1.01); no WPC
Moderate vanished under (a); 4.5-6.4% of our Moderate area is in 1-2 cell patches. The pooled 3.8-4.9x is therefore a
real footprint difference - and it is mostly **frequency, not size**: we issue Moderate+ on 4.7x (Day 1), 8.7x (Day 2)
and 13x (Day 3) as many days as WPC; on days both have one, ours is 2.1x / 1.5x / 1.0x WPC's area (median).

*Part 2 - footprint (impact truth; official in output):*
| Lead | 40% impact events detected ours / WPC (of n) | km^2 per detected event ours / WPC | verified fraction of Moderate area ours / WPC | at WPC's area (first probability step): ours detects / impact fraction |
|---|---|---|---|---|
| Day 1 | 126 / 45 (164) | 187k / 108k | .374 / .474 | C0 >= .60: 72 vs WPC 45; .524 vs .474 |
| Day 2 | 82 / 20 (162) | 129k / 138k | .373 / .411 | C0 >= .70: 23 vs 20; .667 vs .411 |
| Day 3 | 61 / 9 (162) | 94k / 149k | .432 / .487 | no step reaches WPC's area (C0 >= .70: 4,392 vs 3,742 km^2; 34 vs 9) |
Official UFVS: ours detects 217/288 (D1), 138/284 (D2), 86/279 (D3) vs WPC 44 / 21 / 10; verified fractions .52 / .51 /
.59 vs .54 / .49 / .59. Our regions: 2.8 / 2.0 / 1.7 per Moderate day, median 6-8k km^2 (WPC 1.1 per day, median
39-70k km^2). Geometric contraction: one erosion ring removes 64-87% of our Moderate area.

*Part 3 - periphery (first erosion ring), impact rate, area-weighted:* CONUS ring .353 / .356 / .404 (Days 1-3) vs our
interior .470 / .464 / .622, WPC-(a) Moderate+ .474 / .411 / .487 and our Slight .156 / .163 / .163 -> **"mixed"** at
every lead (official ring rates .50 / .49 / .56). Regions: "mixed" everywhere except Day 2 MDWST (ring .323 vs WPC .268)
and Day 2 WEST (.385 vs .372), "excess includes meaningful risk". The periphery verifies impacts at about 2.2-2.5x our
Slight rate but below WPC's Moderate.

*Empirical summary:* (a) the gap is real, not a grid artifact; (b) it is mainly how often we issue Moderate (many
smaller, more scattered regions on many more days), less how large a shared-day Moderate is; (c) our Moderate detects
2.8-6.8x as many impact events as WPC's, at a lower verified fraction at Days 1-2 and similar area per detected event;
(d) at WPC-equal area, our probability ranking detects more events than WPC's Moderate with an equal or higher impact
fraction (Days 1-2) - the model's ordering is not the problem; (e) the periphery is genuinely intermediate risk.
Caveats: WPC areas reflect forecaster judgment and drawing conventions, not only risk; 08Z only; Days 1-3 only; 40%
event counts on a 16-month sample. No rule follows from this section (forecaster's instruction).

## 76. Ensemble threshold-exceedance inputs for the v2.0 stack (Layer 1) — written 2026-10-31 (time in the commit), before building

**Why:** the 10/31 Day 3 Dakotas diagnosis (EXPERIMENTS.md 2026-10-31): the deployed stack raised a 25% base to 59%
mostly through the deterministic AIFS 24-h total while 0/31 AIGEFS members reached the local 6-h FFG. Test whether the
share of ensemble members reaching the target's own thresholds adds information beyond the existing QPF and QPF/FFG
predictors. A predictor test, not a gate; the doctrine question from section 75 (issuance frequency vs WPC practice) is
separate and untouched. Forecaster's decisions (2026-10-31): cell approximation (option a), no re-download, feature
frozen before any result.

**Features (frozen; per init, lead Days 1-3, 0.5-deg cell):** AIGEFS members (data/ai/aigefs_<init>00.npz, already on
the 0.5-deg grid), 6-h accumulations in the four synoptic windows of the 12Z-12Z valid day (forecast hours
12+24(d-1)+{6,12,18,24}). Per member: peak 6-h = max of the four windows (fixed windows: a 6-h burst straddling two
windows is split - a stated underestimate); 24-h = their sum.
- **f_ffg** = share of valid members with peak 6-h >= the cell's 6-h FFG (the FFG field the deployed ratio predictors
  use, `{d}_ffg6` in the v2.0 inputs: issued before the run, not valid-time FFG).
- **f_ari6 / f_ari24** = share with peak 6-h / 24-h >= the cell's 5-yr ARI (6-h / 24-h). **Correction to the
  forecaster's wording, stated here:** the official target counts Stage IV > **5-yr** ARI (ero/ufvs.py), so the
  companion uses 5-yr, from the empirical Stage IV ARI already used by the deployed model
  (data/processed/stage4/ari5_empirical_forward_fit20240531.npz, fit through 2024-05-31, before the sample); Atlas 14
  100-yr (Model B severity's event) would test a different, rarer event. Cell threshold = 25th percentile of the
  Stage IV (HRAP) points inside the cell (the target counts any point exceeding nearby, so a low quantile within the
  cell is the closer match than the mean).
- Transform: logit((count + 0.5) / (valid members + 1)). Missing AIGEFS or threshold -> 0.5/1 smoothing at count 0
  with the existing missing indicators (aigefs_missing, miss_ffg) carrying the information; no new indicator.
**Spatial limitation (stated):** the 0.5-deg cell (~50 km across, square) is a grid-cell approximation to the target's
~40-km neighbourhood, not an equivalent; the same cell is used for every fraction; no native-resolution data are mixed
in.

**Models (each refitted exactly as the live Days 1-3 v2.0 HFA + urban stack, scripts/hfa.fit(urban=True): official
masked UFVS labels, lr_fit(1.0), capped map, fit period inits <= 2026-06-30, held-back Jul-Oct 2026 predicted by the
fit-period model):** **C0** = the live design; **FA** (primary candidate) = + f_ffg, f_ari6, f_ari24; **F** (ablation,
reported only) = + f_ffg. One primary candidate, so no selection step.
**Reproduction check first:** the C0 refit with the original leave-one-month-out folds must reproduce
data/processed/hfa_u_oof.npz (max |diff| < 1e-6) or stop.
**Evaluation folds (system-safe):** fit-period months held out with every valid day within 10 days of the test month
excluded from training (as section 74); the capped map fitted on those out-of-sample fit-period predictions; held-back
months predicted by the fit-period model (a 10-day buffer before 2026-07-01 is dropped from that model's training).
C0 and FA use identical folds. No feature or threshold is chosen on held-out data.

**Pass (all; Days 1-3 pooled unless stated; 14-day block bootstrap, 2000 draws):**
1. Official UFVS: fair categorical BSS better than C0 with P(better) >= 90%, and probability Brier lower.
2. Overconfidence: among rows with C0 >= 40% and f_ffg count 0 (no member reaches FFG - the Dakotas-type rows),
   |mean forecast - observed official| smaller for FA than for C0.
3. Skill preserved where members genuinely reach FFG: rows with f_ffg >= 0.2 - Brier (official) not worse (fails if
   P(worse by > 0.001) >= 80%); 40%-level event POD (official; events as section 74) >= 0.98 x C0.
4. Guardrails: impact truth (FFW + reports) and v2w fair BSS not worse (fails if P(delta < -0.001) >= 80%); no lead with
   official fair BSS worse than C0 by more than 0.002; held-back months alone not worse on official fair BSS (point).
**Reported:** F ablation; per lead; regime R 40%+ reliability (section 72), Southwest and north-central boxes;
coefficients of the new columns; 10/31 Dakotas cell replay (45.5N 96.0W, live inputs). A pass makes FA a candidate
for deployment by the forecaster's separate decision; a fail or partial pass changes nothing.

**Section 76 outcome (2026-10-31; scripts/ens76.py, output/ens76.txt). Statistical verdict: FA FAIL -> nothing
changes.** Reproduction: C0 with the original folds = hfa_u_oof exactly (max |diff| 0). Features built for 4,077,192
Days 1-3 rows (4,028,654 with AIGEFS members).
| Criterion (truth) | FA (primary) | F (ablation, reported) |
|---|---|---|
| (1) official fair BSS delta, P(better); Brier | +.0008, 95%; .018418 -> .018402 -> PASS | +.0001, 74% -> fail |
| (2) C0 >= 40% & 0 members reach FFG (17,418 rows, 301 days; observed .513): |gap| | .001 -> .001 -> FAIL | .001 -> .003 -> fail |
| (3) rows with f_ffg >= 0.2 (n = 19!): Brier; 40% event POD official | .132 -> .152, P(worse > .001) 100%; 474 vs 469 of 853 -> FAIL | .132 -> .123; 473 -> pass |
| (4) impact / v2w fair BSS; leads; held-back | -.0007 (26%) / -.0004 (5%); D1-3 +.0008/+.0014/+.0003; held-back -.0000 -> FAIL (point) | pass |
Coefficients (fit period, f_ffg / f_ari6 / f_ari24): D1 -.23/+.21/+.10, D2 -.12/+.16/+.10, D3 -.03/+.23/-.07.
Reported, regime R & C0 >= 40%: CONUS observed .584, C0 .533 -> FA .541; interior SW observed .366, C0 .508 -> FA .538
(the section 73 overconfidence remains and FA worsens it); north-central observed .549, C0 .524 -> FA .512.

*Validity finding (it governs the reading):* the frozen features are nearly constant. On the 0.5-deg grid an AIGEFS
member's 6-h rain reaches the cell's 6-h FFG on 1,240 of 4,028,495 rows (0.03%); the 5-yr ARI shares are likewise at
their floor (mean .0162 vs the 0.5/32 = .0156 floor). Ensemble members at cell scale are too smooth to reach point-
scale thresholds, so the test had almost no variation to work with: the result does not refute the underlying idea
(ensemble support relative to local thresholds), it shows this cell-scale exceedance definition cannot carry it.
Criterion 2 also shows that "C0 >= 40% with no member reaching FFG" is the normal state of a 40%+ cell and verifies at
.513 against .512 forecast - not a marker of overconfidence.
**Correction to the 10/31 Dakotas diagnosis (EXPERIMENTS.md):** "0/31 AIGEFS members reach the local 6-h FFG" was
presented as evidence against the 59%; it is true of 99.97% of cell-days, including those that verify, so it carries no
information about that case. The stack-attribution findings (amplification by the AIFS 24-h total term, the
counterfactuals, limited calibration support) stand.
Any scale-aware variant (e.g. shares reaching a fraction of FFG, or member maxima over a neighbourhood) would be a new
feature chosen after seeing this result and needs its own pre-registration; none is proposed here.

## 77. Threshold-relative AIFS 24-h QPF in the v2.0 stack (Layer 1) — written 2026-10-31 (time in the commit), before building

**Why:** the deployed Days 1-3 stack's largest single term on the 10/31 Dakotas cell was the absolute AIFS 24-h total
(l_aifs_tot = log1p(inches), coef +2.60 at Day 3); counterfactuals 1.56" -> 59%, 1.08" -> 39%. Forecaster's direction
(2026-10-31): test whether the stack does better seeing that amount relative to the local threshold the target counts,
instead of as an independently additive absolute amount. The counterfactuals show leverage, not that the absolute
representation is defective - that is the hypothesis tested. The ensemble-exceedance idea stays open, not rejected
(section 76); live stack, Southwest disposition and doctrine unchanged.

**Matched durations.** 24-h AIFS is never divided by 6-h FFG. AIFS Single is archived 6-hourly (no 1-h/3-h fields); the
short-duration matched form, peak 6-h AIFS / 6-h FFG (r_aifs_pk6), is already a stack input and stays unchanged. So the
one primary candidate is the 24-h form:
- **R24 (primary):** replace l_aifs_tot with **log1p(AIFS 24-h / cell 5-yr 24-h ARI)** - the official target's ARI
  pathway (Stage IV > 5-yr ARI). Cell ARI = the section 76 definition (empirical Stage IV 5-yr ARI fit through
  2024-05-31; 25th percentile of the Stage IV points in the cell); the 4 of 3,467 land cells without one take the
  nearest cell's value. Missing AIFS: as now (0 + miss_aifs). Every other input, the architecture, labels (official
  masked UFVS), lr_fit(1.0) and the capped map are unchanged.
- **DROP (diagnostic, reported only):** l_aifs_tot removed with no replacement - separates "relative form helps" from
  "the absolute term simply hurts".
**Disclosure:** the Dakotas cell's ratio (1.56" / 2.60" = 0.60) was seen before this was written; the populations below
use the target's own threshold (ratio 1), not a cutoff chosen around that value.

**Reproduction and folds:** C0 refit with the original folds must reproduce hfa_u_oof (max |diff| < 1e-6) or stop; then
C0, R24 and DROP on identical system-safe folds (section 76: +/- 10-day buffers, capped map on out-of-sample
fit-period predictions, held-back model trained without the last 10 fit-period days).

**Populations (Days 1-3; ratio = AIFS 24-h / cell 5-yr 24-h ARI):** **D** (Dakotas-style) = C0 >= 40%, AIFS 24-h >= 1.0 in,
ratio < 1; **H** (rain reaches the target threshold) = ratio >= 1; **SW** = section 73 population cells with C0 >= 40%.

**Pass for R24 (all; Days 1-3 pooled unless stated; 14-day block bootstrap, 2000 draws):**
1. Official UFVS fair categorical BSS better than C0 with P(better) >= 90%, and probability Brier lower.
2. D: |mean forecast - observed official| not larger than C0's; reported with the direction of the change.
3. H: Brier (official) not worse (fails if P(worse by > 0.001) >= 80%) and 40%-level event POD (official, events as
   section 74) >= 0.98 x C0.
4. SW: |mean forecast - observed official| not larger than C0's.
5. Guardrails: impact and v2w fair BSS (fail if P(delta < -0.001) >= 80%); no lead with official fair BSS worse than C0
   by more than 0.002; held-back Jul-Oct 2026 official fair BSS not worse by more than 0.001 (a tolerance stated now;
   section 76's zero-tolerance point rule is not changed retroactively).
**Mechanism report (required, not a criterion):** the changed term's contribution (coef x value, logits) in D and H for
C0 vs R24 at each lead, and the 10/31 Dakotas cell (45.5N 96.0W, live inputs) replayed through a fit-period R24 Day 3
model - so an aggregate gain cannot hide an unchanged amplification. Also reported: per lead, DROP, coefficients,
populations' sizes and days. A pass makes R24 a deployment candidate for the forecaster's separate decision.

**Section 77 outcome (2026-10-31; scripts/aifs77.py, output/aifs77.txt). Statistical verdict: R24 FAIL (criteria 2 and
4) -> nothing changes.** Reproduction exact (max |diff| 0). Ratio (AIFS 24-h / cell 5-yr 24-h ARI) percentiles 50/90/99/
99.9: .003 / .10 / .34 / .71.
| Criterion (truth official unless named) | R24 (primary) | DROP (diagnostic) |
|---|---|---|
| (1) fair BSS delta, P(better); Brier | +.0013 (5-95% +.0002/+.0024), 98%; .018418 -> .018407 -> PASS | -.0018, 1% -> fail |
| (2) D: C0 >= 40%, AIFS >= 1 in, ratio < 1 (8,401 rows, 221 days; observed .565) | C0 .553 -> .547; |gap| .012 -> .018 -> FAIL | .538; .027 -> fail |
| (3) H: ratio >= 1 (1,147 rows, 45 days) | Brier .2385 -> .2155, P(worse > .001) 14%; 40% POD 460 vs 469 of 853 (.981) -> PASS | .2416, 86%; 448 -> fail |
| (4) SW, section 73 population at C0 >= 40% (396 rows, 18 days; observed .273) | C0 .514 -> .608; |gap| .242 -> .335 -> FAIL | .517; .244 -> fail |
| (5) impact / v2w; leads; held-back | -.0011 (55%) / -.0006 (26%); D1 +.0025, D2 +.0014, D3 -.0004; held-back +.0011 -> PASS | fail |
Coefficients on the 24-h term (absolute -> ratio): D1 +1.53 -> +2.10, D2 +1.86 -> +1.74, D3 +2.22 -> +2.89.

*Mechanism (required report):* in D the 24-h term's mean contribution roughly halves (D1 +1.35 -> +0.73, D2 +1.66 ->
+0.62, D3 +2.05 -> +1.08 logits) but the forecasts barely move (D1 .565 -> .566, D2 .527 -> .528, D3 .567 -> .539):
the refitted stack carries the same information through its other rain terms. 10/31 Dakotas cell (live inputs,
fit-period models): C0 .591 -> R24 .598 (term +2.09 -> +1.36 logits). The 59% is not an artifact of representing the
AIFS total in absolute form. In H, C0 is underconfident (D1 .387 vs observed .590, D2 .355 vs .562, D3 .361 vs .519)
and R24 moves toward observed (.486 / .454 / .475) - the source of R24's aggregate gain.

*Empirical reading:* (a) the Dakotas-style configuration as a class (40%+ with an inch-plus AIFS below the 5-yr ARI) is
calibrated historically (.553 forecast vs .565 observed): what remains specific to 10/31 is the north-central
limited calibration support (section 72), not a demonstrated class-wide overconfidence; (b) the absolute 24-h AIFS
total carries real information (DROP loses everywhere); (c) a ratio to the local 5-yr ARI raises low-ARI (arid)
regions, where the interior Southwest is already overconfident (.514 -> .608 vs .273 observed); (d) C0 under-forecasts
where AIFS reaches the 5-yr ARI. Any variant motivated by (c)/(d) (e.g. the ratio outside the arid West) would be
chosen after seeing these results and needs its own pre-registration; none is proposed here.

## 78. Precipitation-regime impact yield of high model probabilities (diagnostic) — written 2026-10-31 (time in the commit), before building

**Question (forecaster, 2026-10-31):** among cells where the model is at 40%+ and the official rainfall-exceedance target
verifies, are there identifiable precipitation regimes in which that target corresponds much less often to observed
flash-flood impacts? This is a diagnostic of the gap between a good rainfall-event model and a useful ERO first guess.
Its output is an environmental classification plus historical impact yield with sample support - not a probability,
calibration correction or category rule. **Prohibited, declared now:** changing regime thresholds after viewing
verification; reading a low yield as evidence that the Layer 1 probability is statistically wrong; any CAPE penalty or
category cap from this diagnostic; promoting it into a category rule on a favourable retrospective result alone (any
display or rule needs its own decision / pre-registered test). Insufficient support is a valid outcome, not a reason to
broaden the population afterwards.

**Sample:** section 74's C0 (current doctrine, out-of-sample first guess, Days 1-3), valid 2025-07-02 .. 2026-10-04;
rows with C0 >= 0.40 ("high probability").

**Definitions (frozen):**
- *Instability:* GEFS day-max CAPE (cape_max, as the D2b gate). Low = CAPE < 250 J/kg.
- *Rain concentration:* AIFS Single peak 6-h / AIFS 24-h total for the 12Z-12Z day (the stack's own AIFS inputs:
  aifs_pk6 and aifs_tot, fixed synoptic 6-h windows). Defined only when AIFS 24-h >= 0.5 in (12.7 mm); otherwise
  "undefined" (no class; reported as its own count). Missing AIFS -> undefined. **Long-duration = share < 0.4**, which
  forces rain into at least three of the four windows (two windows can hold at most 80%). Stated limitations: fixed
  windows can split a burst; a 12Z-12Z share cannot see rain that continues across the day boundary.
- *Terrain:* fixed mask from ETOPO1 hypsometry (data/processed/terrain_hyps.npz): cell 95th - 5th percentile
  elevation >= 500 m (943 of 3,467 land cells), computed before any outcome.
- *Season:* cool = valid months Oct-May; warm = Jun-Sep.
- *Regions:* CSU-MLP groups NE, SE, MDWST, PLAINS, WEST (scripts/fit_v12r.group_of). Frozen ground / snowmelt is not
  measured; month and region are imperfect proxies only (stated limitation).
- **Primary population P:** C0 >= 0.40 AND CAPE < 250 AND long-duration (share < 0.4, AIFS >= 0.5 in) AND not terrain
  AND cool season. **Complement Q:** C0 >= 0.40, cool season, defined concentration, not in P.
  *Disclosure:* the motivating 10/31 Dakotas cell has an AIFS share of ~0.50 (0.78 in of 1.56 in, from numbers already
  in hand) and is therefore outside P under this definition; the definition was kept rather than moved to include it.

**Primary outcome - impact yield** = P(impact truth | official UFVS verified), cell level; impact truth = FFW polygon or
flash-flood report (section 74). Every yield is reported with numerator and denominator, valid days and systems.
- *Primary contrast:* yield(P) - yield(Q), region-standardized with fixed weights = each region's share of CONUS land
  cells (geography, not outcomes); plus each region's own yields (primary supporting analysis).
- *Uncertainty:* clustered bootstrap (2000 draws) over systems, a system = a (region, run of consecutive valid dates with
  gaps <= 1 day) among the rows in the contrast; no cell-level binomial intervals.
- *Reading, declared now:* **INSUFFICIENT** if P has < 100 official-verified cells or < 8 systems; else **SYSTEMATIC
  LOW-YIELD REGIME** if the standardized difference <= -0.15, its 95th percentile < 0, and P's yield is lower than Q's
  in at least 3 regions that each have >= 20 verified P cells and >= 3 P systems; **NO SYSTEMATIC DIFFERENCE** if the
  5-95% interval includes 0 and |difference| < 0.10; otherwise **INCONCLUSIVE**.
**Secondary (data permitting):** yields with warnings only (FFW) and reports only, separately; P(impact | official not
verified); official verified rate in P and Q.
**Descriptive:** all CAPE (< 250 / 250-1000 / > 1000) x concentration (< 0.4 / >= 0.4) x terrain x season bins:
cells, verified, yield, days, systems.
**Exploratory (labelled as such):** yield by observed 30-day wetness (WET), forecast antecedent rain, 6-h FFG level,
AIGEFS spread, GEFS member agreement, and run-to-run change of the first guess (same valid day, previous init) -
tertiles fixed on the Q+P predictor distribution (not on outcomes).

**Section 78 outcome (2026-10-31; scripts/yield78.py, output/yield78.txt). Verdict: INCONCLUSIVE - and the observed
direction is the opposite of the hypothesis.** Reproduction exact. High-probability rows (C0 >= 40%) 16,489; cool 5,721
(161 with undefined concentration). P 355 cells on 41 days / 32 systems; Q 5,205 cells on 110 days / 87 systems.
| | official verified | impact yield (impact / verified) | FFW / verified | report / verified | impact / not verified |
|---|---|---|---|---|---|
| P (low CAPE, long-duration, flat, cool) | 185 / 355 (.52), 21 systems | **119 / 185 = .643** | 53 / 185 = .286 | 88 / 185 = .476 | 18 / 170 = .106 |
| Q (complement) | 3,082 / 5,205 (.59), 74 systems | **1,580 / 3,082 = .513** | 932 / 3,082 = .302 | 982 / 3,082 = .319 | 150 / 2,123 = .071 |
Regions (P vs Q yield; P systems): NE 5/6 vs 17/51 (3); SE 18/40 = .450 vs .492 (4, qualifying); MDWST 8/12 vs .634 (2);
PLAINS 10/16 vs .569 (1); WEST 78/111 = .703 vs .483 (11, qualifying). Standardized (fixed land weights) P .655 vs Q
.517, difference **+.138** (5/95% +.047 / +.266); 2 qualifying regions, P lower in 1. Not "systematic low-yield" (the
difference is positive), not "no difference" (interval excludes 0, |difference| >= .10) -> INCONCLUSIVE.

*Reading:* in the cool season, high-probability low-instability long-duration rain over flat ground did not verify
impacts less often than other high-probability rain - if anything more often, driven by the West (78 of 119 impact
hits). Outside the West the P sample is small (SE 40, PLAINS 16, MDWST 12, NE 6 verified cells; 1-4 systems each), so
the Plains/upper-Midwest stratiform setting behind the 10/31 Dakotas case remains essentially unsampled (PLAINS: 1
system). The hypothesis is not supported for the population as defined; it is untested for the Dakotas-type setting.
*Descriptive (not tested; any use needs a new pre-registration):* the lowest-yield large bin is **warm-season** CAPE <
250, long-duration, flat (65/205 = .317, 37 systems) against .53-.70 for the other large warm bins; cool terrain
long-duration .402 (194/482, 23 systems). *Exploratory:* yield falls with GEFS member agreement (.60 / .54 / .44 by
tertile) and with run-to-run change (.57 / .50 / .46); wetness and FFG tertiles show little; the a_gefs_prev tertiles
are degenerate (many zeros tie at the lower cut, leaving the "low" tertile empty) - an implementation artifact, not a
result.
No display, rule or calibration change follows (section 78 prohibitions).

## 79. Decomposition of the official UFVS target into its five layers (measurement) — written 2026-10-31 (time in the commit), before building

**Question (forecaster, 2026-10-31):** is the model's training target responsible for the disconnect between its
probabilities and ERO judgment? The official label is a union: Stage IV > FFG, Stage IV > 5-yr ARI, flash-flood LSRs,
regular-flood LSRs and USGS flood observations, each within 40 km, the two Stage IV layers frozen-masked. The formal
ERO definition is FFG exceedance; WPC research uses Stage IV > FFG as default verification with UFVS as an expanded
alternative (forecaster's check of the 2021 and 2025 Weather and Forecasting papers; the current operational graphic
methodology is to be confirmed separately). **No model change and no retraining:** the aim is to learn what the
existing model learned before deciding what it should learn.

**Data.** Each layer rasterized separately exactly as the official grids (ero/ufvs._rasterize_day with one layer;
40-km rule), the frozen mask of scripts/frozen_mask.py applied to the two Stage IV layers (MRMS frozen share > 0.5),
reports kept everywhere. **Reproduction gate:** the union of the five rebuilt layers must equal
data/processed/ufvs_v2_masked.npz on every sample day, and the rebuilt FFG layer must equal ufvs_ffg_masked.npz; else
stop. **ARI-layer availability:** the ST4gARI file is absent (WPC 404) on days when the other four layers exist - 169
of 855 archived days, concentrated in Oct-Apr. Whether absence means "no exceedance" or a gap cannot be told from the
archive; the official labels have always treated it as zero. Rule: ARI-specific results (ARI target, compositions
involving ARI) use **ARI-available days only** (primary); the "absent = zero" reading is reported as sensitivity; the
official union is scored as trained (all days) and also on ARI-available days.

**Forecast scored:** the Layer 1 out-of-sample first-guess probability before any low-instability rule (sections
72-78's "model before rule"), Days 1-3, valid 2025-07-02 .. 2026-10-04. The same probabilities against every target.

**Outputs (all by lead and pooled; by region NE, SE, MDWST, PLAINS, WEST - the West reported in full, not as a
footnote; cool / warm season):**
1. *Five indicators and their combinations.* Prevalence of each layer; every non-empty mutually exclusive combination
   of the five (counts, share of official-verified cells), and a compact view FFG / ARI / any report (7 combinations).
   Computed for all official-verified cells and for those where the model was >= 40%.
2. *Per-target scoring of the same probabilities* against: FFG, ARI, flash-flood LSR, regular-flood LSR, USGS, the
   official union, and FFG-or-report (union without ARI). For each: prevalence, mean forecast, Brier, BSS against that
   target's sample climatology (14-day block bootstrap 5-95%), ROC AUC, reliability in bins 5-15 / 15-25 / 25-40 /
   40-55 / 55+% (cells, mean forecast, observed), valid days.
3. *External impact - FFW only.* Primary external outcome: P(FFW polygon in the cell | combination), for each compact
   combination (with numerator/denominator, days, systems as section 78). Flash-flood LSR, regular-flood LSR and USGS
   reported individually as **target components**, never described as independent verification.
4. *WPC mismatch (section 75).* For our Moderate+ cells (C0 >= 40%) on (valid, lead) pairs where WPC's 08Z had no
   Moderate+ vs pairs where it did: compact combination shares and FFW rate of the verified cells.
5. *Cases:* the 10/31 run's Days 1-3 (valid 10/31, 11/01, 11/02) - California, Arizona / Southwest, Florida,
   Dakotas / Minnesota - decomposed layer by layer once UFVS is final (run then; reported as pending until).
**Uncertainty and dependence:** block bootstrap over 14-day blocks of valid dates for scores; system clusters
(section 78 definition) for conditional rates; numerators and denominators throughout.
**Declared comparisons (descriptive, no thresholds):** (i) share of model-40%+ official-verified cells verified by ARI
alone (no FFG, no report); (ii) BSS and reliability against FFG alone vs the union; (iii) FFW rate of ARI-only vs
FFG-involved verification - each overall and by region, West separate. The architectural decision on what Layer 1
should predict is the forecaster's and follows the results; nothing changes from this section.

**Section 79 outcome (2026-10-31; scripts/layers79.py, output/layers79.txt). Measurement only.** Reproduction gate
passed: the five rebuilt layers recombine to ufvs_v2_masked and the FFG layer to ufvs_ffg_masked on all 457 sample
days. ARI layer present on 376 of 457 sample days (absent days all Oct-May). 4,077,192 rows, 92,277 official-verified.

*Data-integrity finding:* the archived USGS layer is **byte-identical to the flash-flood LSR layer on all 664 days
compared** - either WPC serves the same content under both layer URLs or our archived USGS files duplicate the flash
LSRs (not resolvable without fetching from WPC; flagged to the forecaster). The union is unaffected (identical layers),
but the USGS column carries no independent information: "USGS" below = flash-flood LSR.

*1. Composition of official-verified cells (ARI-available days):*
| | FFG only | ARI only | report only | FFG+ARI | FFG+report | ARI+report | all three | FFW rate: ARI-only vs FFG-involved |
|---|---|---|---|---|---|---|---|---|
| All cells (91,361) | .265 | .281 | .062 | .320 | .021 | .010 | .040 | .152 vs .43 (FFG only .281, FFG+ARI .429, all three .655) |
| Model >= 40% (8,831) | .253 | **.133** | .051 | .389 | .039 | .027 | .108 | .215 vs .528 |
| Model >= 40%, WEST (2,819) | .079 | **.247** | .075 | .342 | .013 | .074 | .170 | .167 vs .293 |
Model-40%+ ARI-only share by region: NE .122, SE .049, MDWST .052, PLAINS .098, WEST .247. All verified cells, WEST:
ARI involved in .845, ARI only .509, FFG .432.

*2. The same probabilities scored against each target (pooled Days 1-3; reliability fc/obs):*
| Target | prevalence | BSS (5-95%) | AUC | 40-55% bin | 55%+ bin |
|---|---|---|---|---|---|
| Official union (as trained) | .0226 | +.166 (+.150/+.185) | .934 | .45/.46 | .65/.64 |
| **FFG** (formal ERO definition) | .0147 | +.122 (+.103/+.140) | **.944** | **.45/.36** | **.65/.51** |
| ARI (ARI days) | .0162 | +.077 (+.052/+.103) | .924 | .45/.29 | .65/.45 |
| FFG or report (no ARI) | .0163 | +.141 | .940 | .45/.39 | .65/.57 |
| Flash-flood LSR / regular-flood LSR | .0005 / .0026 | -6.9 / -1.0 (scale mismatch) | .874 / .937 | .45/.01, .45/.07 | .65/.03, .65/.15 |
By region against FFG (40-55% bin): PLAINS .45/.38, MDWST .45/.38; WEST cool .47/.27 (55%+ .67/.50), WEST warm
.45/.30 (55%+ .61/.35). ARI-days sensitivity (absent = zero) changes the composition shares by < .01.

*4. WPC mismatch (our Moderate+ cells, ARI-available days):* verified cells on (valid, lead) pairs where WPC had no
Moderate+ vs pairs where it did - ARI-only share .148 vs .104; FFW | verified by region NE .77 vs .75, SE .52 vs .66,
MDWST .59 vs .66, PLAINS .42 vs .55, WEST .17 vs .45. FFG is involved in .77 / .83 of them.

*Reading (descriptive):* (a) the model discriminates the formal FFG event best of all targets (AUC .944 vs .934 for
the union it was trained on), but its probability scale is the union's: against FFG alone its 40-55% cells verify .36
and its 55%+ cells .51 - FFG-calibrated, roughly our ~.50 corresponds to 40% FFG; (b) ARI-only verification is about
half as likely to come with an FFW (.15-.22 vs .43-.53), but at 40%+ it is a minority outside the West (5-12% of
verified cells); the high-probability cells that concern us are mostly FFG-verified; (c) the West is different in
kind: there the model is effectively an ARI model (ARI involved in 85% of verified cells, ARI only 51%), and against
FFG alone its high bins verify .27-.35; (d) WPC's no-Moderate days are not mainly ARI days - they verify through FFG
about as often, but with fewer warnings, most of all in the West and Plains. Section 5 (10/31-11/02 cases) pending
final UFVS. The architectural decision on what Layer 1 should predict is the forecaster's; nothing changes here.

**Section 79 addendum - data questions resolved (2026-10-31):**
- *USGS layer:* one GeoJSON fetched from WPC with the forecaster's OK (ALL_USGS_2026030512_to_2026030612_vday1_vhr12,
  204 bytes): byte-identical to both our archived USGS and flash-LSR files for that day. Our archive is faithful; WPC's
  published day-by-day "USGS" GeoJSON carries the flash-LSR content (a WPC-side publishing matter), so the published
  UFVS layers contribute no separate gauge information.
- *Missing ARI layer:* report layers use placeholder files on empty days (468 of 855 flash-LSR files are placeholder
  only); no ARI file ever is (0 of 686; 63 carry <= 3 points), consistent with WPC writing no ARI file when nothing
  exceeds. Independent check with our Stage IV > empirical 5-yr ARI pixel count (rank correlation with WPC's ARI points
  on present days .843): absent days median 4 pixels (68 of 169 zero) vs 405 on present days; 28 absent days have >= 50
  pixels (e.g. 2024-09-10 2,157) - likely genuine gaps. In the model sample: 81 absent days, 14 with >= 50 pixels;
  proxy ARI cells not already official-positive <= 227 cell-days vs 31,400 positive land cell-days (0.7%, an upper
  bound before the frozen mask). The training labels carry a small, cool-season-concentrated false-negative error.

## 80. Target-specific calibration of the existing Layer 1 score (FFG and ARI probabilities) — written 2026-10-31 (time in the commit), before building

**Why (forecaster's decision after section 79, Option C path):** the existing score ranks FFG exceedance best (AUC
.944) but on the union's probability scale. Test whether target-specific calibration of the same score yields a
probability that means P(FFG exceedance within 25 mi) - the formal ERO definition - and, separately, P(Stage IV > 5-yr
ARI), before considering retraining. Investigation only; the union probability stays live; any display or category
use is a separate decision.

**Score:** s = the Layer 1 out-of-sample first-guess probability before any low-instability rule (sections 72-79), Days
1-3, valid 2025-07-02 .. 2026-10-04. **Truths:** FFG = ufvs_ffg_masked (Stage IV > FFG, frozen-masked); ARI = the
section 79 rebuilt ARI layer, **fitted and scored on ARI-available days only**.

**Calibration (frozen):** isotonic regression of the truth on s (monotone, so the ranking is preserved up to ties), per
lead, fitted with system-safe folds - each valid month predicted by a map fitted on all other months with a +/- 10-day
buffer excluded (section 74). **A (primary):** one CONUS map per lead. **B (diagnostic, reported only):** per lead x
region (NE, SE, MDWST, PLAINS, WEST) - reported to show whether a single map is adequate, not as a candidate, because
regional maps reintroduce boundaries.

**Adequacy criteria for A (each truth separately; pooled Days 1-3 unless stated):**
1. Brier against that truth better than s itself, P(better) >= 90% (14-day block bootstrap).
2. Reliability: |mean forecast - observed| <= 0.05 in every bin >= 15% (15-25 / 25-40 / 40-55 / 55%+) with >= 200 cells.
3. Ranking preserved: AUC within 0.002 of s's AUC against that truth.
4. Regional adequacy (FFG only): per region, the 40%+ bin's |forecast - observed| <= 0.10 - if any region fails, the
   single map is not adequate there and B's numbers show by how much (the West is expected to be the test case).
**Reported:** the s value at which calibrated FFG = 0.40 and 0.70 per lead (and per region from B); Moderate+ area per
day and 40%-level event detection (FFG truth, section 74 events) for calibrated-FFG >= 0.40 vs s >= 0.40 vs WPC 08Z
Moderate+ (section 75 rasterization); FFG-verification rate of WPC Moderate+ cells vs ours; FFW rate of calibrated-FFG
40%+ cells; the 10/31 Days 1-3 audit cases (California, Arizona, Florida, Dakotas/Minnesota) as calibrated FFG and ARI
probabilities from maps fitted on the full sample (out-of-sample for those dates). A pass makes target-specific
calibration a candidate for display (the forecaster's decision); a fail sends the question to retraining options.

**Section 80 outcome (2026-10-31; scripts/calib80.py, output/calib80.txt).** 4,077,192 rows, 403 days; prevalence FFG
.0147, ARI (ARI days) .0162.
*FFG probability, one CONUS map per lead: ADEQUATE (all four criteria).* (1) Brier vs FFG .01269 -> .01245, P(better)
100%; (2) reliability (calibrated fc/obs) 15-25% .194/.195, 25-40% .300/.298, 40-55% .458/.452, 55%+ .626/.610; (3) AUC
.9436 -> .9431; (4) regional 40%+ (fc/obs): NE .493/.463, SE .516/.419 (gap +.097, at the edge), MDWST .470/.514, PLAINS
.502/.583, WEST .520/.451 - all within .10. Score s at which calibrated FFG reaches 0.40: Day 1 .507, Day 2 .528, Day 3
.521 (0.70 is never reached: the calibrated FFG probability tops out below 0.70). Regional maps (diagnostic) would put
that point at NE .41, MDWST .43, PLAINS .46, WEST .60, SE .67.
*ARI probability, one CONUS map per lead: NOT ADEQUATE* - fails reliability in the 55%+ bin (.633 vs .573; criteria 1
and 3 pass). Score at calibrated ARI 0.40: Day 1-2 .603, Day 3 .732.
*Moderate level against FFG truth (Days 1-3 pooled, same (valid, lead) pairs as WPC):*
| | area/day km^2 | FFG-verified fraction | FFW rate | 40% FFG events detected (of 419) |
|---|---|---|---|---|
| score >= 0.40 (current union scale) | 37,264 | .414 | .309 | 241 |
| **calibrated FFG >= 0.40** | **15,636** | **.493** | **.360** | **189** |
| WPC 08Z Moderate+ | 8,212 | .434 | .426 | 52 |
*10/31 audit cases (maps fitted on the full sample):* California D1 max .50 -> calibrated FFG .39 (Moderate cells 6 -> 0);
Arizona D1 .57 -> .43 (10 -> 5); Southwest D2 .77 -> .68 (97 -> 77); Florida D2 .67 -> .56 (8 -> 5); Florida D3 .28 -> .23;
Dakotas/MN D3 .59 -> .48 (14 -> 6).
*Reading:* the existing score supports a probability that means P(FFG exceedance within 25 mi) through a single
monotone map per lead, with ranking intact - no retraining needed for that. On the formal definition our Moderate area
falls by 58% (to ~1.9x WPC's), its FFG-verified fraction rises above WPC's (.49 vs .43) and it still detects 3.6x as
many 40%-level FFG events (189 vs 52); the cost against the union-scale Moderate is 22% of those events. It does not
resolve the forecaster's 10/31 judgments by itself: California drops below Moderate, Arizona, Florida and the Dakotas
shrink but remain Moderate. ARI needs more than one map (the top bin). Nothing changes live; display or category use
of the FFG probability is the forecaster's decision.

## 81. FFG-calibrated probability on the map and the shadow FFG-scale first guess — written 2026-10-31 (time in the commit)

**Forecaster's decision (2026-10-31, after section 80):** (a) display the FFG-calibrated probability now, display only;
(b) run an FFG-scale first guess as a shadow; (c) categories from the FFG probability only after a separate
pre-registered deployment test. The live first guess and its categories are unchanged.
**Frozen maps:** scripts/ffg_cal80.json (sha256 918c2b2013a3...), one isotonic map per lead fitted on the full section 80
sample (score = Layer 1 before any low-instability rule; truth ufvs_ffg_masked). Replays the section 80 case values
(10/31 Arizona D1 .43, Southwest D2 .68, Dakotas D3 .48).
**Display (scripts/map_export.py, map page):** "Chance of rain > FFG within 25 mi (calibrated, display only)" and the
shadow, labelled distinctly from the union-scale first guess (readout rows renamed "First guess (UFVS scale)" and
"Model before rule (UFVS scale)"). Neither is called a probability of flash flooding.
**Shadow FFG-scale first guess (scripts/ffg80.py, nightly step, archived as day{1,2,3}_ffg80.npz):** FFG probability of
the pre-rule score; D2b-governed cells held at 0.39 (top of Slight, the doctrine acting on the category as now); cells
that passed the live HIGH gate keep their value; Days 1-3 only.
**Evaluation plan (the deployment test will be pre-registered separately before it is run):** judged on live days
only, once >= 60 final-UFVS days have accumulated (or at 2027-03-01, whichever is later), against FFG truth (primary),
the union, impact (FFW + reports) and the warning breakdown; Moderate area and 40%-level detection vs the live first
guess and WPC; and the forecaster's assessment on audit cases. The 10/31-11/02 cases are the first prospective checks.

**Section 81 addendum (2026-10-31, forecaster's approval; written before any shadow day has final UFVS):** fixes how
the eventual deployment test is read. Nothing in the model, the frozen maps, category thresholds or the shadow changes.
(1) **Categorical comparisons are primary:** at each category level (5 / 15 / 40%), area per day, events detected,
verified fraction and misses (union and warning truth as well as FFG), shadow vs live first guess vs WPC. (2) **Brier
scores are descriptive diagnostics, not decision criteria:** the live first guess is on the union scale, so scoring it
against FFG truth mostly measures that mismatch and favours the shadow by construction. (3) **Governed / ungoverned
split:** every result is also reported separately for cells the D2b low-instability rule governs and cells it does
not. The governance mask is the rule's own condition as the live run computed it (`capped` in day{d}_modelb20.npz:
pre-rule score >= 0.15, CAPE < 50, low rates, not Pacific, not HIGH-exempt), never inferred from a shadow value of
0.39; naturally low cells are not counted as governed. This separates the recalibration from the weaker bite the rule
has on the FFG scale. (4) **Regional results reported explicitly**, with the WEST and SE called out: under the single
national map the score needed for 40% sits at .52-.53 (Days 2-3), but regional maps would put it at .60 (WEST) and
.67 (SE), and the SE 40%+ bin was at the edge (.516 vs .419). This regional watch is diagnostic only: it does not permit
fitting regional calibration maps after seeing the results; any regional map would need its own pre-registration.
(5) Unchanged: live days only, >= 60 final-UFVS days or 2027-03-01 (whichever is later), the truths listed above,
and the audit-case assessment.

## 82. The CAPE boundary of the D2b low-instability rule (descriptive) — written 2026-10-31 (time in the commit), before building

**Question (forecaster's framing, 2026-10-31):** among low-rate cells the rule could govern, do cells just above the
50 J/kg CAPE boundary verify more like governed low-CAPE cells or like other ungoverned cells? Motivated by the 11/02
SD/MN case (AUDIT_CASES.md: the surviving Moderate escapes D2b only on CAPE 51-68). This tests the rule's boundary, not
whether D2b improves skill (section 71 settled that); written before the 11/02 verification is final, and the case and
this test stay independent evidence. **No live change follows from any result:** a favourable result justifies a
separately pre-registered amendment test, nothing more.
**Population (primary):** section 80 sample (valid 2025-07-02 .. 2026-10-04), Days 1-3, regions NE / SE / MDWST /
PLAINS (WEST reported separately, descriptive), pre-rule Layer 1 score >= 0.15 (the rule's eligibility threshold), the
rule's low-rate condition (Day 1 HRRR peak 1-h < 12.7 mm; Days 2-3 max(AIFS, AIGEFS) peak 6-h < 25.4 mm), CAPE known,
not HIGH-exempt (doctrine_gate.gates definitions). Reproduction gate: the 0-50 band must equal doctrine_gate.gates'
conv mask on these rows exactly, or the test stops. Population sizes were counted before writing (no outcomes):
0-50 J/kg 1,859 cells, 50-100 2,049, 100-200 3,696, >= 200 73,292.
**Probability and outcomes:** one probability throughout, the pre-rule Layer 1 score (never the post-rule value);
absolute O/E is not interpreted (the score is on the union scale), only ratios between bands. O/E = sum(y) / sum(p)
per band. Two primary truths, scored separately: FFG (Stage IV > FFG within 25 mi, ufvs_layers79 layer 0) and
flash-flood impact (FFW or flash-flood / flood report, impact_gate.impact_labels).
**Bands:** G = 0-50 (governed), E = 50-100 (edge), U = 100-200 (nearest ungoverned); >= 200 reported. Ratios
rG = O/E(E) / O/E(G), rU = O/E(E) / O/E(U), and the boundary contrast O/E(G) / O/E(U). Uncertainty: 90% interval from
2,000 resamples of 7-day valid-date blocks (synoptic-system scale; seed 82), all bands resampled jointly; 14-day blocks
as a sensitivity. "Systems" reported per band = runs of consecutive valid days with band cells (gap >= 2 days splits).
**Minimum support (per truth):** G and E each >= 30 valid days, >= 15 systems and >= 20 observed events; otherwise
that truth is INSUFFICIENT.
**Classification per truth:** resembles governed = rG interval contains 1 and rU interval entirely < 1; resembles
ungoverned = rU contains 1 and rG entirely > 1; intermediate = rG entirely > 1 and rU entirely < 1; unresolved = both
contain 1; anything else = other (described). Separately reported: whether the boundary discriminates at all (G/U
interval entirely < 1).
**Verdict:** INVESTIGATE THE BOUNDARY = at least one truth resembles governed and neither resembles ungoverned;
RETAIN THE BOUNDARY = at least one resembles ungoverned and neither resembles governed; GRADUAL = at least one
intermediate and neither of the above; INCONCLUSIVE = any truth insufficient, both unresolved, the truths conflict,
or a regional conflict (the same classification run on PLAINS+MDWST and on NE+SE, each with the support rule: one
resembles governed and the other resembles ungoverned on the same truth). Inconclusive retains the existing rule.
**Descriptive (no decision):** O/E with intervals by 25 J/kg bins 0-200 and >= 200, both truths; whether O/E steps at
50 or changes gradually; the same for score >= 0.40 cells; WEST separately; Day 1 vs Days 2-3; cells / valid days /
systems / events per band. Prohibited: choosing a new cutoff from these bins; regional thresholds; re-evaluating D2b
skill.

**Section 82 outcome (2026-10-31, output/edge82.txt): GRADUAL - no simple revised cutoff supported; the existing rule
stands.** Reproduction gate passed (0-50 band = doctrine_gate.gates conv mask exactly). Non-West, score >= 0.15, 7-day
blocks; O/E of the pre-rule score (ratios only): FFG truth G .530 / E .715 / U .900, rG 1.35 [1.00, 1.83], rU .79
[.65, .97] -> intermediate; flash-flood impact truth G .173 / E .393 / U .663, rG 2.27 [1.31, 3.74], rU .59 [.42, .76]
-> intermediate. The boundary discriminates on both truths (G/U .59 [.43, .80]; .26 [.17, .39]). Support met (G 95
valid days / 52 systems, E 124 / 68; events >= 71). 14-day blocks: impact intermediate, FFG resembles ungoverned (rU
interval upper 1.02). Regional, no conflict: PLAINS+MDWST resembles governed on both truths (wide intervals: rG FFG
[.81, 2.15], impact [.91, 4.13]); NE+SE FFG unresolved, impact intermediate.
Descriptive: impact O/E by 25 J/kg bin 0-200 = .16 / .18 / .32 / .47 / .55 / .66 / .68 / .76, >= 200 .73; FFG .48 /
.58 / .65 / .79 / .89 / .95 / .86 / .90, >= 200 .84. No step at 50: relative to the ungoverned plateau, the pre-rule
score overforecasts low-rate cells progressively from ~0 up to ~125-175 J/kg (strongest on impact truth); cells at
50-100 sit about halfway. Score >= 0.40: same shape, too few cells / days for any reading (7-11 days per bin). WEST
(east of 117W): impact the same shape (.14 / .18 / .46 / .48 / .48 / .71 / .85 / .92); FFG noisy. Day 1 noisy (HRRR
rate condition; 16-35 days per bin). The 11/02 SD/MN eastern cells (CAPE 51-68) sit in the 50-75 bin (impact .32 vs
plateau .73; FFG .65 vs .84). Population 2,046 / 3,685 edge / near cells vs 2,049 / 3,696 counted before writing (the
section 79 date set and the rate-known condition; G identical). One divide-by-zero warning from a resample with no
expected events in a band (excluded from the interval, as the code specifies).
Reading (statistical, no decision): the CAPE dependence is real but continuous; a single cutoff at 50 is neither
clearly too low nor clearly right, and moving it is not supported. The pattern is a conditional-calibration property of
the pre-rule score among low-rate cells (it overforecasts more the lower the CAPE), not evidence for another category
gate. Not directly comparable with section 78 (yield among high-probability long-duration cells, West-driven, a
different population and statistic).

## 83. Does CAPE add calibration information beyond the Layer 1 score in low-rate cells? (feasibility) — written 2026-10-31 (time in the commit), before building

**Question (forecaster, 2026-10-31, after section 82):** section 82's O/E gradient could come from different score
distributions across CAPE bands. Does CAPE carry information about the outcome after conditioning on the pre-rule
score? Feasibility only: no correction is fitted for use, nothing live changes; a positive result motivates a
separately pre-registered calibration experiment (EXPERIMENTS.md candidate), with D2b held fixed.
**Population:** section 82's eligible rows without the CAPE restriction: section 80 sample, Days 1-3, NE / SE / MDWST /
PLAINS, pre-rule score >= 0.15, the D2b low-rate condition, CAPE known, not HIGH-exempt (all CAPE values, including
the >= 200 plateau). WEST east of 117W: same analysis, descriptive.
**Models (per truth: FFG within 25 mi; flash-flood impact = FFW or reports), out of sample:** M0 = logistic
recalibration of the score alone (logit(score) + lead indicators); M1 = M0 + a natural cubic spline in log(1 + CAPE)
(fixed knots at 25, 50, 100, 200 J/kg). Reference: the unadjusted score. Folds: leave one calendar month out with a
±10-day embargo (system-safe, as in sections 72-80).
**Incremental information established for a truth if all hold:** (1) out-of-sample Brier M1 < M0 with P(M1 better)
>= 0.95 from 2,000 resamples of 7-day valid-date blocks (seed 83); (2) reliability where the question lives: |O/E - 1|
of M1 smaller than M0's in both CAPE 0-50 and 50-100 bands; (3) consistency: M1 Brier <= M0 (point) in each of
Days 2-3, warm season (May-Sep), cool season (Oct-Apr), PLAINS+MDWST, NE+SE (Day 1 reported, not required: HRRR rate
condition, small).
**Verdict:** INCREMENTAL ON BOTH / ON IMPACT ONLY / ON FFG ONLY / NOT INCREMENTAL (section 82's gradient is explained
by the score distribution; then the CAPE-conditional calibration candidate is closed) / INCONSISTENT (criterion 1 met,
2 or 3 not).
**Descriptive:** O/E of the unadjusted score by CAPE band within score strata (.15-.25, .25-.40, >= .40) - the direct
"controlled for score" view; the fitted CAPE effect (M1 log-odds shift vs CAPE, with fold spread); log loss alongside
Brier. Prohibited: choosing knots, bands or cutoffs after seeing results; any live use of the fitted models.

**Section 83 outcome (2026-10-31, output/capecal83.txt): NOT INCREMENTAL by the pre-registered rule - but the verdict's
stated meaning ("the gradient is explained by the score distribution") is contradicted by the descriptive view; design
weakness recorded, candidate not closed on that reading.** Population check passed; non-West 80,881 rows (CAPE < 100:
3,905), 330 valid days. FFG: Brier M0 .15275 -> M1 .15271, P(M1 better) 71% (criterion 1 fails); reliability at CAPE
0-50 / 50-100 O/E M0 .64 / .86 -> M1 .93 / .92 (passes); consistency fails narrowly (NE+SE +.00005). Impact: Brier
.13578 -> .13554, P 86% (fails); reliability M0 .25 / .56 -> M1 .94 / .75 (passes); consistency fails narrowly (warm
+.000008). Fitted CAPE effect (log-odds vs CAPE 1000, median over folds): FFG 25 J/kg -0.42, 50 -0.19, 75 -0.08, 100
-0.02; impact 25 -1.53, 50 -0.76, 75 -0.36, 100 -0.16, 150 -0.04 (stable across folds).
**Controlled for score (descriptive; mean score matched within strata to +-.005):** impact O/E at score .15-.25 by CAPE
0-50 / 50-100 / 100-200 / >= 200 = .21 / .37 / .62 / .72; .25-.40: .12 / .51 / .79 / .74; >= .40: .09 / .28 / .57 / .75.
FFG: .62 / .76 / .89 / .81; .33 / .65 / .97 / .87; .40 / .68 / .78 / .85. The CAPE gradient persists at equal score: CAPE
carries outcome information beyond the score, much more for flash-flood impact than for FFG exceedance.
**Design weakness (stated, not used to change the verdict):** criterion 1 scored Brier over the whole population, 95%
of it on the >= 100 J/kg plateau where M1 cannot differ from M0, so a large, localized effect (< 5% of rows) could not
reach P >= 0.95; criteria 2 and the strata show the effect. A follow-up would have to score where the effect lives
(CAPE < 100 or < 200), which is motivated by this result and therefore needs out-of-sample replication on data after
2026-10-04 before it counts.
WEST east of 117W (descriptive): impact passes all three (Brier .14328 -> .14056, P 98%; O/E .22 / .66 -> .81 / 1.01;
consistent); FFG does not (non-monotone, M1 worse).
Reading: probability (FFG) and threat (impact) separate here - low CAPE among low-rate cells moves FFG exceedance
modestly (log-odds -0.2 at 50 J/kg) but flash-flood impact strongly (-0.8 at 50, -1.5 at 25). For the 11/02 SD/MN
eastern cells (51-68 J/kg) that is roughly .48 -> ~.44-.46 on the FFG scale, while their impact expectation is about
halved: the case's problem is mostly a threat question, not an FFG-calibration one.

## 84. Prospective replication of the section 83 CAPE-conditional impact relationship — written 2026-10-31 (time in the commit), before any post-2026-10-04 outcome is read

**Question (forecaster, 2026-10-31):** does section 83's relationship - at equal Layer 1 score, low-CAPE low-rate cells
have much lower flash-flood impact rates - hold on forecasts after 2026-10-04, with the fitted relationship frozen?
A successful replication supports a distinct conditional impact estimate for low-rate cells as a separate output
(Layer 1 union probability / FFG-calibrated probability / conditional impact estimate); it is not a category gate
(section 74), does not change Layer 1, and any display or use needs its own decision. Nothing live changes.
**Frozen candidate (scripts/rep84_frozen.json, sha256 a1baa03da5d7..., scripts/rep84.py freeze):** section 83's M0
(logit score + lead) and M1 (+ natural cubic spline in log(1 + CAPE), knots 25 / 50 / 100 / 200 J/kg), refit once on the
full section 83 non-West sample, per truth; never refit on replication data. Impact is primary; the frozen FFG pair is
a specificity check (a much smaller effect is expected).
**Population:** section 83's, unchanged: NE / SE / MDWST / PLAINS, Days 1-3, the D2b low-rate condition, pre-rule
score >= 0.15, CAPE known, not HIGH-exempt; CAPE continuous. **Affected cells** (primary skill population) = CAPE < 150
J/kg, fixed from section 83's fitted curve (impact effect >= 0.04 log-odds below 150; above it M1 and M0 barely differ,
which is why the whole-population Brier failed in section 83). Score = the archived live pre-rule score (precap; runs
before 2026-10-30 recomputed as map_export does, checked against the archived first guess). Valid dates from
2026-10-05.
**Primary criteria (impact truth, affected cells):** (1) Brier M1 < M0 with P(M1 better) >= 0.95 from 2,000 resamples
of 7-day valid-date blocks (seed 84); (2) calibration: |O/E(M1) - 1| < |O/E(M0) - 1| and O/E(M1) within [0.75, 1.33];
(3) model-free direction: O/E of the unadjusted score in CAPE 0-50 and in 50-100 each below that in CAPE >= 200.
**Guardrail (not the skill test):** over all eligible cells (all CAPE), Brier M1 - M0 <= +0.0002.
**Minimum support (counted without outcomes):** affected cells on >= 60 valid days, >= 30 systems (runs of consecutive
valid days, gap >= 2 splits), >= 40 impact events. Projection from section 83 (affected: 170 days, 69 systems, 536
impact events in 16 months; 1-7 systems a month, fewest Nov-Feb): support expected around May-July 2027. Support is
first counted 2027-04-01 and then at each month end; the evaluation runs once, at the first month end support is met;
not met by 2027-12-31 -> INCONCLUSIVE. Not relaxed after any count.
**Verdict:** REPLICATED = (1), (2), (3) and the guardrail; PARTIAL = (2) and (3) without (1) (guardrail held);
NOT REPLICATED = otherwise; INCONCLUSIVE = support not met.
**Reported (descriptive):** O/E by CAPE band x score strata (.15-.25 / .25-.40 / >= .40); Brier and O/E by lead and by
region pair; FFG specificity (frozen FFG pair, same criteria, reported only); the M0 shift diagnostic (live score vs
section 83's out-of-sample score: M0 O/E on replication data); split before / after 2027-06-01 (the dormant Jun-Sep
ECMWF ENS switch changes the live score version then); the 11/02 SD/MN case is one system in the sample.
**Prerequisites:** the impact truth (FFW, UFVS reports) and the section 79 layer cache built through the evaluation
date with the same builders; per-run eligibility inputs (pre-rule score, GEFS CAPE max, peak rates, HIGH exemption)
kept for every run from 2026-10-05 - local inputs exist for most runs to date, but the cloud keeps only rolling state,
so an archive-only nightly step is proposed (forecaster's OK pending; it does not change any forecast).

**Section 84 amendment (2026-10-31, forecaster's review; before any replication outcome is read).**
(a) **Stopping rule - fixed date replaces first crossing:** the first-month-end-with-support rule let the impact-event
count (part of the primary outcome) choose the evaluation date, a form of outcome-dependent stopping that the block
bootstrap does not correct. Replaced by one fixed analysis: valid dates 2026-10-05 .. 2027-07-31, evaluated once
after the truths are final (target 2027-08-31); the three support requirements are checked at that date only; unmet ->
INCONCLUSIVE, no extension, no interim support counts. Projection for that window: roughly 30-40 systems and ~80 valid
days with affected cells, impact events well above 40.
(b) **Score configurations reported separately:** before and after 2027-06-01 (dormant Jun-Sep ECMWF ENS switch), each
with its own cells / days / systems / events and all primary measures; a pooled result never stands alone.
REPLICATED additionally requires that no configuration with >= 10 systems has M1 Brier worse than M0 (point) in
affected cells; otherwise at most PARTIAL.
(c) **Archive in place (forecaster's OK 2026-10-31):** scripts/elig84.py, nightly step after the FFG step (--recent:
the last 3 days), writes output/live/<init>/day{1,2,3}_elig84.npz: full-precision pre-rule score, GEFS CAPE max, the
peak-rate fields (AIFS / AIGEFS ratios, FFG6, HRRR peak 1-h on Day 1), severity, the HIGH exemption, the Pacific
exclusion, every component mask and the composite eligible / governed / affected masks, with provenance (init, lead,
valid period, code commit, model, tau, thresholds, grid checksum, SHA-256 of the score file and both input files).
Append-only (never rewrites an archive file); failures append to day{d}_elig84_MISSING.txt (missing is never read as
"not eligible"); a failure only adds to FAILED_STEPS and cannot affect the forecast. Each file records whether the
reconstructed governed mask equals the run's own capped mask: true for all 30 lead-runs archived so far.
(d) **Coverage of 2026-10-05 .. 10-30 (known before outcomes):** runs 10-07 .. 10-13 have no Days 1-3 v2.0 files;
the pre-rule score is not archived before 10-30 and the verified recomputation (map_export; must reproduce the
archived first guess exactly) fails for most runs 10-14 .. 10-24 (code / model changes since), so those lead-runs are
recorded MISSING and excluded as missing. Archived: 10-16 D3, 10-17 D2-3, 10-18 D1-3, 10-19 D1-2, 10-24 D3, and every
lead-run from 10-25 on. The backfilled files are on the laptop (the cloud keeps the nightly ones; the laptop mirror
never overwrites local files).

## 85. Meteorological character of our Moderate footprint vs WPC Moderate (descriptive) — written 2026-10-31 (time in the commit), before building

**Question (forecaster, 2026-10-31):** about 98% of our Moderate cells are set by probability magnitude alone (D2b
removes 317 of 16,806 pre-rule Moderate cells, Days 1-3, section 80 sample). Do our extra Moderates (where WPC is
below Moderate) differ in rainfall character from WPC's Moderates, and do they verify differently? Two phases, both
fixed here: Phase A reads no outcomes; Phase B's outcomes and comparisons are fixed now, before Phase A results.
Descriptive throughout: no threshold selection, no gate, no live change; any doctrine idea would need its own test.
**Sample:** section 80 sample (valid 2025-07-02 .. 2026-10-04), Days 1-3, all CONUS land cells, only (valid, lead)
pairs that have a WPC outlook in data/processed/wpc_ero_d15.npz (pairs without one are dropped from every group and
counted). Our first guess = the deployed out-of-sample score with the D2b ceiling (0.39 on doctrine_gate.gates conv
cells; must reproduce data/processed/early_detect_preds_s71_D2b.npz exactly, or stop). WPC category from the same
archive (3 = Moderate, 4 = High).
**Groups (per cell, same valid date and lead):** OURS-ONLY = ours >= 0.40, WPC < Moderate; SHARED = ours >= 0.40 and
WPC >= Moderate; WPC-ONLY = WPC >= Moderate, ours < 0.40; OUR-SLIGHT (reference) = ours 0.15-0.40.
**Typology (18 types, existing thresholds, never tuned):** rate - LOW = the D2b low-rate condition (Day 1 HRRR peak
1-h < 12.7 mm; Days 2-3 max(AIFS, AIGEFS) peak 6-h < 25.4 mm), HIGH = forecast peak reaches FFG (Day 1 HRRR peak 1-h /
1-h FFG >= 1; Days 2-3 max(AIFS, AIGEFS) peak 6-h / 6-h FFG >= 1), MODERATE otherwise; instability - GEFS day-max
CAPE < 150 / 150-500 / >= 500 J/kg; severity support - Model B P(Stage IV >= 100-yr ARI within 100 km) < 2% / >= 2%
(a forecast of exceptional rainfall, not observed severity). Missing inputs -> an "unknown" class, counted.
**Phase A (character only):** per group: cells, area (0.5-deg cell area by latitude) in total and per (valid, lead)
pair, distinct valid days and systems (runs of consecutive valid days, gap >= 2 splits); share of cells and of area in
each of the 18 types and each single dimension; concentration (GEFS peak 6-h share of the 24-h total, peak_frac)
median and quartiles; region (NE / SE / MDWST / PLAINS / WEST) and season (warm May-Sep / cool Oct-Apr) shares; share
of OURS-ONLY area within D2b reach (low-rate and CAPE < 50 before the ceiling is impossible at >= 0.40, so reported:
low-rate with CAPE 50-150). Read: is OURS-ONLY disproportionately LOW-rate, CAPE < 150, or severity < 2% relative to
SHARED and WPC-ONLY?
**Phase B (outcomes, fixed now; run after Phase A is recorded):** truths kept separate - FFG (ufvs_layers79 layer 0),
ARI (layer 1, ARI-available days only), flash-flood impact (FFW or reports), FFW alone. Per group, and per type with
>= 200 cells and >= 10 systems in the group: numerator, denominator, rate, 90% interval from 2,000 resamples of 7-day
valid-date blocks (seed 85). Pre-set comparison: OURS-ONLY vs WPC MODERATE (SHARED + WPC-ONLY) impact yield, ratio and
difference with interval, plus a direct-standardization split of the gap - OURS-ONLY yield reweighted to WPC
Moderate's type mix (types with support in both; the rest pooled as "other") gives composition (OURS-ONLY minus its
standardized yield) and within-type (standardized minus WPC) parts. Reading, fixed now: (A) weaker character =
OURS-ONLY impact yield ratio <= 0.75 with the interval excluding parity and composition >= half of the gap; (B)
frequency / extent = ratio >= 0.85 with the interval including parity; MIXED otherwise (type-level and regional
differences reported). FFG / ARI / FFW reported the same way, not used for the reading.
**Prohibited:** choosing or moving boundaries, building a gate or score from the types, using Phase B to redefine the
groups.

**Section 85 Phase A outcome (2026-10-31, output/moder85_A.txt; no outcomes read).** Reproduction exact (max |diff| 0).
1,093 of 1,176 (valid, lead) pairs have a WPC outlook (83 dropped). Area per pair: OURS-ONLY 31,818 km^2 (14,376
cells, 292 valid days, 59 systems), SHARED 4,788 (2,056 / 55 / 30), WPC-ONLY 3,425 (1,482 / 47 / 29); by lead OURS-ONLY
54,430 / 25,509 / 14,669 (Days 1 / 2 / 3). Shares of area, OURS-ONLY / SHARED / WPC-ONLY:
rate LOW 41 / 30 / 68%, HIGH 18 / 23 / 2%; CAPE < 150: 22 / 21 / 38%, >= 500: 61 / 58 / 41%; **severity support >= 2%:
54 / 82 / 83%**; concentration median .49 / .46 / .45; cool season 31 / 16 / 9%; WEST 27 / 22 / 46%, NE+MDWST 32 / 19 / 18%.
Largest OURS-ONLY types without severity support: LOW / >= 500 / < 2% 11.8%, MODERATE / >= 500 / < 2% 11.9%,
HIGH / >= 500 / < 2% 5.7%, LOW / < 150 / < 2% 5.5% (the 11/02 SD/MN type; 0.5-0.7% of WPC Moderate area). Low-rate
with CAPE 50-150 (reach of a D2b boundary change): 6.3% of OURS-ONLY area.
Reading (character only): our extra Moderate is NOT disproportionately low-rate or low-CAPE relative to WPC's Moderate
(WPC-ONLY is more so, West- and cool-AR-weighted). The clear difference is severity support: ~46% of OURS-ONLY area has
Model B < 2% vs ~17% of WPC Moderate, and it is more cool-season, more NE / Midwest, and concentrated on Day 1. A D2b
boundary change could reach at most ~6% of the excess. Severity support is a forecast of exceptional rainfall, and a
>= 2% severity requirement already failed as a gate (section 74); whether the difference matters is Phase B's question.

**Section 85 Phase B outcome (2026-10-31, output/moder85_B.txt): READING MIXED.** All 156,586 group cells have truth
dates. Impact yield (FFW or reports), events / cells: OURS-ONLY 5,055 / 14,376 = .352 [.321, .377]; SHARED 1,123 /
2,056 = .546 [.495, .643]; WPC-ONLY 478 / 1,482 = .323 [.266, .395]; WPC MODERATE 1,601 / 3,538 = .453 [.403, .550];
OUR-SLIGHT .155. FFG: .396 / .547 / .277 / .434 (Slight .174). ARI (ARI days): .336 / .408 / .238 / .336. FFW: .286 /
.507 / .312 / .426. Pre-set comparison: ratio OURS-ONLY / WPC MODERATE .78 [.64, .86], difference -.101 [-.194,
-.056]; not (A) - ratio above .75 and composition explains none of the gap (standardized OURS-ONLY yield .346;
composition +.006, within-type -.106, share -0.06); not (B) - the interval excludes parity.
Types with support in both (all severity >= 2%): HIGH / >= 500 .371 vs WPC Moderate .662; MODERATE / >= 500 .324 vs
.466; MODERATE / 150-500 .283 vs .509; LOW / >= 500 .379 vs .375; MODERATE / < 150 .314 vs .305. Regional (OURS-ONLY vs
WPC Moderate): NE .57 / .81, SE .32 / .51, PLAINS .29 / .47, MDWST .36 / .39, WEST .36 / .40.
Descriptive, not pre-set: within OURS-ONLY, severity support < 2% vs >= 2% impact .358 vs .346, FFW .286 vs .287,
FFG .366 vs .421, ARI .285 vs .378 - severity support tracks rainfall extremes, not impacts (consistent with section 74).
OURS-ONLY vs WPC-ONLY (each system's solo Moderates): impact .352 vs .323, FFG .396 vs .277, ARI .336 vs .238, FFW .286
vs .312 (WPC-ONLY small: 1,482 cells, 29 systems, West-weighted).
Reading (statistical, no decision): the character typology, including the severity-support difference that stood out
in Phase A, explains none of the impact gap. The gap is within type and comes from where the two systems agree:
SHARED cells verify best (.55), and they are ours too; cells either system puts in Moderate alone verify similarly
(.35 ours, .32 WPC), about twice our Slight and near the bottom of the formal Moderate range on FFG (.40). The excess is
mainly a frequency / extent matter that the type of rain does not identify - pointing back to the probability scale
(section 80: on the FFG scale the Moderate area falls 58% and the FFG-verified fraction rises to .49), not to a
character-based category rule. No live change.

**Section 81 addendum 2 (2026-10-31, after section 85; still before any shadow day has final UFVS):** the deployment
test also reports, at the Moderate level, shadow vs live first guess vs WPC: impact yield (FFW or reports) and FFW
alone with numerators and denominators; the section 85 split into cells shared with WPC Moderate and solo cells; and
40%-level FFG event detection lost and gained against the live first guess, so the footprint / yield / detection
trade-off is judged together. Descriptive additions; the primary criteria and sample rules are unchanged.
**Addendum 2, membership frozen (2026-10-31, forecaster):** cell groups are defined per (valid, lead) on the same
cells, never recomputed independently per forecast in a way that hides overlap: for each forecast F in {live first
guess, shadow}, F-SHARED = F >= 0.40 and WPC >= Moderate, F-ONLY = F >= 0.40 and WPC < Moderate; and the anchor set
LIVE-SHARED (live >= 0.40 and WPC >= Moderate) is tracked through the shadow: retained (shadow >= 0.40) vs dropped,
with impact yield, FFW and FFG for each part. Likewise LIVE-ONLY cells retained vs dropped by the shadow. The
historical ~1.9x WPC area is an expectation, not a target.

### 81 deployment test — pre-registered 2026-10-31 (time in the commit), before any shadow day has final UFVS (forecaster's bounds)

**Candidate (shadow definition 2, frozen):** FFG map of the pre-rule score (scripts/ffg_cal80.json, sha256
918c2b2013a3...); D2b-governed cells <= 0.39; cells the live HIGH gate passed (>= 0.70) kept; then the section 33b
small-area rule (same parameters, same order as live: cap -> HIGH -> small-area rule), applied to the shadow's own grid
(scripts/ffg80.py shadow81; archived as day{1,2,3}_ffg81.npz with the pre-rule-33b grid kept). Definition 1 (no
small-area rule, day{d}_ffg80.npz) is superseded and never enters the sample; the only run built under it (10/31) was
rebuilt from archived inputs under definition 2. **Comparator:** the live first guess as issued; for calibration, the
frozen FFG-calibrated display of the live score (p_ffg), never the raw union-scale probability against FFG truth.
**Sample and endpoint (unchanged from section 81):** live runs from the 2026-10-31 00Z init, Days 1-3, valid dates with
final UFVS; evaluated once at >= 60 final-UFVS valid dates or 2027-03-01, whichever is later; no early stop, no
extension. Runs whose shadow cannot be reproduced exactly from archived inputs are marked and excluded, never kept
under another definition.
**All criteria mandatory; an inconclusive criterion is not a pass; failure = no promotion, the failed trade-off
recorded, no automatic new research section.** Intervals: 2,000 resamples of 7-day valid-date blocks (seed 81),
paired (live and shadow resampled together).
1. **FFG calibration:** national bins [.05, .15), [.15, .25), [.25, .40), [.40, .55), [.55, 1] of the shadow, each with
   >= 200 cells and >= 10 systems: |forecast - observed| <= .10; and no material deterioration against p_ffg: shadow
   FFG Brier - p_ffg FFG Brier <= +0.001 (point; "material" fixed at 0.001 here).
2. **Moderate impact yield** (FFW or reports; FFW alone reported): shadow Moderate+ > live Moderate+, paired 95% interval
   of the difference entirely above 0.
3. **Moderate FFG-verified fraction:** shadow > live, paired 95% interval entirely above 0.
4. **Shared Moderate retention:** of the frozen live-WPC shared set (live Moderate+ and WPC 08Z Moderate+ on the same
   valid day and lead), area with shadow Moderate+ >= 60%; cell-count retention reported.
5. **FFG detection retention:** of 40% FFG events (practically perfect, sigma 2.5, components >= 3 cells, near = 100 km,
   as section 80) detected by live Moderate+, >= 70% also detected by shadow Moderate+; events lost and gained
   reported as counts.
6. **Regional reliability:** per region (NE / SE / MDWST / PLAINS / WEST), shadow 40%+ bin with >= 200 cells and >= 10
   systems: not a clear failure, where clear failure = the 95% interval of observed - forecast lies entirely outside
   [-.10, +.10]; unsupported regions reported as inconclusive (not a failure by themselves, not a pass for the region).
7. **Forecaster review:** REVIEW81.md has at least one line for every run with a Moderate-category difference;
   explicit sign-off recorded; no unresolved recurring pattern of areas the forecaster would still highlight.
**Reported, not criteria:** section 81 addenda (shared / solo split with frozen membership, LIVE-SHARED and LIVE-ONLY
retained vs dropped, impact and FFW numerators / denominators), union and ARI scores, by lead, region and month.
**Decision:** promote only if 1-7 all pass and sign-off is recorded; promotion follows the deploy procedure with its
own double checks.
**Deployment test amendment (2026-10-31, forecaster; before any outcome):** criterion 1's non-inferiority margin is
+0.0001, not +0.001 (section 80's whole calibration gain was .01269 -> .01245 = .00024; +.001 would have allowed a
score worse than uncalibrated). The Brier population is every Days 1-3 land cell in the sample (the shadow and p_ffg
differ only in D2b-governed, HIGH and small-area-rule cells, so the comparison is paired and cell-identical). Bin
support confirmed: >= 200 cells and >= 10 systems, national and regional. Criterion 6's handling of unsupported regions:
pending the forecaster's choice (recorded before any outcome).
**Criterion 6, unsupported regions (forecaster, 2026-10-31; before any outcome):** an unsupported region is unevaluated,
not inconclusive; criterion 6 fails only when a supported region clearly fails. No special support requirement for any
region. The final report names every unevaluated region with its cells, systems and the reason it lacked support;
national calibration is not read as regional reliability. The WEST and SE get particular scrutiny in the report.
**Known limitations of the section 81 evaluation (forecaster, 2026-10-31; recorded before any outcome; the frozen
criteria, endpoint and shadow definition are unchanged):**
1. *Historical evidence is partly in-sample for the maps.* Section 80's Brier gain was out of sample, but the frozen
   maps (ffg_cal80.json) were fit on that same period; the historical retention (70% shared area) and detection (78.4%)
   figures used to set bounds establish feasibility, not independent prospective validation.
2. *First cloud nightly not yet verified.* The FFG layers, the eligibility archive (elig84), the definition-2 shadow
   (ffg81) and the daily report (shadow81) are built; their cloud execution and publication are unverified until that
   run is inspected.
3. *Seasonal representativeness.* A decision at the 2027-03-01 endpoint rests mostly on cool-season evidence, while
   most Moderate area and impact come in Jun-Sep. If promoted, the first summer's daily review (REVIEW81.md
   continued) is a post-promotion monitoring requirement, with attention to convective cases.
4. *Score configuration change on 2027-06-01.* The dormant Jun-Sep ECMWF ENS switch changes the Layer 1 score the FFG
   maps transform. Before it activates: test the existing maps against the switched configuration, or fit
   configuration-specific maps under a separate validation; transferability is not presumed. A distinct configuration
   risk, not a reason to delay or alter this evaluation.

**Early-promotion path: considered and dropped (forecaster, 2026-11-01).** Scoping: the stack's inputs (AIGEFS from
Jun 2025, AIFS ENS from Jul 2025) start 2025-07-02, so a strictly forward historical cool-season window would test a
stack and FFG maps trained on four warm months - a different system (rejected); the first defensible forward cool
window is Nov 2026 - Mar 2027, section 81's own period. A strict forward warm-season test (fit Jul 2025 - Mar 2026,
test Apr - Oct 2026) was feasible but is not adopted as an added gate. Decision: (1) the FFG-calibrated probability is
experimental decision support now (on the map since the 2026-11-01 run, relabelled "experimental decision support;
calibrated on 2025-26 history, not yet verified live"); the live first-guess categories stay authoritative; (2)
section 81 is the only category-promotion gate, unchanged (criteria, thresholds, definition 2, review, sample,
endpoint, no early stop / extension); (3) if promoted, the first summer gets heightened monitoring (known limitation 3).

**First cloud nightly with the section 81 steps: qualification (2026-11-01 run 41282725503; forecaster's checklist).**
Run health DEGRADED (00Z AIGEFS had no complete members; the 6-h older AIGEFS was used) - kept as reported: not a clean
demonstration of current-cycle inputs; live vs shadow stays a fair comparison (same score). Checks: (1) ffg81 files
10/31 and 11/01 Days 1-3 - definition 2, FFG probability, shadow and pre-33b shadow equal to a recomputation from the
live first guess, cloud and laptop 10/31 copies identical: PASS (hash caveat below); (2) elig84 - governed == run capped
(recorded and rechecked), score == run pre-rule score, file hash and commit recorded: PASS; (3) daily report - laptop
rerun identical to the status-branch copy: PASS after the issuance fix (b); (4) public map - shadow layer exact; FFG
probability layer differed in 2 Day 1 cells (fix c), PENDING the recheck after the fix is published; (5) live
isolation - map first guess == live first guess, live code and models unchanged since be28c9b: PASS.
Corrections (forecaster-approved 2026-11-01; none changes the issued forecast, the shadow definition or the frozen test):
(a) **FFG-map hash:** the 11/01 files record 92b34e6b1fe2, the 10/31 laptop files 918c2b2013a3 - the same
scripts/ffg_cal80.json with LF (git / cloud) vs CRLF (laptop checkout) line endings, contents verified equal; not
different maps. From 2026-11-01 the hash is computed on LF-normalized bytes (canonical 92b34e6b1fe2...; ffg80.map_sha).
(b) **WPC issuance in the daily report:** the 07Z nightly precedes the 08Z issuance and the report fell back to the 01Z
Day 1 update dated the init date, which is for the previous valid day (11/01 Day 1; 0 shared Moderate, no effect). Now
08Z, else 16Z, else 20Z of the init date only, otherwise "not yet issued"; the 14:30Z and 22:30Z cloud runs rerun the
report and the review uses that version. The 10/31 review report (08Z) is unaffected.
(c) **Public FFG probability layer:** it showed the probability after the D2b ceiling (0.39; 11/01 Day 1 38.0N 107.5W
54% shown 39%, 35.0N 111.0W 43% shown 39%). The layer is the likelihood axis: now the uncapped calibrated probability
(the archived ffg arrays and the criterion 1 comparator); category logic (D2b ceiling, small-area rule) stays in the
shadow layer only.
**Check (4) recheck after fix (c) (viewer run 41284168889, site built 2026-11-01 07:19Z): PASS.** Public 11/01 JSON vs
the archived arrays, every cell (land and off-land), Days 1-3: FFG probability 0 differing, shadow 0, first guess vs
live 0. Click readout at 38.0N 107.5W: first guess 39% SLGT, model before rule 67%, low-CAPE rule "limited to Slight",
FFG probability 54%, FFG shadow 39%; at 35.0N 111.0W: 39% / 57% / limited / 43% / 39%. Qualification of the 11/01
nightly: all five checks pass; run health DEGRADED (as reported).

## 86. Trained daytime update, Days 1-5 (forecaster's request 2026-11-01) — rules committed before any result
Rules: the headers of scripts/update20_test.py (Days 1-3; commit 16d6aef) and scripts/update45_test.py (Days 4-5;
0e484b7, input correction 9c68f6d before any result). Inputs: scripts/update20_inputs.py (caches update20 / update16a /
update45; reproduce the 00Z caches exactly when given the 00Z cycle, checked 2026-09-15). New data: 12Z GEFS control
extended (gefs3ext, 2025-07-01..2026-10-21, 478 cycles, 1.2 GB, AWS; user-approved 2026-11-01). Candidates, each the
current live stack refit with the same folds on update-time inputs, through the deployed pipeline, vs the 00Z first
guess on the same rows: T1 (~16:50Z) Days 2-3 = 12Z GEFS + 06Z AIGEFS / AIFS ENS / AIFS Single; T2 (~18:30Z) = T1 + 12Z
AIFS Single; D1a (16Z, option (a)) Day 1 = 06Z GEFS / AI + 18Z/00Z/06Z HRRR + rain observed 12-14Z; T45 Days 4-5 =
12Z GEFS + 06Z AIFS ENS + 00Z EPS (00Z AIGEFS kept: 06Z history stops at f90). Criteria: section 50's five.

**Outcome (2026-11-01, output/update20_test.txt, output/update45_test.txt).** Reproductions exact (deployed Days 1-3
refit vs hfa_u_oof 0.00e+00; E2 rebuild vs the section 66 file 0.00e+00).
| Block | impact fair BSS (00Z -> cand) | weighted CSI | 40% POD (D4-5: 15%) | office gap | West Jun-Sep POD | verdict |
|---|---|---|---|---|---|---|
| T1 Days 2-3 | .0742 -> .0803 (P(worse) 0%) | .3109 -> .3245 | .374 -> .429 | D2 .100 -> .116, D3 .112 -> .130 | .682 -> .719 | **PASS** |
| T2 Days 2-3 | .0742 -> .0819 (0%) | .3109 -> .3291 | .374 -> .451 | D2 .096, D3 .162 (limit .132) | .707 | FAIL (4) |
| D1a Day 1 | .1100 -> .1245 (0%) | .3765 -> .3697 | .753 -> .769 | D1 .196 -> .202 | .675 | FAIL (2) |
| T45 Days 4-5 | .0327 -> .0353 (0%) | .1823 -> .1796 | .486 -> .516 | D4 .234 -> .332, D5 .513 -> .531 | .377 -> .432 | FAIL (2), (4) |
v2w / official fair BSS improve for every candidate (P(worse) 0%). Cells >= 15% / >= 40%: T1 95,991 -> 106,188 /
6,508 -> 8,308; T2 102,685 / 8,210; D1a 56,393 -> 55,598 / 9,693 -> 9,595; T45 64,781 -> 68,748 / 1,137 -> 862.
Reading: the update-time inputs raise cell-level skill in every block; the failures are on event / office-scale
category consistency (more area or hotter categories), as in section 49. **T1 Days 2-3 passes, by a thin margin on
(4) Day 3 (.130 vs limit .132)** - double checks (seeds, forward split, office-gap robustness) before any live
proposal. No live change; Day 1 and Days 4-5 keep the current products.
**Section 86 double checks for T1 (rules: scripts/dc86.py header, commit fa3a11c; output/dc86.txt): NOT a clear pass -
no live proposal.** DC1 seeds: 1 FAIL, 2 PASS, 3 FAIL (each fails only (4), Day 3 office gap: current .120 / .140 / .143
-> T1 .184 / .154 / .171). DC2 held-back Jul-Oct 2026: FAIL on (4) (D2 .087 -> .120). Every other criterion passes
in every check: impact fair BSS +4-11% (P(worse) 0%), weighted CSI up (e.g. held-back .4625 -> .4827), 40% POD up,
West Jun-Sep POD up. DC3 office gap, current / T1: cool D2 .175 / .193, D3 .160 / .182; warm D2 .087 / .114, D3 .111 /
.125. Reading: the T1 skill and event gains are robust; T1's categories are consistently a little hotter vs WPC at
office scale (gap +.01 to +.06 in every split), and the seed-only spread of the gap (~.03-.05) is wider than the .02
allowance. Next step needs a new pre-registered test (update-specific category mapping; office gap judged across seeds).

## 87. Update category step (follow-up to 86) — written 2026-11-01 (time in the commit), before any 87 result
Motivation (section 86 + EXPERIMENTS 2026-11-01): every update raised skill (P(worse) 0%), but categories ran hotter at
office scale (Days 2-5) or fragmented into small warm-season false-alarm spots (Day 1); the office gap moves ~.03-.05
with the subsample seed alone. Base candidates unchanged from section 86 (D1a Day 1, T1 Days 2-3, T45 Days 4-5; same
inputs, refits, deployed pipelines). Category steps, applied to the final first-guess probabilities:
- **Q (quantile match):** per (lead day, region NE/SE/MDWST/PLAINS/WEST, season cool Oct-May / warm Jun-Sep), the
  update's probabilities are mapped onto the 00Z first guess's distribution (p' = F00^-1(F_upd(p)), 1001 quantiles):
  the update keeps its ranking, the category frequencies follow the validated 00Z product. Out of sample: fit-period
  rows by leave-one-valid-month-out, held-back rows (inits >= 2026-07-01) with the whole fit period.
- **S (fragment step-down, Day 1 only):** warm-season (Jun-Sep valid) Day 1 grids; 8-connected objects of cells >= 40%,
  then >= 15%, with < 10 cells and no 00Z first-guess cell at that level within 100 km -> capped at 0.39 / 0.14.
Candidates: Day 1 D1a+S, D1a+Q, D1a+S+Q; Days 2-3 T1+Q; Days 4-5 T45+Q.
**Pass (each candidate):** seeds 0-3 (current and candidate refit with the same seed): (1) impact fair BSS improves,
(2) weighted event CSI (v2w) >= 1.00x, (3) 40%-level event POD (Days 4-5: 15%) >= 0.97x, (5) WEST Jun-Sep 15%-level POD
>= 0.95x - each in all four seeds; (4) office gap: the seed-mean of (candidate - current) <= 0.02 on each day of the
block. The same five, computed the same way, must also hold on the held-back rows alone (forward check). Day 1: among
passing, highest seed-mean impact fair BSS; within 0.0005 the simpler (S < Q < S+Q). A pass makes the block's
categories a candidate for live with the forecaster's OK; the display-only probability layer does not depend on it.
Script: scripts/update87_test.py -> output/update87_test.txt.

**87 outcome (run 2026-11-02, output/update87_test.txt):**
- **Day 1: no candidate passes.** All three (D1a+S, D1a+Q, D1a+S+Q) improve impact fair BSS in every seed and both
  scopes, but fail (2) weighted CSI (e.g. seed 0 all-rows D1a+S .3767 -> .3768 passes, but seed 1 .3775 -> .3668 fails;
  held-back .5603 -> .5316) and (3) 40% POD in at least one seed. Neither the step-down nor the quantile match recovers
  the Day 1 CSI.
- **Days 2-3: T1+Q PASSES** in all-rows and held-back. All-rows seed-mean BSS .0765 -> .0800, CSI higher in all four
  seeds (+.004 to +.009), 40% POD .381-.409 -> .381-.403 (within 0.97x), seed-mean gap change D2 +.002, D3 -.018.
  Held-back: BSS .0848 -> .0912, gap change D2 -.008, D3 +.010. The quantile match fixes the office-scale gap that
  failed T1 in section 86 / dc86 without giving up its skill.
- **Days 4-5: T45+Q fails** (all-rows (2), (4) Day 4 +.025, (5); held-back (1), (2), (5)).
Decision state: T1+Q is a candidate for live Days 2-3 afternoon categories, **pending the forecaster's OK**; nothing
changed live. The truth in these verdicts is UFVS-v2w events and impact-weighted fair BSS, as in sections 50 / 86.

## 87b. T1+Q and the doctrine gate (forecaster's condition 2026-11-02) — written before any 87b result
Forecaster's approval of Days 2-3 T1+Q categories (display-only afternoon layer) is contingent on proving that Q does
not unintentionally override the existing doctrine gate: G-conv with the D2b ceiling (Days 1-3 low-instability cells
limited to Slight, min(p, 0.39)), the Model B HIGH gate (D4) and the small-area rule.
Problem as tested: section 87 applied Q *after* the doctrine cap (harness with_gconv, old 0.14 cap). A quantile map
after the gate can move a governed cell back across the gate, and the live gate is D2b, not the 0.14 cap.
**Live design (fixed here):** Days 2-3 afternoon chain = stack -> low-rate maps -> **Q** -> doctrine (G-conv/D2b,
unchanged code) -> Model B HIGH gate -> small-area rule. Q tables are fitted on probabilities *before* any doctrine
rule (update deployed vs 00Z deployed, per day / region / season, section 87 rows), so they do not depend on the cap
version, and every doctrine rule sees Q's output exactly as it sees a 00Z probability.
**Checks (script scripts/dc87.py -> output/dc87.txt; seeds 0-3; all rows and held-back rows):**
- P1 (why the order matters, descriptive): with the tested order (Q after the cap), count regime cells (GEFS CAPE < 50,
  low rates, not Pacific, not a HIGH candidate before Q) that Q put above the doctrine value: >= 0.15 under the 0.14
  cap, >= 0.40 under D2b. With the live order the same count must be 0 (by construction; computed, not assumed).
- P2 (rescore with the live order): T1 -> Q (pre-doctrine) -> doctrine vs the current 00Z product -> doctrine, the five
  section 87 criteria (seed-mean office gap), under both the 0.14 cap (section 87 harness) and the D2b ceiling (live).
  **Must pass in both scopes under both cap versions.**
- P3 (live, by construction): on the 11/01 afternoon run (and 11/02 when it exists): the doctrine mask recomputed on the
  final probabilities has no cell above 0.39; no cell >= 0.70 that the HIGH gate did not keep; doctrine, HIGH gate and
  small-area rule are the unchanged live_modelb functions running after Q; and a synthetic test (a regime cell forced to
  0.60 and a HIGH-gated cell forced to 0.80 before the doctrine step) comes out at 0.39 and 0.69.
Pass of P2 and P3 (P1 with the live order = 0) -> T1+Q categories go on the display-only afternoon layer with the label
"categories verified (sections 87/87b)". Fail -> the layer stays probabilities-only and the result is reported.

**87b outcome P1/P2 (run 2026-11-02, output/dc87.txt):**
- P1: with the tested order (Q after the cap), Q put regime cells above the doctrine value in most seeds - 0.14 cap:
  7 / 70 / 55 / 53 cells (seeds 0-3, all rows; held-back 0 / 11 / 15 / 2); D2b: 1 / 5 / 32 / 0 into Moderate (held-back
  0 / 4 / 32 / 0). The forecaster's concern was real for the order as tested. With the live order (Q before doctrine):
  0 in every seed, scope and cap version.
- P2: T1 -> Q -> doctrine **passes all five criteria in both scopes under both cap versions.** Seed-mean office gap
  change: 0.14 cap all D2 +.000 / D3 -.018, held -.002 / +.006; D2b all +.000 / -.018, held -.003 / +.006. Impact BSS
  and weighted CSI up in every seed (e.g. D2b all seed 3 .0752 -> .0794, CSI .3123 -> .3203).
P3 (live invariants) next; categories stay off the public layer until P3 passes and the forecaster decides.

**87b outcome P3 (run 2026-11-02, output/p3_87b.txt):** on the 10/31 afternoon update - *deviation from the rule
text:* the 11/01 afternoon run's inputs exist only in the cloud state, so P3 ran on 10/31, the most recent afternoon
update held locally (no download); 11/01 / 11/02 to follow if the forecaster wants them. Q tables:
models/qmap_u20t1.json (20 groups; fitted on all section 87 rows before any doctrine rule; not used live).
- Harness without Q reproduces the archived 10/31 update exactly (prob, cat, precap, capped).
- With Q (low-rate -> Q -> doctrine -> HIGH gate -> small-area rule, unchanged live_modelb code via a wrapper around
  the low-rate step): regime cells above 0.39 - 0 (Day 2: Q left 43 regime cells above 0.39 and D2b lowered all 43);
  prob >= .70 vs HIGH category mismatches 0; >= .70 cells not kept by the HIGH gate 0.
  Categories without -> with Q: Day 2 MRGL 131->150, SLGT 234->239, MDT 76->71; Day 3 MRGL 382->425, SLGT 318->274,
  MDT 1->0.
- Synthetic: a regime cell forced to 0.60 before doctrine came out 0.39, a non-regime non-HIGH cell forced to 0.80
  came out 0.69, both days.
**P3 PASS (10/31). With P1 and P2, section 87b passes.** Categories remain off the public layer: display is the
forecaster's decision (DOCTRINE.md status, 2026-11-02).

**87b live record, first live run (added 2026-11-02 ~21Z; output/u20_record_20261102.txt).** The 11/02 16:50Z afternoon
update (cloud run 41485380237, finished 16:55Z, no failed steps) was rechecked from its archive by
scripts/u20_record.py on a runner (diag run 41522130281; state asset state-20261102T1654Z.tar.gz sha256 131b3c2c...,
static.tar.gz 5d1eaaa5..., 78,231,897 B). Q table hash in the run's record = models/qmap_u20t1.json in git and in the
static bundle (458c6a3b...). Both days: low-rate -> Q (cool) -> G-conv/D2b order confirmed from the run's own step
records; independent recheck governed above 0.39 / HIGH mismatch / not HIGH-gated / HIGH while ineligible all 0, equal
to the run's own invariants. Day 2 max .309 (MRGL 382, SLGT 84), Day 3 max .262 (MRGL 147, SLGT 36); D2b governed 8 / 15
cells, none lowered. The public map's 11/02 fg_u20 grid and category outlines (built 16:53Z) are byte-identical to
those recomputed from the archived probabilities. **RECORD PASS.** A quiet day (no Moderate, no HIGH candidate), so it
confirms the order, hashes and publication path, not behaviour near the 0.39 ceiling; that is covered by P3 (10/31,
43 cells lowered) and the per-run asserts. The run's "update" label still read "display only"; corrected for later
runs in a140602 (wording only). Sections 87/87b entries above describe the state at the time of each result.

## 88. Consequence axis: does observed rainfall overshoot of FFG explain impact severity? — step 1 written 2026-11-02, before any exposure or impact association is computed
**Question (forecaster, 2026-11-02):** an exceedance is not a uniform event. Does observed overshoot
R_d = (Stage IV rain over d) / (FFG over d), d = 1, 3, 6 h, have a measurable dose-response with actual impacts?
Order, each step gated by the previous: (1) archive feasibility; (2) exposure definition (native-grid overshoot,
FFG level, valid-pixel coverage, spatial matching to impact locations); (3) Stage A: overshoot magnitude vs impact
severity, storm systems (NCEI episodes / contiguous event clusters) as the independent sampling unit; (4) Stage B,
forecasting conditional overshoot, only if Stage A supports the relationship. Primary outcome: reports and damage
(NCEI Storm Events: damage, injuries, deaths; LSRs where Storm Events is not yet published); secondary: FFWs, whose
issuance itself depends on radar QPE and FFG (stated with every FFW result). **A negative Stage A ends this line.**
Nothing live changes; Model A is untouched. Steps 2-3 get their own rules (exposure definition, severity scale,
association statistic, pass / fail threshold, seeds / resampling) written here before any association is read.

**Step 1, archive feasibility (inventory of local holdings 2026-11-02; no outcome read):**
- FFG, native: `data/raw/ffg/5kmffg_<YYYYMMDD>00.grb2`, 2024-10-11 to 2026-11-02, 752 files (1 day missing), 00Z
  issuance only; each holds 1-, 3-, 6-, 12- and 24-h FFG on a 1082 x 794 polar-stereographic ~5-km grid (kg m-2).
  Limitation: one issuance per day (RFCs update ~6-hourly), so later-in-period FFG changes are not represented.
  `data/processed/ffg` is the 0.5-degree reduction (not usable for native exposure).
- Stage IV, local: `data/processed/stage4/st4_<D>.npz`, 2002-07-01 to 2026-10-31, native HRAP 881 x 1121 (~4.7 km,
  lat/lon in hrap_latlon.npz), float16: q24 (12Z-12Z) and q6 = max of the four *fixed* synoptic 6-h blocks. No 1-h
  or 3-h, and no running 6-h max (a fixed-block max can split a 6-h burst and under-state R_6).
- Stage IV hourly is available from the same IEM archive (`ST4.<YYYYMMDDHH>.01h.grib`, ~0.22 MB each; 06h ~0.34 MB).
  For the native-FFG period 2024-10-11 to 2026-11-02 (~18,300 hours) that is ~4 GB, from which running 1-, 3- and
  6-h maxima can be built consistently. **Download not done: needs the forecaster's OK.**
- Common grid: Stage IV HRAP and FFG polar-stereographic are both ~4-5 km but different projections; step 2 will
  map FFG to HRAP pixels by nearest neighbour (no smoothing of FFG) and carry an FFG-valid mask.
- Impacts: NCEI Storm Events details 2002-2025 local (2025 file c20260819); Flash Flood / Flood rows with begin lat /
  lon in the native-FFG overlap: 2024-10-11 to 2024-12-31 535 rows (287 flash, 101 episodes); 2025 7,654 rows (5,393
  flash, 1,651 episodes). 2026 Storm Events not yet published -> 2026 relies on LSRs / FFWs (IEM, local) until it is.
  Overlap with full damage fields ~15 months, ~1,750 episodes - adequate in count for an episode-level Stage A, but a
  single season-cycle plus a cool-season tail; the long Stage IV record (2002-) has no native FFG, so it cannot extend
  Stage A without a different exposure definition (to be decided before step 2, not after).
Feasibility verdict: **feasible for d = 6 h with local data only in a weaker form (fixed blocks); feasible for d = 1,
3, 6 h as specified once hourly Stage IV for 2024-10-11 onward is downloaded (~4 GB).**

**Forecaster's decisions (2026-11-02, after step 1):** hourly Stage IV approved and downloaded. Stage A stays inside
the period with contemporaneous FFG; no reconstructed or surrogate FFG for older Stage IV years (R_d is undefined
without FFG, and an estimated threshold would change the exposure). Samples: **primary** 2024-10-11 to 2025-12-31
with NCEI Storm Events; **2026 provisional**, local LSRs / FFWs, kept separate and never pooled with NCEI (different
reporting and ascertainment); revisit when 2026 NCEI data are published.

**Step 1b, hourly archive (2026-11-02; `scripts/st4_hourly.py`; data/raw/stage4_01h/manifest.csv, grib_meta.csv;
summary output/st4_hourly_inventory.txt):** expected 18,078 hour-ending timestamps = 18,072 (753 days, 2024-10-11 01Z
to 2026-11-03 00Z) + 6 padding hours (2024-10-10 19Z-24Z). Retrieved 2026-11-02 ~21:20Z: 18,074 present (4.13 GB, each
with size and SHA-256), 4 not yet posted (2026-11-02 21Z-11-03 00Z, 404; outside the primary sample). GRIB metadata of
every file (not the filename): one message each; stepType accum, startStep 0 / endStep 1 h, i.e. the 1-h total ending
at the filename hour (18,074 of 18,074 agree); tp, kg m-2 (= mm); polar-stereographic HRAP 1121 x 881; bitmap present,
missingValue 9999 for masked pixels; no negative values; complex-packed (values in 1/8-mm steps at the top end).
Baseline masked pixels 397,045 (outside the Stage IV domain); 131 hours carry > 50,000 extra masked pixels (partial
mosaics, e.g. 2024-11-15 19Z on, and the newest hours, 11/01 03Z, 11/02 19Z, which are provisional - Stage IV hourly
is revised as RFCs report). Hourly maxima above 150 mm occur in 28 hours, the largest 327.6 mm (2025-03-01 18Z) and
277.6 mm (2025-02-20 08Z) - cool-season values that may be artifacts; handled by the QC rule below, not by editing.
FFG (native 00Z files, 752): every file holds 1-, 3-, 6-, 12- and 24-h FFG (accum, 0-d h, kg m-2, 1082 x 794, bitmap,
missingValue 9999); 1-, 3- and 6-h fields are populated in all 752 (masked pixels 372,322-382,486, stable); the 24-h
field is entirely masked in 717 files (not used). No value <= 0; the 1-h minimum is 0.0001 mm and values < 2.5 mm are
rare (0-2 pixels per sampled file). The one missing issuance is 2026-11-01 00Z (2026 provisional sample only).

## 88 step 2. Exposure definition — frozen 2026-11-02 (time in the commit), before any overshoot value is compared with any impact
Nothing below may be changed after an overshoot-impact pairing is computed; a change needs a new dated section that
reports both versions.
**Rainfall (Q_d).**
1. Hourly fields only: the 1-h total ending at hour H (from the GRIB metadata above). A pixel is valid in an hour if
   its bitmap is set (value != 9999) and the value is >= 0.
2. Rolling sums Q_d(H) = sum of the d hourly fields ending H-d+1 .. H, for d = 1, 3, 6, at every hour H. A pixel is
   valid for a window only if valid in all d hours; a missing hourly file invalidates every window that contains it,
   at every pixel. Missing rain is never filled with zero, interpolated, or taken from another product.
3. The fixed 6-h products are QC only: for each ERO day, max over the four synoptic blocks of Q_6 from hourly vs the
   local `stage4/st4_<D>.npz` q6 (same blocks), on pixels valid in both; report median and 99th-percentile absolute
   difference and the days with > 5% of valid pixels differing by more than max(2 mm, 10%). Never used to change Q_d.
4. Provisional hours: before Stage A is run, re-fetch every hourly file whose valid time was < 30 days before its
   first retrieval; record any changed SHA-256 in the manifest; Stage A uses the re-fetched version. (Affects the 2026
   provisional sample only.)
5. QC of extreme values (no edits): a pixel-window is an *isolated spike* if Q_1 >= 75 mm and every one of its 8
   neighbours has Q_1 < 25% of it in the same hour. Primary analysis keeps all values; pre-set sensitivity drops every
   window containing an isolated spike. Spike counts are reported with every result.
**Flash flood guidance (FFG_d).**
6. FFG_1, FFG_3, FFG_6 from the native 00Z 5-km files (kg m-2), matched to d. Vintage (primary): the latest 00Z
   issuance at or before the start of the window (window [H-d, H]); one fixed snapshot per window; its age =
   window start - issuance time (0-23 h) is recorded. If that day's file is missing, the window is invalid (no fallback
   to an older issuance). Pre-set sensitivity: windows that cross 00Z (start < 00Z < end) recomputed with the issuance
   at the window end; reported side by side, primary unchanged.
7. Grid: the Stage IV HRAP grid is the analysis grid. Each HRAP pixel takes FFG from the nearest native FFG pixel
   (great-circle distance between the two grids' pixel centres; no smoothing, no interpolation). The pixel's FFG is
   valid only if that FFG pixel is unmasked, > 0, and within 5 km; else invalid. The FFG-valid mask is stored.
   Pre-set sensitivity: pixels with FFG_d < 2.5 mm also invalid (near-zero guidance would dominate R_d).
8. R_d = Q_d / FFG_d on pixels valid for both. FFG_d at the pixel is carried with every exposure (FFG level as a
   stratifier / covariate, so "dose" is overshoot, not low-threshold places).
**Impact records (primary sample).**
9. NCEI Storm Events details, EVENT_TYPE Flash Flood (primary) and Flood (reported separately), 2024-10-11 to
   2025-12-31, CONUS only (Stage IV domain; AST / SST / HST / GST zones excluded). Times converted from CZ_TIMEZONE
   (standard-time offsets as given, e.g. CST-6) to UTC. FLOOD_CAUSE "Dam / Levee Break" excluded; "Snow Melt" and
   "Burn Area" kept but flagged. Location = begin point; the end point is a pre-set sensitivity (neither point is ever
   chosen by its exposure).
10. Severity fields carried, not yet combined (combining them is a step 3 rule): DAMAGE_PROPERTY + DAMAGE_CROPS
   (parsed K/M/B), INJURIES / DEATHS direct + indirect, and the event narrative is not used.
**Matching exposure to records.**
11. Footprint: HRAP pixels within 40 km (25 mi, the ERO neighbourhood) of the record's point. Time: windows ending in
   [BEGIN - 3 h, END] (UTC). Exposure metrics per record and d over that space-time footprint:
   (a) primary: max R_d over valid pixel-windows;
   (b) sensitivity: 90th percentile over the footprint's valid pixels of each pixel's time-max R_d;
   (c) sensitivity: fraction of the footprint's valid pixels with time-max R_d >= k, k = 1, 1.5, 2, 3;
   (d) recorded: valid pixel count n, coverage = n / land pixels in the footprint, FFG_d at the max pixel and the
       footprint-median FFG_d, FFG age, isolated-spike flag.
   Coverage rule: the record's exposure for d is valid only if coverage >= 0.80 (primary); sensitivity at >= 0.95.
**Exceedance population (so dose-response is read among exceedances, including those with no record).**
12. For each ERO day (12Z-12Z) and d: pixels whose time-max R_d >= 1 and whose time-max window is valid. An
   *exceedance system* is a connected set of such pixels after joining pixels within 40 km of each other (8-connected
   on the HRAP grid after a 40-km dilation), with >= 3 exceeding pixels; per system the same metrics (a)-(d) over its
   exceeding pixels plus area (pixels >= 1). Records are assigned to a system if their footprint touches it and their
   time window overlaps the day; a record touching two systems is assigned to both and flagged.
13. Sampling unit = the storm system: primary = exceedance system (rule 12), sensitivity = NCEI EPISODE_ID (systems
   that share an episode merged). Uncertainty by resampling whole systems (block bootstrap), never pixels or records.
   Within-system reading uses records inside a system; across-system reading uses one value per system - both kept,
   so "bigger storms have higher maxima and more reports" cannot pass as dose-response.
**Not decided here (step 3, Stage A rules, written before Stage A is run):** the severity scale and how damage /
casualties / report counts combine; the association statistic and its pass / fail threshold per duration; how a
relationship at one duration or one region is qualified; seeds / bootstrap count. The 2026 provisional sample uses
the same exposure rules with LSR / FFW records in place of NCEI and is reported separately.

## 88 step 2a. Amendments to the exposure definition (forecaster, 2026-11-02) — frozen (time in the commit), before any record-level matching or Stage A
Written after the gridded build was started and before any impact record was read; the gridded build reads only
Stage IV and FFG. Where this conflicts with step 2, this wins.
**Confirmed as written:** local q6 QC (an internal consistency check of the hourly reconstruction, not independent
validation); isolated-spike rule, primary keeps values; FFG < 2.5 mm sensitivity (report how often it changes the
maximum exposure); 40-km footprint primary; NCEI primary and 2026 provisional kept separate.
**Clarified:** (rule 4) when a re-fetched hour's checksum changes, both versions are kept (old file renamed with its
sha256 prefix), and the manifest records both checksums, both retrieval times and which version is used. (rule 5) a
pixel is isolated only if all 8 neighbours are valid and each < 25% of it - a missing neighbour never counts as low;
the hourly pixel is flagged first, then every rolling window containing it (implemented this way in
scripts/s88/exposure.py). Added: a 20-km footprint sensitivity (spatial dilution).
**A1. Spatiotemporal coverage.** For every eligible window end of a record (rule 11 time range), spatial coverage =
valid pixels (rain and FFG valid for that window, `valid{d}` masks) / footprint pixels inside the FFG domain (HRAP pixels
with an FFG pixel within 5 km). A window is evaluated only if spatial coverage >= 0.80 (sensitivity 0.95). The record's
temporal coverage = evaluated windows / eligible windows; the record's exposure for d is valid only if temporal
coverage >= 0.75. Maxima, percentiles and area fractions are taken over evaluated windows only. Both coverages are
recorded. Replaces the single coverage ratio of rule 11(d).
**A2. Exceedance objects with distance-tested, time-coherent connectivity.** Nodes are exceedance windows (pixel,
window end time; valid, R_d >= 1; `exc{d}`), not daily time-maxima. Two nodes are linked if their pixel centres are
<= 40 km apart (great-circle, HRAP centres) and their window ends are <= 3 h apart. An object is a connected component
with >= 3 distinct pixels. Implemented as a distance graph (KD-tree pair search on 3-D unit vectors); the threshold is
verified by test: every linked pair <= 40 km and <= 3 h, and on sampled days a brute-force check finds no pair of
nodes in different objects within 40 km and 3 h. Replaces "8-connected after a 40-km dilation" in rule 12. Object
metrics (rule 12) are computed over the object's nodes.
**A3. Event clusters across ERO days.** The graph of A2 is built on the continuous timeline (all days, per duration).
Event cluster = a connected component over the whole period; daily object = a connected component of the graph
restricted to one ERO day's windows (12Z-12Z), carrying its cluster ID. Daily objects are the forecast-day units;
**event clusters are the primary bootstrap blocks** (NCEI EPISODE_ID merges are a sensitivity grouping, not a
substitute). Cluster duration and span are reported; a chain-through cluster is reported, not cut.
**A4. Record search duration.** Each record carries its number of eligible window ends and its search duration
[BEGIN - 3 h, END]. Stage A must account for duration explicitly (step 3 rule). Pre-set sensitivity: a fixed window
[BEGIN - 3 h, BEGIN + 3 h] for every record.
**Binding on step 3:** an exceedance object or cluster with no record is "no record", never severity 0 - no recorded
impact is not evidence of no impact. FFG level, storm size (object area / duration), reporting coverage and exposure
duration are controlled or stratified so none can pass as dose-response. A relationship at one duration or one region
is reported as such, not generalized; a negative Stage A ends the line.

## 88 step 2b. Amendment A4-r (forecaster, 2026-11-02) — frozen (time in the commit), before any record-level matching or Stage A
**A4 as frozen in step 2a (retained for the record):** "Each record carries its number of eligible window ends and its
search duration [BEGIN - 3 h, END]. Stage A must account for duration explicitly (step 3 rule). Pre-set sensitivity:
a fixed window [BEGIN - 3 h, BEGIN + 3 h] for every record."
**Replaced by A4-r:** primary record search window = the fixed **[BEGIN - 3 h, BEGIN + 3 h]** (UTC) for every record;
**sensitivity = [BEGIN - 3 h, END]**. Record duration (END - BEGIN) is **not a covariate in the primary model**; the
number of eligible window ends and the sensitivity window's duration are still recorded.
**Why changed:** NCEI END can reflect flood persistence, recession or when impacts were resolved, so record duration
is partly an outcome; adjusting for it could condition on part of the consequence and remove a real signal. The fixed
window gives every record the same temporal opportunity to produce an extreme overshoot.
**Diagnostic added (before Stage A, never used to move windows or redefine exposure):** distribution of the observed
rainfall-peak timing (window end of the record footprint's max R_d over [BEGIN - 24 h, END + 6 h]) relative to NCEI
BEGIN, by duration and region; share of peaks before, within and after the fixed window. It tests whether BEGIN is a
reasonable anchor; it reads no severity field.
**Also fixed here (confirming the step 3 draft choices):** A2 40-km link distance stays primary; object size
distribution reported before any join; 20-km link distance a pre-set sensitivity. A3 clusters use the same temporal
coherence (40 km, 3 h); the largest cluster's share of systems and of exceedance area is reported, so one persistent
regime cannot silently dominate the within-system analysis. A1's 0.75 temporal-coverage minimum is a pragmatic
eligibility rule, not a physically derived threshold; the number of records it excludes is reported.
Still held: no pairing or Stage A until the severity scale, association statistic, pass thresholds and bootstrap
design (step 3) are frozen.

## 88 step 3. Stage A rules — FROZEN 2026-11-02 (time in the commit), before any damage, injury or death field is opened
Approved by the forecaster 2026-11-02 (draft v3, output/s88_step3_draft.md at c3cdfe0) with the amendments below.
Severity-blind preparation already done (no severity field read): gridded exposure (753 days, 6-h QC), objects and
clusters at 40 / 20 km (output/s88_objects_*km.txt), record placement by location and time only
(output/s88_records_place.txt). Order from here: BEGIN-timing diagnostic -> forecaster reviews it -> join and Stage A.
**Amendments at freeze:**
- **Fragments.** Primary records whose max-R_d window lies in a fragment of 1-2 exceeding pixels (below the 3-pixel
  object rule; 454-515 records by duration) stay in the primary sample. Their area covariate is log1p(fragment pixel
  count), stored as `area_source = fragment`, separately from object area (`area_source = object`). A fragment is not
  a qualifying exceedance object; its pixel count is only a fallback area proxy. They are flagged in every table.
  Pre-set sensitivity (reported, not scored): fragment records excluded. The 3-pixel threshold is an
  object-identification rule, not a physical threshold for whether an exceedance occurred.
- **Bootstrap blocks.** Records outside any event cluster are singleton blocks.
- **Model Q vs Model R** is conditional on the shared R-defined event geometry: both models use the same primary sample
  (records with R_d >= 1) and the same R-defined object / fragment area, so the comparison is of two exposure
  summaries on one R-conditioned sample, not of an R-free alternative.
- Reading of the severity-blind placement (forecaster): ~40-50% of records with valid exposure have R_d < 1 in the
  fixed window. This supports keeping the primary analysis conditional on exceedance; it does not show that FFG under-
  or over-states flood risk (00Z FFG, one rainfall product, a fixed window).
**Frozen text (draft v3):**
### Question
Once an FFG exceedance has occurred, does greater observed overshoot (R_d, d = 1, 3, 6 h) distinguish more
consequential events, beyond FFG level, storm size and reporting opportunity? This is not the combined
occurrence-and-consequence process.

### Sample and unit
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

### Severity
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

### Model, per duration d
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

### Pass rule, per duration d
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

### Verdict
- **Stage A positive:** PASS at one or more durations, and no duration whose coefficient has a 95% CI upper bound < 0.
  The verdict names the durations that pass; one duration earns only a duration-specific conclusion.
- **Inconclusive** durations are named as such.
- **Regional qualification:** each region with >= 100 primary records is reported. If dropping one region turns a
  PASS into a fail, the verdict says "driven by <region>".
- **Stage A negative:** no duration passes. The consequence line ends (no Stage B).
- **Truth named in every verdict:** "NCEI Storm Events Flash Flood severity (composite ordinal; S0 = no reported
  consequence), 2024-10-11 to 2025-12-31, among records with observed R_d >= 1".

### Descriptive, outside the verdict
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

### Before the join (severity-blind; record locations and times only, no damage or casualty field)
- Object and cluster size distributions, at 40 km and the 20-km link sensitivity. The largest cluster's share of
  systems, of exceedance area **and of primary records**.
- Records excluded by A1 (0.75 temporal coverage: a pragmatic eligibility rule, not a physical threshold).
- BEGIN-timing diagnostic (step 2b): peak timing over [BEGIN - 24 h, END + 6 h], with the duration-dependent search
  opportunity reported; never used to move windows.

**88 BEGIN-timing diagnostic, result (2026-11-02, severity-blind; scripts/s88/timing.py, output/s88_timing.txt).**
5,456 records; search [BEGIN - 24 h, END + 6 h]; peak = window end of the footprint's max R_d (R_d < 1 included).
Search opportunity: 21 h before the fixed window for all records, after it median 4 h (p90 8 h).
| d | before | within BEGIN +- 3 h | after | peak - BEGIN median (IQR) |
|---|---|---|---|---|
| 1 h | 17.5% | 75.4% | 6.6% | -0.5 h (-2.0 to +0.5) |
| 3 h | 12.2% | 77.0% | 10.3% | +0.6 h (-0.8 to +1.7) |
| 6 h | 10.2% | 59.0% | 30.3% | +1.9 h (+0.3 to +3.5) |
Regions similar (WEST has the most "before": 21% / 19% / 16%); records with <= 6 h after-window search give the same
picture. Magnitude, among primary records (fixed-window max >= 1): search max / fixed max median 1.00 at all d, p90
1.10 / 1.13 / 1.57. Sample membership: records with fixed max < 1 but search max >= 1: 8.2% / 7.4% / 7.2% (split
before / after 269 / 177, 214 / 190, 149 / 242).
Reading (no rule changed): BEGIN is a good anchor for 1-h and 3-h peaks. The 6-h "after" share is mostly the
window-end convention - a 6-h window ending 4-5 h after BEGIN still holds rain from around BEGIN - and the fixed
window's 6-h maximum is the same as the search maximum for most records (median ratio 1.00), but under-states it by
>= 57% for the top tenth. Primary rules stand as frozen; the [BEGIN - 3 h, END] sensitivity already scored in Stage A
covers part of this, and the 6-h result is to be read with this note.

## 88 Stage A outcome (run 2026-11-02 ~23:00-23:50Z; code dec188e committed before any severity field was read; output/s88_stage_a.txt)
Truth: NCEI Storm Events Flash Flood severity (composite ordinal; S0 = no reported consequence), 2024-10-11 to
2025-12-31, among records with observed R_d >= 1. Fitter validated against statsmodels OrderedModel (point estimates
agree to 1e-4 on every primary fit) and sklearn; per-record exposure recomputed from raw files matches the placement
for 100% of primary records.
Records 5,456: S0 4,023, S1 1,053, S2 256, S3 62, S4 62; "unknown" 0 (NCEI writes 0.00K, never blank - as anticipated).
28 WFOs meet the 0.00K exclusion rule (>= 20 no-casualty records, >= 90% 0.00K); median WFO share 85%.
| d | n (S3+S4) | ordinal log R coef (95% CI) | PO check | primary after PO: S>=3 logit (95% CI) | [2] within-storm tau (90% CI), clusters | [3] dose shape (mean rank by R quartile) | [4] FFG tertiles | [5] robustness | PASS |
|---|---|---|---|---|---|---|---|---|---|
| 1 h | 2,662 (S3/S4 see file) | +0.014 (-0.45, +0.51) | fails (cut slopes -0.06 / +0.61 / +1.86 / +1.44) | +1.86 (+0.68, +3.08) ok | -0.006 (-0.11, +0.10), 91 - **fail** | 1300 / 1365 / 1406 / 1254, reversal 2.3 SD - **fail** | -0.11 / -0.04 / +0.02 - **fail** | 4 of 6 positive - ok | **no** |
| 3 h | 3,465 (54 + 50) | +0.243 (-0.19, +0.72) | fails (+0.13 / +0.90 / +2.35 / +1.55) | +2.35 (+1.29, +3.28) ok | +0.117 (+0.04, +0.20), 118 - ok | 1710 / 1767 / 1773 / 1682, reversal 1.15 SD - **fail** | +0.37 / -0.75 / +0.79 - **fail** | 5 of 6 - ok | **no** |
| 6 h | 3,248 | +0.004 (-0.47, +0.53) | fails (-0.13 / +0.86 / +2.05 / +1.39) | ok (CI > 0) | +0.043 (-0.04, +0.13), 121 - ok (direction; limited evidence) | 1634 / 1613 / 1640 / 1611 - **fail** | -0.24 / -1.59 / +0.93 - **fail** | 3 of 6 - **fail** | **no** |
**STAGE A: NEGATIVE.** No duration passes; none is confidently negative; none inconclusive. **Under the frozen rule,
the consequence-axis line ends here (no Stage B).**
Recorded, not part of the verdict and not to be used to reopen it:
- In all three durations the proportional-odds assumption fails the same way: the log R slope is ~0 at S >= 1 and
  rises to +1.9 to +2.3 at S >= 3. The composite ordinal coefficient is near zero; the association, where present, is
  at the consequential end only (injury / death / >= $1M), which rests on 104-124 S3 / S4 records. Consistent with the
  0.00K encoding diluting the low end (S0 + S1 merged sensitivity: +0.67 / +1.00 / +0.95, CI > 0 at 3 h and 6 h;
  reported, not scored) and with the secondary any-injury-or-death logit slopes (+1.50 / +1.54 / +1.42).
- Text ambiguity flagged during the run (before the 3-h and 6-h results): after a PO failure the S >= 3 logit replaces
  the ordinal coefficient "in criterion 1" only; criteria 3-5 were applied as written (composite rank, ordinal
  coefficient). Recomputing them on the S >= 3 outcome after seeing these results would be post hoc; not done.
- Regions (ordinal, primary sample): MDWST positive with CI > 0 at 1 h and 3 h, SE at 3 h; NE negative point estimates
  at 1 h and 6 h. Q vs R held-out log score: R marginally higher at every d (differences ~0.001-0.002 per record).
  Across-storm Spearman (cluster gridded max R vs fraction S3 / S4): +0.14 / +0.18 / +0.23 (descriptive).
- Not run (secondary, outside the verdict): FFW outcome, recorded-yield curve, 2026 provisional sample.
Any further consequence work would be a new question with its own pre-registration on independent data (e.g. the
2026 NCEI records when published), decided by the forecaster - not a continuation of this test.

**Section 88 closed (forecaster, 2026-11-02).** Stage A is closed as negative; Stage B is not run. The association at
the severe-impact end (S >= 3) stays a documented observation, not an operational finding, and supports no impact-
severity adjustment in the ERO system. Data and code are kept as completed research: data/raw/stage4_01h (hourly
Stage IV with manifest), data/raw/census_cenpop, data/processed/s88 (gridded R fields, objects, placement, Stage A
tables), scripts/st4_hourly.py and scripts/s88/. Reopening requires a genuinely new, pre-registered hypothesis tested
on independent data.

## 89. D2b audit (Dakotas 11/02 concern) and a held-out test of a narrower hypothesis — frozen 2026-11-03 (time in the commit), before any audit result
**Decisions (forecaster, 2026-11-03):** sample architecture approved (draft output/s89_draft.md at 584c8c8); Step 1
audit authorized; **Step 2 not authorized until its complete test protocol is frozen**; even a positive Step 2 supports
only further consideration of a narrower D2b doctrine - it establishes a consequence difference, not the correct
operational category, and never by itself justifies a live Marginal ceiling. **Section 84 stays frozen and
independent**; no valid day after 2026-10-04 enters any statistic here. Nothing live changes.
**Samples (fixed):** A = live-model out-of-sample rows, Days 1-3, valid 2025-07-02..2026-10-04 (sections 80-83 rows) -
discovery / audit only, never confirmation (section 83 already examined these data). B = GEFSv12 reforecast 2007-10..
2019-06, cool season, Days 1-3 (refcst68_rows, refcst70_base_p) - held-out test. C = live D2b-governed cases after
2026-10-04 - case log in AUDIT_CASES.md only, never pooled.
**Qualifications (forecaster):**
1. B has warning truth only, no FFG / UFVS coverage truth. A positive B result supports a regime-warning relationship;
   it does not show lower impacts at equivalent rainfall coverage - which matters for any Marginal-ceiling question.
2. FFW issuance partly depends on rainfall relative to FFG, so the B outcome is not independent of the meteorological
   inputs. Held-out years give independence from earlier analyses, not from this measurement limitation. Stated with
   every B result.
3. Step 2's full protocol - estimand, matching procedure, minimum effective storm count, bootstrap method, pass
   threshold - is frozen before any B outcome is read.
4. Storm systems are the independent units; grid-cell rows are not. Reports lead with storm counts and storm-level
   uncertainty.
**Step 1 (audit, sample A, descriptive) - specification:**
- Base filter (as section 83): Days 1-3, pre-rule score >= .15, CAPE and rate known, not Pacific (WEST west of 117W),
  not HIGH-exempt. **G** = D2b-governed (low rate and CAPE < 50; checked equal to doctrine_gate.gates' conv mask).
  **N** = base-filter rows not in G. Secondary contrast: N_low = low-rate rows with CAPE >= 50 (isolates CAPE).
- Truths, kept apart: coverage - FFG (ufvs_ffg_masked, layer 0 of ufvs_layers79) and v2w; impact - FFW or reports
  (impact_gate.impact_labels).
- Estimand per truth and pre-rule score stratum (.15-.25, .25-.40, >= .40): O/E of the pre-rule score in G and in N
  (observed events / summed score), and the ratio O/E_G / O/E_N; mean score per group reported (matching by O/E plus
  the reported means).
- Storm systems: connected components over unique (valid date, cell) of G union N, linking 8-neighbour cells on the
  same valid date and the same or neighbouring cell on consecutive valid dates; every lead's row at a cell-date shares
  its system. Uncertainty: storm-block bootstrap, 5,000 resamples, seed 89, 90% intervals.
- Reported: storm counts (all, G, G with >= 1 impact event) per stratum; by region (NE, SE, MDWST, PLAINS, WEST east of
  117W) and season (warm May-Sep, cool Oct-Apr); Days 1-3 pooled and per day.
- Output: a written narrower hypothesis for Step 2, or a statement that the audit does not support one.

**89 Step 1, storm-definition problem found before any outcome was read (2026-11-03).** The frozen storm definition
(3-D connected components over the whole period) chains persistent regimes: one system holds 29.3% of all rows and
21.3% of G rows, spanning 65 valid days - unusable as a bootstrap block (qualification 4). The first run had already
written its report when it was stopped; that report and its log are sealed unread in output/sealed/
(audit89_v1_UNREAD*). Truth-free diagnostic of alternatives (sizes only, AUDIT89_DIAG): 7-day calendar blocks - 929
systems (128 with G), largest 4.4% of rows / 8.9% of G rows; 3-day blocks - 1,147 (146), 2.3% / 9.0%; same-day only -
1,951 (185), 0.9% / 5.8%. Awaiting the forecaster's choice; recorded as a dated amendment before the audit is rerun.

**89 Step 1 amendment S1 (forecaster, 2026-11-03) — frozen before any outcome is read.** *Original:* storm systems =
3-D connected components over the whole period. *Rejected because* it chained persistent regimes (one system 29.3%
of rows, 21.3% of G rows, 65 valid days), unacceptable as a bootstrap block. *Primary now:* connected components
(same 3x3x3 connectivity) within fixed 7-day calendar blocks counted from the first valid date - largest system 4.4%
of rows, 8.9% of G rows. This is a practical resampling unit, not a claim that each block is one meteorologically
independent storm (storms can cross block boundaries; separate systems can share a block). *Sensitivities, reported
only and never selected by result:* 3-day blocks and same-day-only components. The sealed first-run output
(output/sealed/audit89_v1_UNREAD*) is excluded from all analysis. Sample B stays closed until the Step 2 hypothesis
and complete test protocol are frozen.

**89 Step 1 result (audit, sample A, descriptive; run 2026-11-03 with amendment S1; output/audit89.txt).** Discovery
only - section 83's rows - not confirmation. Population check passed. 146,933 rows over 364 valid days; G 3,394 rows
(D2b-governed), N 143,539; 929 storm systems (7-day blocks), 128 with G rows; largest system 4.4% of rows, 8.9% of G.
O/E of the pre-rule score, G vs N, ratio with storm-block 90% interval, per stratum .15-.25 / .25-.40 / >= .40:
| Truth | G O/E | N O/E | ratio G/N [90%] | G storms (with event) |
|---|---|---|---|---|
| FFG coverage | .58 / .62 / .73 | .77 / .81 / .81 | .76 [.53, .99] / .76 [.34, 1.14] / .90 [.39, 1.26] | 126 (41) / 61 (26) / 22 (12) |
| v2w coverage | .79 / .81 / .96 | 1.05 / 1.02 / .95 | .76 [.58, .94] / .79 [.44, 1.12] / 1.01 [.58, 1.31] | 126 (51) / 61 (30) / 22 (14) |
| Impact (FFW or reports) | .20 / .14 / .11 | .71 / .73 / .74 | **.28 [.19, .39] / .19 [.12, .28] / .15 [.06, .27]** | 126 (26) / 61 (12) / 22 (7) |
Unchanged against N_low (low rate, CAPE >= 50) and under the 3-day and same-day storm sensitivities (impact ratios
.27-.28 / .18-.19 / .15). Impact ratio below 1 in every region with G rows (NE .10-.16, MDWST .24-.28, PLAINS
.07-.23, WEST .15-.22; SE too small), both seasons (warm .06-.26, cool .23-.39) and all three leads. Coverage
differences are smaller and mixed: FFG ratio below 1 in NE / MDWST / PLAINS and the cool season, near or above 1 in the
WEST and the warm season.
**Reading:** at matched pre-rule probability, D2b-governed cells verify on rainfall coverage modestly less than other
cells (FFG / v2w ratio ~.75-1.0, intervals mostly including 1 above the lowest stratum), but their flash-flood impact
rate is about one-fifth (ratio .15-.28, every interval well below 1, on 45 G storms with an impact event in total). The
consequence gap is much larger than the coverage gap. Implied impact rates in G: ~4% (.15-.25), ~4% (.25-.40), ~6%
(>= .40) - against ~13-38% in N. This restates section 83's gradient in Slight-specific, storm-grouped form.
**Candidate narrower hypothesis for Step 2 (not frozen; protocol to be agreed):** at matched probability, low-CAPE /
low-rate (D2b-regime) cells have a lower flash-flood warning rate than other cells. Sample B can test the warning side
only (qualification 1) and FFW depends partly on QPE vs FFG (qualification 2). Sample B remains closed.

**89 Step 2 design problem found before freezing (2026-11-03; no Sample B outcome read).** Sample B's stored base
probability (refcst70_base_p, section 68's model) is a leave-one-season-out LightGBM trained **on FFW truth** with
`cape` and `apcp_peak6` among its features (scripts/refcst68.py FEATS). It therefore already prices the regime's
lower warning yield: O/E of FFW against that score is near 1 for regime and non-regime cells by construction, so the
proposed estimand would be biased toward the null and the test uninformative. Its scale (FFW prevalence 0.4%) also
makes the .15 / .25 / .40 bands meaningless - section 70 used the top 3% of the score instead. Sample A's score, by
contrast, is the live Layer 1 trained on rainfall-based UFVS truth, not impacts. Protocol not frozen; redesign of B's
score pending the forecaster's decision.

## 89 Step 2. Held-out test on Sample B — protocol FROZEN 2026-11-03 (time in the commit), before any Sample B warning outcome is read
**Decision (forecaster, 2026-11-03):** use a rainfall-trained score for B; the stored FFW-trained score is unsuitable.
This is a **new Sample B experiment**, not a replication of section 70's score analysis. **Question:** among cells
given comparable probabilities of exceeding a rainfall threshold by a model trained on rainfall verification, do
D2b-regime cells have lower flash-flood warning yield than other cells? It does not test whether rainfall is forecast
equally well in the two groups. Section 84 untouched; **no operational change follows from a pass** (a pass supports
further consideration of a narrower D2b doctrine only).
**B1. Rows.** refcst68_rows (GEFSv12 reforecast, valid 2007-10-01..2019-06-04, cool season as stored), Days 1-3,
CONUS land cells; Pacific cells (WEST west of 117W) excluded as in the live gate.
**B2. Rainfall target (score training truth and coverage outcome).** ERO day (12Z-12Z) of the row's valid date, local
Stage IV daily files (data/processed/stage4/st4_<D>.npz: q24, q6 = max of the four fixed 6-h blocks). Pixel hit =
q24 > max(ARI5_24, 25.4 mm) or q6 > max(ARI5_6, 25.4 mm), with ARI5 from data/processed/stage4/ari5_empirical.npz -
exactly ero.stage4.exceedance_points' rule. Cell target = 1 if any hit pixel lies within 40 km of the 0.5-degree cell
centre. Missing: no Stage IV file for the day -> row excluded; < 80% of the HRAP pixels within 40 km valid (finite q24
and finite ARI) -> row excluded. Note: ARI5 was estimated from 2002-2024 Stage IV, which includes B's years - a
climatological threshold, no warning information.
**B3. Predictors (forecast-time only).** section 68's FEATS: apcp_mean24, apcp_max24, apcp_peak6, apcp_f1in, ivt,
cl_speed, upslope, cape, pwat (GEFSv12 reforecast member statistics), lat, lon, elev, doy_sin, doy_cos, day. No Stage
IV, warning or post-event variable. apcp_peak6 is the forecast member-mean peak 6-h APCP (not Stage IV).
**B4. Score.** LightGBM with section 68's PARAMS (seed 0, deterministic), objective binary on the B2 target;
leave-one-season-out (season = Oct-Jun; every row scored by a model that never trained on its season). Fold manifest:
rows and positives per fold, model sha256, score array sha256. Reproducibility: the whole fit repeated with seed 0
must reproduce the scores exactly (max |diff| = 0); a seed-1 fit is reported (score correlation, band agreement).
**Calibration check** (rainfall target, outcome-free for warnings): pooled O/E of the B2 target in each band within
[0.80, 1.25], and per held-out season band O/E reported (median, IQR). Pooled band O/E outside the range -> STOP,
INCONCLUSIVE (the bands' scale is not reliable). Reproducibility failure -> STOP, INCONCLUSIVE.
**B5. Groups.** Score >= .15. G (regime) = day-max CAPE < 50 J/kg and forecast member-mean peak 6-h APCP < 25.4 mm (the
section 70 / live low-rate convention); N = all other rows with score >= .15. Bands on the B4 score: .15-.25, .25-.40,
>= .40.
**B6. Blocks.** Deterministic 7-day temporal blocks counted from 2007-10-01 (B's first valid date; the same
first-valid-date anchoring as sample A). All rows and warnings in a block stay together; blocks are never connected
across boundaries. Called 7-day blocks, not storms. Reported: eligible blocks, blocks with G rows, blocks with G
warnings (the last only at the support gate).
**B7. Common support (outcome-free; before any warning is read).** Every band needs >= 10 blocks with G rows and >= 10
blocks with N rows. If any band fails -> STOP, INCONCLUSIVE (no band is dropped from the estimand).
**B8. Standardization weights (outcome-free; frozen at this step):** w_b = (n_G,b / N_G + n_N,b / N_N) / 2 on rows, from
the B4 score and B5 regime only. Recorded before the support gate.
**B9. Support gate (the single outcome-derived count before the analysis):** (i) blocks with G rows >= 40 (no outcome);
(ii) then the number of G blocks containing >= 1 FFW >= 20. Comparison-group counts reported. If (i) or (ii) fails ->
STOP, INCONCLUSIVE; nothing else about warnings is read.
**B10. Estimand.** Per band, O/E_X,b = (FFW events) / (summed B4 score) for X = G, N. Standardized S_X = sum_b w_b O/E_X,b;
primary = S_G / S_N. Secondary (reported): unstandardized aggregate O/E ratio; the same standardized ratio on the B2
rainfall target (Stage IV / ARI coverage - built from the same Stage IV used to train the score, so not independent of
score construction, and not FFG or UFVS coverage); by region and lead (point estimates).
**B11. Uncertainty.** 5,000 bootstrap replicates of the 7-day blocks, seed 8902; 90% interval = 5th-95th percentiles.
**B12. Verdict.** PASS: 90% upper bound of S_G / S_N < 0.70 and the band ratio O/E_G,b / O/E_N,b < 1 (point) in every
band with >= 10 G blocks - a consistency requirement, not separately powered tests (band intervals reported, not
required to exclude 1). FAIL: support passed, criteria not met. INCONCLUSIVE: any STOP above.
**B13. Limitations (stated with every result):** cool season only; FFW issuance partly depends on radar QPE vs FFG, so
the outcome is not independent of the meteorological inputs; B's rainfall coverage is Stage IV / ARI, not FFG / UFVS,
and is not independent of the score; a pass shows a warning-yield difference, not equal operational rainfall
coverage and not the correct operational category.

**89 Step 2, warning-free stages (run 2026-11-03/04; output/s89b.txt; no FFW value read).** B2 target: 2,967 valid
days (158 without Stage IV), 11.06M valid cell-days, 0.63% positive. B4: 24,962,281 Days 1-3 rows, 12 held-out
seasons, 146,632 positives; seed-0 refit identical (max |diff| 0, score sha256 6d9c3c5c...); seed 1 correlation .968,
band agreement .996. Calibration (pooled target O/E by band): .983 / 1.002 / .943 - all within [0.80, 1.25]; per-season
medians .949 / .980 / .893. B5: G 58,784 rows, N 101,493 (score >= .15). B6: 400 eligible blocks, 397 with G, 370 with
N. B7 common support: G / N blocks per band 397 / 368, 356 / 331, 265 / 239 - passes. B8 weights frozen: .6274 /
.2614 / .1113. B9(i): 397 G blocks >= 40 - passes. Next: B9(ii) and B10-B12 (reads FFW) only on the forecaster's go.

**89 Step 2 outcome (run 2026-11-04, code 94c82c2 committed before it ran; output/s89b.txt). Truth: FFW (IEM storm-based
warnings as stored in refcst68_rows), GEFSv12 reforecast cool seasons 2007-10..2019-06, Days 1-3, cells with
rainfall-trained score >= .15.**
- B9(ii) support: 132 G blocks with >= 1 FFW (>= 20 required); comparison 232 of 370 N blocks.
- **Primary: standardized FFW O/E ratio G / N = 0.129 (90% 0.103 to 0.156).** Unstandardized 0.119 (0.091 to 0.151).
  Bands: .142 (.115-.170) / .108 (.084-.136) / .108 (.048-.180), all < 1.
- **B12 VERDICT: PASS** (upper bound 0.156 < 0.70; band ratios < 1 in all three bands, 397 / 356 / 265 G blocks).
- Secondary, Stage IV / ARI coverage: standardized ratio 0.995 (0.920 to 1.075); bands 1.005 / .951 / 1.052 - at equal
  rainfall-exceedance probability the two groups verify on rainfall alike (not independent of the score, and not FFG /
  UFVS coverage).
- Breakdowns (point): regions NE .36, SE .73, MDWST .41, PLAINS .29, WEST .21; Days 1 / 2 / 3 .11 / .13 / .16.
**Qualification recorded with the verdict (not used to change it):** 83% of G rows are WEST (48,733 of 58,784; cool-
season low CAPE is common there), while N is mostly eastern, and the protocol did not stratify by region. The pooled
0.129 is below every single-region ratio, so part of it is region composition. Within every region the ratio is still
below 1, but the effect is weaker outside the West (SE .73, MDWST .41, NE .36, PLAINS .29). Limitations B13 apply
(cool season only; FFW depends partly on QPE vs FFG; Stage IV / ARI coverage not FFG / UFVS and not independent of the
score; B's regime broader than the live gate's typical use).
**Reading, per the forecaster's decision:** a held-out, independent-years result that, at matched rainfall-exceedance
probability, low-CAPE / low-rate cells carry far lower flash-flood-warning yield while verifying on rainfall about
equally - consistent with the Step 1 audit (A: impact ratio .15-.28, coverage ratio ~.76-1.0). It supports further
consideration of a narrower D2b doctrine (a consequence difference), not a live Marginal ceiling or any operational
category by itself. Section 84 untouched. No live change.

**89 Step 2 regional addendum (reported only, not part of the B12 verdict; forecaster's request 2026-11-04;
`python -m scripts.s89b regions`).** Standardized FFW ratio per region, frozen weights, 7-day blocks, 5,000 replicates,
seed 8902: NE .363 [.274, .479]; SE .728 [.544, .933]; MDWST .410 [.288, .570]; PLAINS .290 [.199, .408]; WEST .208
[.116, .306]. Regime blocks with an FFW per band: NE 44 / 24 / 7, SE 39 / 30 / 13, MDWST 29 / 21 / 3, PLAINS 24 / 13 / 4,
WEST 27 / 24 / 16. The pooled PASS is West-dominated and does not by itself validate any regional change.

**D2b consequence note implemented (forecaster's go 2026-11-04; commit 269ed5f pushed 2026-11-04 02:25Z).** Display
only, in the map's click / hover readout (forecaster's choice; no map layer or annotation): shown for governed D2b
cells inside the scope grid (`note_scope` in each map JSON: region codes NGP, SGP, MDWST, NE, and ROCK / SW east of
117W; SE and Pacific excluded), wording as approved. No probability, category, threshold or forecast-generation change.
**Effective date: the first public map build after the push - the 07:05Z nightly of 2026-11-04 (00Z 11/04 run),
re-exporting the archived runs too.** For verification, forecasts are "note visible" from that build on; WPC
issuances before it could not have seen the note. Region codes follow the project's CSU-MLP approximation, in which
"NE" covers everything east of 84W - including peninsular Florida, eastern Georgia and the Carolinas - and "SE" is the
Gulf / Deep South west of 84W; the note's scope follows the evidence's codes.

## 90. Tier A non-inferiority check (Marginal ceiling .14 vs current Slight ceiling .39; D2b-regime cells, Plains / Midwest / Northeast, Days 1-3, Oct 1 - Apr 30) — margins and power design fixed 2026-11-04 (time in the commit), before the power analysis is run
Draft: output/s90_draft.md. **Margins (forecaster, set before any power computation; never relaxed using sample A's
observed effects):**
| Measure | Max acceptable degradation | Failure criterion |
|---|---|---|
| Slight-level impact detection POD (events in p >= .15) | 5% relative loss | P(POD ratio candidate / current < 0.95) >= 80% |
| Slight-level FFG-coverage detection POD | 5% relative loss | P(POD ratio < 0.95) >= 80% |
| Impact fair BSS | 0.002 absolute | P(delta BSS < -0.002) >= 80% |
| FFG-coverage fair BSS | 0.002 absolute | P(delta BSS < -0.002) >= 80% |
Truths: impact primary = FFW + flash-flood reports (as section 71); coverage primary = ufvs_ffg_masked. Reported
sensitivities: impact + areal Flood Warning; v2w. Diagnostics (CSI, false alarms, firing frequency, pre-cap bins)
reported, never added as pass criteria. **Regional:** the pooled Tier A population and each region (fr.region codes
PLAINS, MDWST, NE - frozen mapping, scripts/fit_v12r.group_of) are evaluated separately; each region must have
adequate support and pass both truth dimensions before its ceiling can be considered; a partial result authorizes no
three-region rule (a narrower regional adoption would need explicit approval). Section 90 may overlap section 84's
dates; it is a separate analysis (own hypothesis, data products, frozen protocol) and never modifies section 84.
**Power analysis (authorized):** sample A (live history 2025-07-02..2026-10-04; its cool season Oct 2025 - Apr 2026)
for design only, not confirmation; paired current vs candidate on the same rows; 14-day valid-date blocks (section
71); accrual per region; simulated prospective durations of 1-4 cool seasons; operating characteristics under three
scenarios - none (delta BSS 0, POD retention 1.00), small inside margins (-0.001, 0.975), material (-0.004, 0.90);
target >= 80% probability of failing the material scenario, with the pass probability under none and small reported;
the weakest-supported region sets the duration and minimums. Limitation stated with the result: one cool season gives
within-season block variability only, not between-season variability. No Tier A category change until the
prospective validation passes and is separately approved.

**90 power analysis result (run 2026-11-04, scripts/s90_power.py, output/s90_power.txt; sample A, design only).**
Sample A's cool season: 163 valid days, 12 fourteen-day blocks per region. Operating characteristics of the frozen
failure rules (block resampling of sample A, scenarios imposed as shifts; normal approximation to the 80% rule):
- **PLAINS:** P(fail | material) >= 80% on all four measures needs **2 seasons** (FFG-coverage BSS 76% at 1 season, 89% at 2,
  95% at 3); P(fail | none or small) <= 2%. Per season: 12 blocks, 9 impact-event blocks, 11 FFG-event blocks.
- **MDWST:** 1 season suffices (material 90-100%; none / small <= 3%). Per season: 12 blocks, 9 / 11 event blocks.
- **NE:** **not reachable within 4 seasons** - material-scenario failure probability 15-37% at 4 seasons; and P(fail | none)
  7-22% (block SEs ~10x the other regions: 291 impact events and 7 impact-event blocks in the season). The NE cannot
  be validated by this design in a practical window.
- Pooled Tier A: 1 season.
Exploratory only (discovery data, not used for margins or design): observed candidate-minus-current fair BSS was
positive in every region and truth; POD ratios .99 (PLAINS / MDWST) but NE FFG-coverage POD ratio .783 (P(< .95) 98%)
and impact .897 - the NE is also where the candidate removes the most Slight-level coverage detections (314 -> 246).
Limitation: one cool season - within-season variability only; between-season variability is not represented, so
these durations are a planning guide, not a precise end date.

**90 20-block design check (forecaster's condition, run before freezing; design only).** P(fail | material) at exactly
20 blocks: PLAINS impact BSS 98% / POD 100%, FFG-coverage BSS 86% / POD 100%; MDWST 99% / 100%, 98% / 100%; P(fail |
none) 0% and | small <= 1% in both. All four measures >= 80% in the Plains -> the 20-block floor is retained. (NE at 20
blocks: 15-29%.)

## 90 protocol — FROZEN 2026-11-04 (time in the commit), before any prospective outcome exists (forecaster's approval 2026-11-04)
**Scope:**
| Region (fit_v12r.group_of) | Treatment | Possible outcome |
|---|---|---|
| PLAINS | Oct 1 - Apr 30, Days 1-3 | independently eligible for Marginal-ceiling consideration |
| MDWST | Oct 1 - Apr 30, Days 1-3 | independently eligible for Marginal-ceiling consideration |
| NE | **not testable in this window** (power analysis: excessive uncertainty; exploratory coverage loss) - not a FAIL | no category change; Slight ceiling and consequence note unchanged |
| Tier A pooled (PLAINS + MDWST, NE reported) | reported only | cannot authorize adoption |
**Products:** current = live 00Z issued first guess, Days 1-3 (D2b .39 ceiling); candidate = the same with governed D2b
cells in PLAINS / MDWST, valid Oct 1 - Apr 30, at min(pre-rule probability, .14), then the unchanged HIGH gate and
small-area rule. The experimental afternoon T1+Q product is excluded. Computed counterfactually each night from the
archived run (scripts/s90_log.py); nothing published.
**Window:** start = the first complete eligible 00Z forecast after this freeze with logging running; period 1 = the rest
of the 2026-27 cool season through 2027-04-30; period 2 = 2027-10-01..2028-04-30; **fixed end 2028-04-30** (last valid
date); final analysis once verification is mature (~mid-May 2028). No early stopping; no extension without a formal
amendment.
**Truths:** impact primary = FFW + flash-flood reports (impact_gate.impact_labels, as section 71); coverage primary =
ufvs_ffg_masked (final UFVS). Reported: impact + areal Flood Warning; v2w; and every result split before / after the
consequence note's effective date (2026-11-04 07:05Z build) - the whole window is after it. Warning issuance can respond
to the note; the impact truth includes FFW, so this is stated with every impact result.
**Measures and failure criteria (unchanged):** per region, 14-day valid-date blocks; delta fair BSS (candidate - current)
on each truth - fail if P(delta < -0.002) >= 80%; Slight-level POD ratio (candidate / current, events in p >= .15) on
each truth - fail if P(ratio < 0.95) >= 80%. Bootstrap: 5,000 replicates of the 14-day blocks, seed 9090.
**Support minimums per region (else INCONCLUSIVE):** valid 14-day blocks >= 20; impact-event blocks >= 14; FFG-event
blocks >= 18; impact events >= 2,200; FFG events >= 4,000; current Slight-level impact detections >= 1,250; current
Slight-level FFG detections >= 2,200 (current forecast's detections; candidate counts reported).
**Verdict per region:** PASS = support met and none of the four failure criteria triggered; FAIL = any criterion
triggered; INCONCLUSIVE = support unmet. Diagnostics (CSI, false alarms, firing frequency, pre-cap bins) and
sensitivities reported, never scored. **Adoption:** each region independently; a PASS in one region with FAIL or
INCONCLUSIVE in the other gives no multi-region rule; any narrower adoption needs a separate explicit decision. No live
change until then. Section 84 frozen and independent (date overlap disclosed).

**90 logging implemented (2026-11-04; scripts/s90_log.py, nightly step after the section 84 archive).** One immutable
record per init (output/live/<init>/s90_log.npz + s90_log_meta.json; never rewritten once present), carried in the
cloud state with the archive. Rebuilds current and candidate from the archived run through the unchanged gate and
small-area rule and checks that the current rebuild reproduces the archived first guess (a mismatch fails the step and
is reported). Tested on a scratch copy of the 11/02 run: Days 1-3 reproduce exactly; 79 governed PLAINS / MDWST cells,
all Slight -> Marginal under the candidate. **Start of the prospective window: the 2026-11-04 00Z run (07:05Z nightly),
if its log reproduces; otherwise the first later init that does.**

**90 logger correction (forecaster's review 2026-11-04, before any cloud run of the logger).** The first version wrote
its record even when a lead was missing or did not reproduce, and a retry then treated the file's existence as
completion (false-success path). Fixed in scripts/s90_log.py: preflight of the run metadata and all three lead files
before anything is computed or written; the canonical record (s90_log.npz + s90_log_meta.json with status "complete")
is written only when all three leads reproduce, via temporary files with the metadata last; failed attempts and any
invalid canonical pair are kept for audit in output/live/<init>/s90_log_failed/ (unique microsecond stamps, never
overwritten); an existing record counts as done only after verify() checks status, all three lead checks and the
record's checksum against its metadata. Failure-and-retry tests on a scratch copy of 11/02: old-format record ->
quarantined and rebuilt; missing lead -> no canonical record, audit kept, retry after restore succeeds; tampered status
and tampered record bytes -> detected, quarantined, rebuilt; altered archived lead -> MISMATCH, no canonical record;
three rapid failures -> three separate audit copies. **The 11/04 run becomes the official start only after this
corrected logger writes a verified record for it with all three leads reproducing.**

**90 official start: init 20261104 (00Z 2026-11-04), recorded 2026-11-04.** Nightly run 41788731377 (finished 07:05Z,
no failed steps, run health COMPLETE, no manifest problems, no input warnings); logs/s90_log.log from the corrected
logger (e47d998 or later): "s90_log 20261104: 9 governed PLAINS / MDWST cells, category changed 9; reproduction all
three leads 'reproduces the archived first guess'; verified complete record", no FAILED line. The prospective window
runs from this init to the fixed end 2028-04-30. Consequence note and REFS layers confirmed on the public map
(20261104.json has note_scope and the p_refs fields; map built 2026-11-04 08:52Z).

## 91. Low rain-to-FFG Moderate check (TN Valley 11/03 - 11/04 and KC / SE KS 11/02 busts) — protocol FROZEN 2026-11-05 (time in the commit), before any outcome is computed
**Motivation (forecaster, 2026-11-04):** two clear Moderate busts in a row. The 00Z 11/04 Day 1 Moderate over middle
TN had peak 6-h AI rain / 6-h FFG 0.24-0.29, and so did the 11/03 repeat. That makes the KC / SE KS case the second
pattern of this kind (AUDIT_CASES). The forecaster's view is that two cases are not enough on their own, but are worth checking
for a change that could be made now. **Question:** on sample A, do cells the live first guess puts at Moderate
(>= .40) while the AI rainfall guidance is far below FFG verify at Moderate rates, or only at Slight rates?
Discovery data, chosen because of the cases. The motivating cases are post-10/04 and are not in sample A. Section 84
is not touched. **Nothing goes live from this section.** A pass is a proposal to the forecaster only. It would then
need a doctrine decision and a prospective log in the style of section 90.
**91.1 Rows.** The early_detect out-of-fold cache (sample A, valid <= 20261004), Days 1-3, land cells, built as in
scripts/s90_power.py:
- pre-rule = ec_instability.deployed(...);
- current = pre-rule with the live D2b ceiling (doctrine_gate conv cells at min(p, .39)).
**91.2 Ratio.** r = fmax(r_aifs_pk6, r_ag_pk6), the map's "Peak 6-h AI rain / 6-h FFG". A row with r missing is not
eligible.
**91.3 Candidate.** Low-ratio Moderate (LRM) rows are current >= .40 and r < t, excluding the Model B HIGH-exempt cells
(doctrine_gate HIGH_TAU rule: day d, sev >= tau_d, pre-rule >= .40). Candidate = current with LRM rows at .39 (Slight
ceiling). Thresholds t in {.25, .35, .50}, declared now. The Pacific is not excluded, so the West is reported
separately.
**91.4 Truth.**
- Primary: ufvs_v2w_masked cell labels (the model's calibration truth).
- Secondary, reported only: FFG-coverage layer (ufvs_layers79 Z[:, 0]) and impact labels (impact_gate.impact_labels).
**91.5 Measures** (per t, Days 1-3 pooled, also by day and region):
- (a) O = observed v2w frequency in LRM rows, against their mean forecast;
- (b) the same for Moderate rows with r >= t (contrast);
- (c) delta Brier (candidate - current) over all eligible Days 1-3 rows;
- (d) Moderate-level hits lost: v2w events in LRM rows, as a share of v2w events in all current >= .40 rows.
**91.6 Uncertainty.** 7-day valid-date blocks anchored on the first valid date. Block bootstrap with 5,000 replicates,
seed 9191, one-sided 90% bounds.
**91.7 Decision rule.**
- A threshold t PASSES if all three hold:
  - (i) support: >= 200 LRM rows in >= 20 blocks;
  - (ii) the upper 90% bound of O in LRM rows is < .40;
  - (iii) the upper 90% bound of delta Brier is <= 0.
- Selection: the largest t that passes and whose smaller thresholds also pass.
- None passing: no change proposed, and the cases stay logged.
- Seed check: rerun with seed 9192. The selection must be identical, or the result is INCONCLUSIVE.
- The 11/02 KC / SE KS and 11/03 / 11/04 TN cases are reported for the selected t, as illustration only.
**91 result (2026-11-05; output/s91_seed9191.txt, seed check s91_seed9192.txt): FAIL at every threshold. No change
proposed.**
- Sample A has 16,416 non-exempt current-Moderate rows (v2w frequency .497 against a mean forecast of .523).
- A low ratio is the normal state of a Moderate cell, not a marker of busts.
- Seed 9192 makes the same selection (None).

| t | Share of Moderate rows with r < t | v2w freq, r < t (90% upper) | v2w freq, r >= t | Delta Brier (90% upper) |
|---|---|---|---|---|
| .25 | 73% | .465 (.482) | .584 | +.000026 (+.000045) |
| .35 | 91% | .482 (.499) | .652 | +.000055 (+.000079) |
| .50 | 98% | .494 (.509) | .689 | +.000077 (+.000106) |

- Low-ratio Moderate cells verify near Moderate rates (O/E .93-.95), so lowering them to Slight worsens Brier.
- FFG coverage does separate the two groups: r < .25 gives .38 against .51. Impact frequency does not (.38 against .36).
- Lowest regional frequencies for r < .25: SE .41 and WEST .41. MDWST .44, PLAINS .52, NE .55.
- The TN and KC busts are therefore not explained by rain-to-FFG ratio alone. Untested candidates are storm motion /
  training (cl_speed, corfidi in the frame) and antecedent soil.

## 92. Fast-motion Moderate check (follow-up to 91; the forecasters' storm-motion / training reasoning in the KC and TN busts) — protocol FROZEN 2026-11-05 (time in the commit), before any outcome is computed
**Question:** on sample A, do cells the live first guess puts at Moderate verify at only Slight rates when the system
is fast-moving? The forecasters argued this for KC / SE KS (storm motions 40-60 kt, limited training) and for TN
(progressive line). Discovery data. **Nothing goes live**; a pass is a proposal to the forecaster only.
Everything is as in section 91 except the stratifier:
- rows, current product, HIGH exemption, truths, measures (a)-(d), blocks, bootstrap and seeds (9191, check 9192)
  are unchanged;
- (a) and (b) compare Moderate rows that are fast (F) against Moderate rows that are not fast, instead of by r.

**92.1 Measures, both declared now** (GEFS ensemble mean, section 34's ne_fix definitions, frame columns, m/s):
- M1 = cl_speed, the mean 700/500/300 hPa wind speed (cloud-layer steering);
- M2 = corfidi, |cloud-layer wind - 850 hPa wind| (a Corfidi-type propagation proxy; larger = less back-building).
A row is eligible if the measure is finite.
**92.2 Candidate.** Fast-Moderate rows are current >= .40, measure >= T, and not HIGH-exempt; they are set to .39.
- M1: T in {15, 20, 25} m/s (~29 / 39 / 49 kt).
- M2: T in {10, 15, 20} m/s.
**92.3 Decision.**
- A (measure, T) PASSES on section 91.7's criteria (i)-(iii): >= 200 rows in >= 20 blocks, O upper 90% < .40, and
  delta Brier upper 90% <= 0.
- Within a measure, the selected T is the lowest passing T such that every higher T also passes.
- If both measures select a T, the one with the more negative delta Brier point estimate is preferred, and both
  are reported.
- None passing: no change proposed.
- Seed 9192 must reproduce the selection, otherwise INCONCLUSIVE.
- Day, region, the FFG-coverage and impact truths, and the share of Moderate-level hits lost are reported.
**92 result (2026-11-05; output/s92_seed9191.txt, seed check s92_seed9192.txt): FAIL for both measures at every
threshold. No change proposed.** Seed 9192 makes the same selection (None for both). In sample A, fast-moving Moderate
cells verify at Moderate coverage rates, the same as slow ones.

| Measure >= T | Share of Moderate rows | v2w freq fast (90% upper) | v2w freq not fast | Delta Brier (90% upper) | Impact freq fast / not fast |
|---|---|---|---|---|---|
| cl_speed 15 | 52% | .499 (.521) | .495 | +.000049 (+.000071) | .363 / .392 |
| cl_speed 20 | 31% | .499 (.527) | .496 | +.000031 (+.000050) | .354 / .387 |
| cl_speed 25 | 20% | .529 (.562) | .489 | +.000026 (+.000043) | .351 / .383 |
| corfidi 10 | 57% | .500 (.520) | .494 | +.000053 (+.000077) | .354 / .408 |
| corfidi 15 | 31% | .504 (.531) | .494 | +.000034 (+.000053) | .333 / .397 |
| corfidi 20 | 15% | .516 (.557) | .494 | +.000018 (+.000034) | .325 / .386 |

Among Moderate rows, cl_speed has a median of 15.3 m/s and corfidi 11.1 m/s.
The secondary readings (not decision criteria) are:
- Impact frequency is consistently lower in fast Moderate rows, by 3-8 points, with the largest gap at the corfidi
  thresholds. FFG coverage does not differ.
- Small regional subsets with low fast frequencies: NE corfidi >= 20 .34 (n 102); SE corfidi >= 15 .36 (n 364).
  These are exploratory only.

Reading: across sample A, storm motion does not separate Moderate cells by rainfall exceedance. If it matters, it
matters on the consequence side (fewer impacts per exceedance). That belongs on the consequence axis, not as a
category rule from this test. Sections 91 and 92 together leave the KC and TN busts unexplained by any single
forecast-time stratifier available. Antecedent soil is untested; it needs a soil-moisture source. The busts stay
logged as cases.

## 93. Dry-antecedent Moderate check (follow-up to 91 / 92; antecedent soil was the forecasters' remaining reason in the TN busts) — protocol FROZEN 2026-11-05 (time in the commit), before any outcome is computed
**Question:** on sample A, do current-Moderate cells on dry ground verify at only Slight rates? Discovery data.
**Nothing goes live**; a pass is a proposal to the forecaster only.
Everything is as in section 92 (rows, current product, HIGH exemption, truths, measures (a)-(d), blocks, seeds 9191 /
9192, criteria 91.7 (i)-(iii)) except the stratifier. The candidate sets dry Moderate rows to .39.
Context:
- Section 40b tested the same Stage IV dryness as a v2.0 model input. It was not adopted: fair BSS improved, but CSI
  missed its bar by .0007.
- This section asks a narrower category question and does not reopen 40b.
- RFC FFG already reflects soil state (high FFG on dry soils), so some of the dryness is already in the stack through
  the FFG ratios.

**Part A (local data, no download).** scripts/build_dryness grids for the row's init. The stratifier is the 30-day
Stage IV ratio R30 = exp(d30) = (s30 + 5) / (n30 + 5) (ending 12Z init - 1, 2002-2024 normal, the map's "30-day
Stage IV / normal"); R60 likewise. Measures, both declared:
- M1 = R30;
- M2 = R60.
Dry if R <= D, with D in {0.75, 0.50, 0.35}. A row is eligible if R is finite (d_missing false). Selection within a
measure: the highest D that passes such that every lower D also passes. If both measures select, the one with the
more negative delta Brier is preferred.

**Part B (only after the forecaster approves the download; design fixed now).** CPC global daily leaky-bucket soil
moisture, 0.5 degree (ftp.cpc.ncep.noaa.gov/wd51yf/global_daily). Sources:
- 2026: the as-issued daily GeoTIFFs (GeoTIFF/w.<date>.tif);
- 2025: the annual archive clim/w.2025.tif.tar.gz. These are reprocessed values, not as-issued; this is disclosed,
  and both periods are reported separately.
- Normal: clim/w.2015-2024.
Value for a row:
- the file dated init - 2 days (the as-issued lag at 00Z);
- the mean of the CPC cells whose centres lie within 0.5 degree of our cell centre;
- its percentile among the 2015-2024 values for calendar days within +-15 days at the same cell.
Dry if the percentile is <= P, with P in {30, 20, 10}. Selection and the decision rule are the same as Part A.
Part B is reported against Part A, and either passing is only a proposal.
**93 Part A result (2026-11-05; output/s93_seed9191.txt, seed check s93_seed9192.txt): FAIL for R30 and R60 at every
threshold. No change proposed.** Seed 9192 makes the same selection (None for both).

| Measure <= D | Share of Moderate rows | v2w freq dry (90% upper) | v2w freq not dry | Delta Brier (90% upper) | Impact freq dry / not dry |
|---|---|---|---|---|---|
| R30 .75 | 27% | .490 (.519) | .500 | +.000027 (+.000045) | .324 / .396 |
| R30 .50 | 14% | .523 (.560) | .493 | +.000023 (+.000039) | .345 / .382 |
| R30 .35 | 9% | .558 (.602) | .491 | +.000017 (+.000030) | .367 / .378 |
| R60 .75 | 17% | .439 (.474) | .509 | +.000003 (+.000012) | .280 / .396 |
| R60 .50 | 6% | .476 (.548) | .498 | +.000004 (+.000014) | .346 / .379 |
| R60 .35 | 2% (14 blocks) | .571 (.601) | .495 | +.000005 (+.000010) | .444 / .375 |

Among Moderate rows, both R30 and R60 have a median of 1.1.
Secondary readings (not decision criteria; exploratory):
- R60 <= .75 is the strongest dry signal in sections 91-93: v2w O/E .87, impact .28 against .40, FFG coverage .36
  against .43. Even so, it stays above the .40 bound, and the Brier change is about zero.
- It is regional:
  - lower east of the Plains and in the West: MDWST .38 vs .48, SE .36 vs .46, NE .44 vs .56, WEST .39 vs .52;
  - higher in the PLAINS: .54 vs .52, and .62-.64 at the driest thresholds (dry Plains Moderates verify more often).
- Pooling hides the two opposing directions.
Any regional dry rule would be a new, separately pre-registered hypothesis tested prospectively. It cannot be selected
from this table.
**93 Part B result (2026-11-05; output/s93b_seed9191.txt, seed check s93b_seed9192.txt): FAIL at every threshold. No
change proposed.**
- Data: CPC global daily soil moisture, downloaded with the forecaster's approval (1.2 GB, data/raw/cpc_soil;
  scripts/cpc_soil.py builds data/processed/cpc_soil_cells.npz).
- Coverage: 4,294 days, 2015-01-01 to 2026-10-04.
- Eligible: 15,300 non-exempt Moderate rows. Some coastal cells lack four finite CPC cells.
- Seed 9192 makes the same selection (None).

| Percentile <= P | Share of Moderate rows | v2w freq dry (90% upper) | v2w freq not dry | 2025 reprocessed / 2026 as-issued | Delta Brier (90% upper) | Impact dry / not dry |
|---|---|---|---|---|---|---|
| 30 | 37% | .449 (.466) | .525 | .389 (n 749) / .459 (n 4,882) | +.000010 (+.000018) | .336 / .392 |
| 20 | 27% | .444 (.467) | .517 | .409 / .447 | +.000005 (+.000013) | .331 / .386 |
| 10 | 18% | .437 (.467) | .510 | .418 / .439 | +.000001 (+.000008) | .340 / .378 |

Secondary readings (not decision criteria; exploratory):
- This is the most consistent signal in sections 91-93, and the same direction at every threshold:
  - dry Moderates verify at O/E .87-.90, against .98-.99 for the rest;
  - FFG coverage is .37-.38 against .43-.44;
  - impacts are .33-.34 against .38-.39.
- Even so, the upper bound stays above .40, so dry Moderates still verify as Moderate on average. Lowering them to
  Slight leaves Brier about neutral (+.000001 at P <= 10).
- By region:
  - SE: dry .36-.39 against not dry .52-.59, the largest gap; TN is in this region.
  - NE: .44-.48 against .59-.62.
  - WEST at P <= 30: .40 against .52.
  - PLAINS and MDWST: about equal.
- Sample A's 2026 was dry by CPC (median Moderate-row percentile 42), so most dry rows are 2026 (as-issued).

Reading: dry soil lowers how often a Moderate verifies by about 10% relative, mainly in the Southeast and Northeast.
This is consistent with the forecasters' reasoning, but it is a calibration shift, not a Moderate-to-Slight category
error. If used, it would be a probability adjustment or a model input (CPC percentile; section 40b came close with
Stage IV), tested by a new pre-registered fit, not by a category rule from this table.

## 94. CPC soil moisture as a v2.0 input (follow-up to 93 Part B) — written 2026-11-05 (time in the commit), before any fit
**Motivation:** section 93 Part B found dry-soil Moderates verify at O/E .87-.90, strongest in the SE and NE. That is
a calibration shift, so the right test is an input, not a category rule (forecaster OK 2026-11-05: "go ahead with the
CPC input test"). Section 40b (Stage IV dryness as an input) improved BSS but missed CSI by .0007. CPC adds a soil
bucket and evaporation.
**Incumbent:** the deployed v2.0 HFA + U2 (models/stack_v20_hfa_u_2run.json) and its first guess, with the deployed
maps (ec_instability.deployed) and the live D2b ceiling (doctrine_gate conv cells at min(p, .39)), exactly as
scripts/urban59.py except D2b replacing the retired G-conv 0.14.
**Data:** CPC global daily soil moisture (scripts/cpc_soil.py; 2025 reprocessed annual archive, 2026 as-issued). The
per-cell percentile is the section 93 Part B definition (init - 2 day value vs 2015-2024 +-15 calendar days, at 00Z the
as-issued lag), the same for every lead day of an init. A missing percentile (some coastal cells, < 5%) is filled with
50 and flagged.
**Candidates** (HFA + U2 Stage B refit, same design, folds, seeds, labels and maps as sections 56 / 59; Days 1-3 only):
- **(S1)** + c_pct (percentile / 100), its 3x3-cell mean, and c_missing.
- **(S2)** S1 + c_pct x r_aifs_pk6 and c_pct x r_ag_pk6 (float32, as hfa.urban_columns), so soil state can modulate
  the response to the AI peak 6-h rain / FFG ratios.

**Rules:** section 56 rules (1)-(7), unchanged, against the incumbent:
- (1) impact fair BSS better on each of Days 1-3, with P(worse) < 20% pooled;
- (2) weighted event CSI >= 1.00x;
- (3) 40% POD >= 0.97x;
- (4) Day 1 office gap not worse by > 0.02;
- (5) WEST Jun-Sep POD >= 0.95x;
- (6) cool-season WEST and PLAINS not worse;
- (7) v2w fair BSS pooled not lower.

**Gates:**
- The incumbent refit must reproduce data/processed/hfa_oof (U) exactly (max |diff| <= 1e-6), else void.
- Selection: the highest pooled impact BSS among passing candidates. Within 0.0005 of the incumbent, the incumbent
  stays; within 0.0005 of each other, the simpler S1 is chosen.

**Reported:**
- region x season;
- 2025 (reprocessed CPC) and 2026 (as-issued) separately;
- the 11/03 - 11/04 TN cells (outside sample A; descriptive only).

**Before any live use:**
- A pass gets the section 54 double checks (seeds, months, held-back, region x season, reliability, live run).
- It then needs the forecaster's OK and the CPC climatology in the static bundle.
- Days 4-5 and the summer seasonal stack are unchanged.
**Section 94 outcome (2026-11-05, output/s94.txt): no candidate passes; the incumbent stays.** Both S1 and S2 fail
rule (6) only, on cool-season WEST impact fair BSS: .1770 -> S1 .1762 (P(worse) 69%), S2 .1756 (74%); the rule fails
at P(worse) >= 50%.
- Reproduction: incumbent refit vs hfa_u_oof max |diff| 0.00e+00.
- CPC missing (filled 50) on 5.2% of Days 1-3 rows; median percentile .40.

| Measure | Current | S1 | S2 |
|---|---|---|---|
| Impact fair BSS, Day 1 (P(worse)) | .1107 | .1132 (0%) | .1125 (2%) |
| Impact fair BSS, Day 2 | .0825 | .0831 (17%) | .0834 (11%) |
| Impact fair BSS, Day 3 | .0684 | .0694 (2%) | .0695 (1%) |
| Impact fair BSS, pooled | .0873 | .0887 (1%) | .0886 (2%) |
| v2w fair BSS, pooled | .1144 | .1155 | .1153 |
| Official fair BSS, pooled | .1210 | .1223 | .1225 |
| Weighted event CSI / 40% POD | .3333 / .505 | .3349 / .503 | .3352 / .502 |
| Day 1 office gap | .196 | .192 | .189 |
| WEST Jun-Sep POD | .687 | .680 | .671 |

Every other rule holds for both candidates.
Region x season impact fair BSS:
- better: SE warm .0859 -> .0897, SE cool .0538 -> .0555 / .0560, PLAINS warm .0906 -> .0945, PLAINS cool .1074 ->
  .1094 / .1084, MDWST cool .0599 -> .0619 / .0622;
- slightly worse: MDWST warm, NE warm / cool, WEST warm / cool (P(worse) 63-88%).
- By CPC source: 2025 (reprocessed) .0796 -> .0806 / .0808 (P(worse) 13%); 2026 (as-issued) .0923 -> .0944 / .0941
  (0%).

The verdict stands under its rules. Excluding the West, or limiting CPC to the SE / PLAINS / MDWST, would be a
post-hoc variant chosen from this table: it needs its own pre-registration, and under the standing standard >= 21
live days not worse on the two-truth scorecard before entering the first guess.

## 95. CPC soil moisture input outside the West (post-hoc variant of 94) — written 2026-11-05 (time in the commit), before any fit
**Status: post-hoc.** Chosen after seeing section 94, where both candidates failed only rule (6), cool-season WEST.
The forecaster OK'd writing it up on 2026-11-05. Under the standing standard, a pass here does not enter the first
guess directly. It runs as a shadow and needs >= 21 live days not worse on the two-truth scorecard (coverage and
impacts), then the forecaster's OK.
**Incumbent:** as section 94 (deployed HFA + U2, deployed maps, live D2b).
**Candidates:** section 94's S1 / S2 columns, applied only outside the West:
- E = 1 where fit_v12r.group_of(cell) != "WEST", else 0. This is the same WEST group used by rules (5) and (6).
- **(S1E)** (c_pct - .5) x E, (c_pct3x3 - .5) x E, c_missing x E. Centred, so WEST rows carry exactly 0 in every CPC
  column.
- **(S2E)** S1E + (c_pct - .5) x E x r_aifs_pk6 and (c_pct - .5) x E x r_ag_pk6 (float32).
- WEST probabilities still move slightly, because every coefficient is refit jointly. That is the point of rule (6),
  which is kept.
- Everything else is as section 94: the CPC percentile definition and fill, Stage B refit, design, folds, seeds,
  labels and maps, Days 1-3.

**Rules:** section 56 rules (1)-(7) against the incumbent, unchanged; reproduction <= 1e-6 or void.
- Selection: the highest pooled impact fair BSS among passing candidates. Within 0.0005 of the incumbent, the
  incumbent stays; within 0.0005 of each other, S1E is chosen.
- Reported: region x season and 2025 / 2026 as in 94, plus the West's change from the incumbent.

**If one passes:**
- the section 54 double checks (seeds 0 / 1 / 2, months, held-back Jul-Oct 2026, region x season, reliability, live
  run);
- then a shadow first guess in the nightly, with CPC fetched (init - 2 file) and the 2015-2024 climatology in the
  static bundle, for >= 21 live days;
- then the forecaster's OK.
Days 4-5 and the dormant summer stack are unchanged.
**Section 95 outcome (2026-11-05, output/s95.txt): no candidate passes; the incumbent stays.** Both fail rule (6)
only, on cool-season WEST impact fair BSS: .1770 -> S1E .1762 (P(worse) 78%), S2E .1753 (90%).
- WEST rows carried 0 in every CPC column (checked in the run), so the West still got worse with no CPC input there.
- The likely route is indirect: the joint refit of the Stage B coefficients, and the 36c West cool-season map, which
  deployed() refits on each candidate's out-of-fold v2.0. This is not established here.
- Reproduction exact (0.00e+00).

| Measure | Current | S1E | S2E |
|---|---|---|---|
| Impact fair BSS, Day 1 / 2 / 3 | .1107 / .0825 / .0684 | .1125 / .0832 / .0697 | .1122 / .0835 / .0695 |
| Impact fair BSS, pooled (P(worse)) | .0873 | .0885 (0%) | .0885 (0%) |
| v2w fair BSS, pooled | .1144 | .1151 | .1155 |
| Official fair BSS, pooled | .1210 | .1219 | .1221 |
| Weighted event CSI / 40% POD | .3333 / .505 | .3340 / .495 | .3410 / .533 |
| Day 1 office gap | .196 | .195 | .192 |
| WEST Jun-Sep POD | .687 | .694 | .689 |

Region x season impact fair BSS:
- S2E: SE warm .0859 -> .0891, SE cool .0538 -> .0562, PLAINS warm .0906 -> .0924, PLAINS cool .1074 -> .1102,
  MDWST cool .0599 -> .0619, NE cool .0833 -> .0857.
- Worse: MDWST warm (82%) and WEST cool (90%).
- By CPC source: 2025 .0796 -> .0808; 2026 .0923 -> .0941 / .0942.

Reading: the CPC gain outside the West is robust across sections 94 and 95, and S2E is the strongest overall (CSI
.3410, 40% POD .533). The rule (6) failure persists without any CPC signal in the West, which points to West
sensitivity to any refit. Whether rule (6) fails on a null refit (a no-information column) is untested. That would be
a check of the rule's noise floor, not a new candidate. Sections 94 and 95 stand as FAIL under their rules.

## 96. Null-refit check of rule (6) — written 2026-11-05 (time in the commit), before any fit
**Status: a check of the rule, not a candidate.** The forecaster asked for it on 2026-11-05 after section 95. Nothing
here can enter the first guess, and the section 94 and 95 verdicts stand whatever it shows. Any change to rule (6)
would be a separate decision by the forecaster, written down before it is used, and would apply to future tests only.
**Question:** how often does rule (6) (cool-season WEST and PLAINS impact fair BSS, fail if P(worse) >= 50%) fail when
the refit adds a column set that carries no information about the truth?
**Null columns:** S2E's exact five columns (section 95), built from CPC grids whose dates are shuffled:
- each init's CPC percentile grid is replaced by the grid of another init, drawn by a random permutation of the unique
  inits (numpy default_rng(seed), seeds 1-10, one permutation per seed);
- spatial structure, the value distribution, the missing pattern, the E mask (zero in the WEST) and the products with
  r_aifs_pk6 / r_ag_pk6 are kept; only the link between the soil state and that day's rain is broken.
**Pipeline:** identical to section 95 for each draw: Stage B refit Days 1-3 (same folds, fit_v12.rng seed 0),
deployed() maps refit on the draw's out-of-fold v2.0, live D2b, against the same incumbent.
**Anchor:** the real S2E is run first in the same script; its cool-WEST impact fair BSS must reproduce .1753 and its
pooled .0885 (to 4 decimals) or the check is void.
**Bootstrap:** p_worse as in section 95 (14-day blocks, 1000 replicates), with fit_v12_addons.rng reset to
default_rng(9191) before every comparison, so every draw is scored on the same resamples.
**Reported per draw:** cool WEST and cool PLAINS impact fair BSS and P(worse); rule (6) pass / fail; pooled impact fair
BSS and P(worse); MDWST warm (the other region S2E worsened).
**Reading, fixed now:**
- (a) Rule (6) false-fail rate = share of the 10 null draws failing rule (6). >= 3 / 10: rule (6) fails often on refit
  noise alone and cannot by itself separate a real West loss from a refit at this size. <= 1 / 10: the section 94 / 95
  West failures are not ordinary refit noise. 2 / 10: inconclusive.
- (b) S2E's cool WEST change (.1770 -> .1753, -.0017) against the null draws' changes: within the null range if at
  least 2 of the 10 draws drop as much or more.
- (c) Descriptive: S2E's pooled impact gain (+.0012) against the null draws' pooled changes. A gain larger than every
  null draw is evidence the CPC signal is real outside the West.
**Section 96 outcome (2026-11-05, output/s96.txt):** the anchor reproduced section 95 (cool WEST .1753, pooled .0885).
- (a) **Rule (6) fails in 7 / 10 null draws** (cool WEST alone 4 / 10, cool PLAINS the rest). Under the reading
  fixed above, rule (6) fails often on refit noise alone and cannot by itself separate a real West loss from a refit.
- (b) S2E's cool WEST change (-.0017) is **outside the null range by the fixed reading**: 1 / 10 draws dropped as much
  or more (seed 2, -.0019). It is borderline: two other draws dropped .0013 and .0012 (seeds 6 and 9), and
  null cool WEST changes ran from -.0019 to +.0027.
- (c) S2E's pooled impact gain (+.0013) is **larger than every null draw** (null min -.0009, median +.0001, max
  +.0005): the CPC signal outside the West is real, not a refit artefact.
- Null MDWST warm changes ran -.0018 to +.0008, so S2E's -.0007 there is inside refit noise.

Reading: rule (6) as written (P(worse) >= 50% in either of two region-seasons) is close to a coin toss per region for
any refit, so it rejects most candidates regardless of merit. S2E's West loss is at the edge of what noise produces.
Sections 94 and 95 stand as FAIL. Whether to revise rule (6) for future tests is the forecaster's decision; nothing
changes until it is written down separately.

## 97. Rule (6) revision and the CPC (S2E) shadow — written 2026-11-05 (time in the commit), before any number below is computed
**Decision (forecaster, 2026-11-05):** revise rule (6) for future input tests, and shadow S2E in the nightly.
**Why:** section 96. Rule (6) as written (fail if P(worse) >= 50% in cool WEST or cool PLAINS) failed 7 / 10 refits
that carried no information. The same rule failed earlier candidates on changes of .0002 (e.g. section 57: WEST cool
.1783 -> .1781 at 56%).
**Rule (6') (replaces (6) in the section 56 rule set for tests written after this commit):**
- a stratum (cool-season WEST, cool-season PLAINS; Oct-May valid months as in (6)) fails when P(delta < -0.002) >= 80%;
- delta = impact fair BSS(candidate) - impact fair BSS(incumbent);
- 14-day valid-day blocks, 1000 replicates, rng default_rng(9191) reset before each stratum.
- The margin .002 and the 80% screen are DOCTRINE.md's non-inferiority form for cool-season strata. Section 96's null
  changes ran down to -.0019 (WEST cool) and -.0015 (PLAINS cool), so .002 sits just outside refit noise.
- A test with a different column structure from S2E should also run its own null (section 96 form) and report it.
- Earlier rule (6) verdicts (sections 55b-95) are not reopened.

**Re-reading S1E / S2E under (6') is post-hoc** (the rule was written after seeing them). A pass cannot enter the first
guess. It only qualifies the candidate for the standing shadow route.
- Computed from the saved section 95 grids (data/processed/early_detect_preds_s95_*.npz), with no refit.
- Reported: delta, its 5 / 50 / 95% quantiles, P(delta < -.002) for both strata, and the (6') verdict. Rules (1)-(5)
  and (7) are as section 95 (both passed).

**Shadow (regardless of the post-hoc re-read, per the forecaster):**
- Primary: S2E.
- S1E alongside, because section 95's written tie-break (within .0005 of each other, S1E is chosen) would pick it: .0885
  vs .0885 pooled.
- Production fits are as scripts/hfa.fit (urban=True) plus the CPC columns, on the same sample A. Their low-rate maps
  are refit on each one's out-of-fold v2.0, as scripts/hfa.maps.
- **Fit check before going live:** the production out-of-fold v2.0 run through deployed() + D2b must reproduce section
  95's saved grids to <= 1e-6 on Days 1-3.
- Live CPC input:
  - the init - 2 day file from ftp.cpc.ncep.noaa.gov/wd51yf/global_daily/GeoTIFF/w.<YYYYMMDD>.tif;
  - percentile against the 2015-2024 climatology, which ships in the static bundle as
    data/processed/cpc_soil_clim.npz;
  - the live percentile must equal scripts/cpc_soil.Pct on archived 2026 days (<= 1e-6);
  - missing file -> c_missing = 1 and the percentile filled with .5, as in training. This is recorded in the meta file.
- Nightly chain:
  - live_v20 writes day{1,2,3}_v20cpc.npz (S2E) and day{1,2,3}_v20cpc1.npz (S1E);
  - live_modelb runs each through the live chain (its own low-rate maps, D2b, Model B HIGH gate, section 33b
    small-area rule) to day{d}_modelb20cpc.npz and day{d}_modelb20cpc1.npz;
  - Jun-Sep valid days are not covered: the shadow has no seasonal stack, and runs end before June;
  - never changes the first guess, the map or the site.
- **Endpoint:** >= 21 live 00Z runs with final (or provisional, flagged) UFVS.
  - Two-truth scorecard (coverage and impacts, Days 1-3) of S2E vs the live first guess.
  - S2E passes if not worse on both truths: category-resolution skill and SLGT+ / MDT+ POD and precision, each not
    lower by more than its 21-day block-bootstrap 80% screen.
  - Then the forecaster's OK.
  - S1E is reported alongside for information.
**Section 97 re-read (2026-11-05, output/s97.txt): S1E and S2E both pass rule (6'), post-hoc.** The saved grids
reproduce section 95 (.0873 / .0885 / .0885).

| Stratum | Candidate | Impact fair BSS | 5 / 50 / 95% delta | P(delta < -.002) |
|---|---|---|---|---|
| WEST cool | S1E | .1770 -> .1762 (-.0009) | -.0026 / -.0009 / +.0014 | 14% |
| PLAINS cool | S1E | .1074 -> .1104 (+.0031) | -.0010 / +.0031 / +.0052 | 3% |
| WEST cool | S2E | .1770 -> .1753 (-.0017) | -.0034 / -.0018 / +.0006 | 42% |
| PLAINS cool | S2E | .1074 -> .1102 (+.0028) | -.0040 / +.0037 / +.0079 | 10% |

S2E's West loss is the weak point: P(delta < 0) is 87%, though P(delta < -.002) is 42%, under the 80% screen. The shadow should
watch the cool-season West. Both qualify for the shadow route only (post-hoc).

## 98. Overnight discovery: high-total, low-rate regime, coverage vs impacts — written 2026-11-05 (time in the commit), before any number
**Status: discovery,** except part E, which is a pre-registered test run only if part B triggers it. The forecaster
asked (2026-11-05) for overnight checks of the impression that we run hot on high totals over long-duration regimes.
Nothing goes live. A pass anywhere needs the section 54 double checks and the forecaster's OK.
**Common definitions:**
- Forecast = the deployed first-guess chain on sample A: OOF HFA + U2 -> deployed() -> D2b (as section 95 "current").
  Categories: MRGL [.05, .15), SLGT [.15, .40), MDT [.40, .70), HIGH >= .70. Days 1-3.
- Truths:
  - coverage = ufvs_v2w_masked labels (the official target);
  - FFG coverage = ufvs_layers79 Z[:, 0];
  - impacts = FFW or report layers (impact_gate.impact_labels);
  - impact yield = P(impact | coverage hit).
- Rate regime: r = max(r_aifs_pk6, r_ag_pk6), the AI 6-h peak over 6-h FFG. LR: r < .35; MR: .35-.70; HR: >= .70.
- Total bins: AI 24-h total (expm1(l_aifs_tot) x 25.4 mm) < 1 in, 1-2, 2-3, >= 3 in.
- HT (the "high-total, long-duration" regime) = total >= 2 in and r < .35.
- Uncertainty: 14-day valid-day block bootstrap, 1000 replicates, rng 9898.

**A. Live record (runs 2026-10-07 to the latest with a finished window; first guess as issued):**
- Truths: coverage = the viewer's truth (ero.provisional.truth: final UFVS, else provisional; MRMS stand-in days are
  dropped); impacts = FFW (scripts/live_twotruth.ffw_grids) or UFVS report layers.
- Per category: n, mean forecast, coverage frequency, impact frequency, impact yield. WPC 08Z alongside on the same
  day-leads.
- The backtest comparison uses the same viewer-style truth on Oct-Nov 2025 valid days (final UFVS).
- Reading A: "live hot on coverage at MDT+" if the live MDT+ coverage frequency is below .5 x the 2025 Oct-Nov
  backtest's, with a 90% upper bound below it.

**B. Backtest regime anatomy (sample A):** for regime (LR / MR / HR) x total bin x category, report n, mean forecast,
each truth's frequency, O/E on coverage, and impact yield. Also pooled and by region x season for HT vs HR.
- Reading B1: a cell of the table is "hot on coverage" if O/E < .85 with a 90% upper bound < 1.0, on >= 15 independent
  valid days.
- Reading B2: HT is "impact-poor" at a category if its impact frequency is < .7 x HR's at the same category.

**C. Attribution (descriptive):** for MDT+ cells, HT vs HR, the mean logit contribution by feature group of the deployed
stack (models/stack_v20_hfa_u_2run.json, per day). Contribution = coef x (x - the day's training mean). Groups: v1.2
core, addon A, AI totals / peaks, AI ratios, FFG, HRRR (Day 1), HFA, urban.

**D. Impact layer (scripts/impact_layer.py, out-of-fold as its fit):** in HT vs HR (first-guess base >= 15%), report
reliability on impacts and impact-resolution skill. Reading D: "the impact layer already carries the HT impact deficit"
if its HT O/E on impacts is within [.85, 1.15] while the first guess's HT impact frequency is below its HR one.

**E. Conditional test (run only if B1 flags HT at SLGT or MDT, pooled):**
- T1 = a regime recalibration on HT cells with forecast >= .05: lower-only Platt map (lowrate_cal.fit_map) fit on the
  coverage labels, leave-one-month-out, applied after deployed() and before D2b.
- Judged by section 56 rules (1)-(5), (6') and (7) against "current"; within 0.0005 the incumbent stays.
- If B1 flags nothing, T1 is not run. The reading is then that coverage is calibrated in HT and the gap is on the impact
  axis (a consequence question, not a probability fix).
**Section 98 amendment (2026-11-05, before reading the B / C / D tables):** the fixed rate bins were degenerate.
- The AI 6-h peak / 6-h FFG ratio rarely exceeds .35: MDT+ forecasts have median .16 and 95th percentile .35, so HR
  (>= .70) held 0.00% of rows and LR almost all.
- The first run printed only the row count and the B1 line ("FLAGGED SLGT"), on those degenerate bins, before it was
  stopped. That line is void.
- **Replacement, fixed now:** bins are terciles computed among SLGT+ forecasts (f >= .15) per day (Days 1-3).
  - Rate: LR = bottom tercile of r, HR = top tercile.
  - Total: high = top tercile of the AI 24-h total.
  - HT = high total and LR; HR as defined.
  - The total x regime table uses total terciles (low / mid / high) by rate tercile. Everything else is unchanged.
- The B1 flag from the degenerate run is not used to decide part E. Part E follows the rerun's B1 on these bins.

## 99. Follow-ups from section 98 (post-hoc, chosen after seeing the section 98 B tables) — written 2026-11-05 (time in the commit), before any 99 number
**Why:** in section 98 B, the AI totals proved a poor "multi-inch" proxy. The SLGT+ top tercile of the AI 24-h total
starts at only .63-.67 in (AI deterministic totals run low). The tables also showed the one clear coverage over-forecast
by region rather than by regime: SE cool SLGT+, O/E .75 in both HT [.44, .94] and HR [.63, .90].
**99a (discovery):** Oct-May valid days, Days 1-3, the deployed chain as section 98.
- Per region (fit_v12r.group_of): SLGT [.15, .40), MDT+ (>= .40), and SLGT+.
- Report n, independent days, mean forecast, coverage frequency, O/E with block-bootstrap 90% CI (rng 9898), impact
  frequency and yield.
- Reading 99a: a region is "cool-season hot" at SLGT+ if O/E < .85 with a 90% upper bound < 1.0 on >= 15 days.
**99b (discovery, Day 1):** the HRRR as the multi-inch proxy (realistic totals).
- Bins: HRRR 24-h total (hrrr_tot, mm) < 1 / 1-2 / 2-3 / >= 3 in, crossed with the HRRR 1-h peak / FFG1 (r_hrrr_pk1)
  < .35 vs >= .35.
- Per category, the same measures. Same B1 / B2 readings as section 98 (B2 compares the < .35 rows with the >= .35
  rows at the same total and category).
**99c (test, run only for regions that 99a flags):**
- T2 = a lower-only Platt map (lowrate_cal.fit_map) for that region's Oct-May cells with forecast >= .05.
- Leave-one-month-out on the coverage labels, applied after deployed() and before D2b. This is the section 36c form,
  without the low-rate regime restriction.
- One candidate per flagged region, plus T2-all (all flagged regions together) when two or more are flagged.
- Judged by section 56 rules (1)-(5), (6') and (7). Within 0.0005 the incumbent stays.
- Being post-hoc, a pass qualifies only for the shadow route (>= 21 live runs, two-truth scorecard, then the
  forecaster's OK).
**Section 98 outcome (2026-11-05; output/s98a.txt, output/s98b.txt):**
- **A (live record, 57 day-leads, valid 10/14-11/02):** live MDT coverage .449, impacts .370, impact yield .67; SLGT
  .199 / .138; MRGL .128 / .076.
  - Reading A: not hot on coverage. The Oct-Nov 2025 backtest gives MDT+ .621 on the same truth, and the live value
    is not below half of that.
  - The block CIs are degenerate: about 20 valid days make fewer than two 14-day blocks.
  - WPC 08Z on the same day-leads: MDT .589 / .508 (4 days), SLGT .269 / .233. Our MDT+ area share is 3x WPC's;
    MDT+ coverage POD .131 vs .057.
- **B (regime anatomy):** coverage is calibrated in every rate x total tercile at SLGT and MDT+. Reading B1 flags
  nothing pooled, so part E (T1) was not run.
  - HT MDT+ O/E .98 [.81, 1.15]; HR MDT+ .96 [.91, 1.00].
  - Reading B2: HT is not impact-poor (MDT+ impact frequency .394 vs .369).
  - Caveat: the AI 24-h total proved a weak multi-inch proxy (top tercile from .63 in), which led to section 99b.
  - Regional exceptions: SE cool (HT and HR both O/E .75) and WEST cool HT (n 56).
- **C (attribution):** in Day 1 MDT+ cells, the v1.2 core contributes about +3 logits in both regimes. HT gets more
  from the HRRR (+1.93 vs +1.50) and less from the AI totals (+1.13 vs +1.53).
- **D (impact layer):** HT O/E .84 [.64, 1.02], HR 1.00. The impact layer resolves impacts better than first-guess
  categories (.026 vs .008 HT; .080 vs .068 HR). Reading D not established, because the first guess's HT impact
  frequency is not below HR.

**Section 99a / 99b outcome (output/s99.txt):**
- **99a, cool-season hot at SLGT+: SE only.**
  - SE: SLGT+ O/E .76 [.66, .83], MDT+ .66 [.52, .74], every lead .75-.77, on 88 days.
  - WEST cool SLGT .82 [.66, .98] and Day 1 .78. NE cool Day 1 .78 [.54, .98]. Neither region is flagged at SLGT+.
  - PLAINS cool MDT+ under-forecasts (1.17).
  - Warm season is calibrated everywhere (1.00-1.06), except WEST at 1.13.
  - 99c runs T2-SE.
- **99b (Day 1, HRRR):** at the same HRRR total and category, coverage is calibrated (O/E .9-1.05 in most cells), but
  rows with HRRR 1-h peak / FFG1 < .35 are **impact-poor** (Reading B2).
  - SLGT, < 1 in: .111 vs .163.
  - SLGT, 1-2 in: .079 vs .167.
  - SLGT, 2-3 in: .084 vs .156.
  - MDT+, < 1 in: .241 vs .379.
  - Low-rate MDT+ with < 1 in is also hot on coverage (.80).
  - Cool-season HRRR >= 2 in, low rate, SLGT+: O/E .66 [.39, 1.12] (n 148).
  - Reading: the high-total, low-rate impression is mainly an **impact-yield** gap at calibrated coverage, plus a
    cool-season SE coverage over-forecast.
**Section 99c outcome (output/s99e.txt): T2-SE fails rule (2) only. The incumbent stays.**
- T2-SE mapped 27,642 rows, mean change -.028. Pooled fair BSS gains: impact .0873 -> .0878, v2w .1144 -> .1147,
  official .1210 -> .1214; office gap .196 -> .190.
- Event CSI .3333 -> .3331 fails (2), and 40% POD .505 -> .501.
- **SE cool impact fair BSS gets worse: .0538 -> .0512 (P(worse) 100%).** Lowering the SE cool-season probabilities
  to fix coverage costs impact skill in the same region. This is the coverage-vs-impacts conflict in its plainest form.
- Descriptive comparison with WPC on the same rows (Days 1-3, coverage / impacts; WPC MDT n is small):

| Region, season | Our SLGT | WPC SLGT | Our MDT | WPC MDT |
|---|---|---|---|---|
| SE cool | .175 / .112 | .165 / .121 | .333 / .210 (n 999) | .368 / .421 (n 19) |
| MDWST cool | — | — | .440 / .315 (n 802) | .714 / .571 (n 14) |
| NE cool | — | — | 127 cells | none |
| WEST cool | — | — | .472 / .317 (n 2191) | .471 / .581 (n 172) |

- **Reading:** the SE cool-season Slight over-forecast is shared with WPC's own Slight, so it is a regime / truth
  property, not ours alone.
- What separates us from WPC is the **Moderate footprint and its impact yield.** Our cool-season Moderates are 10-50x
  WPC's in area, with coverage in or near band but impacts at about half of WPC's. This is the probability-only MDT vs
  WPC's high-end-impact MDT difference (DOCTRINE; "Moderate footprint vs WPC"). It is a category-definition question,
  which probability recalibration cannot fix (sections 74, 91-93, 98, 99c).

## 100. Joint residence-time x receptivity check (from the forecasters' reasoning in the 10/31 - 11/06 cases) — protocol FROZEN 2026-11-09 (time in the commit), before any outcome is computed
**Motivation (AUDIT_CASES, "Meteorological reading", 2026-11-09):** in the written discussions, forecasters judged
flash-flood potential on two things together:
- how long intense rain stays over a point (storm motion, training, stalling, rate);
- how receptive the surface is (antecedent wetness).
They never cite either alone. Sections 92 (storm motion) and 93 (dry soil) each tested one factor and found small
effects in the expected direction. **Question:** in sample A, do Slight+ cells where *both* factors are
unfavorable verify clearly lower on coverage and/or impacts than cells where neither is, and by more than either
factor alone? Discovery data; the hypothesis comes from post-10/04 cases, not in sample A. Section 84 is untouched.
**Nothing goes live.** A signal is a proposal only; any use needs its own pre-registered fit or consequence-axis
design.

**100.1 Rows.** As sections 91-93:
- early_detect out-of-fold cache (sample A), Days 1-3, valid <= 20261004, land cells;
- current product = deployed v2.0 chain with the D2b ceiling; Model B HIGH-exempt rows excluded;
- current >= .15, in two bands: SLGT (.15 <= p < .40) and MDT (p >= .40).
A row is eligible only if corfidi, cape_max, r = fmax(r_aifs_pk6, r_ag_pk6) and the CPC percentile are all finite.

**100.2 Factors (fixed now, thresholds taken from sections 91-93 / D2b, not fitted):**
- Residence unfavorable, RU = (corfidi >= 15 m/s), the section 92 middle threshold (fast, little back-building), OR
  (cape_max < 250 J/kg AND r < .25), i.e. long-duration light rain: weak instability and peak 6-h AI rain under a
  quarter of 6-h FFG.
- Receptivity unfavorable, SU = CPC soil-moisture percentile <= 30 (section 93 Part B; scripts/cpc_soil Pct.grid
  of the init, as live).
- Classes: J = RU and SU (joint); R = RU only; S = SU only; N = neither.
- Reported only, the favorable corner: F = corfidi < 10 and cape_max >= 250 and CPC >= 70.

**100.3 Truths:**
- v2w (ufvs_v2w_masked), the calibration truth;
- FFG coverage (ufvs_layers79 Z[:, 0]);
- impacts (impact_gate.impact_labels: FFW + UFVS reports).

**100.4 Measures per band x class:**
- rows, blocks, mean forecast E;
- v2w O and O/E;
- FFG-coverage frequency;
- impact frequency I and impact per unit forecast I/E;
- impact yield (impact frequency among v2w-hit rows).
- Ratios against N:
  - q_cov(X) = (O/E)_X / (O/E)_N;
  - q_imp(X) = (I/E)_X / (I/E)_N, for X in {J, R, S}.
- Uncertainty: 7-day valid-date blocks; 5,000 block-bootstrap replicates resampling blocks jointly for all classes;
  seed 9191, check 9192; two-sided 80% intervals (10th / 90th percentiles).
- Secondary, reported only: delta Brier over all eligible Days 1-3 rows if MDT-band J rows were set to .39; and J
  rows by day and region.

**100.5 Decision (MDT band primary; SLGT band reported the same way, secondary):**
- Support: J has >= 200 rows in >= 20 blocks.
- Coverage signal: q_cov(J) 90th percentile < 0.90, and the point q_cov(J) < both q_cov(R) and q_cov(S).
- Impact signal: q_imp(J) 90th percentile < 0.80, and the point q_imp(J) < both q_imp(R) and q_imp(S).
- Outcome labels:
  - "joint coverage signal" and/or "joint impact signal" if support plus the respective condition hold;
  - otherwise "no joint signal".
- Seed 9192 must give the same labels, otherwise INCONCLUSIVE.
- Reading fixed now:
  - an impact signal without a coverage signal is consequence-axis evidence (category definition / Model B), not
    a probability adjustment;
  - a coverage signal is a likelihood-input candidate, needing a pre-registered fit as sections 94-95 did.
  - The 10/31 - 11/06 cases are classified by the same factors for illustration only, from the live inputs where
    available.
**100 result (2026-11-09; output/s100_seed9191.txt, seed check s100_seed9192.txt, identical labels):**
- **MDT band: joint coverage signal and joint impact signal.**
- **SLGT band: joint impact signal only.**
- 150,568 eligible Slight+ rows; 66 blocks.

| Band | Class | Rows | Mean fcst | v2w O/E | FFG cov | Impact freq | q_cov vs N [80%] | q_imp vs N [80%] |
|---|---|---|---|---|---|---|---|---|
| MDT | J (both unfavorable) | 1,701 | .501 | .81 | .327 | .262 | .81 [.75, .89] | .64 [.54, .76] |
| MDT | R (residence only) | 3,918 | .544 | .98 | .437 | .345 | .98 [.93, 1.05] | .78 [.69, .88] |
| MDT | S (dry only) | 3,927 | .503 | .93 | .400 | .368 | .93 [.89, .98] | .90 [.83, .98] |
| MDT | N (neither) | 5,750 | .519 | 1.00 | .448 | .425 | 1 | 1 |
| MDT | F (favorable corner) | 967 | .507 | .96 | .424 | .456 | .96 [.89, 1.03] | 1.10 [1.00, 1.20] |
| SLGT | J | 17,448 | .226 | .92 | .145 | .107 | .84 [.79, .91] | .60 [.54, .68] |
| SLGT | R | 21,971 | .233 | 1.00 | .166 | .116 | .92 [.88, .97] | .64 [.57, .72] |
| SLGT | S | 45,013 | .227 | 1.03 | .173 | .174 | .95 [.91, 1.00] | .98 [.91, 1.06] |
| SLGT | N | 50,840 | .227 | 1.09 | .193 | .177 | 1 | 1 |
| SLGT | F | 10,784 | .223 | 1.14 | .204 | .217 | 1.05 [1.00, 1.09] | 1.25 [1.17, 1.31] |

- At Moderate the factors combine: J is lower than either factor alone on both truths. Coverage .81 vs .98 / .93;
  impacts .64 vs .78 / .90.
- At Slight, residence time carries most of the impact effect (R .64, J .60) and dry soil adds little.
- The favorable corner has 10-25% *more* impacts per unit forecast than N.
- J by day (MDT): O/E .87 / .74 / .72 and I/E .56 / .43 / .55 on Days 1 / 2 / 3.
- J by region (MDT, O/E against N): NE .73 vs 1.29, SE .69 vs 1.00, WEST .73 vs .82, PLAINS .88 vs 1.03, MDWST 1.03
  vs .93 (MDWST is the exception).
- Secondary: setting MDT-band J rows to .39 is Brier-neutral (-.000001 [-.000005, +.000003]). J Moderates still
  verify at .41 on v2w (forecast .50), so on coverage this is a calibration shift (about -19%), not a category error.

**Reading:**
- The forecasters' joint reasoning holds up in sample A, and more strongly than either single factor did in
  sections 92-93.
- On coverage it is a likelihood-input candidate. It would need a pre-registered fit (an RU x SU interaction in the
  v2.0 stack), as in sections 94-95.
- On impacts it is the largest consequence-side separation found so far: 36-40% fewer impacts per unit forecast, at
  both Slight and Moderate. It is evidence for the consequence axis (Model B / impact layer / a display note), not
  for a probability rule.
- Nothing goes live from this section.

**Case illustration (output/s100_cases.txt; Day 1 Slight+ cells, live inputs; 11/01 and 11/04 inputs not on the
laptop):**
- TN 11/03: J in 32-55% of cells, the rest S (CPC 0-7th percentile).
- Florida 11/02: all N, with 38-43% in the favorable corner.
- Dakotas 11/02: J 10%, R 49%.
- The factors as frozen miss two cases:
  - KC 11/02: 85% N. Corfidi only ~11 m/s: a strong LLJ aligned with the cloud-layer flow keeps the Corfidi proxy
    low, even though cells moved 40-60 kt. Cloud-layer speed would have flagged it.
  - S New England 11/06: 91% R but not dry. CPC 52nd percentile; its long memory misses the three dry weeks, as
    noted in the case entry.
- Both point to measurement limits (residence proxy, short-memory dryness), not to the principle. Any follow-up fit
  must declare its measures in advance; these two observations are post-hoc.

**Forecaster review of section 100 (2026-11-09).** The forecaster's statement of the finding:
> In the discovery sample, the prespecified joint residence-time and soil-receptivity classification identifies a
> subset of Moderate cells with lower coverage and impact yield than cells with neither factor. The impact separation
> is also present at Slight, where residence time alone explains most of it.

Strictly research-only, with these qualifications:
- **Not independent confirmation.** Sample A is the discovery sample. The thresholds come from sections 91-93 and the
  motivation from the recent cases. The seed check confirms the bootstrap's stability, not the meteorology.
- **Intervals are conditional.** They are conditional on this sample and classification. 66 seven-day blocks are not
  66 independent episodes. Threshold, model-version, truth-definition and regional uncertainty are not in them.
- **The coverage effect is a calibration shift, not a category error.** J Moderates verify at .41 against .50, and
  lowering them to .39 is Brier-neutral. It must not become a probability ceiling or a category-suppression rule.
- **Keep the impact truths separate.** The combined impact label merges FFWs and reports, which are neither uniform
  nor independent. Follow-ups report the components separately.
- **The proxies' blind spots stay unfixed for now.** Corfidi in KC; CPC memory in SNE. The measures are not changed
  after seeing these cases.
- **Moderate and Slight differ.** The interaction matters at Moderate; residence time dominates at Slight. No single
  universal interaction is to be assumed for both.
- **The favorable corner does not prove causality.** Its higher yield and J's lower yield may both reflect omitted
  environmental or geographic variables.

**Order of work:**
1. Consequence side first (section 101).
2. The likelihood side (an RU x SU stack interaction) only if the coverage signal survives an independently specified
   evaluation, in its own pre-registered fit.

## 101. Consequence-side control check of the section 100 joint classification — protocol FROZEN 2026-11-09 (time in the commit), before any outcome is computed
**Question:** do J cells keep a lower impact yield than N cells once forecast probability, region, lead day and season
are held fixed? Which impact component (FFW or report) carries the effect? Research only: same discovery sample A,
not independent confirmation. **Nothing goes live.**

**101.1 Rows and factors.** Exactly as in section 100: same rows, the frozen RU / SU definitions, and classes
J / R / S / N. No measure is changed.
- Primary: MDT band, J vs N.
- Secondary: SLGT band, J vs N and R vs N, where residence time is expected to dominate (from section 100).

**101.2 Strata:**
- forecast bin: MDT [.40, .50), [.50, .60), [.60, 1]; SLGT [.15, .25), [.25, .40);
- x region (NE, SE, MDWST, PLAINS, WEST);
- x lead day (1, 2, 3);
- x season (cool Oct-May, warm Jun-Sep).

**101.3 Indirect standardization:**
- For each stratum s with >= 30 N rows: rate_N,s = outcome_N,s / n_N,s.
- For class X: expected E_X = sum over matched strata of n_X,s x rate_N,s.
- SIR_X = observed_X / E_X, over matched rows only.
- The matched share of X rows is reported.

**101.4 Outcomes, each standardized separately:**
- combined impact (impact_labels);
- FFW only;
- report only;
- coverage, secondary: v2w and FFG coverage (ufvs_layers79 Z[:, 0]).

**101.5 Uncertainty.** 7-day valid-date blocks; 5,000 block-bootstrap replicates. Stratum counts are summed per block,
and rates and SIRs are recomputed per replicate. Seed 9191, check 9192. 80% intervals (10th / 90th percentiles).

**101.6 Robustness, reported:** combined-impact SIR_J with each region left out in turn, and with each season left out.

**101.7 Decision (MDT band, combined impact).** "Consequence signal survives controls" if all hold:
- (i) matched J rows >= 200 in >= 20 blocks, and >= 70% of J rows matched;
- (ii) the SIR_J 90th percentile < 0.80 (the section 100 bar);
- (iii) the SIR_J point estimate < 1 in every leave-one-region-out run.
Otherwise "does not survive controls". Seed 9192 must give the same label, otherwise INCONCLUSIVE.

**Components.** A component carries the effect if its SIR_J 90th percentile < 1. Report whether FFW, reports, both
or neither do.

**Reading fixed now:**
- Survival supports designing a display-only consequence note under its own protocol and the forecaster's OK. It is
  never a probability change.
- Non-survival means section 100's impact separation is explained by probability, region, lead or season mix.
- Either way this is the discovery sample; prospective confirmation would be a section 90-style live log.
**101 result (2026-11-09; output/s101_seed9191.txt, seed check s101_seed9192.txt, identical labels):**
- **MDT: does not survive controls** (FFW carries what remains).
- **SLGT: survives controls** (FFW and reports both carry it, through different factors).

Standardized ratios (SIR, observed / expected from N rates in the same probability bin x region x day x season
stratum; 80% intervals):

| Band | Outcome | SIR_J | SIR_R | SIR_S |
|---|---|---|---|---|
| MDT | combined impact | .77 [.64, .90] | .88 [.78, 1.01] | .93 [.86, 1.01] |
| MDT | FFW only | .75 [.60, .93] | .83 [.69, 1.09] | .95 [.87, 1.04] |
| MDT | report only | .82 [.58, 1.02] | .95 [.81, 1.14] | .72 [.60, .85] |
| MDT | v2w coverage | .88 [.78, .95] | 1.03 [.95, 1.11] | .92 [.86, .96] |
| MDT | FFG coverage | .80 [.70, .87] | 1.07 [.97, 1.16] | .90 [.84, .95] |
| SLGT | combined impact | .67 [.60, .75] | .77 [.68, .86] | .98 [.91, 1.05] |
| SLGT | FFW only | .64 [.56, .72] | .61 [.53, .69] | 1.01 [.94, 1.08] |
| SLGT | report only | .69 [.57, .92] | 1.63 [1.32, 1.90] | .73 [.63, .89] |
| SLGT | v2w coverage | .92 [.84, 1.00] | .98 [.91, 1.04] | .99 [.94, 1.04] |
| SLGT | FFG coverage | .84 [.76, .94] | .88 [.81, .96] | .96 [.91, 1.02] |

**MDT fails two criteria:**
- (i) Only 66% of J rows fall in strata with >= 30 N rows (n 1,118 matched, 46 blocks). J Moderates sit in unusual
  probability / region / season combinations, which is itself part of the section 100 contrast.
- (ii) The SIR_J 90th percentile is .90 (bar .80).
- Leave-one-region-out stays below 1 everywhere, but without the Plains it is .92.
- By season: the warm season alone is .94 and the cool season alone .71. The residual Moderate effect is cool-season
  and Plains-weighted.

**SLGT:** robust. Leave-one-region-out .64-.69; warm alone .61, cool alone .74.

**Components diverge (the forecaster's concern, confirmed):**
- FFW reductions follow residence time: SLGT FFW R .61 ≈ J .64, while S is 1.01.
- Report reductions follow dry soil: S .72-.73.
- Residence-only cells have *more* reports at Slight (1.63). Fast, low-instability or long-duration cells may draw
  reports that warnings do not, or this may be a reporting-density effect. It is unexplained.
- The combined impact label hides two opposite behaviours. Any follow-up keeps FFW and reports apart.

**Reading:**
- The section 100 Moderate impact separation (.64) is largely probability / region / lead / season mix. After
  controls a residual remains (.77, mostly FFW, mostly cool season and Plains) that does not meet the bar.
- At Slight, a residence-driven reduction in FFW yield of about a third survives every control and robustness cut.
- Research-only, per DOCTRINE (2026-11-09). There is no case yet for a Moderate consequence note.
- If anything is designed, it is a Slight-band, FFW-specific, residence-time diagnostic under its own protocol and the
  forecaster's OK.
- The coverage side (MDT v2w SIR_J .88, FFG .80) stays a likelihood question for an independently specified
  evaluation.

## 102. Prospective log of the section 100 classes — protocol FROZEN 2026-11-09 (time in the commit), before the first logged run
**Purpose:** independent confirmation of the one section 101 result that survived controls: lower FFW yield in Slight
cells with unfavorable residence time (J and R). It also accrues the Moderate and coverage readings as secondary
evidence. Forecaster-approved 2026-11-09. **Archive only: never changes, displays or publishes a forecast.**

**102.1 Record (scripts/s102_log.py, nightly step after the section 90 log).**
- Scope: each 00Z init from **20261110** on, Days 1-3, the first guess as issued (day{d}_modelb20.npz, prob).
- One immutable record per init: output/live/<init>/s102_log.npz + s102_log_meta.json, carried by the state bundle.
  An existing record is never rewritten.
- Grids per lead:
  - class code: 0 J, 1 R, 2 S, 3 N, -1 ineligible;
  - the factor values: corfidi, cape_max, r = fmax(r_aifs_pk6, r_ag_pk6), CPC percentile;
  - prob;
  - HIGH-exempt flag (doctrine_gate HIGH_TAU on the record's severity / precap).
- Factors exactly as section 100.2, from the live inputs:
  - ingredient file (scripts/ne_fix, same build as sample A);
  - v2.0 live inputs;
  - cpc_soil.live_grid (the S2E shadow's path; its columns matched training exactly, section 97).
- A missing input makes that lead's grid ineligible and is recorded in the meta. A failure never affects the run.
- Valid dates <= 20261109 are never used: the 10/31 - 11/06 cases motivated the hypothesis.

**102.2 Truths (at scoring, once each valid day's UFVS is final, >= 5 days after valid):**
- FFW: storm-based FFW cells in the 12Z-12Z window (live_twotruth.ffw_grids).
- Reports: UFVS report layers (LSRFLASH | LSRREG | USGS).
- Supplementary: IEM flood LSRs, reported only, because the UFVS report layers are thin (AUDIT_CASES 2026-11-09).
- Coverage: final official UFVS (provisional.truth, final only).

**102.3 Endpoints.**
- **Primary:** Slight band (.15 <= p < .40, not HIGH-exempt), FFW only:
  - SIR_J = observed J FFW cells / expected from N rates;
  - strata: forecast bin [.15, .25), [.25, .40) x region (5) x lead day (3);
  - season is added as a stratum only if the window crosses Jun-Sep;
  - strata need >= 20 N rows.
- **Co-primary:** SIR_R, same construction (section 101 found residence time carries the Slight FFW effect).
- **Secondary, reported only:**
  - Slight reports-only and combined SIRs;
  - the Moderate band (bins [.40, .50), [.50, .60), [.60, 1]), all outcomes;
  - coverage SIRs.

**102.4 Evaluation time (no interim looks at the endpoints):**
- at the first nightly after both hold:
  - (a) >= 2,000 eligible matched J Slight rows;
  - (b) >= 30 distinct valid days with J Slight rows;
- or on 2027-04-30, whichever comes first.
- Only the counts in (a)-(b) are monitored before then.

**102.5 Decision.**
- Uncertainty: 7-day valid-date block bootstrap, 5,000 replicates, seed 9191 (check 9192), 80% intervals.
- **Confirmed** if:
  - SIR_J (FFW) point <= 0.80 and 90th percentile < 1.0;
  - and >= 70% of J Slight rows are matched;
  - "confirmed for R" in the same way.
- **Not confirmed** otherwise. If the support counts were not reached by 2027-04-30: **insufficient**.
- Seed 9192 must give the same label, otherwise INCONCLUSIVE.
- Confirmation would allow designing a Slight-band, FFW-specific residence-time diagnostic, under its own protocol and
  the forecaster's OK. It is never a probability change.

## 103. Scoring specification for the section 97 CPC shadow endpoint — written 2026-11-09 (time in the commit), before any shadow day has a final truth or any shadow score is computed
Section 97's endpoint says S2E passes if it is "not worse on both truths ... each [measure] not lower by more than its
21-day block-bootstrap 80% screen". A 21-day block over about 21 valid days is a single block, and POD / precision have
no DOCTRINE margin. The script (scripts/score_cpc_shadow.py) therefore fixes the following now. The forecaster may
amend it before the endpoint is reached; it is never changed after seeing shadow scores.

**103.1 Pairs and gate:**
- Pairs: 00Z inits >= 20261107 (the first shadow run) whose day{d}_modelb20cpc.npz (S2E), day{d}_modelb20cpc1.npz
  (S1E) and day{d}_modelb20.npz (live) exist, Days 1-3.
- Jun-Sep valid days are excluded (the shadow does not cover them).
- An init counts once all three leads have a truth:
  - final UFVS, or provisional UFVS flagged (as section 97);
  - MRMS stand-ins are not used.
- **Gate:** >= 21 counted inits. Before the gate the script reports counts only, never a score (no interim looks).

**103.2 Truths (the standing two-truth scorecard, scripts/live_twotruth):**
- coverage: UFVS (provisional.truth) on land;
- impacts: FFW cells | UFVS report layers;
- supplementary, reported only: IEM flood LSRs.

**103.3 Measures, each truth, Days 1-3 pooled (also by day, and cool-season WEST, the watch item; reported):**
- category resolution skill (live_twotruth.res_skill on the 5 categories);
- SLGT+ POD and precision;
- MDT+ POD and precision.
These are the section 97 list.

**103.4 Screen:**
- delta = S2E - live for each measure (10: 5 measures x 2 truths).
- Valid-day blocks of 3 consecutive days, so one synoptic system mostly stays in one block. 2,000 replicates,
  default_rng(9191).
- A measure **fails** when P(delta < 0) >= 80%. The margin is 0: "not worse" read literally, since no DOCTRINE margin
  exists for POD / precision.
- **S2E passes** when no measure fails on either truth. Then it goes to the forecaster's OK.
- Every measure reports the delta, its 5 / 50 / 95% quantiles and P(delta < 0), plus the counts behind it (inits,
  valid days, blocks, cells per category).
- S1E: the same table, for information only.

## 104. Base v3 forward retest of the two 2026-11-09 audit findings (region map, report labels before 2007) — written 2026-11-09 (time in the commit), before any candidate label, table, model or score exists
The forecaster asked (2026-11-09) to start whatever needs a retest or retrain and to implement only if the result is
good. This section fixes Stage 1. Stage 1 changes nothing live. No number below exists yet.

**104.0 What is known before the test (diagnosis only, no score):**
- Region map: `ero/grid.region_of` calls every cell east of 84W "NE" at any latitude. It sets the per-region Stage IV
  label scale and the `region_id` feature. `scripts/fit_v12r.csu_region` is the second, sane map already in the repo.
- Report labels: before 2007 `CZ_TIMEZONE` is mostly a bare abbreviation ("CST", "EST", ...). `ero/labels.load_reports`
  reads only a numeric suffix ("CST-6"), so those rows get no date and are dropped: 0 report rows for 2003 and 2005,
  964 for 2006, 14,803 for 2008.
- Coordinates are also sparse early (flood rows with coordinates: 2003 309 of 6,195; 2005 4,204 of 5,576; 2006 1,413
  of 3,868; 2007 all). A timezone fix can recover most of 2005-2006 and little of 2002-2004.
- `lat` and `lon` are model features, so the `region_id` part of the map fix may matter little; the label scale is
  the larger lever.

**104.1 Candidates (v3 forward framework of scripts/run_v3, periods unchanged):**
- **B0** as deployed (reproduction and reference).
- **B1** one region map: `csu_region` for the label scale (refit by scripts/calibrate3 on 2024-06-15 .. 2024-12-31,
  same rule) and for `region_id`.
- **B2** report timezone fallback: a bare abbreviation maps to its standard offset (EST -5, CST -6, MST -7, PST -8,
  AST -4, HST -10, SST -11, AKST -9); rows with any other value stay dropped and are counted. Scale as B0.
- **B3** = B1 + B2.
- **B4** = B3 with training rows from init 2005-01-01 (the B3 table, filtered).
- Fixed for all: train 2002-07-01 .. 2023-05-31, early stop 2023-06-01 .. 2024-05-31, refit on both at best_iter x
  1.05, ero.train3.PARAMS, neg_keep 0.2, `models/pwat_clim3_forward.npz`, the default ARI and its ratio cache, the
  newest local Storm Events file per year (no download).
- Test features: the existing `data/processed/v3/test.parquet` (labels are not used at test time); only `region_id`
  is replaced for B1 / B3 / B4.

**104.2 Truth and rows:** UFVS on land, valid days 2025-01-01 .. 2025-12-31 that UFVS covers, 00Z inits, Days 1-3,
every land cell. The same rows for every candidate.

**104.3 Primary measure:** Brier skill of the raw model probability after an out-of-sample isotonic map.
- Why: candidates have different label rates; the live chain recalibrates downstream, so the question is resolution,
  not the raw level.
- Per lead day, 2-fold by valid month: fit isotonic on odd months, apply to even, and the reverse.
- BSS = 1 - sum(SE) / sum(SE_ref), reference = the lead day's sample base rate. Days 1-3 pooled.
- delta = candidate - B0 (same seed).
- Uncertainty: blocks of 7 consecutive valid days, 2,000 replicates, default_rng(104); the isotonic maps are not
  refitted inside replicates.

**104.4 Secondary (reported, no rule):** raw BSS; AUPRC; reliability (observed frequency where the calibrated value
is >= 5 / 15 / 40%, with counts); by lead day; warm (May-Sep) / cool; West (lon < -104) / East; the cells whose
region differs between the two maps (the "changed" stratum: the Southeast coast and Florida, plus the 95-94W strip
south of 36.5N); label rates by year for each label set; best iteration; calibration scales.

**104.5 Selection rule:**
- A candidate **passes** when all hold:
  - (a) pooled delta > 0 with P(delta > 0) >= 90%;
  - (b) no lead day has P(delta < 0) >= 80%;
  - (c) the changed stratum does not have P(delta < 0) >= 80%;
  - (d) delta > 0 also at seeds 1 and 2 (candidate seed s vs B0 seed s).
- Seeds: seed 0 = PARAMS as deployed and table seed 0. Seed s in (1, 2) = LightGBM `seed=s` and table seed s (a new
  negative sample). All five candidates run at seed 0. Seeds 1-2 run for B0 and for the candidate with the largest
  seed-0 delta among those passing (a)-(c); if it fails (d), the next one.
- **Winner:** the passing candidate with the largest seed-0 delta. A simpler passing candidate (B1 or B2 before B3
  before B4) within 0.002 BSS of it wins instead.
- No candidate passes: nothing changes. The two defects stay documented; whether to fix them anyway for correctness
  is the forecaster's decision.

**104.6 Machinery checks before any candidate score:**
- Switches off: `REGION_ID` and the rebuilt labels equal the deployed ones (labels: outside 2012, where a newer
  Storm Events file exists locally; the 2012 difference is reported).
- B0 seed 0 against the existing `data/processed/v3/test_pred.parquet`: the difference in the primary measure is
  reported; B0 as rebuilt is the reference.
- B0 vs B0 (identical inputs): every delta exactly 0.

**104.7 Caveats, stated now:**
- 2025 was already used to choose v3 and the blend; it is not untouched. This is a paired comparison on it, not a
  new skill estimate.
- Stage 1 tests the v3 half alone. Live is a 50/50 blend with v2, which also uses `region_id` and its own labels.
- A pass is not a deployment. Stage 2 (final base refit, base predictions for the stacking sample, v1.2 / v2.0 / HFA /
  urban stacks, low-rate maps, Model B check, forward re-verification) needs the forecaster's OK and its own
  pre-registered section.
- All outputs go to `data/processed/s104/` and `output/s104_*.txt`. Nothing under `models/` is written.

**104.8 Amendment, 2026-11-09, before any candidate table, model or score exists (only the label sets b0-b3 and the
calibration tables had been built):**
- Found while refitting the scale: `models/labels3_scale.json` (and `labels3_scale_final.json`) were fitted on
  `ufvs.npz`, the UFVS build from before the truth fix of commit ec1cfb5 (FFG gap bands included, point layers
  missed). The same script on the corrected `ufvs_v2.npz`, deployed map, gives MDWST 1.0, NE 1.0, NGP 1.0, PCST 1.15,
  ROCK 1.3, SE 0.9, SGP 0.9, SW 1.5 (deployed: 1.15, 1.15, 1.15, 1.75, 1.75, 0.9, 1.0, 2.0). On `ufvs.npz` it
  reproduces the deployed values exactly. The labels were never refitted after the truth fix.
- So B1 as written changes two things (map and calibration truth). Two candidates are added to separate them:
  - **B0c** deployed map, scale refitted on the corrected UFVS (same window and rule).
  - **B5** = B0c + the timezone fallback.
- B1, B3, B4 stay as written (csu map, scale refitted on the corrected UFVS). The map effect alone is B1 - B0c
  (reported, same bootstrap). B2 keeps the deployed scale.
- Selection rule unchanged; every candidate is compared with B0. Simplicity order for the 0.002 tie rule: B0c, B2,
  then B1, B5, then B3, then B4.
- Machinery check result so far: with the switches off the rebuilt label set b0 equals the deployed forward labels
  on all 8,324 days (0 differing cells, 2012 included).

**104.9 Machinery correction, 2026-11-09, before any candidate score (only B0 seed 0 existed; no candidate model):**
- Check 2 of 104.6 failed: the rebuilt B0 did not reproduce the existing forward predictions (max |diff| 0.325,
  correlation 0.984, 1,497 trees vs 1,581).
- Cause: the rebuilt train / valid tables differed from the 10/07 tables only in elev, elev_std5, slope,
  upslope_mflux_max and warm_cloud_depth. The pseudo-elevation averages surface pressure over every cached hour;
  hours 90-132 were appended on 10/08. The reused 2025 test table (10/07) holds the hours <= 84 convention, so
  the first build trained on one convention and tested on the other.
- Fix: the driver sets ERO_ELEV_MAX_FH=84 for every table (the section 57 switch). Nothing else changes. The first
  B0 run is void and kept aside (data/processed/s104/_allhours_*, output/s104_*_allhours.*); its numbers are not used.
- Added check before any training: the rebuilt b0 seed-0 train / valid tables must equal data/processed/v3
  train.parquet / valid.parquet on every column.

**104.10 Result, 2026-11-09 (seed 0, output/s104_score.txt): no candidate passes; nothing changes.**
- Machinery: checks 1 and 2 OK after 104.9 (rebuilt B0 = the existing forward predictions on all 3,744,360 rows,
  max |diff| 0; 1,581 trees). Rows 3,744,360, 361 valid days, 53 blocks, 67,503 events. B0 cal-BSS 0.1345.

| candidate | pooled delta | P(>0) | Day 1 / 2 / 3 delta | changed cells delta, P(<0) | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|
| B0c | +0.0048 | 94% | +0.0073 / +0.0052 / +0.0020 | -0.0046, 99% | pass | pass | fail |
| B1 | +0.0032 | 82% | +0.0051 / +0.0027 / +0.0018 | -0.0047, 99% | fail | pass | fail |
| B2 | +0.0006 | 73% | +0.0004 / +0.0018 / -0.0003 | -0.0018, 87% | fail | pass | fail |
| B3 | +0.0040 | 86% | +0.0079 / +0.0035 / +0.0007 | -0.0048, 98% | fail | pass | fail |
| B4 | +0.0038 | 83% | +0.0067 / +0.0040 / +0.0008 | -0.0054, 99% | fail | pass | fail |
| B5 | +0.0045 | 92% | +0.0069 / +0.0043 / +0.0024 | -0.0042, 99% | pass | pass | fail |

- Rule (c) fails for every candidate, so no seed check is run (104.5) and the base stays as deployed. The queued
  B0 seeds 1-2 were stopped: without a passing candidate they have no use under the rule.
- Reported, no rule:
  - Region map alone (B1 - B0c): pooled -0.0016, P(<0) 92%; cool season -0.0066, P(<0) 100%. The csu map in
    the labels does not help; the audit finding on the map is a consistency issue, not a skill issue here.
  - Timezone fallback alone (B2): +0.0006, P(>0) 73%; with the refitted scale (B5 - B0c) about -0.0003. No signal.
  - Refitted label scale (B0c): the gain is West (+0.0205, P(>0) 100%) and warm season (+0.0056, 100%); East
    -0.0017 (P(<0) 65%); the changed-cells stratum loses (-0.0046, 99%). Raw BSS +0.0097 (mean probability
    0.0175 vs 0.0122, observed 0.0180): much of the raw gain is the label rate moving toward the UFVS rate.
  - Start year 2005 (B4 - B3): -0.0002. No signal.
- Open, not decided here: the deployed label scale was fitted on the pre-fix UFVS file. B0c says a refit helps the
  West and hurts the changed cells (340 land cells: 297 deployed-NE, 43 deployed-SGP; csu puts 221 in SE and 119 in
  MDWST; the refit moves NE 1.15 -> 1.0 and SGP 1.0 -> 0.9). A per-region refit
  (West only) is a new hypothesis born from these results; it needs its own pre-registered section and a truth it
  has not seen, not a rerun on 2025.

## 105. Audit H1 stage 1: size of the gap between the shipped stack coefficients and the scored ones — written 2026-11-10 (time in the commit), before any number is computed
Audit 4.1: the frozen stack coefficients are refit on fit + held-back rows (`fit(X[d], y[d])`), while the
held-back score and the calibration map come from fit-period models. The shipped file has no score of its own.
The live Days 4-5 inputs (AIFS ENS and others) are kept only in the cloud state, so a live-day replay is not possible
on the laptop. Stage 1 measures the gap on the rows the fits used; a live-day replay (stage 2) is only proposed if
the gap is material.

**105.1 Stacks:** the two in the live chain.
- v2.0 HFA + urban, `models/stack_v20_hfa_u_2run.json` (Days 1-3), rows / columns / labels as `scripts/hfa.fit(urban=True)`.
- v1.2, `models/stack_v12.json` (variant core+A, Days 1-5; live for Days 4-5 and Model B Days 4-5), rows / columns /
  labels as `scripts/fit_v12_addons` with tag v10.

**105.2 Models compared, per stack and day (the shipped map applied to every one, np.interp on calib_x / calib_y):**
- SHIP: the coefficients in the file.
- SCORED: refit on fit-period rows (init <= 20260630) with the same fit function. For v2.0 the negative-subsample RNG
  replays the deployed sequence (reset to default_rng(0) per day, LOMO fits, then fit period), so SCORED is exactly
  the model behind the deployed held-back score. For v1.2 the deployed sequence cannot be replayed without the full
  section 17 run; SCORED uses seeds 0-2 and the result is the mean.
- NOISE floor: all-rows refits at seeds 1-3 compared with SHIP (what a different negative subsample alone does).

**105.3 Machinery check, before any gap is read:** v2.0: replaying the deployed sequence, the all-rows refit must
equal the shipped coefficients (max |diff| < 1e-6). If it fails, the data has drifted since 10/24: stop and report.
v1.2: SHIP's probabilities must lie within the NOISE spread (mean |dp| SHIP vs refit not more than 2x the spread
between refits); otherwise stop and report.

**105.4 Measures, on held-back rows (init >= 20260701) and on fit-period rows, per day:**
- mean |p_SHIP - p_SCORED| and its 99th percentile;
- flip share: among cells with p >= 0.05 in either, the share whose category (5 / 15 / 40 / 70%) differs;
- the same two against the NOISE floor;
- held-back plain Brier and fair categorical BSS of SCORED (out of sample) and SHIP (in sample on these rows, flagged).

**105.5 Rule:** the gap is **negligible** when, for every day of both stacks, on held-back rows, the flip share
SHIP vs SCORED is <= 1% or <= 2x the NOISE flip share, and mean |dp| <= 0.002. Then H1 is closed for the current files:
the held-back score stands for what ships, and only the process change for future deploys remains (forecaster's
call). Otherwise the gap is **material**, and stage 2 (a cloud replay of SHIP vs SCORED on the archived live days)
is written as its own section. No live change in either case.

## 106. Audit H2: two past verdicts rescored with calibration-sensitive measures — written 2026-11-10 (time in the commit), before any number is computed
Audit 5.1: the fair categorical BSS gives each category the verifying sample's own frequency, so it cannot see a
calibration error. Report only: no verdict is reopened, nothing live changes.

**106.1 Verdicts:** the two live adoptions decided on that score, from their saved full-chain predictions (Days 1-3):
- section 54: current = `early_detect_preds_s49_current.npz`, candidate HFA = `early_detect_preds_s54_HFA.npz`;
- section 56: current = `early_detect_preds_s56_current.npz`, candidate U2 = `early_detect_preds_s56_U2.npz`.
Truths as those sections: impact (FFW + UFVS reports, `impact_gate.impact_labels`), v2w (`ufvs_v2w_masked`), official
(cache label). Rows: Days 1-3 with a finite current probability (as the sections).

**106.2 Machinery check first:** recomputing the published pooled impact fair BSS from the saved files must give
section 54 current 0.0810 / HFA 0.0865 and section 56 current 0.0865 / U2 0.0887, each within 0.0005. Otherwise stop
and report.

**106.3 Measures, per truth, pooled and per day, current vs candidate:**
- (P) plain Brier skill of the probability, reference = the row's climatology (`clim`, as the fair BSS);
- (X) out-of-sample categorical BSS: each category (5 / 15 / 40 / 70%) gets its observed frequency from the other
  calendar months (leave-one-month-out), not from the verifying rows;
- reliability: mean forecast and observed frequency in [5,15), [15,40), [40,70), [70,100] %, with counts;
- the published fair BSS beside them.
Bootstrap P(candidate worse): 14-day calendar blocks of valid dates, 2,000 replicates, a local default_rng(106) per
comparison (audit H4), number of blocks printed.

**106.4 Reading (pre-declared):** on the primary truth (impact, pooled), a verdict **flips** if P or X shows the
candidate worse with P(worse) >= 80%; it **weakens** if P or X has the candidate lower but P(worse) < 80%; otherwise it
**holds**. The v2w and official rows are reported the same way.

## 107. Audit R5: does bagging stabilise the Model B HIGH threshold (tau)? — written 2026-11-10 (time in the commit), before any new fit
Audit 4.4: Day 1 tau of v0.4d (100-km target, LightGBM, inputs d) is .405 / .398 / .588 for single fits with seeds
7 / 101 / 202 and .375 / .362 for the two section 32 bags of 5 (base seeds 1 / 2); Day 2 tau is undefined in 3 of 5.
Live uses the seed-7 single fit (.405, Day 1 HIGH only). Model B only; research; no live change from this section.

**107.1 New fits:** three more bags of 5, exactly as section 32 (`scripts/fit_modelb3`, MODELB_V03_VARIANT=d,
MODELB_TARGET_KM=100, MODELB_V03_MODEL=lgbm, MODELB_V03_BAG=5, Days 1-3), base seeds 3, 4, 5 (members disjoint from
bags 1 and 2). Outputs: models/modelb_v04d_r100_lgbm_s{3,4,5}_bag5*.{json,txt} and output/..._checks.txt (new file
names; the live model files are not touched).

**107.2 Measures:** per day, tau of the five bags (1-5) and of the three singles; range and standard deviation of each
group; how many bags define tau; the section 30b pass checks of each new bag (reported).

**107.3 Reading (pre-declared):**
- Day 1 tau is **stable under bagging** if the range over the five bags is <= 0.05 (a third of the singles' range
  .190) AND all five define tau.
- Day 3 the same with range <= 0.03.
- Day 2: reported only; "defined in k of 5 bags".
- If Day 1 is stable, the follow-up proposal (its own section, the forecaster's OK) is to replace the live seed-7
  single fit by a bag with tau from that bag. The live tau would move from .405 toward the bag median, and the HIGH
  count on archived days would be reported before any change. If not stable, the live configuration stays and the
  instability is documented as a known limit of the HIGH gate.

**105.6 Result, 2026-11-10 (output/s105_ship_gap.txt): gap MATERIAL on every day of both stacks -> stage 2 needed.**
- Machinery OK: v2.0 replay reproduces the shipped coefficients and map exactly (max |diff| 0) on Days 1-3; v1.2
  SHIP sits within the refit noise on Days 1-5.
- Held-back rows, SHIP vs SCORED (vs the NOISE floor of a different negative subsample):

| stack, day | mean abs dp | flips | NOISE flips | held-back Brier SHIP (in sample) / SCORED | fair cat BSS SHIP / SCORED |
|---|---|---|---|---|---|
| v2.0 D1 | 0.0020 | 8.8% | 3.0% | .02485 / .02493 | .1662 / .1656 |
| v2.0 D2 | 0.0019 | 8.9% | 4.1% | .02632 / .02640 | .1228 / .1208 |
| v2.0 D3 | 0.0024 | 10.8% | 3.8% | .02703 / .02714 | .0963 / .0937 |
| v1.2 D1 | 0.0022 | 10.2% | 2.4% | .02608 / .02619 | .1272 / .1236 |
| v1.2 D2 | 0.0025 | 12.4% | 1.3% | .02696 / .02710 | .1044 / .1018 |
| v1.2 D3 | 0.0028 | 14.6% | 1.5% | .02774 / .02789 | .0785 / .0741 |
| v1.2 D4 | 0.0030 | 15.9% | 1.7% | .02834 / .02848 | .0597 / .0556 |
| v1.2 D5 | 0.0031 | 17.1% | 2.1% | .02889 / .02905 | .0356 / .0309 |

  (v1.2 SCORED = mean of seeds 0-2.) Fit-period rows show the same pattern (flips 8-13%).
- Reading: the probability shift is small (mean 0.002-0.003, p99 about 0.03), but 9-17% of cells at 5% or more
  change category, 3-10 times the subsample noise. So the deployed held-back score does not stand for the shipped
  files. SHIP looks better on the held-back rows only because it was fit on them, so that is not evidence either way.
- Next (stage 2, its own section, nothing live): score SHIP vs SCORED on archived live days since each freeze. That
  needs the live inputs in the cloud state, so it would run as a branch-triggered cloud job. Process change for future
  deploys ("freeze what was scored", or one nested fit) is the forecaster's call.

**106.5 Machinery correction, 2026-11-10, before any section 106 measure was read:** the first run failed 106.2 by a
constant +0.0029 on all four published values. Cause: sections 54 and 56 ran with ERO_TRUTH=ufvs_v2w_masked, which
sets the row climatology (the BSS reference); the rescoring ran with the default truth. Fix: the script sets the same
ERO_TRUTH. The first output is kept aside (output/s106_*_wrongclim.*) and not used.

**106.6 Result, 2026-11-10 (output/s106_rescore.txt): both verdicts HOLD.** Machinery exact after 106.5 (0.0810 / 0.0865,
0.0865 / 0.0887). 33 calendar blocks.
- Section 54 (current -> HFA), impact pooled: plain BSS .0651 -> .0699, out-of-sample categorical .0799 -> .0856 (both
  P(worse) 0%); every day and every truth better (smallest: Day 1 plain impact, P(worse) 2%).
- Section 56 (HFA -> U2), impact pooled: plain .0699 -> .0724, out-of-sample categorical .0856 -> .0877 (P(worse) 0%).
  On v2w and official the gain is small (plain +.0007 / +.0005; official Day 2 plain P(worse) 15%), but nowhere is U2
  worse with P >= 80%.
- The fair BSS is about .0005-.0015 above the out-of-sample categorical score (own-sample frequencies flatter it
  slightly) and moves the same way in all 24 rows.
- Reliability: on v2w / official both chains are close to calibrated (40-70%: fc .507 obs .480 v2w / .507 official).
  On impact truth every bin verifies about 30% below the forecast (15-40%: fc .229 obs .160). That is expected:
  the probabilities target coverage, not impacts. U2 lowers the 40%+ forecasts slightly and keeps calibration.
- Reading: the categorical scores did not hide a calibration loss in these two adoptions. The audit's concern stands
  as a method point (report P / X beside the fair BSS from now on), not as a reason to reopen either verdict.

## 108. West label-scale refit, forward test on 2026 — written 2026-11-10 (time in the commit), before any label, table, model or score of this section exists
Origin: section 104.10 (a hypothesis from 2025 results). Refitting the per-region Stage IV label scale on the
corrected UFVS (`ufvs_v2.npz`) helped the West clearly in 2025 (B0c: West +0.0205, P(>0) 100%) but not the East. 2025
is used up for this question; this section tests it on 2026, which no label-scale choice has seen. Base (v3 half) only;
the forecaster asked for the best live model, so a pass leads to Stage 2 (below), not to a live change by itself.

**108.1 Framework (v3 forward, shifted one year):**
- train 2002-07-01 .. 2024-05-31; early stop on 2024-06-01 .. 2025-12-31; refit on both at best_iteration x 1.05;
- test inits 2026-01-01 .. 2026-10-04 (the last final UFVS day), 00Z, Days 1-3;
- fixed as section 104: ero.train3.PARAMS, neg_keep 0.2, `models/pwat_clim3_forward.npz`, default ARI, newest local
  Storm Events file per year (ERO_SE_LOCAL=1), deployed region map, no time-zone fallback;
- every table (train, valid, test) built with ERO_ELEV_MAX_FH=84 (104.9);
- one 2026 test table shared by all candidates.
Outputs only under data/processed/s108/ and output/s108_*.

**108.2 Candidates (label scale per region; order MDWST, NE, NGP, PCST, ROCK, SE, SGP, SW):**
- **B0**: deployed `models/labels3_scale.json` (1.15, 1.15, 1.15, 1.75, 1.75, 0.9, 1.0, 2.0); label set = s104 b0.
- **W**: deployed except the three western regions take the 104.8 refit values: PCST 1.15, ROCK 1.3, SW 1.5.
- **B0c**: full refit `data/processed/s104/scale_refit.json` (1.0, 1.0, 1.0, 1.15, 1.3, 0.9, 0.9, 1.5); label set = s104 b0c.
W is new; b0 and b0c are reused (built 2002-07-01 .. 2025-12-31, the span this section needs).

**108.3 Truth, rows, measure:** UFVS (`ufvs_v2.npz`) on land, valid days in 2026-01-01 .. 2026-10-04 that UFVS covers;
the same rows for all candidates. Primary measure and bootstrap exactly as 104.3: Brier skill after an
out-of-sample isotonic map (per lead day, 2-fold by valid-month parity), reference = the lead day's base rate,
delta = candidate - B0 (same seed), 7-day valid blocks, 2,000 replicates, default_rng(108). Secondary (reported): raw
BSS, AUPRC, reliability at 5 / 15 / 40%, by day, warm (May-Sep) / cool, West (lon < -104) / East, by region of the
deployed map, label rates, best iteration.

**108.4 Selection rule:**
- pass = (a) pooled delta > 0 with P(delta > 0) >= 90%; (b) no lead day with P(delta < 0) >= 80%; (c) the East stratum
  (lon >= -104) not P(delta < 0) >= 80%; (d) delta > 0 at seeds 1 and 2 (seed s = LightGBM seed=s + table seed s).
- Seeds 1-2 are run for B0 and the best seed-0 candidate that passes (a)-(c).
- Winner: largest seed-0 delta among passers; W wins a tie within 0.002 (it changes three values, B0c six).
- No pass: nothing changes, and the 104.10 West signal is recorded as not confirmed.

**108.5 Machinery checks before any candidate score:** B0 vs B0 every delta exactly 0; label set w equals b0 on every
cell outside PCST / ROCK / SW (deployed map) on every day; test table rows equal across candidates (one file); each
candidate's train / valid row counts printed.

**108.6 Caveats, stated now:**
- 2026 rows were used to fit and check the v1.2 / v2.0 stacks, but not for any base label choice.
- The test covers Jan - early Oct only (no Nov - Dec); the warm season is included.
- v3 half only: the live base is the 50/50 v2 + v3 blend with stacks and maps on top.
- **Stage 2 (only after a pass, its own section, the forecaster's OK before anything goes live):** rebuild the live
  v3 final with the winning scale, re-derive the stacks and maps on the new base under the DOCTRINE "ship what was
  scored" rule, and test the full chain against the live chain before any deploy.

**108.7 Amendment, 2026-11-10, before any section 108 label exists:** the 108.5 label check is wrong as written.
labels3 applies the scale of the Stage IV box's region and then marks cells within 40 km, so cells just outside
PCST / ROCK / SW can take a western box's label. The check becomes: w equals b0 on every cell more than one grid
cell (0.5 degree, > 40 km) from any PCST / ROCK / SW cell, on every day. The number of differing cells inside the
West and in the one-cell border band is reported.

**107.4 Result, 2026-11-11 (models/modelb_v04d_r100_lgbm_s{1..5}_bag5.json, output/modelb_v04d_r100_lgbm_s*_bag5_checks.txt):**

| fit | Day 1 tau | Day 2 tau | Day 3 tau | 30b checks D1 / D2 / D3 |
|---|---|---|---|---|
| single seed 7 (live) | .405 | .400 | .133 | pass / pass / pass |
| single seed 101 | .398 | - | .127 | pass / fail / pass |
| single seed 202 | .588 | - | .127 | pass / fail / pass |
| bag 1 | .375 | - | .100 | pass / fail / pass |
| bag 2 | .362 | .435 | .112 | pass / fail / pass |
| bag 3 | .426 | - | .096 | pass / fail / pass |
| bag 4 | .432 | .365 | .120 | pass / pass / pass |
| bag 5 | .415 | .346 | .092 | pass / pass / pass |

- **Day 1: NOT stable under bagging** (107.3). The five bags range .362-.432 (range .070 > .05; sd .032, median .415)
  against the singles' .398-.588 (range .190). Bagging narrows the spread by about two thirds but not to the declared bar.
  The live .405 lies inside the bag range, near its median.
- **Day 3: stable** (range .028 <= .03; median .100). Every bag sits below every single fit (.127-.133). Day 3 HIGH
  is off live, so nothing follows from this now.
- Day 2: tau defined in 3 of 5 bags (.346-.435), with 2 passing every 30b check.
- Reading (107.3): the live configuration stays. The Day 1 HIGH bar is uncertain by roughly +/- .035 even with bagging;
  this is documented as a known limit of the HIGH gate. No follow-up deploy proposal.

## 109. Where does the first guess overforecast impacts? Rate-to-FFG ratio x instability (descriptive) — written 2026-11-11 (time in the commit), before any number is computed
Forecaster (2026-11-11, after the 11/11 Day 3 California case): the pattern "strong, consistent heavy-rain signal, AI peak
6-h rain well below 6-h FFG, very low instability; calibrated on rainfall truth, too high on impact truth" has been seen
in many cases. Section 106 showed that the deployed chain verifies about 30% below its forecast on impact truth in every
probability bin. This section asks whether that shortfall is concentrated in the stratum above. Descriptive only:
no rule, no probability change. A doctrine candidate, if any, gets its own section and the DOCTRINE acceptance test.
Not an interim look at sections 100-102: different strata, backtest rows only, none of their endpoints is computed.

**109.1 Rows:** the deployed chain's out-of-sample backtest predictions (`early_detect_preds_s56_U2.npz`, the section 56
U2 = live design), Days 1-3, forecast >= 15%, frame rows of `ne_analogs.frame` (ingredients present). Truths: official
(cache label), v2w, impact (as section 106). ERO_TRUTH=ufvs_v2w_masked for the climatology, as section 106.

**109.2 Strata (fixed now):**
- ratio r = max(AIFS, AIGEFS peak 6-h rain) / 6-h FFG (the D2b inputs): < 0.5, 0.5-1, >= 1;
- instability: GEFS CAPE max < 50, 50-250, >= 250 J/kg;
- forecast band: 15-40%, 40%+;
- region: Pacific (WEST and lon < -117, the D2b exemption), rest of WEST, PLAINS, the other groups pooled as East;
- season: cool (Oct-May), warm.

**109.3 Measures, per stratum:** cells, valid days, mean forecast, observed frequency on each truth, the ratio
observed / forecast on each truth, impact ratio divided by official ratio (the "rain verifies, flooding does not" gap),
and WPC's category mix in those cells (none / MRGL / SLGT / MDT+) where WPC is known. Day-block bootstrap (14-day
calendar blocks, 2,000 replicates, default_rng(109)) 5-95% interval for the impact ratio. Also: the share of all
40%+ cells that fall in r < 0.5 and CAPE < 50.

**109.4 Reading (pre-declared):** the pattern is **concentrated** if, in the 40%+ band, the impact ratio for
r < 0.5 and CAPE < 50 is below 0.6x its value for r >= 1 (any CAPE) and the two 5-95% intervals do not overlap, and
the same holds in at least two of the four regions with >= 100 cells each. Otherwise it is **not concentrated**
(the impact shortfall is general, not specific to this setup).

**109.5 Result, 2026-11-11 (output/s109_impact_gap.txt): the 109.4 test is NOT EVALUABLE as declared; descriptive pattern
reported.** The script printed "NOT CONCENTRATED" by default; that label is wrong and is not used.
- Design error: the declared comparison stratum (r >= 1) has fewer than 100 cells at 40%+ in every region (AI peak 6-h
  rain at 0.25 degree almost never reaches 6-h FFG: 98% of 40%+ cells have r < 0.5). So r does not separate
  setups; CAPE does.
- Descriptive (post hoc, research only). Within r < 0.5 the impact shortfall grows as CAPE falls, in every region:
  - impact obs/fc at 40%+, all regions: CAPE < 50 0.56 (5-95% 0.43-0.67), 50-250 0.64, >= 250 0.76 (0.67-0.83);
  - official obs/fc at the same time: 1.32 / 1.03 / 0.96. Rain verifies more than forecast; impacts much less.
  - At 15-40%: East 0.38 / 0.59 / 0.83; WEST other 0.13 / 0.65 / 0.87; PLAINS 0.35 / 0.44 / 0.52.
- The setup is mostly Pacific: 48% of Pacific 40%+ cells are r < 0.5 with CAPE < 50 (other regions 0-4%). That is the
  region the D2b G-conv rule exempts (section 42: Pacific atmospheric rivers).
  - Pacific 40%+ at CAPE < 50: fc .59, official .79, v2w .58, impact .34;
  - WPC had none 23%, MRGL 41%, SLGT 35% there.
- Context (section 47): capping the West cool-season top end lost impact skill (0.0810 -> 0.0796), because a .34 impact
  rate is still far above climatology. The cells are rightly high relative to other cells; the level is too high on
  impact truth. That is a calibration-to-target question, not a ceiling question.
- Any rule from this needs its own section, data it has not seen (prospective days or a held-out season) and the
  DOCTRINE acceptance test.

## 110. Doctrine D2b ceiling extended to the Pacific (low-CAPE atmospheric rivers) — written 2026-11-11 (time in the commit), before any number is computed
Forecaster (2026-11-11): Pacific low-CAPE AR first guesses of 55-69% where WPC has nothing are "overdone in terms of actual
flash flooding, impacts". Reports and FFWs in the West may not be representative, so the forecaster does not want to
retarget the model on them (that is why Stage IV / UFVS exist). Section 109 (descriptive, post hoc): in Pacific 40%+
cells with CAPE < 50 the chain verifies official .79, v2w .58, impact .34 at a mean forecast .59. Decision for this test:
keep Model A and its truth unchanged; treat it as doctrine. D2b (Slight ceiling for low instability and low rates,
Days 1-3) exempted Pacific cells in section 42; this section tests removing that exemption. Nothing goes live without the
forecaster's OK. The data were seen in section 109 (in-sample, as section 71 was), so a pass is a non-inferiority
screen, not independent proof. The live cases go on the DOCTRINE live-audit list either way.

**110.1 Current:** the live Days 1-3 chain = section 71 D2b (deployed HFA + urban stack, maps, G-conv cells set to
min(pre-rule, 0.39)), rebuilt from hfa_u_oof as section 71. Reproduction check first: it must equal
`early_detect_preds_s71_D2b.npz` (max |diff| < 1e-6; that file equals the section 99e current), else stop.

**110.2 Candidates (Days 1-3; Pacific = WEST and lon < -117; HIGH candidates exempt as in D2b: Day 1 / 3 severity >= tau
and pre-rule >= 0.40):**
- **P1:** Pacific cells with pre-rule >= 0.15, GEFS CAPE < 50 and D2b's own rate test (Day 1 HRRR peak 1-h < 12.7 mm;
  Days 2-3 max(AIFS, AIGEFS) peak 6-h < 25.4 mm) get min(pre-rule, 0.39).
- **P2:** the same with the rate test replaced by r = max(AIFS, AIGEFS peak 6-h) / 6-h FFG < 0.5 (all three days).
Everything else as current.

**110.3 Acceptance (DOCTRINE, as section 71):**
- impact fair BSS (primary truth) not worse beyond m with P(delta < -m) >= 80%: m = .001 all, .002 cool, .002 WEST cool;
- (2) weighted event CSI (v2w) >= 0.98x;
- (3) 40% POD (v2w) >= 0.99x;
- (4) Day-1 systems peak-right not down by more than max(5 points, 2 systems) in any region;
- (5) WEST Jun-Sep 15% POD >= 0.95x.
- **Stated now:** lowering 40%+ cells to 39% lowers v2w 40% POD by construction, so (3), and possibly (2), may fail.
  These are guardrails on the coverage truth the forecaster says overstates flash flooding here.
- **Reading:**
  - all pass -> recommend adoption (forecaster's OK);
  - impact margins pass and only (2) / (3) fail -> "impact-acceptable with a measured coverage cost", reported, the
    forecaster decides;
  - impact margins fail -> not adopted.
- **Selection:** larger pooled impact fair BSS delta; within 0.0005, P1 (one rate test for all regions).

**110.4 Reported:** plain BSS and out-of-sample categorical BSS (section 106) on impact, v2w and official; changed cells per
day and month, their verification on each truth, and WPC's category in them; Pacific cool-season stratum; the 11/11
Day 3 California case replayed (cells changed).

**110.5 Result, 2026-11-11 (output/pac110.txt): neither candidate is adopted (impact margins fail in the cool season);
nothing changes.**
- Reproduction exact: the rebuilt current equals the section 71 D2b chain (= live), max |diff| 0.
- Lowered cells (pre-rule > 39%): P1 771 rows on 39 days, P2 1,247 on 44, all but 2 in the cool season.
  - Pre-rule mean .58. Verified official .77, v2w .59 / .57, impact .35 / .33.
  - WPC had none 31% / 24%, MRGL 45% / 42%, SLGT 23% / 34%.
- Impact fair BSS, delta (P(delta < -m)):
  - all: -0.0006 (18% / 27%), pass;
  - cool: -0.0039 / -0.0047 (84% / 85%), **fail**;
  - WEST cool: -0.0161 / -0.0182 (99% / 96%), **fail**;
  - Pacific cool (reported): -0.019.
- Guardrails all pass:
  - CSI .3333 -> .3337 / .3348;
  - 40% POD .505 -> .503 / .502;
  - Day-1 systems and WEST summer POD pass.
- Plain BSS on impact improves (.0705 -> .0711 / .0718): the ceiling brings these cells closer to their impact rate.
  The categorical score falls because the cells, which verify impacts at .33-.35, are merged into Slight, where ordinary
  cells verify about .16. Reading: the chain ranks these cells correctly (the most impact-prone in the cool-season
  Pacific) but sets their level too high on impact truth. A ceiling fixes the level by discarding the ranking, as in
  section 47.
- WPC's outlook in the same cells (none / MRGL in 69-76%) is as far below their impact rate as the first guess is above it.
- Open ideas, not decided: a display label for these cells (no probability change), or an impact-calibration layer that
  keeps the ranking (its own section, on data not yet seen).

## 111. Target choice: numbers for the design note (descriptive, no rule) — written 2026-11-11 (time in the commit), before any number is computed
Forecaster (2026-11-11): the goal is a first guess for WPC that detects events earlier and does better, without cases like
the 11/11 Day 3 (55% where WPC had nothing). Before choosing one training target (DESIGN_TARGET.md), the note needs
numbers. Descriptive only; nothing changes; no section 100-103 endpoint is computed.

**111.1 Rows:** the live Days 1-3 chain on the backtest (`early_detect_preds_s71_D2b.npz` = live, reproduced in 110.1),
forecast finite. Truths: official (cache label), A = v2w nationwide (UFVS hit only with Stage IV > FFG or a report;
`ufvs_v2w_masked` is that rule for the cool-season West only, so A uses ufvs_v2w_masked in the WEST Oct-May and, elsewhere,
official minus recurrence-only hits where the stored layers allow it, else official, stated in the output), B = impact
(FFW or report), C = blend (B, or 0.5 credit for an A hit without impact; used as a fractional outcome).

**111.2 Measures:**
- (1) Glaring disagreements: cells with first guess >= 40% where WPC had no category, per day and region (Pacific split
  from WEST), how many, on how many days, verified on each truth; the mirror (WPC SLGT+ where the first guess < 5%).
- (2) Recalibration proxy: the live chain mapped to each target by isotonic regression per lead day x region x season,
  leave-one-month-out. Reported: plain BSS and fair BSS of each recalibrated product on each truth (a target x truth
  table), the glaring count of each, and the 11/11-type cell (Pacific, cool, Day 3, live 0.55-0.69) under each.
- (3) Early detection: for impact events (valid day-region groups with >= 3 impact cells), the share caught at >= 15%
  in at least one cell at Day 3 / Day 2 / Day 1, live vs WPC SLGT+.
The proxy keeps the live ranking; a rebuild on a target can change ranking, so (2) bounds the calibration side only.

**111.3 Result, 2026-11-11 (output/s111_target.txt), descriptive:** 4,077,192 rows, 403 valid days; the five stored
layers reproduce the official label on every row.
- (1) Glaring disagreements (first guess >= 40%, WPC none): 684 cells on 97 days (4.2% of 40%+ cells).
  - 518 of them are Pacific; they verify impact .18 / .26 / .34 on Days 1 / 2 / 3, all regions .23.
  - Mirror (WPC SLGT+, first guess < 5%): 3,641 cells, impact .04.
- (2) Recalibration proxy (plain BSS on official / A / B / C):

| product | official | A | B (impact) | C |
|---|---|---|---|---|
| live | .1657 | .1409 | .0918 | .1618 |
| cal -> official | .1667 | .1262 | .0748 | .1512 |
| cal -> A | .1528 | .1476 | .1085 | .1613 |
| cal -> B | .1354 | .1318 | .1237 | .1585 |
| cal -> C | .1545 | .1389 | .1141 | .1683 |

  - Glaring cells: live 684, cal -> A 519, B 280, C 583.
  - 11/11-type cells (Pacific, cool, Day 3, live .55-.69; 74 cells on 17 days, verified official .65, A .46, impact .36)
    map to .68 (A), .51 (B), .62 (C): on other months of this single cool season, similar cells verified impacts about half
    the time.
- (3) Impact events caught at >= 15% (1,177 events):

| | Day 3 | Day 2 | Day 1 |
|---|---|---|---|
| live | 52% | 59% | 67% |
| cal -> C | 47% | 54% | 63% |
| cal -> B | 35% | 44% | 52% |
| WPC SLGT+ | 23% | 33% | 45% |

  Detection alone ignores the larger area that buys it.

## 112. One target, two models: Days 1-3 stack rebuilt on impact and impact-or-FFG-exceedance (retrospective development screen) — written 2026-11-11 (time in the commit), before any fit, table or score
Origin: DESIGN_TARGET.md (forecaster, 2026-11-11), revised after two external reviews. The 16 months used here were
seen in sections 106-111, so this is a **retrospective development screen**, not independent evidence. The winter's
live cases are the independent check (DOCTRINE live audit). Nothing goes live without the forecaster's OK.

**112.1 Targets (per cell and valid day, Days 1-3):**
- I = impact: an FFW cell, or a UFVS report (`impact_gate.impact_labels`).
- U = I, or a UFVS hit without a recurrence-only layer: Stage IV > FFG, LSR flash / regular or USGS
  (`ufvs_layers79.npz` layers 0, 2, 3, 4). Recurrence-only hits count 0.
- Precedence: I implies U by definition.
- C truth = I, else 0.5 if U (fractional).
- Combined forecast: C_w = w P(I) + (1 - w) P(U). w = 0.5 is primary; 0.25 / 0.75 are reported only.
- Semantics: P(I) and P(U) are probabilities; C_w is a graded hazard estimate, not a probability of FFG exceedance.
  Categories drawn from C_w at 5 / 15 / 40 / 70 are C-based guidance (a stated product choice).

**112.2 Models (identical procedure for every target):**
- Design: the deployed v2.0 HFA + urban stack (`scripts/hfa.fit(urban=True)` columns, lr_fit(1.0), negative
  subsample default_rng(0) per day) and the capped calibration map.
- Fitted once per target: official (**baseline**: the same procedure on the current target, so the comparison isolates
  the target), I and U.
- Procedure: leave one month out over all months of the backtest; each month gets coefficients from the other months.
  Its map is fitted on the other months' out-of-fold predictions; that month's own truth is never used.
- This is the single nested procedure that DOCTRINE "ship what was scored" allows. A shipped file would be the same
  procedure applied to all rows, with this score reported.
- Downstream for all products: the D2b ceiling (G-conv cells -> min(p, 0.39), section 71 rule) on the product.
  Model B and the small-area rule are unchanged, as in sections 71 / 110.
- **Maps ablation:**
  - M0: no low-rate maps.
  - M1: deployed map design applied to each component, refit leave one month out against that component's own truth
    (R-east regional on all regime cells; West Oct-May regime map).
  - The baseline gets M1 against its deployed truths (official / v2w): that is the live design (110.1).
  - Primary candidate C-M0; C-M1 reported, and kept only if it beats C-M0 on C.

**112.3 Measures (rows: Days 1-3, cells with a live forecast, layer days):**
- plain BSS (reference = lead-day mean of that truth) on C, I, U, A (= U), official;
- reliability (5 / 15 / 40 / 70 bins) on each truth;
- per lead day, per region group (Pacific / WEST other / PLAINS / MDWST / SE / NE) and per season;
- glaring cells (>= 40%, WPC none);
- Day 3 / 2 / 1 impact-event detection (day x region events with >= 3 impact cells, an impact cell at >= 15%) together
  with the area at >= 15% (cells per day) and the share of >= 15% cells without U;
- monotonicity: share and size of P(I) > P(U);
- the label-composition table (I, U-only, recurrence-only, FFW share of I) by region x season.
Uncertainty: 14-day calendar blocks, 2,000 replicates, default_rng(112). Day x region events are counted once per
valid day.

**112.4 Acceptance (C-M0 at w = 0.5 vs the baseline):**
- (a) C plain BSS delta > 0 with P(delta > 0) >= 90%;
- (b) I plain BSS delta > 0 with P(delta > 0) >= 90%;
- (c) U not worse: P(delta < -m) < 80%, with m = .001 all, .002 cool, .002 WEST cool (DOCTRINE margins);
- (d) per lead day and per region group, no C or I delta with P(delta < -.002) >= 80%;
- (e) glaring cells not more than the baseline's;
- (f) Day 3 impact-event detection not lower than the baseline's by more than 3 points at an equal or smaller
  >= 15% area (reported with the area).
- Official UFVS is reported, not gated.
- All pass -> the forecaster decides on deployment under the standing rule (clear pass + double checks); a passing
  screen is labelled as such in DOCTRINE / HANDOFF.
- Any fail -> nothing changes, and the failing criteria are reported.

**108.8 Seed-0 screen, 2026-11-11 (output/s108_score.txt):** both candidates pass (a)-(c); W goes to the seed check
(largest delta, and simpler).
- Machinery: B0 vs B0 every delta 0; label set w differs from b0 only in the West (51,042 cell-days) and the
  one-cell border band (438), 0 elsewhere.
- Rows 2,870,676, 277 valid days, 40 blocks, 60,111 events. B0 cal-BSS .1117.

| | W | B0c |
|---|---|---|
| pooled delta (P(>0)) | +.0092 (100%) | +.0077 (100%) |
| Day 1 / 2 / 3 | +.0094 / +.0090 / +.0091 | +.0074 / +.0082 / +.0074 |
| West / East | +.0317 / +.0008 (P(<0) 23%) | +.0261 / +.0008 (24%) |
| warm / cool | +.0108 / +.0029 | +.0091 / +.0021 |
| PCST / SW / ROCK | +.0241 / +.0156 / +.0452 | +.0137 / +.0160 / +.0377 |
| NGP / SGP / MDWST | +.0010 / +.0019 / **-.0033 (P(<0) 95%)** | -.0023 / +.0003 / -.0013 |
| SE / NE | +.0069 / +.0008 | +.0206 / **-.0039 (P(<0) 100%)** |

- W's MDWST loss is not a gate (the rule's (c) is the East stratum, which passes). It is reported and checked at seeds 1-2.
- Seeds 1-2 next for B0 and W (108.4 (d)).

**112.5 Result, 2026-11-11 (output/s112_target.txt): C-M0 (primary) FAILS (c) and (f); C-M1 fails the same; nothing
changes.** Retrospective screen, 4,077,192 rows, 33 blocks.
- Machinery: I <= U on every row. P(I) > P(U) on 5.4% of rows, mean excess .0006, max .17 (not clipped).

Plain BSS, pooled:

| product | C | I | U | official | glaring | Day 3 detection / 15% area (cells/day) |
|---|---|---|---|---|---|---|
| baseline (official, same procedure) | .1606 | .0891 | .1732 | .1650 | 746 | 57% / 133 |
| C-M0 (w .5) | .1729 | .1218 | .1703 | .1532 | 323 | 53% / 99 |
| C-M1 (w .5, maps) | .1729 | .1228 | .1697 | .1524 | 302 | 52% / 96 |
| C-M0 w .25 (reported only) | .1711 | .1092 | .1756 | .1586 | 498 | 57% / 119 |
| C-M0 w .75 (reported only) | .1699 | .1289 | .1615 | .1444 | 243 | 48% / 78 |
| live | .1618 | .0918 | .1732 | .1657 | 684 | 52% / 117 |

- C-M0 gates:
  - (a) C +.0123, P(>0) 100%: pass;
  - (b) I +.0327 (Pacific +.113, PLAINS +.061), P(>0) 100%: pass;
  - **(c) U fail**: pooled -.0029 (P(<-.001) 88%), cool -.0119, WEST cool -.0150, WEST other -.0113;
  - (d) days / regions pass;
  - (e) glaring 746 -> 323: pass;
  - **(f) fail**: Day 3 detection 57% -> 53% (-4 points against the 3 allowed), at a 26% smaller 15% area.
- Calibration: C-M0 is calibrated on C in every bin (15-40%: fc .230, C .230; 40-70%: .497 / .501).
- The maps add nothing on C (C-M1 = C-M0 to 4 decimals); under 112.2 they would not be kept.
- Label composition: Pacific cool impacts are 75% reports, 25% FFW (elsewhere FFW is 53-97% of I); Pacific cool
  recurrence-only hits (.0118) outnumber impacts (.0094).
- **Post hoc, not a result:** at w = .25 every gated quantity moves the right way against the baseline (C +.0105, I +.020,
  U +.0024, glaring 498, Day 3 detection 57% at area 119). That weight was declared report-only. Choosing it now, on the
  data that showed it, is the selection the two reviews warned against. A weight test needs data not yet seen, i.e.
  the winter's live days.

## 113. Prospective shadow of the two-model target (weights 0.25 and 0.50) — written 2026-11-11 (time in the commit), before any shadow model is fitted or any shadow day exists
Section 112 failed at w = .5 (U cool loss, Day 3 detection -4 points). w = .25 looked better on every gated quantity,
but post hoc. This section tests both weights on days no choice has seen. Research shadow: never affects the first
guess. Shadow, not a direct deploy, because no candidate has passed a frozen test.

**113.1 Shadow models (fitted once, before the first shadow day):**
- Targets I and U as 112.1, same design and procedure as 112.2, applied to all backtest rows: coefficients on all
  rows; capped map on the all-month leave-one-month-out raw out-of-fold predictions (the DOCTRINE "one nested
  procedure").
- Files: models/stack_s112_I.json, models/stack_s112_U.json.
- Live (`scripts/live_v20.py`, switch models/ENABLE_S112): P(I) and P(U) computed once per init and day on the same
  design matrix as the live HFA + urban stack, written to day{d}_s112.npz.
  - Combined products: day{d}_v20s112w25.npz = .25 P(I) + .75 P(U) and day{d}_v20s112w50.npz.
  - Each goes through `live_modelb` as the live first guess does, except the low-rate maps: D2b ceiling, Model B HIGH
    gate, small-area rule -> day{d}_modelb20s112w25 / w50.
- Nightly parity guard: the same code path applied to the live stack file must reproduce day{d}_v20 (max |diff| < 1e-5);
  the result is written to meta and a failure is a run-health warning.

**113.2 Pairs and truths:**
- 00Z inits from the first shadow run on, Days 1-3; an init counts once all three leads have final UFVS (no
  provisional, no MRMS).
- Control: the live first guess (day{d}_modelb20).
- Truths: I = FFW cells or UFVS report layers; U = I or the UFVS layers Stage IV > FFG, LSR flash / regular, USGS
  (recurrence-only = 0); official reported.

**113.3 Endpoint:**
- the later of 60 counted inits and 2027-02-28; if 60 inits are not reached by 2027-04-30, evaluate then and mark
  strata without support as inconclusive;
- before the endpoint, counts only (no score);
- blocks: 3 consecutive valid days, 2,000 replicates, default_rng(113).

**113.4 Gates, each weight against the control (plain BSS, reference = lead-day mean of the truth):**
- (1) I: delta > 0 with P(delta > 0) >= 90%;
- (2) U: P(delta < -m) < 80%, with m = .001 all, .002 cool, .002 WEST cool (DOCTRINE);
- (3) per lead day and per region group (Pacific, WEST other, PLAINS, MDWST, SE, NE): no I or U delta with
  P(delta < -.002) >= 80%; a stratum with < 10 blocks is "inconclusive", not a pass;
- (4) glaring cells (>= 40%, WPC none) <= control;
- (5) Day 3 impact-event detection (day x region events with >= 3 impact cells, an impact cell at >= 15%) not lower
  than control by more than 3 points, at an equal or smaller >= 15% area.
- The combined value is checked for calibration on its own truth C_w = w I + (1 - w) U (reported, not gated); the
  weights are not compared on their combined score.

**113.5 Reading:**
- one weight passes -> it is the candidate for Stage 2;
- both pass -> the forecaster chooses (the weight is a product choice), shown side by side;
- none passes -> the two-model target is not adopted;
- inconclusive strata are listed.
- Stage 2 (its own section, the forecaster's OK) would combine the passing target with section 108 W in one rebuild
  of base and stack, verified against the live chain. The two gains are not assumed additive.

**108.9 Seed check, 2026-11-11 (output/s108_seeds_W.txt): W PASSES section 108 (rule (d) met).**
- W - B0 at the same seed, pooled: +.0092 / +.0096 / +.0099, each P(>0) 100%.
- Every lead day positive at every seed (+.0080 to +.0110).
- West +.0317 / +.0334 / +.0314; East +.0008 / +.0007 / +.0018.
- **MDWST is consistently worse:** -.0033 / -.0042 / -.0034, P(<0) 95 / 99 / 97%. Not a 108 gate, and MDWST's own
  scale is unchanged, so the loss is the shared model shifting toward the western labels. It is a real effect and must
  be a named check in Stage 2. SE consistently better (+.0069 / +.0066 / +.0127).
- Reading (108.4): W is the winner. Stage 2 (its own section, the forecaster's OK) rebuilds the live v3 final with W's
  scale and re-derives the downstream chain. Per 113.5, it is combined with the two-model target only if that shadow
  passes; otherwise Stage 2 for W alone. Nothing is live yet.

## 114. Impact-scale first guess, Phase 0: impact scorecard and baseline (ML vs WPC, Days 1-5) — written 2026-11-25 (time in the commit), before any number is computed
Origin: HANDOFF "Impact-scale first guess" (forecaster, 2026-11-25). Goal: a first guess the forecaster could issue as
is, in categories that mean what an ERO means in impact terms (all categories), with better skill and lead time than
WPC. Phase 0 is descriptive (the baseline). It fixes the truth, the scorecard and the pass rule that Phase 1 candidates
will be judged by. Nothing changes live.

**114.1 Truth (per 0.5-degree cell and ERO day 12Z-12Z).** The forecaster agreed this impact truth on 2026-11-25.
- **I (primary)** = any of:
  - an FFW cell (`ffw_truth.npz`: polygon intersects the cell while valid);
  - a UFVS LSR flash-flood report within 40 km (layer LSRFLASH);
  - a UFVS LSR flood report (layer LSRREG) that is rain-driven: native Stage IV 24-h total (`stage4/st4_<d>.npz`,
    q24) of at least 25.4 mm within 25 km of the report, on the same ERO day. A report passing that test counts
    within 40 km, as UFVS does.
- Why the rain test: offices differ in whether a rain-flooded road is logged as FLOOD or FLASH FLOOD. The test keeps
  rain-driven FLOOD reports and drops river, tidal and snowmelt reports on days without heavy rain.
- **Sensitivity truths (reported, not gated):**
  - I-strict = FFW or LSR flash only;
  - I-rain0.5 and I-rain2.0 = the rain test at 12.7 mm and 50.8 mm;
  - I-broad = FFW or any UFVS report (LSRFLASH, LSRREG, USGS; the section 111 truth B).
- Days with no UFVS layers or no FFW grid are excluded. Days whose Stage IV file is missing use I-strict for that day;
  the count of such days is reported.

**114.2 Products and rows.**
- **ML.** The 00Z live chain on the backtest:
  - Days 1-3: `early_detect_preds_s71_D2b.npz` p_v20, with the deployed small-area rule (`early_detect_smallarea.
    small_rule`) applied per init and day;
  - Days 4-5: `early_detect_preds_s71d45_current.npz` p_v12 (section 66 E2, as reproduced in section 71);
  - categories at 5 / 15 / 40 / 70.
- **Known gap in the ML product.** The Model B HIGH gate is not applied, so HIGH is pooled into MDT+ for all gated
  measures.
- **WPC.** The issued category from `wpc_ero_d15.npz`, same valid day and lead day.
- **Rows.** CONUS land cells where both products and the truth exist, valid days 2025-07-02 .. 2026-10-04.
- **Category values for Brier measures (same mapping for both products):** none .01, MRGL .10, SLGT .25, MDT .50,
  HIGH .75.

**114.3 Measures (each Day 1-5, Days 1-3 pooled, by region; uncertainty from 14-day block bootstrap, 1000 draws,
seed 0):**
- (a) **Reliability.** Impact frequency inside each category's area, against the ERO bands: MRGL 5-15%, SLGT 15-40%,
  MDT+ at least 40%. Reported with the 90% interval.
- (b) **Skill.** Brier skill score of the category values; reference = lead-day mean of the truth. Fair BSS
  (section 111 definition) is also reported.
- (c) **Detection.** POD and CSI of impact cells at MRGL+, SLGT+ and MDT+, with the area forecast at each level.
- (d) **Lead time.**
  - An impact event is a valid day x region (section 111 regions, Pacific split) with at least 3 I cells.
  - Lead at level L = the largest lead day (5..1) at which the product had level L or higher on at least one of the
    event's I cells; 0 if never.
  - Gain = ML lead - WPC lead per event. Reported as median, mean and share of events with gain >= 1, at MRGL+ and
    SLGT+. Days 4-5 count only where both products exist.
- (e) **Busts (paired).**
  - SLGT+ bust: a region x valid day x lead where the product has at least 5 SLGT+ cells and the impact frequency
    in them is below 5%.
  - MDT+ bust: at least 3 MDT+ cells and frequency below 15%.
  - Each is tallied as both / ML only / WPC only.
- (f) **Office breakdown.** Measures (a) and (e) by WFO for the 15 offices with the most SLGT+ cells, plus KEY, MFL
  and MTR named.

**114.4 Pass rule for Phase 1 candidates (fixed now, before the baseline is seen).** A candidate passes on I if every
item holds for Days 1-3 pooled and for each of Days 1, 2 and 3. Days 4-5 are reported; the same rule is applied but
not gated, because of the small sample.
- P1, reliability:
  - the SLGT impact frequency is within 15-40%, or its 90% interval overlaps the band;
  - the same for MRGL against 5-15%;
  - MDT+ frequency at least .30, or its interval reaches .40;
  - each category at least as close to its band as WPC's (distance 0 inside the band).
- P2, skill: BSS of category values above WPC's, with P(candidate <= WPC) < 20%.
- P3, lead time: median gain at least 1 day at SLGT+ and at MRGL+ (Days 1-5 events).
- P4, busts: ML-only busts no more than WPC-only busts, at SLGT+ and at MDT+ separately.
- P5, detection floor: POD at MRGL+ no lower than WPC's.
- The I-strict and I-rain sensitivities must not reverse P2 or P4. A reversal is flagged, and the forecaster decides.

**114.5 Reading.** The Phase 0 baseline (the raw ML chain) is scored by the same rule.
- If it already passes, the overlay's job is display only.
- Otherwise the failing items name what the Phase 1 overlay must fix.
- No candidate is built in this section.

**114.6 Result, 2026-11-25 (output/s114_scorecard.txt; truth cache data/processed/s114_truth.npz).**

*Reproduction checks, all exact:*
- I-broad equals FFW or `ufvs_reports` (the section 111 truth B) on every cell of 457 days.
- I-strict equals FFW or LSRFLASH.
- I-strict is within I, and I within I-broad, on every day.
- LSRREG: 3,614 reports; 2,888 pass the 1-inch rain test (12.7 mm: 3,126; 50.8 mm: 2,116); no day lacked Stage IV.

*Baseline, raw ML chain vs WPC, truth I, Days 1-3 pooled (384 days):*

| measure | ML | WPC |
|---|---|---|
| MRGL impact frequency (band 5-15%) | .057 | .065 |
| SLGT impact frequency (band 15-40%) | .155 [.143, .168] | .200 |
| MDT+ impact frequency (band 40%+) | .374 [.339, .407] | .452 |
| BSS of category values | .0662 | .0719 (P(ML <= WPC) 78%) |
| fair BSS (resolution) | .1067 | .0871 |
| SLGT+ POD / CSI / area | .500 / .151 / 156k | .310 / .144 / 82k |
| MDT+ POD / CSI / area | .110 / .093 / 16k | .029 / .028 / 3.5k |

- **By day.**
  - BSS of category values: ML is below WPC on Day 1 (.083 vs .091) and Day 2 (.060 vs .070). Day 3 is about
    level (.056 vs .054). Days 4-5 are well below (.025 vs .042; .010 vs .026).
  - Fair BSS: ML is higher on every day 1-5.
- **Lead time (1,017 impact events).**
  - SLGT+: median gain +1 day, mean +1.51; ML earlier in 62% of events, later in 3%. Never caught: ML 23%, WPC 49%.
  - MRGL+: median gain 0, mean +0.43; WPC already catches 90% of events at MRGL+, at a mean lead of 3.9 days.
- **Busts, both / ML only / WPC only.**
  - SLGT+: Day 1 89 / 219 / 55; Day 2 68 / 261 / 47; Day 3 46 / 252 / 56.
  - MDT+: Day 1 9 / 136 / 5; Day 2 2 / 80 / 4; Day 3 1 / 39 / 2.
- **114.4 rule on the baseline:**
  - P1 (reliability) fails on Days 1-3 pooled and on Days 1 and 2. ML's MDT+ sits below the band, while WPC's sits
    inside it.
  - P2 (skill) fails on Days 1-3 pooled and on each of Days 1, 2 and 3.
  - P3 passes at SLGT+ and fails at MRGL+.
  - P4 (busts) fails at SLGT+ and at MDT+.
  - P5 (detection) passes except on Day 1 (POD .823 vs .853).
- **Sensitivities.**
  - I-rain0.5, I-rain2.0 and I-broad give the same pattern.
  - I-strict widens the BSS gap: ML .033 vs WPC .059, P 100%. ML's SLGT area verifies more often through
    rain-driven FLOOD reports than through FFWs or flash reports.
  - No sensitivity reverses P2 or P4 (both fail everywhere).
- **Offices (Days 1-3, SLGT+ impact frequency, ML vs WPC).** Most offices are similar (RLX .35 / .40, EWX .30 / .32,
  OUN .17 / .17). Low verifiers:
  - BIS .03 / .06;
  - MFL .10 (318 cells) / .04 (70 cells);
  - KEY: no rows in the sample (no SLGT+ by either product).
  - MTR .37 / .50.

*Reading (descriptive; no candidate is built in this section):*
- (1) **The earlier "one category too hot" description does not hold on average.** On impact truth, ML's SLGT
  verifies at about 15% and its MDT+ at about 37%: the bottom of each band. WPC sits mid-band (20%, 45%).
  The 11/18 and 11/24 cases were real but not typical.
- (2) **The problem is area, not discrimination.**
  - ML issues about twice WPC's SLGT+ area and about 4.6 times its MDT+ area.
  - That buys much higher POD and a 1-day SLGT+ lead.
  - It also produces four to five times WPC's busts at SLGT+, and about 25 times at MDT+.
  - Fair BSS is higher on every day, so the ranking is better. The losses are where the category lines sit.
- (3) **Phase 1's job** is to move the lines so that each category verifies mid-band and ML-only busts drop to WPC's
  level, while keeping as much of the SLGT+ lead as possible. That is a recalibration / thresholding overlay; the
  ranking does not need to change.

*Rule issue found on reading:*
- P3 at MRGL+ cannot be met for most events. Leads are capped at Day 5, and WPC already has MRGL at Day 4-5 for most
  events (mean 3.9 days), so a median gain of 1 day is out of reach whatever the product.
- **Amendment (post hoc, recorded as such):**
  - P3 at MRGL+ becomes report-only;
  - P3 at SLGT+ stays gated;
  - the original result (MRGL+ fails) stays in this record.

## 115. Impact-scale first guess, Phase 1: overlay candidates (retrospective development screen) — written 2026-11-25 (time in the commit), before any candidate is fitted or scored
Origin: section 114.6. The raw chain ranks better than WPC but draws its category lines too low. Phase 1 tests
overlays that keep the ranking and move the lines. The sample is the same 2025-07 .. 2026-10 period. Every fit is
leave one calendar month out, so each month's grids come from coefficients fitted without that month. This is a
development screen; Phase 2 (prospective) is the independent check. Nothing goes live without the forecaster's OK.

**115.1 Candidates** (inputs: the section 114 ML grids p; target: truth I; per lead day 1-5):
- **A** (impact recalibration): isotonic regression of I on p, per lead day.
- **B** (regional recalibration): isotonic regression per lead day x region (section 114 regions, Pacific split)
  x season (cool Oct-May / warm). A stratum with under 200 impact cells in the training months falls back to A.
- **C** (regional plus impact factors):
  - Logistic regression per lead day on:
    - logit(p), clipped to .001-.999;
    - the urban share (`urban_frac.npz` u_frac_n3);
    - the 30-day dryness d30 for the init (`dryness/<init>.npz`);
    - an office factor = log((impact cells + 5g) / (Stage IV > FFG cells + 5)) per CWA, over the training months
      only (g = their pooled ratio; cells outside a CWA get log g);
    - one-hot region x season.
  - Then isotonic regression on the training months' logistic outputs, fitted within the training months.
- All candidates map to categories at 5 / 15 / 40 / 70. The small-area rule is not re-applied after recalibration;
  that is the same for every candidate.

**115.2 Selection rule (fixed now):**
- A candidate passes if it meets section 114.4 on truth I. P3 is gated at SLGT+ only (114.6 amendment). Also,
  I-strict and I-rain0.5 / I-rain2.0 must not reverse its P2 or P4. A reversal is flagged; it does not pass silently.
- **Among passers:** the highest Days 1-3 BSS of category values wins. Within .002 of each other, the simpler
  (A before B before C) wins.
- **If none passes:** the failing items are reported for each candidate, and none is selected. The next step is
  then the forecaster's decision.
- **Seed check:** the fits are deterministic; the bootstrap behind P2 and the intervals is rerun with seeds 1 and 2,
  and the verdict must not change.
- Also reported, not gated:
  - category areas against WPC's;
  - the MRGL+ lead;
  - Days 4-5 under the same rule;
  - the office table;
  - the 11/11 Pacific Day 3 and 11/18 California cells, where they fall in the sample (they do not: the sample ends
    2026-10-04).

**115.3 Result, 2026-11-25 (output/s115_overlay.txt; leave-one-month-out grids data/processed/s115_{A,B,C}.npz).
Selection: no candidate passes, so none is selected and the next step is the forecaster's decision. The raw chain
reproduces 114.6 exactly (Days 1-3 BSS .0662).**

Truth I, Days 1-3 pooled unless stated; WPC BSS .0719:

| | raw | A | B | C |
|---|---|---|---|---|
| BSS of category values | .0662 | .0981 | .1067 | **.1245** |
| SLGT / MDT+ impact frequency | .155 / .374 | .210 / .483 | .214 / .481 | .222 / .481 |
| SLGT+ area (WPC 82k) | 156k | 85k | 82k | 92k |
| SLGT+ POD (WPC .310) | .500 | .344 | .350 | .410 |
| MRGL+ POD (WPC .781) | .805 | .705 | .720 | .735 |
| SLGT+ lead: median gain / mean / share earlier | +1 / +1.51 / 62% | 0 / +.72 / 42% | 0 / +.85 / 46% | **+1 / +1.39 / 56%** |
| ML-only vs WPC-only busts, SLGT+ Day 1 / 2 / 3 | 219/55, 261/47, 252/56 | 116/83, 142/65, 150/70 | 107/78, 133/71, 138/66 | 106/84, 134/71, 162/73 |
| same at MDT+ | 136/5, 80/4, 39/2 | - | 34/11, 28/4, 34/3 | 51/10, 43/3, 29/2 |

- **C** passes P1 (reliability) and P2 (skill) on Days 1-3 and on each day, with P(ML <= WPC) 0% everywhere. It
  passes P3 (SLGT+ lead). It fails P4 (busts) and P5 (MRGL+ POD: .735 vs .781 overall; Day 1 .768 vs .853).
- **C on Days 4-5 (reported):** BSS .078 vs .042 and .057 vs .026.
- **B** passes P1 and P2 but fails P3, P4 and P5. **A** fails P3, P4 and P5.
- No sensitivity truth reverses P2 or P4 for any candidate.
- **Offices under C, SLGT+ frequency vs WPC:** MFL .16 vs .04; BIS .10 vs .06; GJT .16 vs .10; MTR .55 vs .50.
  The office factor raises the low-warning offices toward the band.
- **Where C's ML-only SLGT+ busts fall (Days 1-3, 402 region-days):**
  - 80% are in the warm season (Jun-Sep), led by WEST other (monsoon) 93, SE 75, PLAINS 60, MDWST 45 and NE 41;
  - 83% are region-days where WPC had nothing at SLGT+;
  - the median bust area is 10 cells, and 52% are 10 cells or smaller.

*Reading:*
- C is closest. It beats WPC on skill (about 1.7x), on reliability and on the SLGT+ lead, and it misses on two things:
  - a narrower MRGL than WPC (WPC's MRGL area is 64% larger and verifies lower, .065 vs .086);
  - too many small, isolated warm-season SLGT areas that do not verify.
- Both look addressable within the overlay: a lower MRGL line, plus a small-area rule at SLGT like the deployed MRGL
  rule. That is a new pre-registered section (115b) if the forecaster agrees. Nothing is selected from 115.

## 115b. Phase 1b: candidate C plus a Slight small-area rule and a lower Marginal line — written 2026-11-25 (time in the commit), before any variant is computed
The forecaster approved this round on 2026-11-25 ("try it") after 115.3. Input: the section 115 C grids,
leave-one-month-out and unchanged. Two post-processing rules target the two items C failed:
- P4 (busts): 52% of C's ML-only SLGT+ busts were 10 cells or smaller.
- P5 (MRGL+ POD): WPC's MRGL area is 64% larger.

Neither rule is fitted, so no data is used beyond choosing among the pre-declared variants. That choice uses the
same sample, which makes this a development screen. Phase 2 (prospective) is the independent check.

**115b.1 Rules (applied per valid day and lead day, Days 1-5):**
- **S(N), the SLGT small-area rule.** It mirrors the deployed MRGL rule:
  - group the SLGT+ cells (p >= .15, land) by connecting cells within 60 km;
  - a group with fewer than N cells and a peak below .40 has its cells set to min(p, .149).
- **M(t), the lower MRGL line.** Cells with t <= p < .05 are raised to .05, so the MRGL line sits at t.
- The order is S, then M.

**115b.2 Variants:** C+S(8)+M(.04), C+S(8)+M(.03), C+S(15)+M(.04), C+S(15)+M(.03). C itself is the reference.

**115b.3 Selection:**
- The 115.2 rule applies unchanged: the 114.4 gates on truth I, with P3 gated at SLGT+ only, and no P2 / P4
  reversal under I-strict, I-rain0.5 or I-rain2.0.
- Among passers, the highest Days 1-3 BSS of category values wins.
- Within .002, the smaller change wins: t = .04 before .03, then N = 8 before 15.
- If none passes: report the failing items. Nothing is selected, and the forecaster decides.
- The selected variant's verdict is rechecked with bootstrap seeds 1 and 2 and must not change.

**115b.4 Result, 2026-11-25 (output/s115b_rules.txt). Selection: no variant passes, so none is selected and the
forecaster decides. C reproduces 115.3 exactly (Days 1-3 BSS .1245).**

Truth I; WPC Days 1-3 BSS .0719, MRGL+ POD .781, SLGT+ busts (WPC only) shown in each row:

| | BSS | MRGL+ POD | SLGT+ lead median / mean / earlier-later | SLGT+ busts ML-only vs WPC-only, Day 1 / 2 / 3 | MDT+ busts, Day 1 / 2 / 3 |
|---|---|---|---|---|---|
| C | .1245 | .735 | +1 / +1.39 / 56-6% | 106/84, 134/71, 162/73 | 51/10, 43/3, 29/2 |
| S8+M.04 | .1240 | .778 | 0 / +1.08 / 48-9% | 77/93, 102/77, 122/74 | unchanged |
| S8+M.03 | .1191 | .826 | 0 / +1.08 / 48-9% | 77/93, 102/77, 122/74 | unchanged |
| S15+M.04 | .1244 | .778 | 0 / +0.84 / 43-12% | 53/103, 60/81, 68/79 | unchanged |
| S15+M.03 | .1195 | .826 | 0 / +0.84 / 43-12% | 53/103, 60/81, 68/79 | unchanged |

- **S15+M.03 is the closest variant.**
  - It passes: P1 on every day (SLGT .23, MDT+ .48); P2 on every day (Day 1 .146 vs .091, Day 2 .116 vs .070, Day 3
    .097 vs .054); P4 at SLGT+ (fewer ML-only busts than WPC-only on each day); and P5 pooled and on Days 2-3.
  - It fails: P5 on Day 1 (.849 vs .853); P3 (SLGT+ median gain 0, mean +0.84 days, earlier in 43% of events and later
    in 12%); and P4 at MDT+.
- No variant changes the MDT+ busts. S(N) only acts on groups peaking below .40, so MDT+ was out of its reach by
  design. That was an omission in 115b.1, not a test of an MDT rule.
- **Trade-off shown by the variants.** Removing small isolated SLGT areas cuts busts below WPC's, but it also removes
  early detections: many events first appear at Day 3-5 as small SLGT areas. The SLGT+ lead goes from +1.39 to +0.84
  days mean, with the median from +1 to 0. Within this sample, P3 and P4 at SLGT+ were not met together by any rule
  tried.

## 115c. Phase 1c: Moderate small-area rule on top of S15 + M, with the forecaster's lead/bust priority — written 2026-11-25 (time in the commit), before any variant is computed
**Forecaster decision (2026-11-25, after 115b.4): fewer busts take priority over a full-day lead.** P3 at SLGT+
changes, prospectively for this and later rounds, from "median gain >= 1 day" to both:
- the share of events caught earlier than WPC is at least twice the share caught later;
- the mean gain is at least +0.5 days.
Every other 114.4 item is unchanged. The forecaster also approved this round, aimed at the MDT+ busts that 115b left
untouched.

**115c.1 Rules:**
- **D(N), the MDT small-area rule.** Group the MDT+ cells (p >= .40, land) by connecting cells within 60 km. A group
  with fewer than N cells and a peak below .70 has its cells set to min(p, .399).
- It is applied after S(15), then M(t).

**115c.2 Variants:** S15 + D(5) + M(.03), S15 + D(10) + M(.03), S15 + D(5) + M(.025), S15 + D(10) + M(.025).
- M(.025) is included because S15 + M(.03) missed Day 1 MRGL+ POD by .004 (.849 vs .853). D cannot change MRGL+.
- Reference: S15 + M(.03) from 115b.

**115c.3 Selection:**
- A variant passes 114.4 on truth I with the amended P3, and has no P2 / P4 reversal under I-strict, I-rain0.5 or
  I-rain2.0.
- Among passers, the highest Days 1-3 BSS of category values wins.
- Within .002, the smaller change wins: t = .03 before .025, then N = 5 before 10.
- The selected variant's verdict is rechecked with bootstrap seeds 1 and 2.
- If none passes: report and stop for the forecaster.
- **A passing variant becomes the Phase 2 candidate:** a prospective shadow layer on the map. It needs the
  forecaster's OK and its own deployment checks. Nothing goes live from this section.

**115c.4 Result, 2026-11-25 (output/s115c_rules.txt). Selection: no variant passes, so none is selected and the
forecaster decides.** The reference S15 + M(.03) reproduces 115b.4 (BSS .1195).

| variant | BSS D1-3 | Day 1 MRGL+ POD (WPC .853) | MDT+ busts ML-only vs WPC-only, Day 1 / 2 / 3 | failing items |
|---|---|---|---|---|
| S15+M.03 (ref) | .1195 | .849 | 51/10, 43/3, 29/2 | P5 Day 1, P4 MDT+ |
| S15+D5+M.03 | .1190 | .849 | 41/10, 30/4, - | P5 Day 1, P4 MDT+ |
| S15+D5+M.025 | .1151 | .861 | 41/10, 30/4, - | P4 MDT+ |
| S15+D10+M.03 | .1190 | .849 | 16/11, 10/4, 6/3 | P5 Day 1, P4 MDT+ |
| S15+D10+M.025 | .1150 | .861 | 16/11, 10/4, 6/3 | **P4 MDT+ only** |

- **S15 + D10 + M(.025) passes every item except P4 at MDT+** (32 vs 18 over Days 1-3). Days 1-3 against WPC:
  - BSS .115 vs .072, P(ML <= WPC) 0% on each day;
  - SLGT / MDT+ impact frequency .23 / .48 or above;
  - MRGL+ POD .850 vs .781 (Day 1 .861 vs .853);
  - SLGT+ ML-only busts 53 / 60 / 68 vs WPC-only 103 / 81 / 79;
  - SLGT+ lead mean +0.84 days, earlier in 43% of events and later in 12%;
  - MDT+ area 6.8k vs 3.5k cells, POD .061 vs .029.
- No sensitivity truth reverses P2 or P4.
- **Reading.** This is the third rule round on the same 16 months. Further tuning here risks fitting the sample.
  The remaining MDT+ excess is small in absolute terms (14 region-days over 384 days) but real (about 1.8x WPC).
- The honest next test is prospective: Phase 2, a display-only shadow on independent days, with the MDT+ bust count
  as a named watch item. That is the forecaster's call.

**115c.5 Phase 2 deployment, 2026-11-25 (forecaster OK: "let's do the display only shadow").**
- **Model.** `models/impact_overlay.json` (sha256 48b45ca1...): candidate C fitted on all 16 months, plus S(15),
  D(10) and M(.025). Per-cell office factors and region labels are stored in the file, so the cloud needs no
  shapefiles.
- **Live.** `scripts/live_impact_overlay.py`, a nightly step after the live archive. It reads `day{d}_modelb20.npz`
  (the issued first guess, unchanged) and the init's dryness, and writes `day{d}_impactov.npz` and
  `meta_impactov.json`. Map field `fg_imp`, with category outlines.
- **Checks, all exact:**
  - stand-alone apply vs the fit-time in-sample values on every backtest day, Days 1-5: max |diff| 0, after fixing
    float32 inputs (float64 gave .0024 through near-vertical isotonic steps);
  - stored per-cell factors vs the shapefile path: 0;
  - rules() vs the 115b/c functions on all 1,919 C grids: 0;
  - the live script on a scratch copy of 20261124 reproduces the hindcast, and its input files are byte-identical
    afterwards.
- **Static bundle** re-uploaded (manifest 251 files; upload run 45725042045, success).
- **Known differences from the backtest:**
  - Days 1-3 live input includes the Model B HIGH gate. The backtest p was D2b plus the small-area rule; the HIGH gate
    only lowers cells at .70 or above, which are rare.
  - Days 4-5 live input is `day{4,5}_modelb20` rather than the section 66 E2 p_v12 used in the backtest.
- **Hindcast 00Z 11/24** (output/shadow_hindcast_20261124.png), against the forecaster's issued outlook:
  - Day 1 MRGL only (California, Florida, Olympics);
  - Day 2 SLGT over SE FL and the Olympics, but only MRGL on the Carolina coast (forecaster SLGT; next day 25%);
  - Day 3 SLGT from VA to NYC with a small MDT core near NJ / NYC (forecaster MRGL; next day SLGT DE-NJ-NYC).
  - Not yet verified.
- **Phase 2 endpoint, fixed now:** 30 live days or 2027-01-31, whichever is later. Scored by the section 114 rule
  (P3 as amended in 115c) on final UFVS-era truth against WPC's issued outlooks. Named watch items: MDT+ busts, and
  coastal-Carolina-type SE cool-season under-forecasts (11/25 hindcast).

**115c.6 Shadow paused, 2026-11-26 00Z (before its first live run).**
- **The miss.** In the 11/24 hindcast, Day 2 (valid 11/25) dropped the Carolina coast to MRGL. The raw chain had
  .33-.46 there and the forecaster had SLGT (next day WPC went to 25%). MHX had issued 8 FFWs and ILM 1 by 00Z with
  the day half over. The forecaster: a shadow that shows MRGL where WPC has 25% and several inches are expected is not
  acceptable.
- **Diagnosis.** In C, three additive penalties stacked:
  - dryness d30 of -1 to -2.4 (bottom 1-5% of the training rows; coefficient +.28);
  - the MHX / ILM office factor (-.07 to -.50; coefficient +.77);
  - SE cool vs SE warm (-.16 vs +.50).
  Together they took .33-.46 to .08-.28, and S(15) then removed what was left of SLGT.
- **The training data contradicts the dryness penalty for strong signals.** Rows with raw p >= .25 and d30 <= -1.2
  verified .242 (n = 3,728), against .254 for all raw p >= .25 rows. The additive term, learned mostly from
  low-probability rows, over-applies to strong signals. The section 114 scorecard pools everything, so this did not
  show in any gate.

## 115d. Overlay fix: adjustments that fade with signal strength, plus a strong-signal gate — written 2026-11-26 (time in the commit), before any fit or score
The forecaster approved this on 2026-11-26. Same sample, the same leave-one-month-out procedure, and the same
section 114 scorer, with P3 as amended in 115c.

**115d.1 Variants:**
- **C2.** As C, plus interaction terms (urban, d30, office factor, region x season one-hot) x logit(p). The model can
  let each adjustment shrink as the raw signal strengthens. Then isotonic regression, then S(15), D(10), M(.025).
- **C2G.** C2 plus guard G: the final category is never more than one level below the raw chain's category. Cells
  below that floor are raised to the bottom of the floor band (.05 / .15 / .40).
- **CG.** The old C plus guard G (tests whether the guard alone is enough).

**115d.2 New gates, on top of 114.4 with P3 amended:**
- **P6, strong-signal demotions verify like what they were demoted to.**
  - Consider cells where the raw chain had p >= .25 but the candidate is below .15 (demoted to MRGL or none).
  - Their impact frequency on truth I must be below .15.
  - This is checked on Days 1-3 pooled and in three subsets:
    - the driest decile of d30 among raw p >= .25 rows;
    - the bottom quartile of office factor among those rows;
    - the cool season.
  - A subset with fewer than 200 such cells is reported, not gated.
- **P7, the case behind this section (a single case, gated at the forecaster's explicit requirement).** The 00Z 11/24
  Day 2 grid must have at least one SLGT+ cell within 34-36.6N, 78.5-75.3W where the raw chain is .33 or above. The
  inputs are the live `day2_modelb20` grid and dryness for 20261124.
- P6 is also computed for the old C and reported.

**115d.3 Selection:**
- A variant passes 114.4 (amended), P6 and P7, with no P2 / P4 reversal under the sensitivity truths.
- Among passers, the highest Days 1-3 BSS wins. Within .002, the order is CG, then C2, then C2G (fewest added parts
  first).
- If none passes: report it. The shadow stays paused, and the forecaster decides.
- A passing variant replaces `models/impact_overlay.json` (refit on all months). It goes through the 115c.5 checks
  (exact apply, rule equality, scratch live run, static bundle re-upload) before the step is re-enabled.

**115d.4 Result, 2026-11-26 (output/s115d_fix.txt). No variant passes; the shadow stays paused.**

| variant | BSS D1-3 | P6 (strong demotions: all / driest / low-office / cool) | P7 | MDT+ busts ML-only vs WPC-only, D1 / 2 / 3 | other 114.4 |
|---|---|---|---|---|---|
| C (reference) | .1150 | .108 / .125 / .078 / .143 pass | FAIL (0 of 6) | 16/11, 10/4, 6/3 | pass |
| CG | .1147 | .101 / .104 / .071 / .129 pass | pass (3 of 6) | 16/11, 13/4, 13/3 | pass |
| C2 | .1156 | .101 / .109 / .077 / .119 pass | FAIL (0 of 6) | - | P4 MDT+ fail |
| C2G | .1147 | .098 / .099 / .073 / .114 pass | pass (3 of 6) | 21/11, 13/4, 12/3 | pass |

- **Reading.**
  - On the 16 months, C's demotions of strong raw signals verified like MRGL in every subset, including the driest
    decile (.125). The Carolina case is real but atypical, and only the case gate catches it.
  - The interaction terms (C2) do not rescue it: S(15) still trims the narrow coastal SLGT.
  - The guard does rescue it. Its extra MDT+ busts come from raw cells at .70 and above being floored at MDT. The
    backtest raw chain lacks the live Model B HIGH gate, so that is partly an artifact.

## 115e. Guard capped at SLGT, plus stronger MDT control — written 2026-11-26 (time in the commit), before any variant is computed
The forecaster instructed on 2026-11-26: "keep working until you get something that works". Base: the 115 C grids
(leave-one-month-out), then S(15), then an MDT rule, then M(.025), then guard G'.

**115e.1 Rules:**
- **G'**, the guard capped at SLGT: the final category is never below min(raw category - 1, SLGT). Cells under the
  floor are raised to the bottom of the floor band.
- **The MDT rule**, one of four variants:
  - D10, as in 115c;
  - D20 (groups under 20 cells);
  - D10 + K;
  - D20 + K.
  - K is a peak rule: any MDT+ group (60-km connected) whose peak is below .50 is set to min(p, .399).
- Variant order for the tie-break (smallest change first): D10, D20, D10+K, D20+K.

**115e.2 Selection:**
- The 115d gates, unchanged: 114.4 with P3 amended, P6, P7, and no P2 / P4 reversal under the sensitivity truths.
- P7 uses the full-sample C model (`models/impact_overlay.json`) with the same rule chain.
- Among passers, the highest Days 1-3 BSS wins; within .002, the earliest in the order.
- If none passes, the next round is designed from the failing items.
- A passer goes through the 115c.5 deployment checks before the step is re-enabled.

**115e.3 Result, 2026-11-26 (output/s115e_rules.txt). Passers: D20 and D20+K. Selected: D20** (BSS .1138 vs .1139,
within .002; D20 comes first in the order). Seeds 1 and 2 both pass.
- **D20 against WPC, Days 1-3:**
  - BSS .114 vs .072 (Day 1 .142 / .091, Day 2 .109 / .070, Day 3 .091 / .054);
  - SLGT / MDT+ impact frequency .237 / .526;
  - MRGL+ POD .852 vs .781;
  - SLGT+ ML-only busts 67 / 67 / 70 vs WPC-only 98 / 81 / 78;
  - MDT+ ML-only busts 6 / 3 / 1 vs WPC-only 13 / 4 / 3;
  - SLGT+ lead mean +0.90 days, earlier 45%, later 11%;
  - P6 passes; P7 passes.
- **Deployed-rule check.** `impact_overlay.rules` was updated to the 115e chain (model file rules D_n 20, guard
  cap_slgt). It equals the s115e chain on all 1,919 grids (max |diff| 0).
- **The v2 hindcast for 11/24 Day 2 shows a P7 weakness.** Only 3 SLGT cells remain in the Carolina box: the raw MDT
  cells inland (Pitt / Beaufort / Carteret). The coastal cells at raw .33 stay MRGL. P7 asked for at least one cell,
  which is weaker than the forecaster's requirement (no MRGL where WPC has 25% and several inches are expected).
  That is fixed in 115f.

## 115f. Forecaster requirement as a stronger guard — written 2026-11-26 (time in the commit), before any variant is computed
Base: the 115e D20 chain. The guard floor is strengthened so that strong raw signals keep SLGT. It is applied after
the D20 chain and before the existing G'.
- **Variants:**
  - **H30:** raw p >= .30 -> final >= .15;
  - **H25:** raw p >= .25 -> final >= .15.
- **P7 strengthened (P7'):** in the 11/24 Day 2 Carolina box (34-36.6N, 78.5-75.3W, raw >= .33), at least 75% of the
  cells must be SLGT+. P7 itself stays as well.
- **P6 is reported only for these variants.** By construction they demote no raw >= .25 / .30 cell below SLGT, so P6
  is trivially met there for the cells the guard covers.
- **Selection:** 114.4 (P3 amended), P6, P7' and no sensitivity reversals must all hold. Highest Days 1-3 BSS wins;
  within .002, H30 before H25. Seeds 1 and 2 are rechecked.
- **If neither passes:** the forecaster's requirement conflicts with the bust gates on this sample. That is reported
  with both sides' numbers, and the forecaster chooses.

**115f.1 Result, 2026-11-26 (output/s115f_rules.txt). No variant passes.** Both pass the stricter Carolina gate (P7':
6 of 6 cells SLGT), but both fail P4 at SLGT+:
- **H30:** ML-only vs WPC-only SLGT+ busts 87/85, 86/75, 91/77 (264 vs 237); BSS .1110;
- **H25:** 107/82, 106/73, 106/72 (319 vs 227); BSS .1079.
- A flat probability floor buys the Carolina case with busts. The forecaster's requirement concerns places where
  several inches are expected. In the case, the AIFS Day 2 QPF in the box was 3.0-4.5 in.

## 115g. QPF-conditioned SLGT floor — written 2026-11-26 (time in the commit), before any variant is computed
Base: the 115e D20 chain. Floor (Days 1-3 only, where the AIFS total exists): where raw p >= r and AIFS 24-h QPF >= q
(`v20_inputs` key `{day}_aifs_tot`; the backtest uses `v20_inputs_2run/<init>.npz` and live uses
`v20_inputs_live_2run/<init>.npz`), the final value is at least .15.
- **Variants, in tie-break order (narrowest first):**
  - **Q3:** r .25, q 3.0 in;
  - **Q2b:** r .30, q 2.0 in;
  - **Q2:** r .25, q 2.0 in.
- **Gates:** as in 115f. 114.4 with P3 amended, P6, P7' (at least 75% of the Carolina box SLGT+; the case's AIFS is
  taken from the published 20261124 map record), and no sensitivity reversals.
- **Selection:** highest Days 1-3 BSS among passers; within .002, the first in the order. Seeds 1 and 2 rechecked.
- **If none passes:** report and design the next round from the failing items.

**115g.1 Result, 2026-11-26 (output/s115g_rules.txt). Passers: Q2b and Q2. Selected: Q2b** (r .30, q 2.0 in; BSS
.1138 for both, so the order decides). Seeds 1 and 2 both pass. Q3 failed P7' (3 of 6).
- **Q2b, Days 1-3:** identical to D20 on every pooled measure. SLGT+ busts 67 / 67 / 70 vs WPC-only 98 / 81 / 78.
  MDT+ busts 6 / 3 / 1 vs 13 / 4 / 3. P6 passes. P7' 6 of 6.
- The QPF floor is narrow: in the backtest it changes very few cells.

**115g.2 Redeployment, 2026-11-26.**
- `models/impact_overlay.json` (sha256 9ffdf4f917e052b8...): rules S15, D20, M.025, guard capped at SLGT, QPF floor (Q_r .30,
  Q_in 2.0). `impact_overlay.rules` gains the AIFS floor. `live_impact_overlay.py` reads the AIFS Day 1-3
  totals from `v20_inputs_live_2run/<init>.npz`; if none are found the floor is skipped, recorded in meta
  (`aifs_source`, `aifs_days`).
- **Checks:**
  - deployed rules vs the 115g Q2b chain on all 1,919 grids: max |diff| 0 (calibrate unchanged since 115c.5);
  - scratch live run on 20261124: Carolina box 6 of 6 SLGT, inputs byte-identical afterwards.
- **v3 hindcast** (output/shadow_v3_hindcast_20261124.png):
  - Day 2 SLGT along the eastern NC coast into SE VA, and over SE FL;
  - Day 3 SLGT from VA to NYC;
  - Day 1 MRGL only.
- The nightly step is re-enabled. The Phase 2 endpoint and watch items are as in 115c.5.

**115c.6 correction, 2026-11-27.** The 115c.6 statement "MHX had issued 8 FFWs and ILM 1 by 00Z" is **wrong**. Those
counts came from an IEM `sbw.geojson` query whose `phenomena=FF&significance=W` parameters are ignored; it returns
every storm-based product.
- **The true FF.W count for valid 11/25** (12Z 11/25 - 12Z 11/26) is 3: MHX 1 (issued 05:27Z 11/26) and RAH 2
  (08:50Z, 09:40Z).
- **SE FL and the Keys had no FFWs.** The rest of what the query returned:
  - 46 Special Marine Warnings;
  - 14 Flood Advisories (MHX 5, MFL 3, KEY 2, others 1 each);
  - 5 river Flood Warnings;
  - 3 areal Flood Warnings;
  - 1 river Flood Advisory.
- **What still stands.** The 115d-115g changes rested on the forecaster's requirement (no MRGL where WPC has 25% and
  several inches are expected) and on the training-data evidence in 115c.6, not on the FFW count. The Carolina box did
  verify: provisional UFVS 28 coverage cells, 15 FFW cells (MHX / RAH), all inside the raw chain's SLGT+ on Day 1.
- **Preliminary verification for valid 11/25, with the correct truth:**
  - CONUS: coverage 43 cells; impacts 15 strict, 19 with flood LSRs.
  - Day 1, SLGT+ impact POD: WPC 13/15, raw chain 15/15, shadow v3 15/15. SLGT+ coverage hit rates .60 / .53 / .64.
  - Day 2, SLGT+ impact POD: WPC 8/15, raw 14/15, shadow 8/15.
  - Day 3, SLGT+ impact POD: WPC 6/15, raw 15/15, shadow 14/15.
- **Gotcha.** Filter `sbw.geojson` results client-side on properties phenomena / significance.

## 115h. Targeted exemptions from the D20 MDT small-area rule (sixth rule round on the same sample) — written 2026-11-28 (time in the commit), before any variant is computed
Origin: the 12/01 SoCal case. In the 11/27 and 11/28 runs, D20 removed a compact coastal MDT (16 and 19 cells) that
WPC issued as MDT at Day 4. The forecaster asked for a test now. **115e already rejected a lower size limit:** D10
failed P4 MDT+ (32 vs 18). This tests exemptions only.

**Base:** the 115 C grids (leave-one-month-out) -> S(15) -> MDT rule variant -> M(.025) -> guard G' -> QPF floor
(.30 / 2 in), i.e. the deployed v3 chain with only the MDT rule changed.

**Variants:**
- **E-warm:** D20 applies only to valid months Jun-Sep. Cool-season MDT groups of any size are kept.
- **E-peak:** D20, except a group whose pre-rule peak is >= .50 is kept.
- **E-both:** a group is kept if cool-season OR peak >= .50.

**Gates (as 115g):** 114.4 with P3 amended, P6, P7', and no P2 / P4 reversal under the sensitivity truths. MDT+ busts
are also reported by season.

**Selection:** highest Days 1-3 BSS among passers; within .002 the order is E-peak, E-warm, E-both (smallest change
first). Seeds 1 and 2 rechecked.

**Use:** a passer is **not** a replacement for v3. It becomes a parallel display layer (v3b) next to v3 and is compared
prospectively, from 12/01 onward, by the 114 rule on live days. If none passes: v3 stays alone, and the result is
recorded.

**115h.1 Result, 2026-11-28 (output/s115h_rules.txt). No variant passes; v3 stays alone.** Every variant fails only on
P4 at MDT+. All of them pass P1-P3, P5, P6 and P7', and BSS is unchanged (.1144-.1149).

MDT+ busts, ML-only vs WPC-only, Days 1-3:

| | cool | warm | total |
|---|---|---|---|
| D20 (deployed v3) | 3 / 3 | 7 / 17 | 10 / 20 |
| E-warm (no D20 in Oct-May) | **17 / 3** | 7 / 17 | 24 / 20 |
| E-peak (keep groups peaking >= .50) | 14 / 3 | 63 / 16 | 77 / 19 |
| E-both | 17 / 3 | 63 / 16 | 80 / 19 |

**Reading.**
- On the 16-month record, small cool-season MDT groups of the kind D20 removes busted about 6 times as often as WPC's
  (14 more ML-only cool-season busts).
- A high peak does not separate good small MDTs from busts.
- The record supports D20 in exactly the 12/01 situation. 12/01 is one independent case. If it verifies at MDT
  level, it is a counterexample to log, not grounds to change the rule.

## 115i. Model B severity override of the shadow's MDT trimming — written 2026-11-29 (time in the commit), before any number is computed
Origin: the 12/01 SoCal event. On the 00Z 11/29 run, Model B severity at Day 3 reached .459 (median .234 over the raw
chain's MDT cells there). In the backtest, the 99th percentile of Day 3 raw-MDT severity is .203; the Day 3 tau (HIGH
threshold) is .133. The shadow's calibration and the D20 rule removed that MDT, while WPC carries an internal 55% with
HIGH considered.
- **The forecaster (2026-11-29):** high-impact events must not be missed. The bust gate weighs every bust the same,
  so it does not capture that asymmetry.

**115i.1 Rule V** (applied last in the v3 chain, Days 1-3, where severity and tau exist): where Model B severity >= that
lead's tau (Day 1 .405, Day 2 .40, Day 3 .133) and the raw chain >= .40, the final value is max(final, .40). No MDT
cell with high-end severity can be calibrated or trimmed below MDT. V never raises anything above what the raw chain
already has at MDT, and never creates HIGH.

**115i.2 Gates:** as 115g/h (114.4 with P3 amended, P6, P7', no P2 / P4 reversal). Also reported: the backtest cells
and region-days V changes, their impact frequency, and the change in MDT+ busts. In the backtest, sev >= tau occurs in 7
Day 1 cells, 0 Day 2 cells and 802 Day 3 cells (62 at raw MDT+). **This test can only show no harm, not benefit.** The
benefit argument rests on Model B's own validation (the HIGH gate) and on 12/01 being outside the backtest range.

**115i.3 Decision:** if V passes the gates, it is deployed into the shadow as v3.1, with the same deployment checks as
115c.5. If it fails, v3 stays. Seeds 1 and 2 are rechecked.

**115i.4 Result and deployment, 2026-11-29 (output/s115i_sev.txt). v3+V passes 114.4 on I (seeds 1 and 2 pass); no
sensitivity reversal.**
- **Effect on the backtest:**
  - V changes 58 cells on 6 grids (Days 1-3);
  - **those cells verified impacts at only .052**;
  - Day 3 ML-only MDT+ busts 1 -> 4 (WPC-only 3); P4 at MDT+ still passes overall;
  - BSS .1136 vs .1138.
- **Reading.** No meaningful harm. The backtest gives no evidence of benefit, and its tiny sample leans the other way.
  Deployment rests on 115i.3 (pre-registered) and the forecaster's high-impact asymmetry.
- **The 12/01 Day 3 (00Z 11/29) with V:** 19 MDT cells in SoCal at .40, plus 15 MDT cells elsewhere (Las Vegas /
  Phoenix areas, where severity also reached tau).
- **Deployed as shadow v3.1.**
  - `models/impact_overlay.json` (sha256 533710175587b3e0...) rules.V = true.
  - `impact_overlay.sev_override`; `live_impact_overlay` reads severity and tau from day{d}_modelb20.npz; meta records
    `sev_override_days`.
- **Checks, all exact:** deployed V vs the 115i rule on 1,176 Day 1-3 grids, |diff| 0; scratch live run on 20261129
  reproduces 19 SoCal MDT cells; inputs byte-identical.
- **Watch item added:** MDT cells restored by V, and how they verify.
- **11/29 00Z redone as v3.1** (display only; forecaster request).
  - Rule V is the last step of the chain, so v3.1 = sev_override(published v3 result). It was applied to the published
    20261129 day{1-5}_impactov.npz with that run's Model B severity and tau.
  - Shipped through the `fixes` release (fixes-20261129-impactov31.tar.gz, re-applied every run) and published by a
    viewer run at 07:40Z.
  - The site's Day 3 now has 34 MDT cells, 19 of them in SoCal. This matches the scratch v3.1 run exactly.

## 115j. Rule V narrowed: restore only what the area rules removed — written 2026-11-29 (time in the commit), before any number is computed
**Problem found on the live 12/01 Day 3 (00Z 11/29, v3.1).** V raised 34 cells to MDT:
- 15 had a calibration-only value of .49-.52, i.e. MDT removed by D20. Correct.
- **19 had calibration .20-.38** (Kern, the southern Sierra / Owens Valley, the Mojave): V overrode the calibration
  itself. The Day 3 tau (.133, not robust enough for live Day 3 HIGH) is cleared by the whole event, so V effectively
  re-enabled the raw chain's MDT footprint.
- The forecaster flagged it ("something about that doesn't look right").

**Rule V' (replaces V):** where Model B severity >= tau and the calibration-only value is >= .40, final = max(final,
calibration-only value). V' undoes only the area rules' removal of a calibrated MDT, at the calibrated value. It never
overrides the calibration.

**Gates and decision as 115i:** the 114.4 rule with P3 amended, no reversals, a no-harm reading, seeds 1 and 2. A pass
replaces V in the deployed shadow (v3.2), and the 11/29 display is redone.

**115j.1 Result and deployment, 2026-11-29 (output/s115j_sev.txt). V' passes 114.4 on I (seeds 1 and 2 pass); no
reversals.**
- **Effect on the backtest:**
  - V' changes 16 cells on 2 grids;
  - **those cells verified impacts at .000**;
  - Day 3 ML-only MDT+ busts 1 -> 3 (WPC-only 3);
  - BSS .1137 vs .1138.
- **Reading:** no harm; no backtest support for benefit.
- **The 12/01 Day 3 with V':** 15 MDT cells (11 SoCal, 4 toward Las Vegas) at the calibrated .49-.52, against 34 at .40
  under V.
- **Deployed as shadow v3.2.** `models/impact_overlay.json` (sha256 35794a4870699277...) rules.V = "calib";
  sev_override(final, calibration-only, severity, tau).
- **Checks, exact:** deployed V' vs the 115j rule on 1,176 grids, |diff| 0; scratch live run on 20261129 gives Day 3
  MDT 15 cells, max .52; inputs untouched.
- The 11/29 fix tarball is replaced (same asset name) with the v3.2 values.

## 115k. Cloud wetness-input gap (incident) and the shadow hindcast — 2026-11-29

Not a test and no tuning: an input bug, its fix, and a display-only hindcast. Nothing in the shadow's model or rules changed.

**The bug.**
- The cloud's Stage IV daily cell archive (`data/processed/st4_cell_daily.npz`, carried in the state) was missing
  **10/23-11/18 (27 days)**, found by a diag run (`diag/st4cmp`) comparing it with the laptop's archive. Where both
  have a day, the values agree (max |diff| 0.1 mm).
- Cause: `build_dryness.build_daily` adds only days whose Stage IV file is on disk. The cloud keeps those files for
  6 days, and nothing called it nightly between about 10/23 and 11/18, so those days were never added.
- Effect: every live shadow run (11/26-11/29) had fewer than 24 of 30 days in its window, so the 30-day wetness was
  NaN and entered as 0 ("normal") everywhere. The live v2.0 dryness shadow (`v20d`, display only) was affected the same
  way. The first guess does not use this input and was not affected.
- Size of the effect: on 11/28 the laptop wetness has mean +.18 and |d30| > .5 in 44% of land cells. For SoCal on
  11/28 it was +.74 (range -.18 to 1.7; one November storm puts a dry-climate 30-day total well above normal).

**The fix.**
- `build_daily` now re-downloads any day missing within the last 75 days, for complete days only (ending 12Z on
  end - 1 or earlier).
- Tested on copies: a simulated cloud archive with the gap and a 6-day Stage IV folder restored all 27 days. The
  re-downloads differ from the laptop's first-release values by at most 11.8 mm in a few cells (Stage IV revisions;
  at most 31 of 4,313 cells over 1 mm on any day).
- The next nightly run fills the cloud gap.

**Hindcast and corrected reruns (display only; `scripts/shadow_hindcast.py`, cloud step after the live shadow).**
- **Inputs.** Shipped once in the fixes release (`fixes-20261129-shadow-hindcast.tar.gz`, 2.2 MB) as
  `data/processed/shadow_hindcast_inputs.npz`, covering inits 10/14-11/29:
  - 30-day wetness computed fresh from the full archive. A stale per-init cache file for 11/29 differed by up to
    2.6, so the cache files are not used.
  - AIFS Single 24-h totals from the dynamical.org archive, identical (|diff| 0) to what live runs used, checked on
    11/09 and 11/20. 11/01 and 11/04 have no AIFS Single, so the QPF floor is off on those two runs (recorded in
    their meta).
- **Runs.**
  - Every archived run with the v2.0 first guess and no shadow (10/14-11/25) gets the current v3.2 shadow, applied
    to the first guess as issued. Its meta carries `hindcast: true`. All of these runs are **out of sample**: the
    calibration and rules were fitted and chosen on valid days 2025-07-02..2026-10-04, where the section 114 truth
    cache ends. (The `in_sample` flag written for inits up to 10/31 is wrong; the map ignores it.)
  - 11/26-11/29 are re-run with the corrected wetness; the files as they were are kept as `*_asissued`.
  - The map labels these layers HINDCAST / CORRECTED.
- **Checks on copies:**
  - 38 hindcasts and 3 corrected reruns;
  - the as-issued copies are byte-identical to the live originals;
  - all 205 first-guess files are untouched;
  - a second run writes 0;
  - with the same inputs, the hindcast Day 1 of 11/28 equals the live shadow (max |diff| .0017).
- **12/01 SoCal with the corrected wetness (box 32.5-35N, 120-116.5W):**

  | Run | Lead | Corrected shadow | Live shadow (as issued) | Displayed fix |
  |---|---|---|---|---|
  | 11/27 | Day 5 | capped at .399 (calibration peak .49) | — | — |
  | 11/28 | Day 4 | 23 MDT cells, max .56 | 0 | — |
  | 11/29 | Day 3 | 21 MDT cells, max .63 | — | 15 cells, max .52 |

  The live shadow's missing Day 4 MDT came from the input bug, not from the D20 rule.
- **Phase 2 scoring:** the forecaster decides whether the 11/26-11/29 live shadows are scored as issued or as
  corrected. Both sets are kept.
  - **Decided 2026-11-29 (forecaster): Phase 2 scores the corrected 11/26-11/29 shadows.** The as-issued copies
    (`*_asissued`) stay for the record only.

**115k.1 MDT removals in the hindcast (look-only; forecaster question 2026-11-29; no rule change).**
- **Data.** The published map files for 10/14-11/29, i.e. the hindcast shadows, plus the corrected shadows for
  11/26-11/29. Truth is section 114 I rebuilt for 10/14-11/24:
  - FFW cells from `ffw_live` (IEM FF.W, polygon-cell intersect);
  - UFVS LSRFLASH within 40 km;
  - LSRREG with Stage IV >= 1 in within 25 km.
- **Scale.** 50 run-days have a calibrated MDT (before rules) or a WPC 08Z MDT+. On WPC's 16 MDT run-days, the
  calibration also had MDT on all 16; the final shadow kept it on 7 and removed it entirely on 9 (mostly D20).
- **Cell impact frequency, final-truth days:**

  | | WPC MDT days (14) | No WPC MDT (36) |
  |---|---|---|
  | WPC MDT | .53 | — |
  | Calibration MDT | .59 | .32 |
  | Final MDT | .61 | .12 |
  | Removed by rules | **.58** (impact in 10/12 areas) | .36 (impact in 20/35 areas) |

  For comparison, backtest SLGT areas verify at .24 and MDT at .53.
- **Reading.** On WPC MDT days, the MDTs the rules removed verified like MDTs. Elsewhere, removed cells verified
  between SLGT and MDT, and the few kept MDTs verified poorly. This is a small out-of-sample sample (Oct-Nov,
  14 / 36 run-days). Conditioning a rule on WPC is not allowed (Model A/B separation). Any change would need a
  pre-registered test on the full sample plus this one; nothing is changed now.

## 115l. Keeping small MDTs corroborated by heavy QPF — written 2026-11-29 (time in the commit), after an exploratory look (disclosed below), before the scorecard runs

**Origin.** The forecaster's 11/29 question (115k.1): on WPC MDT days in Oct-Nov, the shadow's area rules removed
MDTs that verified at MDT level.

**Diagnosis (exploratory, `scripts/s115l_groups.py`, `scripts/s115l_search.py`).**
- **The removed groups verify at MDT level on average.** In the backtest, the 925 MDT groups that D20 removes (V'
  does not restore them) verify at .41 impact frequency, close to the calibration's intent. In the out-of-sample
  hindcast (10/14-11/24), 67 groups verify at .47.
- **Their cost is P4 MDT+ busts.**
  - Base v3.2 is 12 ML-only vs 20 WPC-only MDT+ busts in the backtest, and 2 vs 0 out of sample.
  - Keeping every group gives 123 vs 15.
  - Each kept Day 1-3 group adds about 0.14 busts in the backtest and 0.25-0.35 out of sample.
- **Weak or no separation from:**
  - size, peak and mean;
  - support (the connected .25 / .30 / .35 field around the core);
  - the SLGT area;
  - the previous run's MDT;
  - Model B severity and the first-guess level;
  - drawing a larger footprint around the core.
- **Cool season looked best in the backtest** (+13 busts for 179 groups at .46), but out of sample every cool-season
  cut added 3-16 busts.
- **The one cut that held in both samples is heavy-QPF corroboration.** AIFS Single 24-h QPF >= 2 in within the group
  (the same 2 in as the QPF floor, Q_in): backtest 40 groups at .42, +6 busts; out of sample 11 groups at .71, +1.
- **These numbers were looked at before this registration.** The scorecard below is therefore a check of the whole
  chain (P1-P7', sensitivity truths, seeds), not a blind test. The prospective record decides.

**Variants** (the deployed v3.2 chain; only this step is added, after D20 and before M; Days 1-3, where AIFS is in
the chain):
- **K2:** a D20-removed MDT group (cells >= .40, 60-km buffer, < 20 cells, peak < .70) keeps its calibrated values if
  AIFS Single 24-h QPF >= 2.0 in at any of its cells.
- **K2c:** K2 in the cool season (Oct-May) only.
- **K2r:** K2 and the group's mean first guess >= .50.

**Gates:**
- 114.4 on I, with P3 amended (115c), plus P6 and P7';
- no P2 / P4 reversal under I-strict, I-rain0.5 or I-rain2.0;
- seeds 1 and 2 pass;
- out of sample (10/14-11/24, published hindcast grids with the variant applied): ML-only MDT+ busts rise by at most
  2 over v3.2, and the kept groups verify >= .40.
- Days 4-5 are unchanged (no AIFS in the chain there); reported only.

**Selection.** Among passers, the most retained impact cells in the backtest. Within 5%, the order is K2, K2c, K2r
(simplest first). The winner replaces v3.2 as v3.3 (display only). If none pass, v3.2 stays and the result is recorded.

**115l.1 Result and deployment, 2026-11-29 (output/s115l_rules.txt). All three variants pass; K2 is selected (most
retained impact cells; simplest). Deployed as shadow v3.3.**
- **Backtest, truth I, Days 1-3:**

  | | Changed cells (grids) | Their impact freq | MDT+ busts ML-only / WPC-only | BSS |
  |---|---|---|---|---|
  | v3.2 | — | — | 12 / 20 | .1137 |
  | **K2** | 217 (38) | .42 | 18 / 20 | .1138 |
  | K2c | 145 (26) | .41 | 16 / 20 | .1138 |
  | K2r | 140 (27) | .50 | 16 / 20 | .1139 |

  - P1-P5 pass on every day; the SLGT+ lead is unchanged (+0.90 d).
  - No P2 / P4 reversal under I-strict, I-rain0.5 or I-rain2.0.
  - K2 seeds 1 and 2 pass.
  - Days 4-5 are unchanged (MDT+ busts 1 / 1).
- **Out of sample (10/14-11/24):**
  - K2 keeps 11 groups, which verify at .71; MDT+ busts 3 / 0 vs v3.2's 2 / 0 (gate: at most +2).
  - On WPC's MDT run-days it restores 11/01 Day 3, 11/18 Days 1-2 and 11/20 Days 2-3, plus more of 11/01 Day 2.
  - It does not restore 10/22 Days 1-2 or 11/19 Days 1-2, where AIFS Single was 0.7-1.9 in.
  - K2 does not apply on Days 4-5 (no AIFS Single in the chain there).
- **Deployment:**
  - `models/impact_overlay.json` (sha256 3b6af40b526f...) rules.K = {"q_in": 2.0};
    `scripts/impact_overlay.py` keep_corroborated() runs after D.
  - Deployed rules() + V' equals the tested K2 chain on all 1,919 backtest grids (max |diff| 0).
  - The hindcast and the corrected reruns are redone with v3.3 on the cloud (`shadow_hindcast.py` reruns them when
    the model sha changes; the as-issued files are untouched).
- **Watch:** K2 can add MDT busts in a wet, convective cool season. The P4 slack is now 2 (18 vs 20). Phase 2 counts
  MDT+ busts live.

**115l.2 Follow-ups after K2 (exploratory, not adopted).**
- **Ensemble corroboration.** The candidates were K2 OR AIFS ENS P(24-h > 50 mm) >= .4 / .5, and K2 OR AIGEFS
  member fraction > 50 mm >= .4. AIFS ENS and AIGEFS for 11/10-11/24 were downloaded from the AWS archives so the
  out-of-sample check could include them.
  - Backtest: +26 to +39 retained impact cells over K2, but MDT+ busts 19-22 vs 20, using up the slack.
  - Out of sample: +2 to +4 groups at .64-.75, with no extra busts.
  - The 11/19 cases K2 misses had low QPF support in every model: AIFS Single 0.7-1.9 in, AIFS ENS P(>50 mm)
    .01-.32, AIGEFS .00-.19. Their calibrated MDT comes from the other inputs (wetness, Pacific Northwest warning
    practice), so no QPF corroboration can recover them.
  - Not adopted: a small gain for the last of the bust budget.
- **K2 on Days 4-5** (AIFS Single Day 4/5 totals, leads 90-108 h / 114-132 h).
  - Backtest: groups with AIFS >= 2 in verify at .21 (AIFS >= 1.5: .38, >= 2.5: .27). Days 4-5 MDT+ busts go from 1
    to 4-6, against WPC-only 1.
  - Out of sample: 1-4 groups at .86-1.00.
  - Not adopted: at Day 4-5 a single deterministic run does not separate good small MDTs from busts.
- **Where things stand:**
  - The shadow keeps removing small Day 4-5 MDTs and small Day 1-3 MDTs without heavy-QPF support.
  - The 12/01 SoCal Day 4 MDT stays (corrected wetness; 23 cells, at least 20); the Day 5 one is still capped.
  - The prospective Phase 2 record (MDT+ busts and misses) is the test of all of this.

## 116. High-end events, and a climatology-relative QPF input for the shadow — written 2026-11-29 (time in the commit)

**116.0 The high-end scorecard (look-only; `scripts/s116_highend.py`, output/s116_highend.txt).**
- **Events:** valid day x region (114 regions) with >= 3 impact cells. Classes, none defined from any outlook:
  - H1 widespread: >= the backtest 90th percentile of impact cells, i.e. >= 36;
  - H2 damage-tagged: >= 1 CONSIDERABLE / CATASTROPHIC FFW cell;
  - H3: >= 1 cell with Stage IV 24-h cell max >= Atlas 14 100-yr.
- **Detection:** SLGT+ covering >= 25% of the event's impact cells, or MDT+ over any impact cell. Lead = earliest
  lead day (5..1) with detection.
- **Backtest (1,017 events; H1 105, H2 392, H3 122).** Shadow v3.3 is ahead of WPC in every class:

  | Class | SLGT lead shadow / WPC (d) | Shadow earlier / later | Shadow-only misses / WPC-only |
  |---|---|---|---|
  | H1 | 3.75 / 2.37 | 69% / 10% | 1 / 9 |
  | H2 | 2.30 / 1.46 | 45% / 11% | 18 / 57 |
  | H3 | 2.66 / 1.55 | 50% / 9% | 2 / 21 |

  MDT+ over impacts: shadow Day 1 19-50% vs WPC 14-28%.
- **Out of sample (Oct-Nov 2026; 23 high-end events, all cool season).** At SLGT the shadow is behind WPC:
  - H2: lead 1.91 vs 2.48 d; earlier 17%, later 39%;
  - H3: lead 1.85 vs 2.62 d;
  - the first guess is earliest (2.96 / 3.31 d).
- **The loss is mostly one regime:** the Southwest atmospheric-river events of 10/21-11/01 (FGZ / ABQ / VEF / PSR;
  11/01 alone had 97 impact cells, 64 of them damage-tagged).
- **WPC's ERDs (paraphrased):**
  - an anomalous cool-season AR, PW 4-6 sigma above normal, on soils saturated by a long wet period;
  - orographic forcing on the Mogollon Rim / San Juans;
  - 70-90% odds of exceeding the 100-yr ARI;
  - low instability and fast motion as the only limiting factors.
- **The guidance had a stable signal five days out.** AI ensembles had about 45% of members > 1 in over the event
  area at Days 5, 4 and 3, and AIFS Single about 1.2 in (max 2.4 in). The first guess was only .09-.20 there.
  - Our QPF inputs are absolute (25 / 50 / 100 mm). Nothing tells the shadow that 1 in a day is extreme in Arizona.
  - On Day 2 the D2b low-instability ceiling also capped 53 of the 97 impact cells (first-guess mean .47 before the
    cap). D2b is part of the live first guess and is not touched here.

**116.1 Candidates (impact calibration C refitted, everything else as v3.3).**
- **Input:** q2 = the 2-yr return value of the daily Stage IV cell-mean total (median of the annual maxima,
  2002-2024, the same cell-mean basis as the forecasts). Then rel = AIGEFS member-mean 24-h QPF / q2, clipped to
  0-5, entering as log1p(rel), with a missing flag.
- **X1:** C + log1p(rel).
- **X2:** C + log1p(rel) + logit(AIFS ENS P(24-h > 25 mm)).
- **Protocol:** as 115 (leave-one-month-out logistic + isotonic per lead, the same office factor and strata), then
  the v3.3 rules.

**116.2 Gates.**
- 114.4 on I (P3 amended), P6, P7';
- no P2 / P4 reversal under the sensitivity truths;
- seeds 1 and 2;
- high-end, backtest: on H2 or H3 events, mean SLGT lead >= v3.3 + 0.10 d, and shadow-only misses not above v3.3's.
- out of sample (the final refit applied to the live first guess, 10/14-11/24): high-end mean SLGT lead >= v3.3's,
  and MDT+ busts ML-only not above v3.3 + 2.

**Selection.** The passer with the largest backtest high-end SLGT lead gain. Within .05 d the order is X1, X2. A
passer replaces C in the shadow (v3.4, display only). If none pass, the result is recorded and v3.3 stays.

## 116.3 Recent-rain input — written 2026-11-29 (time in the commit), before X3 / X4 are computed and before the 116.2 results are read

**Origin.** On 11/19 WPC upgraded Brevard County to HIGH: record flooding from long-duration, low-rate rain on
already-flooded ground. The shadow's wetness d30 is a 30-day mean, and a fresh 2-3 day soaking barely moves it.

**Input.** r3 = the 3-day Stage IV cell-mean total ending 12Z on init - 1 (the same latency as d30), divided by
q2, clipped 0-10; enters as log1p(r3). (Brevard at the 11/19 init: r3 .63. The worst rain fell after the cutoff,
so this case is only partly covered.)

**Variants:**
- **X3:** C + log1p(r3).
- **X4:** X1 + log1p(r3).

**Gates and selection.** The 116.2 gates against v3.3. One selection over all 116.2 and 116.3 passers by the
116.2 rule; within .05 d the order is X1, X3, X2, X4.

## 116.4 Long-lead SLGT floor — written 2026-11-29 (time in the commit), before computing

**Origin (116.0, disclosed).** On out-of-sample high-end events the first guess had SLGT+ over 61 / 39 / 35% of
them at Days 3 / 4 / 5, the shadow only 35 / 22 / 4%. Through its cool-season strata the calibration discounts
long-lead signals that the first guess ranks as strong.

**Variants** (applied after the v3.3 chain; only raises cells, so P6 / P7' are unaffected):
- **F25:** Days 3-5, first guess >= .25 -> shadow >= .15.
- **F30:** Days 3-5, first guess >= .30 -> shadow >= .15.
- **F25-45:** Days 4-5 only, first guess >= .25 -> shadow >= .15.

**Gates:**
- 114.4 on I (P3 amended), no P2 / P4 reversal under the sensitivity truths, seeds 1 and 2;
- backtest high-end (H2 or H3): SLGT lead >= v3.3 + 0.10 d, and shadow-only misses not above v3.3's;
- Days 4-5 SLGT+ busts (114 (e) rule) ML-only <= WPC-only + the v3.3 margin, reported;
- out of sample: high-end SLGT lead >= v3.3's, and SLGT+ busts ML-only <= v3.3 + 3.

**Selection.** The largest backtest high-end lead gain among passers. Within .05 d the order is F30, F25-45, F25
(most conservative first).

**116.5 Results (output/s116_fit.txt, s116_fit_r3.txt, s116_floor.txt). Nothing passes; v3.3 stays.**
- **Protocol check:** the refitted C reproduces s115_C.npz exactly (max |diff| 0).
- **Backtest high-end** (H2 or H3, 435 events; v3.3: SLGT lead 2.31 d vs WPC 1.43, shadow-only misses 20):

  | Variant | Scorecard | High-end lead (gain) | Misses | MDT+ busts | Out-of-sample lead (v3.3 1.78-1.91) |
  |---|---|---|---|---|---|
  | X1 rel. QPF | FAIL (P4 MDT, reversals) | 2.33 (+.02) | 20 | 23/22 | 1.91 |
  | X2 rel. QPF + AIFS ENS | FAIL (P4 MDT) | 2.30 (-.01) | 23 | 29/20 | 1.96 |
  | X3 recent rain | pass | 2.32 (+.01) | 21 | 18/19 | 1.78 |
  | X4 X1 + recent rain | FAIL (reversal) | 2.29 (-.03) | 22 | 22/20 | 1.87 |
  | F30 floor | pass | 2.32 (+.01) | 20 | — | 2.00 |
  | F25-45 floor | pass | 2.32 (+.01) | 20 | — | 2.04 |
  | F25 floor | pass | 2.36 (+.05) | 20 | — | 2.09 |

- **Reading:**
  - Given the first guess, climatology-relative QPF gets a negative weight on Days 1-3. The first guess already
    carries the QPF, and the extra term mostly adds MDT busts.
  - Recent rain gets a positive weight but adds nothing beyond d30 at this latency.
  - The floors help out of sample (+.1-.2 d) but barely move the backtest, where the shadow already leads WPC by
    0.9 d.
  - **The out-of-sample lead deficit is mostly an input problem of the first guess, not the shadow.** On 11/01 the
    first guess itself was .09-.20 at Days 3-5 while WPC had SLGT over 92% of the impact area at Day 4.
- **Candidate next steps** (first-guess changes, each its own pre-registered section; not started):
  - (a) climatology- or ARI-relative ensemble QPF and PW-anomaly inputs in the v2.0 stack;
  - (b) a D2b exemption for anomalous-moisture regimes (11/01 Day 2: 53 of 97 impact cells capped);
  - (c) more weight on ECMWF ENS in cool-season Days 3-5.

## 117. Climatology-relative QPF in the first guess (v2.0 stack) — written 2026-11-29 (time in the commit), before any 117 number is computed

**Origin (116.0 / 116.5).** In the Southwest AR of 11/01 the AI ensembles had about 45% of members > 1 in, five
days out, over the impact area. The first guess stayed at .09-.20 at Days 3-5, because the stack sees QPF only in
absolute terms (and as rate / FFG), and 1 in a day there is about two-thirds of a 2-yr day (q2 1.45-1.6 in) against
a quarter at Houston (3.7 in). Adding this input to the shadow did not work (116.5): the shadow sees the input only
through the first guess, which had already lost the signal.

**Current.** The deployed v2.0 HFA + urban (U2) stack, refitted here with the section 56 code (same folds, seeds,
labels and map). Reproduction: against `early_detect_preds_s56_U2.npz`, or stop.

**Candidates** (Days 1-3; Stage B refit; nothing else changes):
- **Q1:** U2 + log1p(AIGEFS member-mean 24-h QPF / q2) + a missing flag.
- **Q2:** Q1 + log1p(AIFS Single 24-h QPF / q2).
- q2 as in 116.1 (2-yr daily Stage IV cell-mean, 2002-2024, nearest-cell fill); ratios clipped 0-5.

**Rules.** Section 56 (1)-(7), unchanged:
- (1) impact fair BSS better on each of Days 1-3, with P(worse) < 20% pooled;
- (2) weighted event CSI >= 1.00x;
- (3) 40% POD >= 0.97x;
- (4) Day 1 office gap not worse by more than 0.02;
- (5) WEST Jun-Sep 15% POD >= 0.95x;
- (6) cool-season WEST and PLAINS not worse;
- (7) pooled v2w fair BSS not lower.

**Selection.** The highest pooled impact BSS among passers; within 0.0005 the simpler Q1.

**A pass then needs:**
- the section 54 double checks: seeds, months, held-back, region x season, reliability;
- the shadow refitted on the new first guess and run through 114.4, P6 / P7', and the 116 high-end scorecard,
  backtest and out of sample (high-end SLGT lead not lower, no new shadow-only misses);
- a live run on a scratch copy.

Only then is it deployed, as a new first guess plus refitted shadow, with the previous models kept for rollback.

**117.1 Result (output/s117_relqpf.txt). Q1 passes (1)-(7); Q2 fails (1), (6) and (7).** Reproduction exact (the U2
refit through the section 56 chain equals early_detect_preds_s56_U2, max |diff| 0).

| Measure | Current (U2) | Q1 | Q2 |
|---|---|---|---|
| Impact fair BSS D1 / D2 / D3 | .1121 / .0842 / .0697 | .1133 / .0853 / .0698 | .1111 / .0831 / .0699 |
| Impact pooled (P(worse)) | .0887 | .0895 (0%) | .0881 (94%) |
| v2w pooled | .1147 | .1149 | .1140 |
| Official pooled | .1209 | .1214 | .1209 |
| Weighted event CSI / 40% POD | .3359 / .516 | .3381 / .517 | .3378 / .518 |
| WEST Jun-Sep POD | .682 | .696 | .691 |
| WEST cool / PLAINS cool | .1784 / .1084 | .1801 / .1110 | .1721 / .1100 |
| Day 1 office gap | .193 | .190 | .190 |

- Q1 is slightly worse (P(worse) >= 60%) in NE cool, PLAINS warm and SE warm; neither of the latter two is a rule
  region.
- SE FL corridor: impact days caught 42 / 76 for both; non-impact SLGT+ days 86 -> 91.
- **The gain is small but consistent.** The AIGEFS signal relative to local climatology adds information the
  absolute-threshold inputs lack; AIFS Single on top (Q2) adds noise.
- Next, as registered: the double checks, the shadow refit, and the out-of-sample replay (10/14-11/09, the inits
  whose live inputs are still on the laptop).

## 118. Days 4-5 low-instability cap: exemption for climatologically extreme QPF — written 2026-11-29 (time in the commit), before computing

**Origin.** In the 11/01 Southwest AR the first guess was held at .14 at Day 5 and reached only .37 at Day 4, while
WPC had SLGT over 49% / 92% of the impact area. The section 44 G cap holds Days 4-5 cells >= 15% at .14 where GEFS
CAPE < 50 J/kg and the ensemble peak 6-h < 1 in, east of 117W. A stratiform AR meets both conditions, even when its
24-h total is a large fraction of the local 2-yr daily maximum (WPC: PW 4-6 sigma, 70-90% odds of 100-yr rain).
The cap rarely acts in the backtest (1,453 rows at .14), so expect little power there; the check is mainly that
nothing gets worse.

**Current.** The deployed Days 4-5 chain: E2 -> W (cool-season WEST map) -> G. Reproduction against
`early_detect_preds_s71d45_current.npz`, or stop.

**Candidates.** G is not applied where rel = AIGEFS member-mean 24-h QPF / q2 (116.1) >= r:
- **R50:** r = .50;
- **R75:** r = .75.

**Rules.** Section 66 judge, unchanged: primary (impact fair BSS not lower, or a better office gap), G1 15% POD
>= 0.97x, G2 weighted CSI >= 0.97x and official not lower by more than .005, G3, G5 WEST summer POD >= 0.95x,
G6 + G7 (cool / warm / held-back not worse).

**Also required:**
- Days 4-5 SLGT+ busts (114 (e) rule, first guess vs WPC) ML-only not above current + 5%;
- out of sample, on the 10/14-11/09 replays: Days 4-5 high-end SLGT lead not lower, and SLGT+ busts not above
  current + 2.

**Selection.** The passer with the most first-guess high-end Days 4-5 detections (backtest + out of sample); within
one event the stricter R75.

**117.2 Double checks (output/s117_checks.txt). Q1 FAILS the seed check; not deployed.**
- **Reproduction:** U2 seed 0 through the live chain (maps + gates + D2b) equals early_detect_preds_s71_D2b exactly.
- **Seeds**, impact fair BSS Days 1-3 on the live chain, current -> Q1:
  - seed 0: .0873 -> .0884 (P(worse) 0%);
  - seed 1: .0871 -> .0877 (2%);
  - **seed 2: .0883 -> .0880 (74%; v2w 98%)**.
- **The seed-to-seed spread of the current stack (.0871-.0883, from the negative subsampling) is as large as Q1's
  gain.** The 117.1 pass was one draw.
- **Other checks would have passed:**
  - 13 / 16 months better;
  - held-back Jul-Oct 2026 impact .0991 -> .1002 (P(worse) 1%), v2w .1274 -> .1291 (0%);
  - reliability unchanged in every bin;
  - damage-tagged events: MDT+ on impacts Day 3 19% -> 22%.
- **Out-of-sample replay** (10/14-11/09; parity with the live archive exact on every run from 10/25, when U2 went
  live):
  - first guess on high-end events, SLGT lead 3.00 -> 3.07 d (WPC 2.40);
  - 11/01 Southwest Day 3 SLGT+ coverage 68% -> 84%;
  - Days 4-5 unchanged: 0-5%, with the Day 5 max exactly .14 = the section 44 G cap (-> section 118).
- **Decision:** v2.0 HFA + U2 stays. A seed-averaged (bagged) stack would make such comparisons decisive; that is a
  candidate for later (it needs about 20 refits).

**118.1 Result and deployment, 2026-11-29 (output/s118_d45cap.txt, s118_oos.txt). R50 and R75 pass; R75 is
selected (detections tie at 249, so the stricter one). Live from the next run.**
- **Reproduction exact:** the v1.2 refit, and E2 -> W -> G against early_detect_preds_s71d45_current.
- **Backtest, Days 4-5** (R75 exempts 153 capped cells; R50 233):
  - impact fair BSS .0327 -> .0327 (P(worse) 37%), official .0426 -> .0427, cool .0415 -> .0417;
  - weighted CSI .1817 -> .1815 (>= 0.97x), 15% POD .486 -> .486, WEST summer POD unchanged, office gap unchanged;
  - SLGT+ busts ML-only 418 -> 424 (+1.4%, limit 5%);
  - damage-tagged events detected 236 -> 238 of 754.
- **Out of sample** (U2 replays 10/14-11/09, chain rerun with the exemption):
  - high-end Day 4 detections 5 -> 6 (Day 5 5 -> 5; WPC 5 / 3);
  - Days 4-5 SLGT+ busts 9 -> 9;
  - 11/01 Southwest: Day 5 SLGT+ coverage of impacts 0% -> 6% (R50 18%), max .14 -> .26; Day 4 5% -> 30%.
- **Deployment:**
  - models/d45_fixes.json rel_exempt = 0.75; scripts/live_modelb.doctrine45 skips G where AIGEFS mean / q2 >= .75;
  - q2 = data/processed/st4_q2_filled.npz, added to the static bundle.
  - Check: the deployed code equals the tested R75 on 20261027 / 20261028 Days 4-5 (max |diff| 0).
  - If AIGEFS is missing, the cap applies as before (logged).
- **Reading.** A small change that affects only rare stratiform heavy-rain regimes. It removes the .14 ceiling that
  held the 11/01 AR at MRGL at Day 5 and nothing else measurable.

## 119 Noise-free stack refit: settling section 117 Q1 (pre-registered 2026-11-29, before any run)
**Why.** In 117.2, Q1 (U2 + relative QPF) passed rules (1)-(7) but failed the seed check. The current stack's
seed-to-seed spread (.0871-.0883 impact fair BSS) is about as large as Q1's gain. The spread comes only from the
random negative subsample in the stack fit: 500,000 of about 1.33 million negatives per lead day.

**Arm F (fixed now).**
- Fit the v2.0 logistic stack on all negatives with weight 1, so there is no subsample.
- The fit is then deterministic: the same data always gives the same model, and the seed check becomes moot.
- Everything else is as deployed: features, LOMO folds, capped calibration map, low-rate maps, gates and D2b.
- The deployed model JSON format is unchanged, so a winner is a drop-in.

**Candidates.**
- **U2F:** the deployed U2 features, fitted with arm F.
- **Q1F:** U2 plus log1p(rel) and a rel-missing flag, as in 117, fitted with arm F.
- The reference is the deployed U2, which is seed 0 subsampled.

**Tests.**
- **A.** Q1F vs U2F: the relative-QPF question, with the noise removed.
- **B.** U2F vs deployed U2, and Q1F vs deployed U2: is the deterministic fit itself any worse?
- Each comparison uses the section 56 rules (1)-(7), on the section 56 chain, as in 117.
- Live-chain checks (low-rate maps + gates + D2b), as 117.2:
  - pooled Days 1-3 impact BSS better, with P(worse) < 20%;
  - held-back Jul-Oct 2026 impact BSS not worse (P(worse) < 50%);
  - months better in at least half.

**Selection rule (fixed now).**
- If Q1F passes A and passes B against deployed U2, Q1F is the candidate.
- Otherwise, if U2F passes B, U2F is the candidate.
- Otherwise, nothing changes.

**Before deployment.** The candidate must also pass two more checks:
- **Shadow refit, as s117_shadow.** The 114.4 scorecard on truth I. High-end SLGT lead must not be lower and misses
  must not be higher than v3.3.
- **Out-of-sample replay, 10/14-11/09, as s117_oos.**
  - High-end first-guess and shadow SLGT lead not lower than deployed.
  - Days 1-3 shadow MDT+ busts not higher than deployed.
  - SLGT+ busts no more than 5% higher.

**119.1 Result (output/s119_full.txt; 61 min). No candidate passes; nothing changes.**
- **Reproduction:** the section 56 chain matches exactly.
- **The live-chain comparison in this script is not reproduced** (max |diff| .24 vs early_detect_preds_s71_D2b). It
  started from the HFA OOF instead of the cache. Those lines are not used; the verdict rests on rules (1)-(7).
- **Q1F vs U2F,** both noise-free:
  - impact fair BSS: Day 1 .1121 -> .1121 (P(worse) 53%), Day 2 .0841 -> .0847 (4%), Day 3 .0696 -> .0707 (0%),
    pooled .0887 -> .0893 (1%);
  - v2w Day 1 .1466 -> .1458 (95%);
  - rule (1) fails on Day 1. Rules (2)-(7) pass: weighted CSI .3348 -> .3391, office gap .184 -> .178,
    WEST cool .178 -> .181.
- **U2F vs deployed:** the deterministic fit is no better (pooled v2w P(worse) 100%, official 100%). Rules (1),
  (2), (6) and (7) fail.
- **Reading:**
  - relative QPF adds skill at Days 2-3 and nothing at Day 1;
  - 117's Day 1 "gain" was subsample noise;
  - full-data fitting is not an improvement in itself.

**119.2 Q1 at Days 2-3 only (pre-registered 2026-11-29, after 119.1; the Day 2-3 split was chosen from 119.1, so the
out-of-sample replay is the independent check).**
- **Candidate Q23:**
  - Day 1 is the deployed U2 (unchanged by construction);
  - Days 2-3 are the Q1 stack (U2 + log1p(rel) + missing flag), subsampled exactly as deployed.
- **Live:** live_v20 already switches the rq columns per lead day (`days[d].rq`), so this needs no new code path.
- **Pass, all required:**
  - **(a) Section 56 rules (1)-(7) on the section 56 chain, seed 0.** Rule (1) is applied to Days 2 and 3 (Day 1
    identical). Rule (4), the Day 1 office gap, is identical by construction.
  - **(b) Live chain (maps + gates + D2b), seeds 0, 1 and 2:**
    - Days 2-3 pooled impact fair BSS better on every seed, with P(worse) < 20% on every seed;
    - Days 1-3 v2w not worse (P(worse) < 50%) on every seed.
  - **(c) Held-back Jul-Oct 2026:** Days 2-3 impact P(worse) < 50% on seed 0.
  - **(d) Out-of-sample replay 10/14-11/09 (s117_replay / s117_oos with Q23):**
    - first-guess high-end SLGT lead not lower than U2;
    - Days 1-3 first-guess SLGT+ busts no more than 5% higher.
- **Then** the shadow refit and the 119 shadow checks before deployment.

**119.3 Result (output/s119b_checks.txt). Q23 FAILS (b) on seed 2; not deployed. (a) was stopped unrun, because it
could not change the verdict.**
- **Reproduction:** exact on the live chain. Day 1 is identical (max |diff| 0).
- **Days 2-3 pooled impact fair BSS:**
  - seed 0: .0754 -> .0766 (P(worse) 0%);
  - seed 1: .0753 -> .0763 (0%);
  - seed 2: .0759 -> .0763 (13%).
- **Days 1-3 v2w P(worse):** 8%, 15%, **50%** on seeds 0, 1, 2. The rule needed < 50%, so the seed 2 change is nil.
- **By day:**
  - Day 2 P(worse) 0%, 2%, 2%, and 4% in the noise-free 119.1 fit;
  - Day 3 1%, 6%, **81%**.
- **Held-back Jul-Oct 2026, Days 2-3:** impact .0838 -> .0849 (0%), v2w .1081 -> .1102 (0%). 11 of 16 months better.
  Reliability unchanged.
- **Reading:**
  - relative QPF gives a small, consistent gain at Day 2 only;
  - Day 3 is not robust, and Day 1 has nothing;
  - the gain is too small for the current sample to confirm. Narrowing again to Day 2 alone would be a third
    post-hoc cut, so it is not tested now.
  - Recheck when the Phase 2 period (Dec-Jan) adds about 60 independent days. The candidate file
    models/stack_v20_hfa_u_q23_2run.json is kept (inactive).

## 120 REFS and the impact-scale shadow (2026-11-29)
**120.0 Look (output/s120_refs_look.txt; no rule change).**
- **Data:**
  - REFS 00Z cycles 2026-08-13..11-28. The local gaps were backfilled from AWS (scripts/refs_backfill), 108 cycles.
  - Day 1 = f12-36, Day 2 = f36-60.
  - Cell max fields: P(24-h > k-yr ARI), max over 6-h windows of P(6-h > k-yr ARI), and P(> FFG).
  - Backtest = 115 C grids valid 08-13..10-04. Its shadow is approximate: rules without the AIFS-based K2 / Q.
  - Out of sample = the published hindcast / corrected shadows, valid 10/14..11/24.
- **Cell AUC vs impact I:**
  - the shadow is .944 in both samples;
  - the best REFS product is r6_2 (.904 / .939); r24_10 is .825 / .824.
  - REFS does not replace the shadow.
- **Within shadow categories, REFS separates impacts in both samples (r6_10 = 6-h 10-yr):**

  | Shadow category | Sample | r6_10 <= .05 | r6_10 > .5 | Category overall |
  |---|---|---|---|---|
  | SLGT | backtest | .138 | .332 | .235 |
  | SLGT | out of sample | .150 | .406 | .258 |
  | MRGL | backtest | .029 | .141 | .058 |
  | MRGL | out of sample | .050 | — | .071 |
  | MDT+ | backtest | .11 (n 90) | .64 (n 206) | — |

  - In MRGL, r6_10 .15-.30 verifies at .10 / .14.
  - P(> FFG 3 h) within MDT+: AUC .65 / .72.
- **D20-removed MDT groups:**
  - backtest (122 groups, Aug-Sep): no REFS separation;
  - out of sample (46 groups, Oct-Nov): strong separation. r6_10 >= .25 verifies at .56 (27 groups), < .25 at .14
    (18).
  - The samples disagree, and the out-of-sample one cannot test a rule chosen from it, so no K3 rule is proposed.
- **Florida 11/18-11/20:**
  - the removed Day 1-2 groups had r24_10 .70-.77, r6_10 .44-.54 and P(> FFG 3 h) .36-.53;
  - they verified at .62-.86.

**120.1 REFS adjustment of the shadow, Days 1-2 (pre-registered 2026-11-29, before any fit).**
- **Model R:** logistic regression on land cells,

  `y_I ~ logit(clip(shadow, .005, .995)) + r6_10 + r6_2 + r24_10 + ffg3 + day2`.

  - Fit on the backtest, valid 08-13..10-04. The shadow is the full chain with AIFS, as deployed.
  - Apply unchanged to the out-of-sample valid 10/14..11/24.
  - When REFS is missing, the shadow is unchanged.
- **Pass, all on out of sample, Days 1-2, truth I:**
  - **(i)** fair categorical BSS better than the shadow, with P(worse) < 20%. Categories use .05 / .15 / .40 / .70;
    the block bootstrap is by valid day.
  - **(ii)** region-day MDT+ busts not higher than the shadow; SLGT+ busts no more than 5% higher. Definitions as
    s117_oos.
  - **(iii)** high-end (116 H2|H3) Day 1-2 SLGT+ detection not lower.
  - **(iv)** reliability: the |forecast - observed| gap no larger than the shadow's, in each category with n >= 200.
- **Reported, not required:** a backtest week-blocked cross-validation; Florida 11/19 Day 1 / Day 2.
- **If it passes,** it is a display candidate. Deployment needs the forecaster's OK and the live REFS timing check
  (00Z REFS is about 03:35Z; the nightly runs at 07:05Z).

**120.2 Result (output/s120_refs_cal.txt). Model R FAILS every criterion out of sample; not deployed.**
- **Fit:** 105 backtest grids. Coefficients:
  - logit shadow +1.06;
  - r6_10 +.66, r6_2 +1.50, r24_10 -1.93, P(> FFG 3 h) +2.14.
- **Backtest week-blocked CV:** fair BSS .1507 -> .1682 (P(worse) 0%).
- **Out of sample (81 grids):**
  - **(i)** .1541 -> .1450 (P(worse) 82%); Day 1 .179 -> .171, Day 2 .131 -> .123;
  - **(ii)** SLGT+ busts ML-only 6 -> 12, MDT+ 2 -> 15;
  - **(iii)** high-end SLGT+ detections 27 -> 25;
  - **(iv)** reliability worse.
- **Florida:** 11/19 Day 1 max .39 -> .46, one MDT cell. Day 2 lower.
- **Reading:**
  - a REFS adjustment learned on Aug-Sep convection does not transfer to the cool season, where the impact rate is
    .005 vs .018;
  - the within-category REFS signal in 120.0 is real in both seasons, but its level and weights are
    season-dependent;
  - a usable REFS term needs cool-season REFS training data. That means the RRFS/REFS hindcast the forecaster's
    lead mentioned, or our own archive through spring 2027.
  - Not retried on the same out-of-sample data (it would no longer be independent).
- **Archive note (correction):** the REFS archive is 2026-08-13 on, 108 00Z cycles plus 12Z. It is not "about 3
  days", as stated in the 11/29 Florida note.

**120.3 Calibration-preserving REFS adjustment, month-blocked (pre-registered 2026-11-29, after 120.2).**
- **Why:** 120.2 failed through the level, not the ranking. Model R re-learned the base rate on Aug-Sep. The
  within-category REFS signal held in both seasons (120.0).
- **Model RC:**

  `logit p' = logit(shadow) + sum_f b_f * (f - mean_f[shadow category, training months])`

  - Fixed offset 1 on logit(shadow), and no intercept.
  - f = r6_10, r6_2, r24_10, P(> FFG 3 h).
  - Category means come from the training months.
  - The b_f are fitted by logistic regression with an offset.
- **Data:** every REFS-covered Day 1-2 grid, valid 2026-08-13..11-24 (backtest 115 C shadows + published
  hindcast / corrected shadows). The test is leave-one-month-out over Aug, Sep, Oct, Nov.
- **Pass, all required:**
  - **(i)** pooled fair BSS (truth I) better than the shadow, with P(worse) < 20% (day bootstrap);
  - **(ii)** better in each of Oct and Nov separately;
  - **(iii)** Oct-Nov region-day MDT+ busts not higher; SLGT+ busts no more than 5% higher;
  - **(iv)** reliability gap not worse in any category with n >= 200;
  - **(v)** Oct-Nov high-end Day 1-2 SLGT+ detections not lower.
- **Caveat, fixed now:** Oct-Nov were seen in 120.0 / 120.2. A pass makes RC a prospective log-only candidate from
  December, not a display change.

**120.4 Result (output/s120c_lomo.txt). RC FAILS (ii), (iii) and (iv); not adopted. Much closer than R.**
- **Data:** 186 grids, 645k cells. Impact rate Aug .019, Sep .017, Oct .008, Nov .004.
- **(i)** pooled fair BSS .1534 -> .1635 (P(worse) 0%): pass.
- **(ii)** fails on November:
  - Aug .146 -> .160, Sep .151 -> .159, Oct .140 -> .149 (P(worse) 5%);
  - **Nov .2335 -> .2330 (51%).**
- **(iii)** Oct-Nov SLGT+ busts ML-only 6 -> 7, **MDT+ busts 2 -> 9**: fail.
- **(iv)** reliability fails: MDT-level cells rise 1675 -> 2626, and in the .40-.70 bin forecast .494 vs observed
  .419 (the shadow's gap is .034).
- **(v)** high-end Day 1-2 SLGT+ detections 34 -> 35; **MDT+ touches 13 -> 25**: pass.
- **Florida:** RC restores the 11/19 MDT on Day 1 (6 cells, max .56) and Day 2 (3 cells, .44).
- **Reading:**
  - Keeping the shadow's level fixes most of R's failure, and REFS ranking helps through October.
  - RC promotes too much to MDT: high-end touches double, but so do MDT busts. That is the same trade-off the
    forecaster weighed for K2.
  - Not retuned on these data.
  - REFS captures are archived nightly, so a Dec-Mar retrospective test needs no extra logging. Recheck RC, with
    an MDT-promotion limit pre-registered then, on the first 60 cool-season days (about 2027-01-31, the Phase 2
    endpoint), or with the REFS hindcast if it arrives.

## 121 D2b ceiling, West cool season, high pre-cap tail (descriptive; pre-registered 2026-11-29 before running)
- **Prompt:** valid 12/01 Day 3. D2b lowered pre-cap .74-.75 cells (Death Valley, southern NV, E Mojave) to .39 where WPC
  expanded MDT. 12/01 is excluded; no rule change can come from this section (live day; D2b is a forecaster doctrine).
- **Prior evidence, not re-litigated:**
  - Section 71: governed cells verify below ordinary Slight in every pre-cap bin.
  - Section 89 B (2007-2019 cool-season reforecast): West regime FFW ratio .21 [.12, .31].
  - The cut not yet made: the West cool-season tail at pre-cap .55+ and .70+.
- **Population:**
  - Section 71 Days 1-3 live set, built with the same code: deployed -> gates conv, pre-cap = deployed.
  - Region WEST (the gate already excludes west of 117W), months Oct-May (cap71 COOL).
- **Reported:**
  - Governed cells by pre-cap bin (.40-.55, .55-.70, .70+): cells, valid days, impact rate (FFW | reports), v2w rate.
  - The same for ungoverned WEST cool cells at matched pre-cap; ordinary ungoverned SLGT (.15-.40) as reference.
  - 90% intervals from a 14-day block bootstrap (2,000 draws, seed 121).
  - Days carrying the governed .55+ impacts.
- **Reading (fixed now):**
  - (a) Governed .55+ impact rate below ordinary ungoverned SLGT, with the upper 90% bound below ungoverned MDT at
    matched pre-cap -> supports D2b at the high end.
  - (b) At or above ungoverned MDT at matched pre-cap -> evidence against the ceiling for the high tail; goes to the
    forecaster as a doctrine question.
  - (c) Otherwise inconclusive.
  - Fewer than 5 valid days in a bin -> inconclusive for that bin.

### 121.1 Result (output/s121_d2b_west.txt; reproduction vs section 60 current exact)
- **Population:** WEST cool season, 2025-10..2026-05 plus Oct 2026: 712,730 rows, 756 governed.
- **Ordinary ungoverned SLGT (.15-.40):** impact .130 [.098, .156] (88 days).

| Pre-cap bin | Governed: n / days / impact [90%] | Ungoverned: impact [90%] | Reading |
|---|---|---|---|
| .40-.55 | 67 / 13 / .030 [.000, .086] | .262 [.205, .308] | (a) supports D2b |
| .55-.70 | 28 / 6 / .179 [.000, .353] | .377 [.325, .407] | (c) inconclusive |
| .70+ | 23 / 5 / .174 [.000, .290] | .565 [.495, .622] | (c) inconclusive |
| .55+ | 51 / 7 / .176 [.000, .308] | .447 [.387, .480] | (c) inconclusive |

- **The .55+ governed cells verify at about Slight level** (.18 vs .13), well under ungoverned MDT (.45).
- **They sit on only 7 days. 5 of the 7 are in the SoCal interior just east of 117W**, the 12/01 location:
  - 10/14/2025: 1 cell, 0 impact cells.
  - 11/15/2025: 19 cells, 3 impact cells, max .77.
  - 11/21/2025: 4 cells, 0 impact cells.
  - 12/24/2025: 13 cells, 6 impact cells (.46, MDT-level), max .75.
  - 2/16/2026: 4 cells, 0 impact cells.
  - Together: 41 cells, 9 impact cells (.22).
  - The other 2 days are Montana, 5/30-5/31: 10 cells, 0 impact cells.
- A SoCal-interior hypothesis drawn from these 5 days is post hoc. It is tested on independent years in 121.2.

## 121.2 SoCal interior D2b regime on the 2007-2019 reforecast (Sample B; pre-registered 2026-11-29 before running)
- **Data and machinery:** section 89 Step 2, unchanged: same rows, score (score_s0a), G / N groups, frozen weights
  and 7-day blocks.
- **Box:** 32.5-37.0N, 117.0-114.5W (east of 117W, as the live gate). Comparison: the rest of WEST (PCST/SW/ROCK east
  of 117W).
- **Reported:**
  - Standardized FFW ratio G / N in the box, 90% interval (5,000 replicates, seed 8902).
  - The same for the rest of WEST.
  - Support: G blocks with FFW per band.
  - Reported only: G rows at score >= .40 in the box, FFW O/E vs N rows at score >= .40.
- **Reading (fixed now):**
  - Box G blocks with FFW < 10 -> inconclusive.
  - Upper bound < .70 -> the low-consequence premise holds in the SoCal interior too (12/01-type cuts consistent with
    the evidence).
  - Point >= .70, or lower bound >= .50 -> the SoCal interior is a candidate exception, a doctrine question for the
    forecaster.
  - Otherwise inconclusive.

### 121.2 Result (output/s121b_box.txt; WEST reproduces the 89 addendum, .208 [.116, .306])
- **SoCal interior:**
  - Standardized FFW ratio G / N .472 (90% .293 to .651).
  - 1,692 G rows, 289 G FFW events; G blocks with FFW per band 17 / 17 / 12.
- **Reading: the premise holds** (upper bound .651 < .70).
- **Rest of WEST east of 117W:** .129 (.062 to .212).
- **Reported only, score >= .40:**
  - Box: G O/E .589 (129 FFW) vs N .750 (90 FFW).
  - Rest of WEST: G .040 vs N .114.
- **Empirical:**
  - The SoCal interior is where the low-consequence premise is weakest. The regime cuts warning yield about in half,
    against about 8x elsewhere in the West.
  - At high scores, regime cells there approach parity with the other cells.
  - The box has 3.5% of West regime rows but 45% of West regime FFW events.
  - Consistent with 12/24/2025 (governed .55+ cells verifying at .46).
- **Not a rule change.** By the pre-set reading the 12/01 desert cuts are consistent with the evidence. The weak
  margin is recorded for the forecaster's doctrine review. 12/01 verification is added to this record when final.

## 122 Day 3 HIGH with a strict severity bar (pre-registered 2026-11-29 before running)
- **Prompt:** valid 12/01. The Day 3 chain had 36 cells at .70+, and WPC issued a Day 3 HIGH.
- **Already on record:**
  - Day 3 HIGH was switched off 2026-10-22: 0 of 6 Day 3 HIGH areas had 100-yr within 100 km; impact .08 against
    Day 3 MDT .39 (output/high_fl_check.txt).
  - The Day 3 tau (.133) is unstable (bags ~.10, section 107), and the whole 12/01 event clears it.
  - Re-enabling the old gate is not a candidate.
- **Question:** does a much stricter Day 3 severity bar separate HIGH-level events?
  - The bar is .203, the 99th percentile of Day 3 severity among MDT+ cells, recorded in 115i before this section.
  - It is not chosen from outcomes.
- **Population:**
  - The section 71 D2b chain (pre-HIGH-gate), Day 3, valid 2025-07-04..2026-10-04, land cells.
  - Model B severity as in the cache.
  - Truths: impact (FFW | reports), official, and Stage IV >= 100-yr within 100 km (high_fl_check.ari100_targets).
- **Reported:**
  - MDT+ cells (>= .40) by severity bin (< .133, .133-.203, >= .203), and the same for .70+ cells.
  - For each bin: cells, valid days, impact / official / 100-yr rates.
- **Candidate H3:** Day 3 HIGH where severity >= .203, chain >= .70 and >= 3 connected cells. Objects are listed.
- **Pass (H3 worth proposing to the forecaster as a live change; otherwise not), all of:**
  - (i) objects on >= 3 distinct valid days;
  - (ii) cell impact rate >= .60;
  - (iii) 100-yr-within-100-km rate >= .30;
  - (iv) no more than one third of objects with impact fraction < .25.
- **Reference:** Day 1 WPC HIGH impact .92, 100-yr .59.
- 12/01 is outside the sample and is reported only (Day 3 severity max .46).

### 122 Result (output/s122_d3high.txt): FAIL, no live change
- **386 Day 3 valid days. MDT+ cells by Day 3 severity:**
  - < .133: 2,281 cells, 149 days; impact .44, official .59, 100-yr .09.
  - .133-.203: none. The isotonic severity has no values in this range.
  - >= .203: 62 cells, 5 days; impact .11, official .34, 100-yr .00.
- **.70+ cells:** low severity 635 cells, 70 days (impact .56, official .78, 100-yr .17); high severity 4 cells, 1 day
  (impact 0).
- **H3:** 1 object (Montana 9/07/2026, 4 cells, impact 0). Fails (i)-(iv).
- **Reading:**
  - In the out-of-sample record, high Day 3 severity marks worse-verifying MDT, not HIGH-level events.
  - Day 3 .70+ cells as a whole verify at strong-MDT level (impact .56, 100-yr .17), not at the Day 1 WPC HIGH level
    (.92 / .59).
  - The 12/01 Day 3 severity (.46) therefore carries no demonstrated HIGH signal.
  - Day 3 HIGH stays off. Nothing to propose.

## 123 Earlier Days 2-3 update from the 06Z cycle (T0+Q) (pre-registered 2026-11-29 before any T0 number)
- **Forecaster (2026-11-29):** day shift issues Days 2-3 by about 17-18:30Z (due 20:30Z). They need the earliest update
  that is reasonably different from 00Z, as the night shift's early run.
- **T1+Q timing:**
  - T1+Q (sections 86/87/87b) starts 16:50Z.
  - It missed 5 of 29 days since 11/01 (11/04, 11/05, 11/17, 11/27, 11/29).
  - Today it failed on the 06Z AIGEFS.
- **Candidate T0+Q:**
  - Identical to T1+Q except that every GEFS-derived input is the 06Z GEFS (archived to f90, 478 cycles), not the 12Z.
  - GEFS-derived inputs: v1.0 base, gefs_agree, the 5-member mean 24-h, CAPE max, PW mean.
  - Day windows are shifted -6 h.
  - The AI inputs are already 06Z in T1 and stay unchanged: AIGEFS, AIFS ENS ep, AIFS Single. FFG stays 00Z.
  - Cache data/processed/update20_06 = the update20 cache with those keys rebuilt from 06Z.
  - Possible start about 14:30Z (the update16 slot that already fetches the 06Z AI).
- **Test:** scripts/dc87.py unchanged in logic (clone scripts/s123_dc.py, paths only).
  - Live order: T0 -> Q (pre-doctrine, fitted out of sample in the test) -> doctrine.
  - Five section 87 criteria, seeds 0-3, all rows and held-back rows (inits >= 2026-07-01).
  - Under both the 0.14 cap and the D2b ceiling.
  - P1 (live order = 0 regime cells above the doctrine value) must hold.
- **Pass:** every P2 criterion in both scopes and both cap versions, as 87b.
- **Reported:**
  - T0 vs 00Z: how different it is, as mean |change| and the category changes per day.
  - T0 vs T1: impact fair BSS on the same rows, seed 0.
- **Decision rule:**
  - T0 passes -> propose to the forecaster as an earlier display-only Days 2-3 layer (about 14:30Z), with T1 kept at
    16:50Z as the later refresh.
  - T0 fails -> no earlier layer. The 16:50Z run gets a retry window instead (an operational change, no model change).

## 124 Practically perfect impact maps (step 1) and a descriptive severity check (pre-registered 2026-11-30 before any number)
- **Forecasters (2026-11-29):**
  - Verify, and possibly build rules for, impacts from flash flood warnings, including severity: CONSIDERABLE vs
    CATASTROPHIC damage tags.
  - Build our own practically perfect (PP) maps: what each day should have been, in ERO categories, to tune toward.
- **Forecaster (2026-11-30):** start with the PP definition plus a look, and the descriptive check.
- Look-only. Nothing changes live. No tuning in this section.
- **124.1 Severity tags.**
  - Per 0.5-deg cell and ERO day (12Z-12Z), as `build_ffw_truth`:
    - CON = an FFW polygon tagged CONSIDERABLE intersects the cell while valid;
    - CAT = the same for CATASTROPHIC (flash flood emergencies).
  - Source: IEM storm-based FF.W.
    - Sep 2021 - 2026-10-13 from data/raw/ffw_iem.
    - 2026-10-01 - 2026-11-28 from one IEM fetch (the same service `live_twotruth` uses).
  - Output: data/processed/ffw_tags.npz. Check: CON|CAT equals the `sig` grids of ffw_truth(_ext) on overlapping days.
- **124.2 PP definitions (drafts for the forecaster's review; nothing is fitted to any forecast):**
  - **PP-I:** the section 114 impact truth I smoothed with a land-normalized Gaussian, sigma 2.5 cells (about 125
    km; as sections 33/74 and SPC practice). Categories at 5 / 15 / 40 / 70.
  - **PP-I s1.5:** the same with sigma 1.5 cells; shown for comparison only.
  - **PP-IS (severity, draft):** PP-I categories, then floors:
    - MDT where the PP of tagged cells (CON|CAT, same smoothing) is >= .15 (dense damage-tagged impacts);
    - MDT on and within 1 cell of any CAT cell;
    - HIGH where PP-I >= .70, or on and within 1 cell of a CAT cell where PP-I >= .40.
  - **Reported for each definition:**
    - days with PP MDT+ / HIGH, and mean area per category;
    - next to WPC's issued Day 1 (08Z) frequency of MDT / HIGH days over the same valid days;
    - impact frequency inside each PP category (how "practically perfect" it is).
- **124.3 Descriptive severity check.** Days 1-3; WPC issued (08Z), first guess, shadow v3.3.
  - Backtest 2025-07-02 - 2026-10-04 (section 114 rows; the ML backtest pools HIGH into MDT+).
  - Out of sample 2026-10-14 - last final truth, from the published site grids, as section 116.
  - **(a) Area verification:** for each product x category, the share of its cells that are CON|CAT and that are CAT,
    with the impact frequency I for reference.
  - **(b) Events:**
    - Tagged clusters = connected (8-neighbour) land components of CON|CAT cells per valid day.
    - CAT events = clusters containing a CAT cell.
    - Per lead day 1-3: the share of clusters whose highest product category on the cluster's cells is SLGT+, MDT+,
      and (WPC) HIGH.
  - **(c)** Day 1 contingency of product category vs PP-IS category (cells).
  - Counts are shown; no pass/fail.
- **124.4 Review set for the forecaster:** maps of PP-I, PP-IS, WPC Day 1 and shadow Day 1 for 18 backtest days.
  - The 6 days with the most impact cells.
  - The 6 days with the most CAT cells.
  - 6 random days with 20-60 impact cells (seed 124).
  - Ties broken by date.

## 124 Result (run 2026-11-29 ~21Z; scripts/s124_tags.py, scripts/s124_pp.py; output/s124_pp.txt, output/s124_review/)
- **124.1:** ffw_tags.npz, 1,915 days (2021-09-01 - 2026-11-28).
  - CON 12,764 cell-days, CAT 409.
  - CON|CAT equals the ffw_truth sig grids on all 1,914 overlapping days (0 differing cells).
- **124.2 PP climatology (backtest, 457 valid days):**

  | Definition | Days with MDT+ | Days with HIGH | Impact frequency inside MRGL / SLGT / MDT / HIGH |
  |---|---|---|---|
  | PP-I (sigma 2.5) | 30% | 1% | .07 / .32 / .76 / .96 |
  | PP-I s1.5 | 57% | 23% | .03 / .29 / .79 / .97 |
  | PP-IS (draft) | 37% | 4% | .07 / .31 / .53 / .92 |
  | WPC Day 1 08Z, issued | 16% | 1% | - |

  - sigma 1.5 is far too hot (HIGH on 23% of days). sigma 2.5 is the usable base.
  - The severity floors add MDT on 7% more days and HIGH on 3% more. Their added MDT cells have lower impact density.
  - Out of sample (42 days): PP-I MDT+ 21% / HIGH 2%; PP-IS 29% / 5%; WPC 17% / 2%.
- **124.3 (a) Share of category cells that are damage-tagged** (Days 1-3, backtest):

  | Product | SLGT | MDT | HIGH |
  |---|---|---|---|
  | WPC | .043 | .142 | .81 (43 cells) |
  | First guess | .031 | .084 | .22 |
  | Shadow | .054 | .179 | .25 |

  - Out of sample, MDT: WPC .35, shadow .29, first guess .14.
- **124.3 (b) Events, backtest:**
  - 849 tagged clusters. At Day 1, MDT+ over the cluster: WPC 6%, first guess 21%, shadow 12%. SLGT+: 40 / 54 / 50%.
  - 35 CAT events, Day 1:
    - WPC: SLGT+ 91%, MDT+ 23%, HIGH 9%;
    - first guess: MDT+ 57%;
    - shadow: MDT+ 34%.
  - CAT events, Day 2 MDT+: WPC 12%, first guess 29%, shadow 26%.
  - Out of sample: 46 clusters, 3 CAT events (none reached MDT in any product).
- **124.3 (c) Day 1 cells, product MDT vs PP-IS (backtest):**
  - WPC MDT cells: PP-IS MDT+ 42%, SLGT 32%.
  - Shadow MDT cells: PP-IS MDT+ 53%.
  - First guess MDT cells: PP-IS MDT+ 25%.
- **124.4** Review set: output/s124_review/s124_review.pdf (18 days), for the forecaster and lead.
- **Reading (descriptive):**
  - Damage tags concentrate where MDT/HIGH are issued, and most strongly at WPC HIGH.
  - Most tagged clusters are small; less than half reach SLGT in any product at Day 1.
  - The shadow sits between WPC and the first guess on catching tagged and CAT events at MDT.
  - The PP-IS definition needs the forecaster's review before any use as a target.

## 124.5 PP-IS v2 (forecaster review round 1, 2026-11-30; definition drafts stay open until locked for step 2)
- **Forecaster's review of the 18 days:**
  - pretty decent overall;
  - some too tight, especially MRGL;
  - 6/18/26 should be HIGH (PP-IS has it, maybe small);
  - 8/13/26 should probably not have a western MDT.
- **Diagnosis:**
  - 8/13 West MDT came only from the tag-density floor, over low-SLGT impacts (PP-I .19-.23).
  - 71% of all cells that floor added in the backtest are west of 104W, which reads as office tagging practice.
  - 6/18 PP-IS had 19 HIGH cells (WPC 13); the smooth contouring made it look smaller.
- **v2 changes** (scripts/s124_pp.pp_v2):
  - MRGL also where the impacts smoothed at sigma 4 cells (~200 km) are >= .05;
  - the tag-density MDT floor only where PP-I >= .25;
  - the CAT-near reach for HIGH is 2 cells (~100 km), and a HIGH area needs >= 3 cells unless PP-I >= .70;
  - the CAT-near MDT floor is unchanged.
- **v2, backtest days with a WPC Day 1** (v1 in parentheses; WPC issued in brackets):
  - cells/day MRGL 243 (183) [378], SLGT 83 (76) [94], MDT 17 (24) [5], HIGH 1.1 (0.8) [0.1];
  - days with MDT+ 42% (46%) [16%], HIGH 5% (5%) [1%];
  - impact frequency inside MRGL / SLGT / MDT / HIGH: .05 / .31 / .65 / .85.
- **Review cases:** 8/13 MDT cells 78 -> 32 (western MDT gone); 6/18 HIGH 19 -> 32 cells.
- **Round-2 review set:** output/s124_review_v2/s124_review_v2.pdf. Same 18 days, drawn as 0.5-deg cell blocks.
- Definition changes come only from map review, never from product scores, until the definition is locked for step 2.

## 123 Result (run 2026-11-29 17:01-~22Z; scripts/s123_dc.py; output/s123_dc.txt)
- **P1:** the live order is 0 in every seed, scope and cap version.
- **P2: T0+Q FAILS.** The same criteria fail in both cap versions:
  - all rows fail (2) weighted CSI: seed 2 .3180 -> .3178 (cap014) and .3176 -> .3164 (D2b);
  - held-back rows fail (2) and (3) 40% POD: seed 2 .438 -> .416 = 0.95x, under 0.97x.
  - (1) impact BSS improves in every seed and scope (for example seed 3, all rows, D2b: .0752 -> .0771).
  - (4) office gap and (5) West pass.
- **Reported:**
  - T0+Q vs 00Z: mean |change| .005; the category changes on about 4% of rows; about 30% of rows move >= 5 points.
  - Seed 3, D2b, all rows, impact fair BSS: 00Z .0752, T0+Q .0771, T1+Q .0794. The 12Z GEFS carries most of the
    afternoon gain.
- **Decision (rule as written):** no earlier 06Z layer. The 16:50Z run gets a retry window instead. That is an
  operational change, proposed to the forecaster.

## 124.6 Nesting fix (forecaster, 2026-11-30: "why is there MDT touching MRGL")
- **Bug:** the severity floors (MDT near a CAT cell, the tag-density MDT) raised cells without the lower categories
  around them.
  - v1: 1,863 category-skipping cells on 105 days (7/4/2025 went MRGL -> MDT with 0 SLGT cells).
  - v2: 236 cells on 48 days.
- **Fix** (`s124_pp.nest`, now the last step of PP-IS v2): every land cell next to (8-neighbour) a category-k cell is
  at least k-1, applied from HIGH down. Category-skipping cells after the fix: 0.
- **v2 after nesting, backtest days with a WPC Day 1:**
  - cells/day MRGL 242, SLGT 83, MDT 17, HIGH 1.1;
  - days with MDT+ 42%, HIGH 5%;
  - impact frequency inside each category .05 / .30 / .64 / .85.
- **Review set re-rendered.** The second panel is now PP-I impacts only (nested, no severity floors) instead of the
  v1 draft, so the effect of the floors is visible.

## 124.7 IEM flood reports as impact evidence (forecaster, 2026-11-30; written before the bulk pull is read)
- **Why:** the UFVS report layers are nearly empty. 7/4/2025 (Kerr County) has 0 flash flood LSRs; 7/31/2025 has 2,
  both in the East. IEM has about 20 flash flood reports in central / southern NM on 7/31 alone, including rescues and
  homes. The impact truth and PP are therefore in practice "FFW issued".
- **Pull:** IEM LSR archive (mesonet.agron.iastate.edu/geojson/lsr.geojson), 2021-09-01 - 2026-11-29, monthly
  chunks, kept raw in data/raw/iem_lsr/. Types kept:
  - FLASH FLOOD, FLOOD, DEBRIS FLOW: impact candidates;
  - RAIN / HEAVY RAIN: rain evidence only, never an impact;
  - COASTAL / TIDAL FLOOD: counted, never an impact.
- **Checks (forecaster: timing, locations, impacts, tags, excessive rain vs river flooding):**
  - **Timing:** ERO day = event time (valid) 12Z-12Z.
    - Lag = issuance (from product_id) - valid. Flagged when > 72 h.
    - Flagged when the remark says the time is estimated.
    - Both kept; the share is reported.
  - **Location:** the report's lat/lon. Counts within 40 km of a cell, as UFVS. Exact duplicates (same time, place,
    type, remark) are dropped.
  - **Cause:**
    - FLASH FLOOD and DEBRIS FLOW are rain-driven unless the remark names snowmelt, ice jam, dam / levee failure or
      breach, tide or surge.
    - FLOOD counts as rain-driven only if there is no river / gauge / stage / lake / snowmelt / tidal language and
      the section 114 test passes (Stage IV 24-h >= 25.4 mm within 25 km).
    - FLOOD with river language is "river" and is never an impact. Low-rain and no-Stage-IV FLOOD reports are
      excluded, with their counts reported.
  - **Impact level from the remark:**
    - S2 = fatality / injury / missing / rescue / evacuation / stranded / water in homes or buildings;
    - S1 = road or bridge washed out or collapsed, vehicles stalled or swept, debris flow / mudslide;
    - S0 = the rest (water over roads, etc.).
  - **Tags:** FFW damage tags (ffw_tags.npz) are compared only in the descriptive tables, never merged with reports.
- **Outputs:**
  - data/processed/iem_lsr_cells.npz: per ERO day and cell, a rain-driven report within 40 km, river, S1+, S2;
  - data/processed/iem_lsr_reports.parquet: every report with its classification and flags;
  - output/s124_lsr.txt: counts by type, cause, flags and year; share of FFW cells with a rain-driven report within
    40 km, by region; the same inside PP MDT zones; and 7/4/2025, 7/31/2025 and 8/13/2026.
- Nothing changes PP or the impact truth until the forecaster has seen this.

## 124.7 Result (run 2026-11-30; scripts/s124_lsr.py, scripts/s124_lsr_report.py; output/s124_lsr.txt)
- **Pull:** 63 monthly chunks, 0 failures. 126,834 flood / rain reports after de-duplication (2021-09 - 2026-11).
- **Classifier fixed after the first spot check, before any table was used:**
  - "river" no longer matches mPING's generic "River/Creek overflowing" or roads named River Rd etc.;
  - "swift water" without a rescue is not S2;
  - "stranded" moved to S1.
- **Causes:**
  - flash flood, rain-driven 21,816;
  - FLOOD, rain-driven (Stage IV >= 1 in within 25 km) 7,379;
  - river 952, FLOOD under 1 in 1,206, FLOOD without Stage IV 681, coastal 2,206, non-rain flash 25;
  - rain-only 92,569 (never an impact).
- **Rain-driven impact reports: 29,195.** S2 2,429, S1 3,927, S0 22,839.
  - Timing: entered > 72 h after the event 4.4%; time estimated 5.2%; median lag 3.3 h.
- **FFW cells with a rain-driven report within 40 km** (2021-09 - 2026-10): NE .51, Midwest .40, Pacific .35,
  SE .32, West .26, Plains .24. Stable by year.
- **PP-IS v2 MDT+ zones** (backtest, 229 zones on 157 days):

  | Zones | Any report | Any S2 report | Any damage tag | Neither reports nor tags | Median share of zone cells with a report |
  |---|---|---|---|---|---|
  | All | 87% | 47% | 68% | 7% | .33 |
  | West of 104W | 79% | 37% | 84% | 7% | .19 |
  | East | 91% | 52% | 60% | 7% | .38 |
  | With HIGH (20) | 100% | 85% | 95% | 0% | - |

- **Cases:**
  - **7/31/2025 NM:** 20 rain-driven flash reports (3 S2, 2 S1): warnings confirmed.
  - **8/13/2026 West:** 7 reports, no S1 / S2.
  - **6/18/2026 LA / MS:** 33 reports, 7 S2.
  - **Kerr County:** the catastrophe peaked on ERO day 7/3 (12Z 7/3 - 12Z 7/4) with only 9 reports (3 S2). Several
    7/4 reports were entered about 36 days later with times just after 12Z. Reports undercount catastrophic events,
    and their timing is least reliable exactly then.
- **Reading:**
  - UFVS's report layers miss most reports. IEM has ~29k rain-driven impact reports where UFVS has 1-2 cells a day.
  - Reports confirm only a quarter to a half of FFW cells, depending on region: reporting density, not warning
    quality. Requiring reports for MDT would penalize sparse areas.
  - The PP MDT zones are mostly backed by evidence: only 7% have neither reports nor tags.
  - Reports show that impacts happened; damage tags and S2 reports carry severity, and neither is complete alone.

## 124.8 PP-IS v3 (forecaster, 2026-11-30: "yes do round 3"; written before rendering)
- **Impact cells:** I3 = section 114 I, or a rain-driven IEM report (124.7: flash_rain / flood_rain) within 40 km.
- **Severity evidence:** cells with a CONSIDERABLE or CATASTROPHIC FFW tag, or an S2 rain-driven report within
  40 km, replace "tagged cells" in the tag-density MDT floor. Everything else is v2:
  - the MDT floor only where PP-I >= .25;
  - MDT near CAT; HIGH from CAT within 2 cells and PP-I >= .40, at least 3 cells, or PP-I >= .70;
  - the wider MRGL halo;
  - nesting.
- **HIGH evidence stays CATASTROPHIC tags only.** S2 reports are too mixed (one water rescue to many deaths) to
  stand in for an FFE.
- **Review set:** the same 18 days. Panels: v3, v2, WPC Day 1, shadow. S2 report locations are marked.
- **124.8 result (backtest days with a WPC Day 1):**
  - IEM reports add 5% more impact cells (most reports fall in warned cells).
  - v3: cells/day MRGL 253, SLGT 87, MDT 19, HIGH 1.2 (v2: 242 / 83 / 17 / 1.1); days with MDT+ 46% (42%), HIGH 6% (5%).
  - Impact frequency (I3) inside MRGL / SLGT / MDT / HIGH: .05 / .30 / .63 / .86.
  - Cases (MDT / HIGH cells, v2 -> v3): 7/31/2025 80 -> 118 / 0 (Mid-Atlantic and NM grow with S2 reports);
    8/13/2026 39 -> 45 / 3 -> 4 (a small SE AZ MDT reappears from S2 reports); 6/18/2026 51 / 32 -> 33;
    7/4/2025 unchanged.
  - Review set: output/s124_review_v3/s124_review_v3.pdf.

## 124.9 PP-IS v3 HIGH areas, one by one (descriptive, 2026-11-30)
- **Why:** the forecaster asked whether HIGH on about 6% of days is too generous, and what drives it. This is a
  listing only; nothing in the definition changes.
- **Script:** scripts/s124_high.py -> output/s124_high.txt (each HIGH area: size, trigger, CAT tags, S2 reports and
  impacts within ~100 km, WPC Day 1 08Z inside and within ~150 km).
- **Result (457 backtest days):**
  - 23 HIGH areas on 21 days: 4.6% of all backtest days. That is the same 21 days as the 6% in 124.8, whose
    denominator is the days with a WPC Day 1. v2 had 20 days.
  - Trigger: 16 through the CATASTROPHIC-tag route only, 5 from impact density alone (PP-I >= .70), 2 mixed.
  - Corroboration rarely bites: 3 areas are under 6 cells, 3 have no S2 report within ~100 km, and no CAT-route
    area is both small and without S2.
  - WPC Day 1 inside the area: SLGT 13, MDT 5, HIGH 4, MRGL 1.
  - Rules that would bite: 5 CAT-route areas have only 1-2 CAT-tag cells nearby; 8 of 16 CAT-route areas have
    PP-I max < .55.

## 124.10 PP-IS v4: stricter HIGH (forecaster decision from the 124.9 listing, 2026-11-30)
- **Decision (map review, not product scores):**
  - the CATASTROPHIC-tag HIGH route needs >= 3 CAT-tag cells within 2 cells (~100 km) of the HIGH area;
  - every HIGH area needs >= 3 land cells, with no exemption for PP-I >= .70 (closes the 8/3/2026 Long Island
    2-cell HIGH).
- **Implementation note:** in v1-v3, any cell with PP-I >= .70 was HIGH straight from the probability-to-category
  step, so the HIGH size rule never reached impact-only HIGHs. v4 caps that step at MDT; HIGH comes only from the
  HIGH rule (scripts/s124_pp.pp_v4). Cells with HIGH removed stay MDT.
- **Result (457 backtest days):**
  - HIGH on 16 days (3.5%), down from 21 (4.6%); 17 areas.
  - Removed: 7/12/2025 central TX, 7/19/2025 VA, 7/20/2025 St. Louis, 6/27/2026 eastern KY, 8/13/2026 KY (1-2 CAT
    cells), 8/3/2026 Long Island (2 cells). 7/14/2025 Mid-Atlantic keeps its impact-dense core (56 -> 31 cells).
    Kerr 7/4/2025 stays HIGH.
  - Everything else unchanged: 118 cells differ from v3 across the backtest (0.007%); MRGL / SLGT / MDT cells/day
    208 / 71 / 16.
  - WPC Day 1 inside the v4 HIGH areas: HIGH 4, MDT 4, SLGT 9.
- **Listing:** output/s124_high_v4.txt.

## 124.11 PP-IS v4 LOCKED as the step 2 target (forecaster, 2026-11-30: "lock it")
- **Definition:** scripts/s124_pp.pp_v4 at the commit that adds this section.
  - Inputs: section 114 impact truth I (FFW | UFVS LSRFLASH | rain-driven LSRREG), IEM rain-driven reports within
    40 km (data/processed/iem_lsr_cells.npz, 124.7), FFW damage tags (data/processed/ffw_tags.npz, 124.1).
  - Steps: PP-I = I | reports, land-normalized Gaussian sigma 2.5 cells, categories 5 / 15 / 40 (capped at MDT);
    MRGL halo where the sigma-4 field is >= .05; MDT where smoothed CON|CAT|S2 >= .15 and PP-I >= .25, and on/next to
    any CAT cell; HIGH where PP-I >= .70, or within 2 cells of CAT where PP-I >= .40, the CAT route needing >= 3
    CAT cells within 2 cells of the area; HIGH areas >= 3 land cells; nested (no category skips).
- **Rules after the lock:**
  - Any change makes v5, written up first, and every scorecard number is rerun and labelled by version.
  - Changes come only from map review by forecasters, never from how a product scores against PP.
  - Tuning done against v4 is rechecked if the target changes.

## 125 Step 2 scorecard: products vs PP-IS v4 (pre-registered 2026-11-30, before any number)
- **Purpose:** a baseline of how WPC, the first guess and the shadow compare to the locked hindsight map. Descriptive;
  no pass/fail, nothing changes live. Later tuning sections pre-register their own criteria against this baseline.
- **Products:** WPC issued 08Z, first guess, shadow (v3.3); Days 1-3, valid date = init + day - 1.
  - Backtest 2025-07-02 - 2026-10-04 (section 114 rows; products as products_backtest in s124_pp).
  - Out of sample 2026-10-14 - last final truth, from the published site grids (site snapshot of 2026-11-29), as
    section 116.
- **Rows:** (valid day, lead) where all three products exist and PP v4 exists (common rows; counts shown). Land cells.
- **Per product x lead x threshold (MRGL+, SLGT+, MDT+; HIGH shown where any product issues it):**
  - cell CSI, POD, FAR and area bias (product cells / PP cells) against PP v4 >= the same threshold;
  - CSI with a 1-cell (~50 km) tolerance: a product cell is a hit if PP >= threshold within 1 cell, and a PP cell
    is detected if the product is >= threshold within 1 cell;
  - day level: the share of days where PP has the threshold anywhere and the product does too, and where the
    product has it but PP does not.
- **Difference vs WPC:** CSI(product) - CSI(WPC), pooled counts, 95% CI from a day-block bootstrap (1000 resamples,
  seed 125; seed check with seed 2).
- **Also shown:** the exact-category contingency (product rows x PP columns, Day 1) and a regional split of MDT+ CSI
  (section 114 regions).
- **Caveat stated with the result:** PP is built from the same impact truth the ML model is trained and scored on,
  while WPC forecasts are not; the comparison favours products that target impact coverage.

## 125 Result (run 2026-11-30, code 739b791; output/s125_scorecard.txt). Descriptive.
- **Backtest (373 / 361 / 359 common rows, Days 1-3).** CSI vs PP v4; difference vs WPC with 95% CI (seed 2 agrees):
  - Day 1: MRGL+ WPC .402, first guess .400 (-.002, ns), shadow .439 (+.036); SLGT+ .306 / .303 (ns) / .339
    (+.033); MDT+ .098 / .179 (+.081) / .192 (+.094); HIGH .077 / .106 (ns) / .078 (ns).
  - Days 2-3: the shadow leads at MRGL+ and SLGT+ (+.047 / +.065 Day 2; +.056 / +.085 Day 3); the first guess leads
    at SLGT+ on Days 2-3 and at MDT+ on all days.
  - Area bias vs PP: WPC MDT+ .25 (Day 1) -> .07 (Day 3); shadow .42 -> .10; first guess 1.28 -> .31. The first
    guess has SLGT+ bias 1.44 and issues SLGT on 80% of days without a PP SLGT (WPC 25%, shadow 40%).
  - Day 1 placement: of WPC MDT cells, 43% are PP MDT+ (shadow 53%, first guess 26%). Of WPC HIGH cells (39), 77% are
    PP HIGH; shadow and first guess HIGH cells are mostly PP SLGT/MDT.
  - Regions, Day 1 MDT+: the shadow's lead is largest in NE (.311 vs .075) and WEST other (.210 vs .074); SE is even
    (.187 vs .176).
  - **Caveat:** the shadow overlay and the first-guess rules were developed on these backtest rows, so the backtest
    lead is optimistic.
- **Out of sample (42 / 41 / 40 rows, 2026-10-14..11-24, cool season):** no difference vs WPC has a CI excluding
  zero. Point estimates: shadow MRGL+ -.013, SLGT+ -.045, MDT+ -.059 at Day 1; first guess MDT+ +.089 (CI -.012,
  +.184). WPC Day 1 MDT+ .170, its best OOS score.
- **Reading:** against the locked hindsight map, WPC is conservative on MDT area but well placed; the shadow is a
  better-placed, still-conservative coverage forecast in the backtest that has not shown an edge in 6 weeks of
  cool-season OOS; the first guess finds MDT areas but over-issues SLGT/MDT. Nothing changes live.

## 126 Where the shadow loses MDT: step-by-step vs PP v4 (pre-registered 2026-11-30, before any number)
- **Forecaster (2026-11-30):** "the rules ... are removing too much MDT". 125: shadow Day 1 MDT+ area bias .42 vs
  PP v4, with 53% of its MDT cells PP MDT+.
- **Descriptive only:** no rule changes, no selection.
- **Steps:** the backtest shadow chain (scripts/s115l_rules.chain, K2 = v3.3), cut after each step:
  - S0 overlay probability (s115_C);
  - S1 SLGT small-area rule;
  - S2 MDT small-area rule;
  - S3 keep_corroborated (K2 restores);
  - S4 MRGL floor, guard cap, AIFS/QPF SLGT floor;
  - S5 rule V' (severity MDT floor) = the shadow.
- **Per step, Days 1-3, backtest rows of 125 (shadow rows), PP v4 as target:**
  - MDT+ cells/day, area bias, CSI, POD, FAR;
  - cells removed from MDT+ by the step (and added), and the share of those that are PP MDT+;
  - the same at SLGT+;
  - Day 1 MDT+ by section 114 region at S0, S2 and S5.
- **Check:** S5 must equal products_backtest's shadow on every grid (max abs diff reported).
- **Caveat:** the overlay (S0) is a calibrated cell probability of impact, while PP is a smoothed neighbourhood
  field, so S0 itself can sit below PP before any rule acts. That split is the point of the table.

## 126 Result (run 2026-11-30, code aa88d31; output/s126_mdt_steps.txt). Descriptive.
- Check: S5 equals chain() exactly (max diff 0).
- **The overlay itself is most of the MDT shortfall.** MDT+ area bias vs PP v4 before any rule (S0): Day 1 .61,
  Day 2 .37, Day 3 .20.
- **The MDT small-area rule (S2) is the only step that removes MDT.** It caps about a third of MDT+ cells at SLGT
  (Day 1 11.6 -> 7.9 cells/day; Day 2 7.1 -> 4.2; Day 3 3.8 -> 1.8). Bias after it: .41 / .22 / .10.
  - Of the cells it removes, 18% / 23% / 32% are PP MDT+, against 43% / 43% / 47% for S0 MDT cells as a whole.
  - CSI effect: Day 1 .196 -> .192 (about neutral); Day 2 .130 -> .111; Day 3 .084 -> .058.
  - By region (Day 1), the cost is largest in the Pacific (.164 -> .132), MDWST and PLAINS; NE and SE gain slightly.
- keep_corroborated restores few cells (60 / 122 / 45); rule V' adds no Day 1-2 MDT; the floors add SLGT only.
- SLGT small-area rule: removes about 7% of SLGT+ cells, 17-21% of them PP SLGT+; CSI flat or slightly up.
- **Reading:** the forecaster is right that a rule removes MDT, and at Days 2-3 it costs CSI against PP. But the
  larger gap is scale: a calibrated cell probability sits below a smoothed hindsight field before any rule acts.

## 127 Shadow MDT: small-area rule at Days 2-3 (A) and impact-scale MDT threshold (B) (pre-registered 2026-11-30, before any number)
- **Forecaster (2026-11-30):** "pre-register and run both". From 126: the MDT small-area rule costs MDT+ CSI vs PP
  v4 at Days 2-3; the overlay's MDT area is well below PP before any rule.
- **Target:** PP v4 (locked, 124.11), MDT+ and SLGT+ cell CSI, land cells, backtest shadow rows (126).
- **Candidates (everything else in the chain unchanged):**
  - **A:** the MDT small-area rule's minimum size D_n at Days 2-3 in {20 (current), 15, 10, 5, off}; Day 1 stays 20.
  - **B:** impact-scale MDT. Before the chain, the overlay is remapped piecewise-linearly so that t -> .40, with
    .15 and .70 fixed (values in [.15, t) -> [.15, .40); [t, .70) -> [.40, .70)); t in {.40 (current), .35, .30,
    .25, .20}, per lead day. Displayed values become impact-scale, not cell-calibrated (Stage 2 direction).
  - A x B combined at Days 2-3 (25 variants); B alone at Day 1 (5).
- **Seasons:** choose = 2025-07-02..2025-09-30; confirm = 2026-06-01..2026-09-30; the cool block 2025-10-01..
  2026-05-31 is a guard. Both warm seasons were in the shadow's development period; the split only protects the
  choice of the new parameters.
- **Selection, per lead day, on the choose season only:** the variant with the highest MDT+ CSI, subject to SLGT+
  CSI >= current - .005 and MDT+ area bias <= 1.0. Variants within .002 of the best are tied; ties go to the one
  closest to current (higher t first, then higher D_n).
- **Pass, per lead day (the chosen variant vs current):**
  1. confirm season MDT+ CSI gain with a day-block bootstrap 95% CI above 0 (1000 resamples, seed 127; seed 2
     must agree);
  2. confirm season SLGT+ CSI >= current - .005;
  3. cool block MDT+ CSI >= current - .01 and SLGT+ CSI >= current - .005.
- If the current variant is chosen, that lead day has no change. A lead day that fails keeps the current rule.
- **Also reported:** MDT+ bias, POD, FAR and CSI vs WPC for current and chosen, by season.
- **After a pass:** deployment (live code and models/impact_overlay.json, static bundle re-upload) is a separate,
  forecaster-approved step; live out-of-sample days are then scored with the rolling 125 scorecard.

## 127 Result (run 2026-11-30, code 70bec3c; output/s127_mdt_tune.txt)
- Check: the current variant equals chain() exactly (max diff 0).
- **A (MDT small-area rule at Days 2-3) is not chosen.** At every t, smaller D_n moves MDT CSI by a few
  thousandths at most; the choose season prefers D_n = 20 (Day 2 tie with 15 goes to 20).
- **B passes at every lead day:** chosen t = .30 (Day 1), .30 (Day 2), .25 (Day 3), all with D_n = 20.

  | Day | confirm MDT+ CSI current -> chosen (95% CI of gain, seed 127 / seed 2) | SLGT+ CSI | cool MDT+ CSI |
  |---|---|---|---|
  | 1 | .222 -> .272 (+.022..+.075 / +.025..+.074) | .387 -> .387 | .052 -> .112 |
  | 2 | .132 -> .208 (+.047..+.104 / +.046..+.108) | .350 -> .350 | .064 -> .081 |
  | 3 | .067 -> .218 (+.113..+.189 / +.114..+.186) | .301 -> .302 | .051 -> .103 |

- **Cost:** MDT+ FAR rises (confirm: Day 1 .46 -> .60; Day 2 .46 -> .57; Day 3 .41 -> .64). HIGH is unchanged
  (.70 is fixed in the remap).
- **Descriptive follow-up (not a criterion; backtest 2025-07-02..2026-09-30):** days with any MDT, cells/day, and
  impact frequency inside MDT:
  - Day 1: current 22% / 7.9 / .51; chosen 39% / 19.8 / .41; WPC 15% / 4.7 / .47; PP v4 43% / 18.9 / .63.
  - Day 2: current 16% / 4.5 / .51; chosen 27% / 11.6 / .42; WPC 6% / 2.6 / .40.
  - Day 3: current 7% / 2.0 / .57; chosen 33% / 17.0 / .36; WPC 3% / 1.1 / .48.
- **Reading:** the pre-registered criteria pass. The chosen Day 3 issues MDT more often than the chosen Day 2,
  because PP v4 has MDT on 43% of days at every lead and CSI rewards matching it. Deployment is the forecaster's
  call (127 pre-registration); not deployed.

## 128 PP-IS v5 LOCKED (forecaster review of v4, 2026-12-01; written before any re-score number)
- **Review:** forecasters approved the v5 candidate (scratch prototypes s124_v5c_proto.pdf, s124_v5e_proto.pdf), including
  the West changes, the 104W line, 9/16/26 AZ, 5/9/26 Gulf Coast as SLGT and majority-of-duration timing. On
  widespread warnings without tags or reports (4/27/26 type): warnings alone should be SLGT. Warnings plus ordinary
  (non-serious) reports: borderline either way, so the East rule stays as prototyped. Multiple CATASTROPHIC tags:
  no case given, no change. MDT frequency target: not set yet.
- **PP-IS v5 = v4 plus** (scripts/s124_pp.py `pp_v5`, `truth_v5`, `tags_v5`, `con_weight`):
  1. CONSIDERABLE counts as severity evidence with weight clip((0.70 - habit) / 0.40, 0, 1); habit = share of
     FFW-covered cell-days carrying CONSIDERABLE over all tag-era days, counts smoothed sigma 2 cells.
  2. West of 104W, warning-only impact cells count half (report cells count fully).
  3. West of 104W, MDT only within 1 cell of a serious (S2) report or CATASTROPHIC tag, and always there when PP-I >= .15.
  4. East of 104W, MDT needs severity evidence (weighted value >= .5) within 2 cells and an impact within 1 cell.
  5. Timing: a warning counts only for the ERO day (12Z-12Z) holding the largest part of its duration
     (data/processed/ffw_timing_lost.npz; truth rebuilt as data/processed/s114_truth_v5.npz). Damage tags follow the
     same timing. The backtest only; out-of-sample truth keeps any-overlap timing (live FFW files) and has no
     strict/report split (all impact cells are treated as warning cells for rule 2).
- **Checks (2026-12-01):** pp_v5 on the old truth equals the scratch prototype on every cell of every day (0 differ);
  the weight map equals the prototype's. Timing moves 693 of 16,817 FFW cell-days (4.1%); truth I 19,050 -> 18,381
  cells (-3.5%), I-strict 17,359 -> 16,674 (-3.9%).
- **Re-scores, same code, metrics, seeds and selection rules as 125-127, target switched with PP_VERSION=v5:**
  output/s125_scorecard_v5.txt, s126_mdt_steps_v5.txt, s127_mdt_tune_v5.txt. v4 outputs stay as they were. The 127
  selection is re-run as pre-registered; its result replaces the v4 choice only for the deploy discussion, which
  stays the forecaster's call.

## 128 Result: 125-127 re-scored against PP v5 (run 2026-12-01; uncommitted code; outputs *_v5.txt). Descriptive except 127.
- **Reproduction:** re-running 125 on v4 after the refactor reproduces output/s125_scorecard.txt byte for byte.
- **PP v5 itself (backtest days to 2026-09-30):** MDT+ on 30% of days, 8.5 cells/day (v4: 37%, 16.5). West 12% / 1.9
  (v4 18% / 6.0); East 23% / 6.6 (v4 29% / 10.5). HIGH on 3% of days. On 125's Day 1 rows, PP MDT cells 7,223 -> 3,613.
- **125 backtest, MDT+ CSI vs PP v5 (difference vs WPC, 95% CI; seed 2 agrees):** Day 1 WPC .095, first guess .123
  (+.028, CI touches 0), shadow .165 (+.069); Day 2 .054 / .095 (+.041) / .122 (+.067); Day 3 .038 / .076 (ns) /
  .071 (ns). SLGT+ is nearly unchanged (shadow leads WPC by +.033 / +.063 / +.079). MDT+ area bias: shadow .82 / .45
  / .20, WPC .49 / .28 / .14, first guess 2.48 / 1.12 / .61. The first guess's MDT lead over WPC shrinks most
  (Day 1 +.081 -> +.028); much of its v4 MDT skill was on cells v5 drops.
- **125 out of sample (42 days, live truth, any-overlap timing):** Day 1 MDT+ shadow .099 vs WPC .178 (-.079,
  CI -.128..-.016); first guess .177. Small sample; the shadow's live MDT is under-sized (bias .33).
- **126 vs v5:** the Day 1 MDT small-area step now helps slightly (MDT+ CSI .157 -> .165; under v4 it cost CSI). Days
  2-3 as before: small change.
- **127 re-run as pre-registered vs v5:**
  - Day 1: picks (.35, 20); confirm MDT CSI .175 -> .175, criterion 1 FAILS. Keep current (.40).
  - Day 2: picks (.35, 20); confirm .132 -> .149 (+.016, CI -.001..+.037 / -.000..+.037), criterion 1 FAILS. Keep current.
  - Day 3: picks (.35, 15); confirm .082 -> .128 (+.045, CI +.020..+.072 / +.019..+.073), SLGT .299 -> .298, cool
    .077 -> .082: PASS. Confirm-season MDT+ bias .23 -> .53 (WPC .16).
- **Reading:** against the forecaster-approved v5 truth, the current shadow MDT size is about right at Day 1 (confirm bias
  .97) and the 127 v4 choice (t .30/.30/.25) would over-issue. Only a mild Day 3 change (t .35, D_n 15) passes.
  Deployment remains the forecaster's call; nothing deployed.
- **Addendum (2026-12-01): out-of-sample truth on majority timing.** New cache data/processed/ffw_live_maj
  (live_twotruth.ffw_majority; the live ffw_live cache is untouched). Checks: its any-overlap grids equal ffw_live on
  all 75 cached days (0 cells differ); on the 21 days shared with the hindcast, lost cells equal the hindcast timing
  file exactly (38 = 38, 0 differ). Majority drops 5.2% of live FFW cells. OOS tags follow. Re-run 125 v5: backtest
  unchanged; OOS Day 1 MDT+ shadow .102 vs WPC .183 (-.081, CI -.129..-.017), first guess .180. v5 is now the
  default target (PP_VERSION=v4 reproduces the v4 outputs).

## 129 Learned category layer (Model B) trained on PP v5 (pre-registered 2026-12-01, before any model is fitted or scored)
- **Question:** can a small learned model, given the shadow's inputs, assign categories closer to PP v5 than the
  hand-built shadow chain (s115l chain + V'), without over-issuing MDT? Never uses WPC outlooks (WPC is scored only).
- **Rows:** backtest (v, day) grids of 127, Days 1-3, land cells where the overlay is finite.
- **Inputs per cell (all live-available):** overlay probability (s115_C, leave-one-month-out), first-guess probability
  (s71_D2b backtest), AIFS window total (in), severity (s71_D2b sev), max overlay and max first guess within 1 and
  3 cells, West of 104W flag, month (sin/cos), lead day not an input (one model set per lead day).
- **Targets:** PP v5 (nested) >= MRGL, >= SLGT, >= MDT; one binary model each. HIGH is not learned (3% of days):
  the chain's HIGH (>= .70) is kept on top, and HIGH is reported descriptively.
- **Model:** sklearn HistGradientBoostingClassifier, max_iter 100, max_depth 3, learning_rate 0.1, min_samples_leaf
  200, random_state = seed. Seeds 129 and 2 (separate fits; both must pass).
- **Seasons (as 127):** train = 2025-07-02..2026-05-31 (choose + cool); confirm = 2026-06-01..2026-09-30 (scored
  once). Cool check: leave-one-month-out over 2025-10..2026-05, each month predicted by a model trained on the
  train period without that month (confirm never used).
- **Categories:** highest level whose probability >= .5 for MRGL and SLGT; MDT threshold tau = .5, raised in steps
  of .05 (up to .95) until the share of training days with any learned MDT <= 2x WPC's share on the same training
  days (cap 2x: placeholder until a target MDT frequency is set). Fixed per lead day from training data only. HIGH from chain.
- **Pass per lead day (vs current shadow, PP v5 target, cell counts as 127):**
  1. confirm MDT+ CSI gain > 0 with the day-bootstrap 95% CI above 0 (1000 resamples, seeds 129 and 2);
  2. confirm SLGT+ CSI >= current - .005;
  3. cool (LOMO) MDT+ CSI >= current - .01 and SLGT+ CSI >= current - .005;
  4. confirm share of days with MDT <= 2x WPC's share on the same days;
  5. forecaster map review (about 12 maps: largest disagreements with the current shadow plus fixed cases
     20250731, 20260509, 20260427, 20260916) before any deploy.
- **Also reported (no criterion):** MRGL+ CSI, MDT+ bias / POD / FAR, HIGH, regional MDT+ CSI, feature importances.
- **Deploy** is a separate forecaster decision. The Day 3 remap from 128 is parked while this runs.

## 129 Result (run 2026-12-01; scripts/s129_model_b.py; output/s129_model_b.txt): FAIL at every lead day
- Criteria 1-4 vs the current shadow (PP v5), seeds 129 / 2:
  - Day 1: confirm MDT+ CSI .175 -> .050 / .136 (CI below 0 both seeds); SLGT+ .379 -> .311; cool MDT+ .056 -> .014.
  - Day 2: MDT+ .132 -> .151 / .039; SLGT+ .346 -> .246; cool MDT+ .090 -> .009; MDT days 38% / 26% vs cap 28%.
  - Day 3: MDT+ .082 -> .072 / .047; SLGT+ .299 -> .203; cool MDT+ .077 -> .000; MDT days 48% / 31% vs cap 14%.
  - MRGL+ was slightly better at Day 1 (.472 -> .499); everything else worse.
- **Why (diagnosis, not a criterion):** (a) a .5 probability threshold under-issues rare classes (SLGT+ bias drops
  well below 1); (b) the two seeds disagree widely (Day 1 MDT .050 vs .136): HistGradientBoosting's automatic early
  stopping (random 10% validation split, on above 10,000 rows) and binning subsample make fits seed-dependent;
  (c) the MDT cap was set on training days that are mostly cool season (WPC MDT on 8% / 3% / 1% of them), so it
  does not bound the warm season.
- **Decision:** the hand-built shadow chain stays. No deploy. Any retry is a new pre-registration (129b).

## 130 Live MDT gap (descriptive, 2026-12-01; scripts/s130_live_gap.py)
- Question: live Day 1 shadow MDT+ area is .34 of PP v5 (125 OOS) vs .97 in the warm backtest. Live bug or season?
- MDT+ area ratio (forecast MDT+ cells / PP v5 MDT+ cells), Days 1 / 2 / 3:
  - live Oct 14-Nov 24 2026: overlay before rules .67 / .84 / .22; shadow .34 / .40 / .10; WPC .52 / .33 / .08.
  - backtest same dates 2025: overlay .73 / .70 / .71; shadow .38 / .36 / .37; WPC .28 / .11 / .00.
  - backtest cool Oct-May: shadow .57 / .44 / .30. Backtest warm Jun-Sep 2026: shadow .97 / .52 / .23.
- Reading: at Days 1-2 the live shadow is sized like the backtest on the same dates; the gap vs the warm backtest
  is seasonal (cool-season MDTs are small and the rules roughly halve the overlay's MDT area in every season), not
  a live fault. Day 3 live is smaller than the same dates in 2025 (overlay .22 vs .71; 40 days, no missing-input
  notes in the run metadata); watch, not yet a finding. Live PP had MDT on 33% of days vs 17% on the same dates
  in 2025 (an active fall), and WPC sized MDT better this fall than in the backtest.

## 128 Deploy: Day 3 MDT change (forecaster-approved 2026-12-01)
- Live: scripts/impact_overlay.py gains per-day mdt_remap / D_n (rules mdt_t {"3": .35}, D_n_day {"3": 15} in
  models/impact_overlay.json); Days 1-2 unchanged. Parity on every backtest grid: the live path equals the scored
  127/128 variant exactly (max |diff| 0 at Days 1-3); vs the old live, Days 1-2 identical, Day 3 changes 258 of 386
  grids. The pre-rules display grid (fg_imp_pre) at Day 3 is the remapped calibration.
- Static bundle re-packed (only models/impact_overlay.json and MANIFEST.json changed vs the 2026-11-29 bundle).

## 131 Scoring policy: PP v5 is the reference; WPC is context, not a contest (forecaster, 2026-12-01)
- Forecaster: claiming "better than WPC" is not fair when the truth is impact-based and the model is trained on it.
- From now on, the headline comparison is category CSI (and bias, MDT-day frequency) against PP-IS v5 (125 scorecard,
  PP_VERSION default v5; rolling out of sample with `python -m scripts.s125_scorecard oos SITE_MAP_DIR` after the tag
  and IEM report refresh). WPC is scored the same way and reported for context, with the caveat that PP v5 is built
  from the same impact data the model trains on.
- The viewer's per-run Brier (UFVS coverage truth, WPC at nominal category probabilities) no longer says
  "% better / worse than WPC"; it shows both Brier scores labelled "coverage truth", with a note that it is not a
  head-to-head. README scoring section rewritten to v5 numbers with the same caveat.
- Earlier sections' WPC comparisons (114-123) stand as recorded, read with this caveat.

## 128 Addendum: PP-IS v5 on the interactive map (2026-12-01; display only)
- scripts/pp_live.py builds PP v5 nightly for the last 8 finished days (cloud): FFW cells and damage tags on the
  majority timing from one IEM fetch, UFVS LSRFLASH and rain-checked LSRREG (s115l_truth), IEM flood reports
  classified as 124.7; warning cells (FFW | LSRFLASH) are the strict set for the West rule. Provisional until the
  final UFVS posting, Stage IV for the day and 6 days have passed; then frozen.
- Check: on 2026-11-18..24 the live build equals PP v5 from the archived tags / reports exactly (0 cells, 0 tag or
  impact cells differ on all 7 days).
- The CONSIDERABLE weight map is frozen in models/pp_v5_con_weight.npz (identical to the archive computation), so the
  v5 definition no longer drifts if the tag archive is refreshed.

## 132 Sub-cell features in the impact-scale calibration (pre-registered 2026-12-01, before any feature is computed)
- **Question (forecaster):** the 0.5-deg model cannot see fine-scale terrain or the low end of FFG (slot canyons, steep
  small basins, burn scars), most of all in the West. Do per-cell statistics computed at fine resolution improve the
  impact-scale calibration (overlay candidate C, section 115), without rebuilding the grid?
- **Features (per 0.5-deg cell; no WPC input):**
  - F1 terrain (static, ETOPO1 ~2 km, data/raw/dem_etopo1): log(1 + elevation standard deviation, m) and the 90th
    percentile of slope (%) over land pixels in the cell.
  - F2 FFG low tail (daily, the init's 00Z 5-km FFG mosaic, data/raw/ffg): 3-h FFG 5th percentile (in) and the share of
    the cell's pixels with 3-h FFG < 1.0 in. Missing file -> the cell's long-run median of the same statistic.
  - F3 burn scars (only if the NIFC perimeter download is approved; otherwise F3 is not run): share of the cell inside
    wildfire perimeters from the three calendar years before the valid date.
- **Candidates:** C (current: logit p, urban, 30-day dryness, office factor, region x season one-hot) vs C+F1F2 vs
  C+F1F2F3. Each new feature enters as a main effect and as an interaction with logit p. Same leave-one-month-out
  folds, logistic (C = 1.0) + isotonic, Days 1-3, rows and impact truth I of section 115.
- **Primary metric:** out-of-fold Brier score of the calibrated probability vs impact truth I, Days 1-3 pooled and per
  day, overall and West (lon <= -104). Day bootstrap 95% CI, 1000 resamples, seeds 132 and 2.
- **Pass (each candidate vs C):**
  1. pooled Brier better, CI of the gain above 0 on both seeds; no lead day worse by more than 0.5%;
  2. West Brier better, CI above 0 on both seeds (the reason for the test);
  3. warm and cool seasons each not worse by more than 0.5%;
  4. after the full shadow chain, CSI vs PP v5: SLGT+ not worse by more than .005 and MDT+ not worse by more than .01
     at any lead day.
- **Selection:** if both pass, C+F1F2F3 only if it beats C+F1F2 on criterion 2 with CI above 0; else the simpler one.
- **Also reported:** coefficients, reliability by decile, and maps for 7/31/25, 9/16/26 and the 12/01/26 Southern
  California event (not used to choose).
- **Deploy** is a separate forecaster decision (refit on all months, live feature build, static bundle).

## 132 Result (run 2026-12-01; scripts/s132_subcell.py; output/s132_subcell.txt): C+F1F2 FAILS
- Check: refitting C reproduces the stored s115_C predictions exactly (max |diff| 0). FFG low tail from the init's own
  00Z file on 100% of rows; terrain filled on 0.2% of rows (coastal cells).
- Out-of-fold Brier vs impact truth I, gain over C: pooled +0.03% (CI -0.08..+0.14% / -0.09..+0.13%); Days 1-3
  +0.02 / +0.03 / +0.03%; West +0.10% (CI -0.15..+0.37% / -0.16..+0.36%); cool -0.11%.
- After the chain, CSI vs PP v5: Day 1 MDT+ .165 -> .152 (fails criterion 4); Day 3 SLGT+ +.010.
- Criteria: (1) FAIL, (2) FAIL, (3) pass, (4) FAIL. Not adopted. Coefficients are physical (more relief and lower 3-h
  FFG raise the impact chance) but the gain is within noise.
- Reading (not a criterion): at the calibration step the features can only rescale the first guess's probability; the
  first guess already carries rain / FFG ratios, and sub-cell vulnerability likely matters only jointly with where heavy
  rain falls (an input to the first guess itself, i.e. the June 2027 refit). F3 (burn scars) was not run.

## 133 Days 4-5 vs PP v5 (pre-registered 2026-12-02, before any number; descriptive, no pass/fail)
- **Question (forecaster):** how far can the Days 4-5 impact-scale categories be trusted (prompted by a Day 5 MDT for
  12/06/26)? Sections 125-128 scored Days 1-3 only.
- **Products, Days 4 and 5:** the impact-scale map (shadow) as live: candidate C calibration (s115_C, leave-one-month-
  out) -> impact-scale MDT remap (Days 4-5: none, t .40) -> scripts/impact_overlay.rules with no AIFS input and no
  severity override (the live chain has neither at Days 4-5); the coverage first guess (Days 4-5 base E2 as reproduced
  in section 71, early_detect_preds_s71d45_current.npz p_v12); WPC issued Days 4-5 (08Z). Check: the backtest chain
  calls the live rule code; it is recomputed on the 12/02/26 run's Days 4-5 and must equal the published grids.
- **Truth:** PP-IS v5 (backtest truth_v5; live days from scripts/pp_live).
- **Reported:** per day, CSI / POD / FAR / area bias at MRGL+, SLGT+, MDT+ vs PP v5 for each product (backtest
  2025-07-02..2026-09-30; warm and cool separately); share of days with MDT; difference vs WPC with day-bootstrap 95% CI
  (seeds 133, 2); every shadow MDT area at Days 4-5 (backtest and live since 10/14) with the PP v5 peak category
  within ~200 km (4 cells) and at the same cells; the same comparison for Days 1-3 shown alongside for reference.
- **Use:** guidance for reading Days 4-5 categories on the map; any rule change for Days 4-5 is a separate,
  pre-registered section.

## 133 Result (run 2026-12-02; scripts/s133_d45.py; output/s133_d45.txt). Descriptive.
- Parity: the backtest chain on the 12/02/26 run's published pre-rule Days 4-5 grids reproduces the published shadow
  categories exactly (0 cells, both days).
- CSI vs PP v5, backtest 2025-07-02..2026-09-30 (WPC for context; PP v5 shares the model's impact data):
  - Day 4: MRGL+ shadow .380 / first guess .344 / WPC .326; SLGT+ .208 / .212 / .118; MDT+ .028 / .022 / .005.
  - Day 5: MRGL+ .355 / .321 / .294; SLGT+ .150 / .168 / .049; MDT+ .002 / .006 / .000.
  - SLGT+ CSI minus WPC: shadow +.089 (Day 4), +.101 (Day 5), CIs above 0 on both seeds. Shadow SLGT+ area bias .61 /
    .50 (draws less SLGT than PP v5), WPC .36 / .16.
- MDT at Days 4-5 is rare and imprecise: shadow MDT on 12 of 345 Day 4 days (3%) and 3 of 320 Day 5 days (1%, all in
  December); WPC 1% / 0%. PP v5 within ~200 km of a Day 4 shadow MDT: HIGH 1, MDT 7, SLGT 4 (never below SLGT); on the
  MDT cells themselves PP v5 reached MDT on 6 of 12. Day 5: MDT 1, SLGT 2.
- Reading: a Days 4-5 shadow MDT has marked a real significant event (SLGT or worse nearby every time, MDT+ two
  times in three at Day 4), but its placement is loose. Read it as "a significant event is likely in this region",
  not as a placed 40% area. Days 4-5 MRGL / SLGT are the useful categories at these leads.

## 134 CSU-MLP alongside, vs PP v5 (pre-registered 2026-12-02, before any number; descriptive, context only)
- **Data:** CSU-MLP GEFS v2022 excessive rainfall probabilities from WPC's public FTP (scripts/csu_mlp.py): the FFG / ARI
  version ("ari") and the UFVS-trained version ("ufvs"), 00Z runs, Days 1-5, bilinear to the 0.5-deg grid. Never a
  model input.
- **Scored exactly as 133** (same rows: backtest 2025-07-02..2026-09-30 where every product exists, PP v5 truth;
  categories at 5 / 15 / 40 / 70%): CSI / bias at MRGL+, SLGT+, MDT+, days with MDT, per lead day, warm / cool; CSU
  minus WPC and impact-scale map minus CSU with day-bootstrap 95% CI (seeds 134, 2). Live days since 10/14 reported
  separately (pp_live truth).
- **Caveat stated with every number:** PP v5 is an impact truth built from the data our model trains on; CSU's
  versions target FFG / ARI exceedance or UFVS, WPC issues for impacts. Context, not a contest (section 131).

## 135 Days 4-5 MDT confidence rule (pre-registered 2026-12-02, before the map review; forecaster decision after review)
- **Forecaster:** MDT must stay possible at Days 4-5 (issued rarely), but only with high confidence. Section 133: a
  Days 4-5 shadow MDT marks a real event nearby but placement is loose; among the 11 backtest Day 4 MDTs, PP v5 reached
  MDT on the MDT cells in 4 of 6 cases where the previous run's Day 5 also had MDT there, and in 1 of 5 where it did not
  (descriptive, seen before this pre-registration; 16 cases is too few for a statistical test).
- **Rule (display only, impact-scale map):**
  - Day 4: a MDT+ cell is kept only if the previous run's Day 5 (same valid date) had MDT+ within 1 cell; HIGH at Day 4
    is capped at MDT. Other MDT+ cells become SLGT (value .399).
  - Day 5: MDT+ cells become SLGT (value .399): there is no Day 6 run to confirm them.
  - Every demoted cell is marked "higher-end potential" (hatched outline on the map), so the signal stays visible.
  - No previous run available -> treated as not confirmed.
- **Review:** all 16 backtest Days 4-5 MDT cases (2025-07..2026-09) as maps - current, proposed with hatching, WPC,
  PP v5 with evidence markers - plus the live cases since 10/14; counts of MDT kept / demoted against PP v5 on the
  cells and within ~200 km. No pass/fail; the forecaster decides from the review.
- **Separate, not part of this rule:** the Days 4-5 cool-season calibration reaches 1.00 (overconfident); a cap is its
  own pre-registered section.

## 135 Review result (2026-12-02; scripts/s135_d45_mdt.py; output/s135_d45_mdt.txt, output/s135/s135_d45_mdt_review.pdf)
- **Correction to the motivation above:** "previous run's Day 5 also had MDT" was counted from values printed to two
  decimals; four of those six were .399 (the small-area rule's cap), not MDT. Correctly, the previous run had MDT within
  1 cell in 2 of 11 Day 4 cases.
- **The pre-registered rule keeps 2 cases** (PP v5 on the kept cells: MDT 1, SLGT 1) **and demotes 15** (on the
  demoted cells: MDT+ 7, SLGT 8). Within ~200 km no case verified below SLGT. Live: both cases (12/01 Day 4, 12/06
  Day 5) would be demoted.
- Reading: the rule would remove 7 of the 8 Days 4-5 MDTs that verified MDT+ on their cells. Not recommended; any
  replacement chosen from these 16 cases would be fitted to them. Forecaster decision pending.

## 134 Result (run 2026-12-02; scripts/s134_csu.py; output/s134_csu.txt). Descriptive, context only.
- Common rows: Days 1-3 2025-07..2026-09 (349-365 days); Days 4-5 2026-02..2026-09 (177-195 days; CSU Days 4-5 start
  then on the FTP).
- SLGT+ CSI vs PP v5, Day 1 / 2 / 3: impact-scale map .332 / .298 / .252; WPC .300 / .232 / .169; CSU ari .169 / .134 /
  .088; CSU ufvs .160 / .125 / .090. Day 4 / 5: map .233 / .165, WPC .131 / .048, CSU ari .050 / .012.
- MDT+ CSI Day 1: map .163, WPC .095, CSU ari .028 (cool season: CSU ari .077, WPC .045, map .059).
- CSU draws much less SLGT+ area than PP v5 (Day 1 bias .65 ari / .63 ufvs, Day 4 .14 / .24) and almost no MDT.
- Caveat (the main reading): PP v5 is an impact truth built from the data our model trains on; CSU's versions target
  FFG/ARI exceedance or UFVS, so this measures how close each product sits to an impact-based ERO, not CSU's own skill.
  CSU's cool-season Day 1 MDT is the one place it leads.
- **Decision (forecaster, 2026-12-02): keep Days 4-5 MDT as is.** No rule change. The map adds a note when a Days 4-5
  MDT is showing (legend and status: significant event likely in the region, placement loose). A prospective log
  starts: output/live/d45_mdt_log.csv (cloud state; scripts/pp_live.log_d45) records every Days 4-5 MDT with PP v5 on
  its cells and within ~200 km. Revisit with ~15-20 new cases not used in this review (likely next warm season).

## 136 Where the high-end signal is lost (pre-registered 2026-12-02, before any number; descriptive)
- **Forecaster:** the ML beats WPC at SLGT / MDT but WPC is ahead on high-end MDT and HIGH (12/01/26 Southern
  California: WPC HIGH at Day 3 from synoptic confidence, no hi-res guidance; ours had no HIGH until Day 1).
- **Cases:** valid days 2025-07-02..2026-09-30 with a WPC HIGH (08Z, any lead 1-3) or a PP v5 HIGH; live days since
  10/14 likewise (published grids; PP v5 from pp_live).
- **Event area:** PP v5 MDT+ cells, plus WPC HIGH cells, dilated by 2 cells.
- **Traced per case and lead (Days 1-5), max over the event area:** first guess (as issued), Model B severity, impact
  calibration before rules, impact-scale final; live days also the first guess before the low-CAPE rule. WPC category
  and PP v5 category alongside.
- **Classified per case and lead (Days 1-3):** (a) never there (first guess < .55); (b) there but capped / removed
  (first guess or calibration >= .55 but final < .70); (c) HIGH-level kept (final >= .70). Counts by class and lead,
  and the same classes on non-HIGH days with first guess >= .70 (false-alarm side).
- **Use:** decide whether the next step is the Days 2-3 HIGH decision (b dominates) or inputs / an extreme-anomaly
  signal (a dominates). No change is made here.

## 136 Result (run 2026-12-02; scripts/s136_highend_trace.py; output/s136_highend_trace.txt). Descriptive.
- 15 backtest cases (WPC HIGH at any of Days 1-3, or PP v5 HIGH). Class counts, Day 3 / 2 / 1: never there 7 / 5 / 1;
  there but not HIGH in the final map 4 / 5 / 7; HIGH kept 3 / 5 / 7.
- Where "there but removed" happens: mostly the impact calibration. The first guess sits at its HIGH-level values (.75
  Day 3, .77 Day 2, .85 Day 1) but the impact calibration maps them to .55-.67 (e.g. 11/15/25 Day 1 .85 -> .55;
  12/24/25 Day 2 .77 -> .55), because top first-guess cells verify at that impact frequency on average.
- The first guess reaching .70 is not specific to HIGH days: on non-case days it reached .70 at Day 2 on 34 days and at
  Day 3 on 62 days (PP v5 nearby: never HIGH; MDT 8 / 21, SLGT 15 / 32). Among all days with a Day 3 first guess >= .70,
  7 of 69 were HIGH cases (~10%).
- Live 12/01/26 (Southern California): the first guess before the low-CAPE rule was 1.00 / 1.00 / .75 / .77 / .85 at
  Days 5 / 4 / 3 / 2 / 1, capped to .69 through Day 2; the impact-scale map was .39 / .56 / .64 / .54 / .75. The signal
  was present and persistent from Day 5; caps and calibration held it below HIGH until Day 1.
- Reading: the high-end signal is usually present (b + c = 8 of 15 at Day 3, 10 at Day 2), but "high first guess" does
  not separate HIGH days from big-MDT days. A separator is needed before any Days 2-3 HIGH route: candidates are an
  extremeness measure (forecast rainfall percentile against the GEFS reforecast's own climate) and run-to-run
  persistence. To be tested as a pre-registered discrimination check on these cases vs the ~96 non-HIGH days.

## 137 Separating HIGH from big-MDT days (pre-registered 2026-12-02, before any feature is computed)
- **Question (forecaster):** the raw model often has HIGH-level values (136), but passing them through would issue
  far too many HIGHs. What separates a HIGH day from a big-MDT day at Days 2-3, without hi-res guidance?
- **Truth: PP v5 throughout.** 2025-07..2026-09: the locked v5 (truth_v5). 2021-09..2025-06: "v5-ext", the same
  definition with IEM flash-flood LSRs in place of the UFVS LSRFLASH layer (UFVS layers start 2025-07). Check before
  use: on 2025-07..2026-09, v5-ext vs v5 cell agreement and HIGH / MDT+ day agreement are reported; v5-ext is used
  only if its MDT+ and HIGH days agree with v5 on >= 90% of days.
- **Population:** days with PP MDT+ (an event area = PP MDT+ cells dilated 2). Positive = PP HIGH in the area;
  negative = MDT only. Features at Days 2 and 3 (00Z runs), max over the event area. WPC HIGH reported alongside.
- **Candidate signals (decided now):**
  - E1 extremeness: percentile of the GEFS ensemble-mean 24-h QPF against the model's own climate (GEFS reforecast
    2002-2019, same cell, same lead, +/- 15 days of year; reforecast quantile-mapped to the operational GEFS as for
    Model B);
  - E2 agreement: share of GEFS members above that cell's model-climate 99th percentile (contingent on per-member
    operational QPF being available for 2021-2024; otherwise E2 uses the member maximum and is labelled so);
  - E3 persistence: the previous run (one day longer lead) had the same E1 >= 95th percentile within 1 cell;
  - E4 antecedent wetness: 30-day Stage IV ratio to normal (dryness input already in the system).
- **Development (2021-09..2025-06):** discrimination of HIGH vs MDT-only per signal (AUC with bootstrap CI) and a
  logistic combination of E1-E4 (no other features); a threshold set to keep 60% of development HIGH days.
- **Test, once (2025-07..2026-09, locked v5):** pass if, at that threshold, (1) >= 50% of HIGH days are flagged and
  (2) >= 70% of MDT-only days are not flagged, both at Day 2 and at Day 3; also reported: the 96 non-case days with a
  first guess >= .70 (136) - share flagged.
- **If it passes:** a Days 2-3 "HIGH possible" outline (display), then a separate decision on categories. If not: the
  record says so; REFS / a CAM hindcast is the next input to try.
- **137 step 1 (v5-ext check, 2026-12-02; scripts/s137_v5ext.py):** on the 453 overlap days v5-ext agrees with v5 on
  MDT+ days 99.6% and HIGH days 100% (criterion 90%); cell confusion is almost all on the diagonal (v5-ext slightly
  smaller: no UFVS-only flash reports). USABLE. v5-ext by year (MDT+ / HIGH days): 2021 Sep-Dec 14 / 1, 2022 55 / 3,
  2023 64 / 6, 2024 85 / 15, 2025 88 / 12, 2026 Jan-Sep 90 / 10. The rise in MDT+ days by year likely reflects
  warning and report practice as well as weather.

## 137 Result (run 2026-12-02; scripts/s137_highsep.py; output/s137_highsep.txt): FAIL at Days 2 and 3
- Population: 260 development days with PP MDT+ (33 HIGH), 138 test days (14 HIGH).
- Development AUC, HIGH vs MDT-only (Day 2 / Day 3): E1 extremeness of the ensemble-mean QPF .81 / .82; E2 member-max
  .78 / .77; E3 persistence .57 / .58; E4 wetness .59 / .58. Logistic combination .78 / .80 (E1 dominant).
- Test, at the threshold keeping 60% of development HIGH days: HIGH days flagged 3 / 14 (Day 2) and 5 / 14 (Day 3)
  (criterion 50%: FAIL); MDT-only days not flagged 84% / 81% (criterion 70%: pass). Test AUC .65 / .63.
- Reading (not a criterion): extremeness against the model's own climate does carry signal in development, but as
  pre-registered it saturates: the area maximum of the percentile is near 1.00 on most big-MDT days too (MDT-only
  median .99), so it ranks mostly on tiny differences, and the test year's HIGH days (with more MDT days per year
  than 2021-24) are not separated. A better-formed measure (how far beyond the model climate's top, and over how large
  an area) is the obvious next candidate; it would be a new pre-registration, and the 2025-26 test year has now been
  looked at once, so a second test there is weaker evidence.

## 137b Better-formed extremeness (pre-registered 2026-12-02, before any number; second look at 2025-26)
- **Why:** 137's area-maximum percentile saturates near 1.00 on most big-MDT days.
- **Measures (Days 2 and 3, 00Z runs; 5-member GEFS from sev5_inputs; model climate s137_mclim, same windows):**
  - X1 excess: max over the area of the ensemble-mean 24-h QPF divided by the cell's model-climate 99.8th percentile;
  - X2 extent: number of cells where the ensemble-mean 24-h QPF exceeds the cell's model-climate 99th percentile;
  - X3 member excess: max over the area of the member-max (fraction of the 100-yr amount) divided by its 99.8th
    percentile.
  - Area from the forecast: cells with ensemble-mean percentile >= .90 that lie within 4 cells of the day's PP MDT+
    area (the truth only assigns the forecast signal to an event; 137 used the truth area itself).
- **Model:** logistic regression on log X1, log(1 + X2), log X3, fit on development (2021-09..2025-06, v5-ext); the
  threshold keeps 60% of development HIGH days.
- **Second look at 2025-07..2026-09 (locked v5), clearly labelled as such:** same criteria as 137 (>= 50% of HIGH days
  flagged and >= 70% of MDT-only days not flagged, Days 2 and 3).
- **Prospective lock either way:** coefficients and threshold frozen (models/research/s137b.json, research only);
  the clean test is valid days 2027-06-01..2027-09-30 with the same criteria. No display or category change before
  that test.

## 137b Result (run 2026-12-02; output/s137b_highsep.txt). Second look: FAIL at Days 2 and 3.
- Development (260 days, 33 HIGH): AUC Day 2 / 3 - X1 excess .82 / .83, X2 extent .86 / .85, X3 member excess .81 /
  .80; combination .86 / .86. Medians HIGH vs MDT-only: excess 2.0x vs 0.9x the model climate's 99.8th percentile;
  extent 60 vs 5 cells above the 99th (Day 2). The saturation of 137 is gone.
- Second look at 2025-07..2026-09: HIGH days flagged 3 / 14 (Day 2) and 4 / 14 (Day 3) (criterion 50%: FAIL);
  MDT-only not flagged 90% / 93% (pass).
- Which HIGH days are caught: the large synoptic or tropical events (11/15/25 excess 4.1x, extent 162 cells;
  9/29/26 6.7x, 218; 8/10/26, 6/18/26, 9/02/26 at one lead). Missed: the June-July 2025-26 convective HIGHs (7/3,
  7/4, 7/14/25; 6/23, 6/25, 6/27, 7/15, 7/16/26), where the GEFS 24-h QPF was not extreme for the place (excess
  0.6-1.3x, extent 0-16 cells).
- Reading: extremeness against the model climate identifies synoptic-scale HIGHs (atmospheric rivers, tropical,
  large stalled systems), the kind forecast with confidence days out from global guidance. Warm-season convective HIGHs
  are not visible in GEFS 24-h QPF at all; those need convection-allowing guidance (REFS), as the forecaster expected.
- Frozen for the prospective test (data/processed/research/s137b.json; moved from models/research so the static
  bundle stays unchanged). Prospective test as pre-registered: valid 2027-06-01..2027-09-30.
- **137b addendum (2026-12-02): regime of the 14 test HIGH days, from WPC's own Day 1 discussions**
  (data/raw/erd, read per day; the first labels above were inferred from the measure itself and are replaced by this):
  caught at one or more leads: 11/15/25 atmospheric river with an upper low (S California); 6/18/26 remnants of
  post-tropical cyclone Arthur (central Gulf Coast); 9/02/26 tropical cyclone Edouard; 9/29/26 remnants of Hurricane
  Polo (Southwest into the High Plains); 8/10/26 Gulf moisture surge with training on the Texas coast. Missed: 7/4/25
  remnants of TC Barry with training storms (Hill Country; mesoscale rainfall from a tropical-remnant environment);
  7/3/25 slow-moving storms in a +3 SD PW plume; 7/14/25 record PW with intense rates (Mid-Atlantic); 6/23, 6/25,
  6/27/26 and 8/12/26 MCS / training along quasi-stationary fronts; 7/15 and 7/16/26 (south-central Texas; setup not
  stated in the extracted lines). Atmospheric-river / tropical-remnant events caught 4 of 5; MCS / training events
  1 of about 7.

## 137c Cool-season prospective test of the frozen 137b signal (pre-registered 2026-12-02, before any of its data exists)
- **Frozen:** data/processed/research/s137b.json (coefficients, standardization, thresholds per Day 2 / 3); model
  climate data/processed/s137_mclim.npz. Inputs per run kept nightly (output/live/<run>/s137_inputs.npz, from
  2026-12-02). Nothing about the signal is changed after today.
- **Test period:** valid 2026-12-03..2027-05-31. Population: days with PP v5 MDT+ (pp_live, final). Positive = PP v5
  HIGH; area as 137b (forecast-defined, within 4 cells of the PP MDT+ area).
- **Pass (both Day 2 and Day 3):** >= 50% of HIGH days flagged and >= 70% of MDT-only days not flagged; if fewer than
  4 HIGH days occur, the result is reported case by case with no pass/fail. Each case's regime is classified from
  WPC's Day 1 discussion before its score is looked at.
- **If it passes:** a Days 2-3 "HIGH possible" outline (display only) for flagged areas, with a forecaster review
  before it goes live. The summer 2027 test (137b) still runs as registered.

## 138 Historical high-end truth 2007-2019 and a refit / test of the 137b signal (pre-registered 2026-12-02, before any build)
- **Why (forecaster):** years of data exist; waiting for prospective seasons is needed only for inputs that are new
  (AI ensembles, REFS). v5 needs FFW damage tags (about 2021 on), so a historical truth has to substitute them.
- **v5-hist definition (fixed now; same pp_v5 rules and code):**
  - impacts: FFW polygons on the majority-of-duration timing (data/raw/ffw_iem_hist, 2007-2019) | IEM rain-driven
    flood reports (flash floods; FLOOD reports with Stage IV >= 1 in within 25 km), pulled for 2007-2021 with the
    section 124.7 classifier; strict (warning) cells = FFW | IEM flash-flood reports;
  - severity evidence (in place of CONSIDERABLE / S2): IEM serious reports (S2 classifier) | NCEI Storm Events flash
    floods with >= 1 direct death or injury, or property damage >= $1M, within 40 km;
  - CATASTROPHIC substitute: Storm Events flash floods with >= 1 direct death or property damage >= $10M, within 40 km;
  - CONSIDERABLE weight map: not applied (no tags before ~2021); every severity cell counts fully.
- **Agreement check (before any use):** build v5-hist also for 2021-09..2024-12 and compare with v5-ext (the checked
  extension of v5): usable if MDT+ day agreement >= 85% and, for HIGH days, both recall and precision of v5-hist
  against v5-ext >= 60%. Reported either way.
- **If usable:** the 137b features (X1 excess, X2 extent, X3 member excess; model climate s137_mclim; forecast-defined
  area) on 2007-2019 with GEFS from the quantile-mapped reforecast (sev5q_inputs, consistent with the climate);
  logistic refit on 2007-2019 only; threshold keeps 60% of 2007-2019 HIGH days. Test on 2021-09..2026-09 (v5-ext to
  2025-06, v5 after), same criteria as 137 (Days 2 and 3: >= 50% of HIGH days flagged, >= 70% of MDT-only not
  flagged). Labelled honestly: the features were designed in 137b, whose development period overlaps this test; the
  test is of the refit, not of a new idea. Results by regime class (WPC discussions) where available (2025-06 on).

## 139 Report-data repair: the IEM flood-report archive was truncated (found 2026-12-02; written before any repaired number)
- **Finding:** data/raw/iem_lsr/<YYYYMM>.json (section 124.7) was pulled one month per request; the IEM service
  silently truncates long requests. On busy days the archive misses a third to half of the reports: 2025-07-14 212 of
  322, 2025-07-31 288 of 456, 2024-08-09 364 of 486, 2026-06-23 73 of 144; a quiet month (2022-09-05) was complete.
  One request per ERO day is complete (a 24-h request equals four 6-h requests within boundary double counts, on days
  with up to ~1,600 reports of all types). The live overlay (scripts/pp_live.py) already fetched per day.
- **Effect:** PP v5 in the backtest under-counted report evidence (rain-driven report cells and S2 serious reports)
  on the busiest days, i.e. most on high-end days. The v5 definition is unchanged; its input data were incomplete.
- **Repair:** re-pull per ERO day (scripts/s124_lsr.py pull_daily -> data/raw/iem_lsr_daily, 2007-2026); keep the old
  build as data/processed/iem_lsr_cells_monthlypull.npz / iem_lsr_reports_monthlypull.parquet; rebuild
  iem_lsr_cells.npz and iem_lsr_reports.parquet from the daily pull (same classifier).
- **Re-run and report old -> new (no new decisions from the re-runs without the forecaster):** report counts by year;
  PP v5 backtest MDT+ / HIGH days and cells; v5-ext and its check (137 step 1); 125 (v5 scorecard), 127 (v5 re-run of
  the MDT selection), 133 (Days 4-5), 134 (CSU), 136 (high-end trace), 137 / 137b (development and second look). The
  deployed Day 3 MDT change (128) stays unless the forecaster decides otherwise.

## 139 Result (run 2026-12-02 11:37-11:41Z; output/s139_repair.txt, output/s139_rerun.log; old outputs *_pre139.txt)
- **Reports:** rain-driven IEM reports 2021-09..2026 rose from 29,195 (monthly pull) to 46,759 (per-day pull); by
  year 2022 4,570 -> 6,638, 2024 5,516 -> 8,908, 2025 6,095 -> 10,463, 2026 6,789 -> 10,641. Serious (S2) rain-driven
  reports 2,429 -> 3,676.
- **PP v5 backtest (453 days):** MDT+ days 138 -> 151, HIGH days 14 -> 16 (2 gained, 0 lost); cells MRGL / SLGT / MDT /
  HIGH 93,064 / 30,383 / 3,557 / 297 -> 94,048 / 31,084 / 4,163 / 314. 162 days changed, most on busy summer days
  (8/13/26 153 cells, 7/15/26 119, 1/4/26 103). v5-ext vs v5 check: 100% / 100%.
- **Re-runs, old -> new:**
  - 125 Day 1 CSI: shadow SLGT+ .334 -> .337, MDT+ .165 -> .166; WPC SLGT+ .301 -> .305, MDT+ .095 -> .100 (shadow lead
    over WPC unchanged within CI).
  - 127 (v5 MDT selection, same rules): Day 1 still FAIL (keep .40). **Day 2 now PASSES** with (t .35, D_n 15): confirm
    MDT+ .129 -> .156 (+.027, CI +.010..+.047 / +.010..+.048). **Day 3 now selects (t .30, D_n 20)** (confirm .078 ->
    .134, CI +.031..+.083), not the deployed (.35, 15) (confirm .124; cool .133 vs .145). Forecaster decision: deploy
    Day 2 (.35, 15)? Day 3 stay at (.35, 15) or move to (.30, 20)?
  - 133 Days 4-5: PP v5 within ~200 km of a Day 4 shadow MDT: HIGH 3, MDT 7, SLGT 2 (was HIGH 1, MDT 7, SLGT 4); Day 5:
    MDT 2, SLGT 1.
  - 136: HIGH kept at Day 3 / 2 / 1: 4 / 6 / 8 (was 3 / 5 / 7); class pattern unchanged.
  - 137 / 137b on repaired data: still FAIL (137: HIGH flagged 7/16 and 6/16).

## 138 Result (run 2026-12-02; output/s138_v5hist.txt, output/s138_highsep_hist.txt): v5-hist USABLE; refit PASSES
- **v5-hist 2007-2019:** 4,748 days; MDT+ days 1,032, HIGH days 175 (2008-2019: 5-22 HIGH days per year).
- **Agreement with v5-ext, 2021-09..2024-12 (1,218 days):** MDT+ day agreement 94.3% (criterion 85%); HIGH days
  v5-hist 34, v5-ext 30, both 24: recall 80%, precision 71% (criterion 60% each). USABLE.
- **Refit on 2008-2019 (984 big-event days, 172 HIGH):** development AUC Day 2 / 3: X1 excess .71 / .71, X2 extent .76
  / .74, X3 member excess .69 / .69; combination .75 / .75 (extent dominant; X1 / X3 signs unstable between days
  because they are strongly correlated).
- **Test 2021-09..2026-09 (461 big-event days, 56 HIGH): PASS at Days 2 and 3.** Day 2: HIGH flagged 33 / 56 (59%),
  MDT-only not flagged 83%, AUC .79. Day 3: 33 / 56 (59%), 81%, AUC .77.
- **Practical precision (descriptive):** about 75 MDT-only days are also flagged at each lead over the 5 test years, so
  roughly 1 flagged day in 3 is a PP HIGH day; as a "HIGH possible" signal on days that already have a big event.
- **Flagged:** mostly multi-day synoptic and tropical events (e.g. 8/20/23, excess 24x; 8/5-8/9/24; 9/26-27/24 - storm
  names Hilary / Debby / Helene from general knowledge, not checked against discussions, which start 2025-06; 1/9/24, 2/15/25, 4/4-5/25, 11/15/25, 9/29/26). Missed: mostly warm-season MCS / training days
  (6/18/24, 7/3, 7/4, 7/14/25, 6/23, 6/27, 7/15, 7/16/26) - consistent with 137b.
- **Caveat:** the features were designed in 137b, whose development overlapped this test period; this tests the refit
  on independent 2008-2019 development data, not a new idea. The prospective tests (137b summer, 137c cool season) stay.
- **Next (forecaster decision):** a display-only Days 2-3 "HIGH possible" outline from this refit, reviewed on maps
  of the flagged and missed test days before going live.

## 140 Live-form "HIGH possible" outline, Days 2-3 (pre-registered 2026-12-02, before any number; forecaster OK to build, display-only)
- **Why a new check:** 138 scored the signal over the *observed* PP MDT+ area. Live there is no observed area, so the
  outline must find its own area from the GEFS alone. This checks that live form before it goes on the site.
- **Frozen model:** the 138 refit (development 2008-2019 v5-hist, logistic on log X1, log1p X2, log X3, standardised;
  threshold = 40th percentile of development HIGH-day scores), refit deterministically by the same code and saved to
  models/high_possible.json. No change to features, coefficients or threshold after this point.
- **Live area (no truth used):** candidate cells A = land cells whose 5-member GEFS ensemble-mean 24-h QPF is at or above
  the model-climate 90th percentile (same lead, time of year). Regions = connected components of A dilated 4 cells; each
  region is scored with X1-X3 over A inside it (as 138). A region is flagged if its score >= the threshold.
  **Outline** = cells of a flagged region above the model-climate 99th percentile (the extent cells), dilated 1 cell;
  if none, the region's A cells.
- **Test:** every day 2021-09-01..2026-09-30 with GEFS inputs, Days 2 and 3; truth v5-ext to 2025-06, v5 after (as 138).
- **Criteria (each lead):** (1) PP HIGH days caught (a flagged outline within 2 cells of a PP HIGH cell) >= 45%;
  (2) flagged days with PP MDT+ within 2 cells of the outline >= 60%; (3) flagged days <= 3x the PP HIGH days in the
  test period. Pass at a lead -> it goes on the site for that lead, labelled display-only, with the measured hit rate.
  Fail -> not shown; reported as is. Descriptive: flagged days that are PP HIGH (precision), and the 12/01/26 case.

## 140 Result (run 2026-12-02; scripts/s140_highposs.py; output/s140_highposs.txt): FAIL at Days 2 and 3 - not shown
- Frozen fit reproduces 138 exactly (coefficients Day 2 -0.34 / +1.05 / +0.31, Day 3 +0.47 / +0.95 / -0.47).
- **Day 2:** PP HIGH days caught 38/56 (68%, pass); flagged days with PP MDT+ near 195/598 (33%, criterion 60%: FAIL);
  598 flagged days vs limit 168 (FAIL). Only 6% of flagged days are PP HIGH; ~118 flagged days per year.
- **Day 3:** caught 36/56 (64%); MDT+ near 188/630 (30%); 630 flagged days (FAIL); 6% PP HIGH; ~124 per year.
- **Reading:** the signal separates HIGH from MDT on days that already have a big event (138), but on its own it
  fires on about a third of all days, most of them SLGT or less. Without a known big-event area it is not usable.
  Missed HIGH days are again mostly warm-season MCS days. Per the pre-registration the outline is not shown.
- A version gated on our own first guess (MDT at that lead) would be a new pre-registration; not run.

## 140b "HIGH possible" gated on our own first-guess MDT (pre-registered 2026-12-02, before any number; forecaster OK)
- **Idea:** 138 passed when the area was a known big event; 140 failed with a GEFS-only area. Live, the closest
  known-event area is our own impact-scale first guess. Score only where it already shows MDT at that lead.
- **Frozen model:** the 140 / 138 fit (data/processed/research/high_possible.json), unchanged. The first guess is the
  live chain with the 2026-12-02 deployed MDT settings (Day 2 t .35 / min 15, Day 3 t .30 / min 20).
- **Area:** event = first-guess cells >= .40 at that lead; region = event dilated 4 cells; features X1-X3 over cells
  in the region at or above the model-climate 90th percentile (as 138 feats_b). Flag if score >= the frozen threshold.
  Outline = flagged region's cells above the model-climate 99th percentile, dilated 1 cell (else the event cells).
- **Test:** the backtest days with first-guess grids, 2025-07-02..2026-09-30 (the coefficients come from 2008-2019,
  so this is out of sample for the fit; small sample, ~16 PP v5 HIGH days, so wide uncertainty is reported).
- **Criteria (each lead):** (1) PP HIGH days caught (outline within 2 cells of a PP HIGH cell), counted over ALL PP
  HIGH days in the window: >= 40%; (2) flagged days with PP MDT+ near the outline >= 60%; (3) flagged days <= 3x the
  PP HIGH days. Pass -> display-only outline for that lead on the site, with its measured hit rate. Fail -> not shown.
- Descriptive: share of flags that are PP HIGH; caught / missed HIGH days; cases 12/01/26 (live inputs) if available.

## 140b Result (run 2026-12-02; scripts/s140_highposs.py test_b; output/s140b_highposs.txt): FAIL at Days 2 and 3 - not shown
- **Day 2:** PP HIGH days caught 6/16 (38%; criterion 40%: FAIL by one day); flagged days with PP MDT+ near 25/32 (78%,
  pass); 32 flagged days vs limit 48 (pass). 6 of 32 flags (19%) are PP HIGH. Caught 11/15/25, 12/24/25, 6/18, 6/25,
  7/28, 9/29/26. Missed: 4 days with no first-guess MDT (7/3, 7/4/25, 6/23, 6/27/26), 6 with a low score (summer MCS).
- **Day 3:** caught 4/16 (25%, FAIL); MDT+ near 22/29 (76%); 29 flags; 4 of 29 (14%) PP HIGH.
- **Reading:** gating on our own MDT fixes the false-alarm problem of 140 (flags drop from ~120/yr to ~25/yr, three
  quarters of them on real MDT+ days), but too few HIGH days get caught: half the misses never had a first-guess MDT,
  the rest are warm-season MCS days the GEFS signal does not see. Day 2 misses by one day out of 16 (tiny sample).
  Per the pre-registration it is not shown. Forecaster decision whether to log it prospectively (hidden).

## 141 Days 2-3 HIGH when two independent signals agree (pre-registered 2026-12-02, before any number; forecaster OK)
- **Forecaster (2026-12-02):** HIGH should be possible at Days 2-3 (especially Day 2) when confidence is high.
  Today Days 2-3 are capped below HIGH (Model B Day 3 HIGH off since 2026-10-22). 136: our own value reaches HIGH
  level on real HIGH days but also on many non-HIGH days; 140b: the GEFS extremeness signal is clean but misses a lot.
- **Rule (per lead, Days 2 and 3):**
  - pre-cap value = max(coverage first guess, calibrated impact-scale value after the deployed MDT remap) (as 136);
  - candidate cells = pre-cap >= .70 on land; event = those cells;
  - GEFS signal = the frozen 138/140 fit (data/processed/research/high_possible.json) scored over the event
    region exactly as 140b (event dilated 4 cells, cells >= model-climate 90th pct; flag if score >= threshold);
  - HIGH issued = candidate cells inside a flagged region, groups of >= 3 cells (as PP HIGH); the live map value
    becomes max(final, .70) there. Nothing else in the chain changes.
- **Test:** backtest days with first-guess grids 2025-07-02..2026-09-30 vs PP v5 (16 HIGH days; small sample; the
  GEFS fit is from 2008-2019). Case: 12/01/26 at Days 2-3 if live inputs allow (descriptive).
- **Criteria (each lead):** (1) issuance days with PP HIGH within 2 cells of the HIGH area >= 50%; (2) issuance days
  with PP MDT+ within 2 cells >= 90%; (3) PP HIGH days caught: Day 2 >= 30%, Day 3 >= 20%.
- Pass at a lead -> map review of every issuance and miss with the forecaster, then deploy for that lead (display in
  the impact-scale first guess). Fail -> reported as is; no retuning on this sample.

## 141 Result (run 2026-12-02; scripts/s141_d23_high.py; output/s141_d23_high.txt): FAIL at Days 2 and 3
- **Day 2:** pre-cap >= .70 on 52 days; HIGH issued on 12. (1) PP HIGH near 4/12 (33%; criterion 50%); (2) PP MDT+
  near 10/12 (83%; 90%); (3) PP HIGH days caught 4/16 (25%; 30%). Caught 11/15/25, 12/24/25, 6/18, 7/28/26.
- **Day 3:** pre-cap >= .70 on 70 days; issued on 15. (1) 3/15 (20%); (2) 11/15 (73%); (3) 3/16 (19%).
- **Misses:** at Day 2, 7 of the 12 missed HIGH days never reached .70 before the cap (mostly warm-season MCS days:
  7/3, 7/4/25, 6/23, 6/27, 8/10, 8/12, 9/2/26); 4 were not flagged by the GEFS signal; 1 was flagged elsewhere.
- **Context (descriptive, same scoring):** WPC issued HIGH at Day 2 on 1 day in this window (12/24/25, verified) and
  at Day 3 on none; at Day 1 on 4 days, all PP HIGH. The rule would issue Day 2 HIGH ~12x as often as WPC, with
  1 in 3 verifying as HIGH (5 in 6 as MDT+).
- Not deployed. 12/01/26 not scored here (its GEFS inputs are only in the cloud state).

## 141 Case 12/01/26 (descriptive, after the result; GEFS inputs from the 12/01 08:41Z cloud state)
- Day 2 (run 11/30): pre-cap >= .70 on 13 cells (LA / Ventura / Kern / Orange); GEFS region score .37 (threshold .27):
  **HIGH issued** (13 cells). Day 3 (run 11/29): 8 cells, score .36 (threshold .26): **HIGH issued** (8 cells).
- Provisional PP v5 for 12/01 (v5-ext recipe, WPC layers not posted yet): MDT, peak PP-I .691 vs the .70 HIGH line.
  Scored as an MDT-only issuance today; it would count as a hit if the final v5 reaches HIGH.

## 141b Prospective hidden log of the 141 rule and the 140b flag (pre-registered 2026-12-02; forecaster OK)
- Nothing on the map. Every live run since 11/29 keeps what the rule needs (GEFS inputs output/live/<run>/s137_inputs.npz
  and the Day 2-3 grids, in the cloud state; 11/29-11/30 also saved locally). scripts/s141_log.py rebuilds the log
  (run, day, valid, HIGH cells, score, 140b flag, PP v5 near) from a state snapshot; no tuning on it.
- Evaluated with 137c (after 2027-05-31, or earlier at 10 issuances per lead), same three 141 criteria.

## 142 A GEFS HIGH model trained on 13 years of HIGH truth (pre-registered 2026-12-02, before any table is built)
- **Why:** 141 shows the main model was never trained for HIGH-level impact. v5-hist (138) now gives 175 HIGH days
  2008-2019 to pair with the GEFS 5-member reforecast (quantile-mapped, as Model B).
- **Target:** cell-day = 1 if PP HIGH within 1 cell (v5-hist 2008-2019; test truth v5-ext to 2025-06, v5 after).
- **Population:** land cells whose GEFS ensemble-mean 24-h QPF is >= the model-climate 90th percentile at that lead.
- **Features (Days 2 and 3, separately):** the 9 GEFS fields at the cell (mean, p50, p100 24-h / 6-h, member max 24-h /
  6-h incl. n5 counts); model-climate percentiles of mean and member max; 3x3 neighbourhood max of mean / member max;
  region extent (cells > model-climate 99th within 4 cells, X2 of 137b); day-of-year sin / cos; longitude. No WPC input.
- **Fit:** LightGBM as Model B (same settings), development 2008-2017, seeds 101 and 202. Threshold chosen on
  2018-2019 only: the lowest probability at which issuances (groups >= 3 cells, as PP HIGH) have >= 50% PP HIGH near.
- **Test once, 2021-09..2026-09 (56 HIGH days), each lead, each seed:** (1) issuance days with PP HIGH within 2 cells
  >= 50%; (2) with PP MDT+ within 2 cells >= 90%; (3) PP HIGH days caught: Day 2 >= 30%, Day 3 >= 20%. Pass = both
  seeds pass. Descriptive: summer vs cool, the 141 rule on the 2025-07+ overlap, 12/01/26.
- Pass at a lead -> map review with the forecaster, then (if agreed) HIGH allowed at that lead where this model
  issues it. Fail -> reported; no retuning on the test.

## 142 Result (run 2026-12-02; scripts/s142_highmodel.py; output/s142_highmodel.txt): FAIL at Days 2 and 3, both seeds
- Table: ~2.06M candidate cell-days per lead (about 10.7k HIGH-positive). Dev 2008-2017, threshold 2018-2019, test once.
- **Day 2:** threshold .38 / .34 (2018-19: only 3 / 6 issuances); test issued 19 / 26 days, PP HIGH near 32% / 27%
  (criterion 50%), MDT+ near 53% / 46% (90%), HIGH days caught 6 / 7 of 56 (30%). Seed 101 caught 9/1/21, 4/9/24,
  8/8/24, 2/15/25, 4/4-5/25.
- **Day 3:** .48 / .46; issued 8 / 14; PP HIGH near 25% / 21%; MDT+ 50% / 43%; caught 2 / 3 of 56.
- **Reading:** worse than 141 on every measure. The top features after the neighbourhood mean are longitude and
  season, i.e. the model learns where and when HIGH days are common, not which days are HIGH. The GEFS 5-member
  0.5 deg rainfall alone does not separate HIGH days; our own first guess (AI ensembles, HRRR-era inputs) carries most
  of the 141 signal. The threshold step had very few 2018-19 issuances to work with (noted, not changed).
- Not deployed. Days 2-3 stay capped; the 141 rule stays in the hidden log (141b).
- **Update 2026-12-02 23Z:** WPC posted the 12/01 UFVS layers (preliminary). PP v5 by the official recipe (pp_live):
  MDT (30 cells, SoCal), no HIGH; peak PP-I .695 vs the .70 line (7 cells >= .65), 0 CATASTROPHIC tags, 10 serious
  reports. Status provisional until final (~6 days). The 141 12/01 issuance stays an MDT-only issuance unless it changes.

## 143 SLGT small-area minimum vs PP v5 (pre-registered 2026-12-04, before any number; forecaster OK)
- **Why:** 12/02/26 (Arizona): Day 1 showed MRGL where PP v5 has SLGT (and a small MDT); a 9-cell SLGT was turned to
  MRGL by the SLGT small-area rule (isolated SLGT under S_n = 15 cells -> MRGL; tuned in 115e on the old truth and never
  checked against v5). The forecaster: the Day 1 MRGL was wrong whatever the final category.
- **Candidates:** S_n in {15 (current), 10, 5, off} per lead, Days 1-3; everything else is the deployed live chain
  (2026-12-02 MDT settings; scripts/s133_d45.shadow with only rules.S_n changed).
- **Data / seasons:** backtest shadow grids vs PP v5 (139-repaired), as 127: choose 2025-07-02..2025-09-30, confirm
  2026-06-01..2026-09-30, cool guard 2025-10-01..2026-05-31.
- **Selection (choose season):** eligible = MDT+ CSI >= current - .005; pick the highest SLGT+ CSI; ties within .002 go
  to the larger S_n (less change).
- **Adopt at a lead if:** (1) confirm SLGT+ CSI gain with a day-block bootstrap 95% CI above 0 for seeds 127 and 2;
  (2) confirm MDT+ CSI >= current - .005; (3) cool SLGT+ CSI >= current - .005 and MDT+ CSI >= current - .01.
- **Descriptive:** the West (lon <= 104W) and East separately; SLGT bias; MRGL+ CSI.
- **Next, separately (not tested here):** a guard so that on a DEGRADED run the small-area rules do not take a cell
  below the previous run's category (own pre-registration later).

## 143 Result (run 2026-12-04; scripts/s143_slgt_small.py; output/s143_slgt_small.txt): current S_n 15 kept at Days 1-3
- Selection picked the current 15 at every lead (10 tied within .002; ties go to the larger minimum). No change.
- Effect sizes are small everywhere: SLGT+ CSI moves by at most about .006 between 15 and off; MDT+ and MRGL+ CSI do
  not move. A smaller minimum raises SLGT bias (Day 1 confirm .93 -> .99 off) without raising CSI.
- **West:** smaller minimums are slightly WORSE (e.g. Day 1 choose .238 at 15 vs .229 off; Day 3 cool .295 vs .286):
  on average the small isolated SLGTs the rule removes in the West do not verify. **East, cool season:** slightly better
  with smaller minimums (Day 3 .148 -> .157 off), not enough to change the selection.
- **Reading for 12/02:** the rule is right on average; the 12/02 Day 1 MRGL came mainly from the overnight drop on a
  run whose GEFS / AIFS inputs cooled, leaving only 9 SLGT cells. (Correction 2026-12-04: AIGEFS was not missing; the
  00Z had no complete members and the pipeline fell back to the 06Z 12/01 run, 18 h older, so AIGEFS barely changed
  between the two runs and did not cause the drop. The degraded-run guard is therefore weakly motivated by this case.)

## 144 Do the low-rate maps help or hurt against PP v5? (pre-registered 2026-12-04, before any number; forecaster OK)
- **Why:** 12/02/26 Arizona: the Day 1 low-rate maps (here the cool-season West map) took the model's SLGT from 34 to
  20 cells, and calibration and the SLGT rule removed the rest (PP v5: SLGT 40 cells + MDT 3). The maps (sections
  35/36b R-east, 36c West Oct-May; refit 56) were fitted on the old coverage truth and never checked against v5.
  Forecaster's question: on balance, do they still help more than they hurt?
- **Variants (Days 1-3, backtest 2025-07-02..2026-09-30):** MAP = the backtest first guess as deployed
  (early_detect_preds_s71_D2b, maps in); NOMAP = the same with every map-lowered cell restored to the pre-map value
  (hfa_u_oof), keeping the separate D2b .39 low-instability cap. Both then go through the identical live chain: the
  deployed calibration (impact_overlay.calibrate; in-sample for both, fitted on MAP, so it slightly favours MAP),
  the 2026-12-02 MDT settings and all rules (s133_d45.shadow).
- **Scores vs PP v5 (land cells, final impact-scale map):** MRGL+, SLGT+, MDT+ CSI, by lead, for West cool (Oct-May),
  West warm, East cool, East warm and all. Day-block bootstrap 95% CI of NOMAP - MAP, seeds 127 and 2.
- **Help / hurt tally (the forecaster's question):** every land cell-day where the final category differs between
  MAP and NOMAP, counted as a map help (PP v5 at or below MAP's category) or a map hurt (PP v5 at or above NOMAP's);
  by region-season, plus the days with the most hurt cells.
- **Decision rule:** for a region-season and lead, the map is judged **harmful** if NOMAP's SLGT+ CSI is higher with
  both CIs above 0, and MRGL+ / MDT+ CSI are not lower by more than .005; **helpful** if MAP's SLGT+ CSI is higher
  with both CIs above 0; otherwise **neutral**. Harmful -> recommend switching that map off (forecaster decides, then
  deploy as usual); helpful or neutral -> keep. No refit of the maps here.

## 144 Result (run 2026-12-04; scripts/s144_lowrate_v5.py; output/s144_lowrate_v5.txt)
- 96,905 map-lowered rows restored for NOMAP (the D2b .39 cap kept on 344). West warm is unchanged (the West map is
  cool-season only).
- **East warm (the R-east maps, Jun-Sep): HARMFUL at Days 1, 2 and 3 by the pre-registered rule.** SLGT+ CSI without the
  map: Day 1 .373 -> .377, Day 2 .337 -> .341, Day 3 .271 -> .279; both seeds' CIs above 0 (e.g. Day 3 +.002..+.013);
  MRGL+ and MDT+ unchanged. Small gains; the maps keep the warm-season East SLGT area further below PP v5's.
- **West cool (where 12/02 falls): neutral at all leads.** Without the map: MRGL+ CSI higher at every lead (.353 -> .367,
  .355 -> .370, .340 -> .369), SLGT+ about equal at Day 1 (.344 / .343) and higher at Days 2-3 (.319 -> .341, .300 ->
  .312) but with CIs spanning 0; MDT+ lower without the map (Day 2 .145 -> .136, Day 3 .206 -> .187). The map shrinks the
  West cool SLGT area well below PP v5's (Day 2: 1224 vs PP 1771; no map 2071).
- **East cool: neutral** (differences within +/- .006).
- **Help / hurt tally:** where the final category changed, the map was right about 2 to 1 in the West cool season
  (Day 1 1247 vs 566 cells, Day 2 2469 vs 1054) and 3-5 to 1 in the East cool season; East warm about 2 to 1 by cells,
  but the cells it removes are disproportionately near real SLGT areas (CSI says harmful).
- **Worst map-hurt days (West cool):** 12/24/25 (a PP HIGH day), 10/13/25, 1/3/26, 10/9-11/25, 11/18/25, 2/17/26;
  12/02/26 is outside the backtest. the map-hurt cells recur on a handful of West cool-season days (which storms they were
  was not checked), so 12/02 is a recurring type, not a one-off.
- **Recommendation (forecaster decides):** switch the R-east maps off in the warm season (Jun-Sep) at Days 1-3; keep the
  West cool map for now (neutral; it costs SLGT/MRGL coverage but protects MDT), and revisit it with a v5-fitted refit.

## 144b Deployed 2026-12-04 (forecaster OK): R-east maps off on Jun-Sep valid dates
- scripts/live_modelb.lowrate skips the regional (NE / SE / MDWST) maps when the valid month is in
  models/lowrate_cal.json "regional_off_months" [6, 7, 8, 9], whichever map file is live; the WEST cool-season map is
  untouched. Checked on synthetic all-low-rate inputs (copies): July 0 of 1388 East cells changed, October all 1388
  (as before). Dormant until 2027-06-01. Manifest rewritten; static bundle uploaded.

## 145 West cool-season low-rate map refit on PP v5 (pre-registered 2026-12-04, before any number; forecaster OK)
- **Why:** 144: the West Oct-May map (fitted on the old coverage truth) is neutral vs PP v5 overall but shrinks the
  West SLGT area well below v5's and repeatedly erases verified SLGT areas (12/24/25, 10/13/25, 1/3/26; 12/02/26 live),
  while protecting MDT.
- **Candidates (WEST cells in the low-rate regime, p >= .05, Oct-May valid dates, Days 1-3; everything else as
  deployed, then the identical live chain as 144):** CUR = deployed (as in the backtest); OFF = no West map;
  R1 = the same map form (lower only) refit with label PP v5 >= MRGL at the cell; R2 = refit with label PP v5 >= SLGT.
  Refits are leave-one-month-out over the one backtest cool season (2025-10..2026-05; 8 months), per lead.
- **Selection (per lead):** among candidates with West-cool MRGL+ and MDT+ CSI >= CUR - .005, the highest West-cool
  SLGT+ CSI; ties within .002 in the order CUR, R2, R1, OFF.
- **Adopt at a lead if** the pick is not CUR and its West-cool SLGT+ CSI gain over CUR has a day-block bootstrap 95% CI
  above 0 for seeds 127 and 2. Deployment = the chosen variant fitted on all 8 months (or the map switched off for OFF).
- **Caveats stated now:** one cool season only; calibration is in-sample and fitted on CUR (favours CUR); picking from
  four candidates is optimistic, hence the CI requirement. Descriptive: the 144 worst days and the help/hurt tally.

### 145 result (2026-12-04): keep the current West cool map at all leads (pre-registered rule)
`python -m scripts.s145_west_map` -> output/s145_west_map.txt. 26,382 West cool regime rows; the deployed map lowers
26,079 of them (31 West-cool lowered rows sit outside the regime set: the D2b cap). R1 (label PP v5 >= MRGL) never
lowers anything (its map sits above p), so R1 = OFF.

| Lead | Variant | MRGL+ CSI | SLGT+ CSI (area vs PP) | MDT+ CSI |
|---|---|---|---|---|
| 1 | CUR | .353 | .344 (1707 vs 1789) | .113 |
| 1 | R2 | .353 | .341 (1714) | .113 |
| 1 | R1 = OFF | .367 | .343 (1936) | .110 |
| 2 | CUR | .355 | .319 (1224 vs 1771) | .145 |
| 2 | R2 | .366 | .353 (1740) | .139 |
| 2 | R1 = OFF | .370 | .341 (2071) | .136 |
| 3 | CUR | .340 | .300 (1016 vs 1766) | .206 |
| 3 | R2 | .358 | .326 (1360) | .190 |
| 3 | R1 = OFF | .369 | .312 (1607) | .187 |

- **Selection:** Day 1 picks CUR (nothing better on SLGT+). Days 2-3: R2 and OFF beat CUR on MRGL+ and SLGT+ but lose
  more than .005 of MDT+ CSI (Day 2 -.006, Day 3 -.016), so only CUR is eligible -> **keep CUR at every lead; no
  change deployed.** The bootstrap CI step was not reached.
- **Reading (descriptive, not a result):** at Days 2-3 the current map clearly shrinks West cool SLGT areas (about 70%
  and 58% of the v5 area) and R2 would roughly restore v5's area with a higher SLGT+ CSI, at a small MDT+ cost. The
  MDT guard decided it; the Day 2 margin (.006 vs .005) is thin. One cool season only. The descriptive tally and
  worst-day list named in the pre-registration were not produced by this script.
- **Follow-up candidate (not run, would need its own pre-registration):** R2 at Days 2-3 with the MDT guard reviewed
  after more cool-season data (2026-27), or R2 for SLGT-level cells only with MDT handling unchanged.

## 146 Lead-to-lead consistency: how often does a category drop out at one lead and come back (pre-registered 2026-12-05, before any number; forecaster OK)
- **Why:** live 12/06 (TN): MDT at Day 5 (12/02 run) and Day 4 (12/03), capped to SLGT at Day 3 (12/04: 13 MDT cells
  before the Day 3 small-area rule, minimum 20), MDT again at Day 2 (12/05, 59 cells). The coverage model v1.2 grew
  steadily (MDT-level cells 14 -> 55 -> 90 -> 118) with the centre fixed, so the dip came from the Day 2-3 chain
  (Model B / low-rate maps 74 -> 39, Day 3 impact calibration -> 13, small-area rule -> 0), not from the weather
  guidance. Each lead's chain is tuned to PP v5 separately; nothing checks the leads against each other.
- **Part 1 (this section, descriptive only; no change can come from it):** backtest 2025-07-02..2026-09-30, the
  deployed chain on the leave-one-month-out calibration (as 133), Days 1-5 final grids per valid date. Cells are land.
  For level t in {SLGT+ (>= .15), MDT+ (>= .40)} and middle lead d in {4, 3, 2}: an "outer pair" is a valid date
  where lead d+1 and lead d-1 both have t, overlapping within 2 cells (~100 km); a **drop-and-return** is an outer
  pair where lead d has no t cell within 2 cells of that overlap. Report, per t and d: outer pairs, drop-and-returns,
  rate; also the one-step keep rate P(lead d has t near lead d+1's t | lead d+1 has t) for d = 4..1; and on each
  MDT drop-and-return day, the PP v5 maximum category near the area (was the dropping lead right?).
  Live runs since the 12/02 rules (results branch, impactov finals) listed the same way, descriptively.
- **Decision rule for Part 2 (fixed now):** Part 2 (a pre-registered Day 3 continuity fix, scored vs PP v5) goes
  ahead only if the MDT+ drop-and-return at middle lead 3 happens on >= 3 backtest valid dates AND its rate is higher
  than at middle leads 2 and 4. Otherwise the Day 3 dip is reported as uncommon and no fix is tested.
- **Caveats stated now:** one 15-month backtest; MDT days are few, so rates are noisy; Days 4-5 and Days 1-3 come from
  different first-guess models, which is the point of the check.

### 146 result (2026-12-05): Day 3 dip uncommon in the backtest -> no Part 2 (pre-registered rule)
`python -m scripts.s146_consistency <live dir>` -> output/s146_consistency.txt. 404 backtest valid dates.

| Level | Middle lead | Outer pairs | Drop-and-return |
|---|---|---|---|
| SLGT+ | 4 | 176 | 15 (9%) |
| SLGT+ | 3 | 199 | 5 (3%) |
| SLGT+ | 2 | 252 | 2 (1%) |
| MDT+ | 4 | 4 | 1 |
| MDT+ | 3 | 12 | 1 (8%) |
| MDT+ | 2 | 46 | 4 (9%) |

MDT+ one-step keep rate: lead 5->4 2/4, 4->3 11/12, 3->2 61/76 (80%), 2->1 62/94 (66%).
- **Decision:** MDT+ drop-and-return at lead 3 on 1 backtest date (needs >= 3, and its rate 8% is below lead 2's 9%
  and lead 4's 25%) -> **no Part 2.**
- **The 6 backtest MDT drop days** (middle-lead max near the area; PP v5 near): 2025-12-09 lead 4 .33 (MDT);
  2026-08-27 lead 3 .399 (MDT); 2026-01-03 lead 2 .17 (MDT); 2026-07-11 lead 2 .399 (SLGT); 2026-08-30 lead 2 .399
  (SLGT); 2026-09-18 lead 2 .28 (MDT). Three of six are a .399 cap (the small-area rule), like live 12/06; when the
  middle lead dropped, PP v5 had MDT nearby on 4 of 6.
- **Live (inits from 12/02, 8 valid dates):** the one MDT outer pair is 12/06 (lead 4 48 cells, lead 3 capped .399,
  lead 2 59 cells); verification pending.
- **Reading:** a Day 4/Day 2 MDT with Days 4-5 MDT behind it is rare in the backtest (12 lead-3 outer pairs in 15
  months), so the check has little power for exactly the 12/06 pattern; Days 4-5 MDT only became common live. The
  larger lead-to-lead churn is MDT being dropped from one lead to the next shorter one (keep 80% at 3->2, 66% at 2->1).
  Recheck with live cases at the 30-day / 2027-01-31 Phase 2 review.

## 147 Which input model has the most skill? Rainfall vs Stage IV, and impact skill vs PP v5 (pre-registered 2026-12-05, before any number; descriptive, no model change)
- **Why:** the forecaster asked which guidance has the best skill (doubt about the AI GFS / AIGEFS). The October
  first look (section 17 era, data/ai_firstlook*.log) ranked AIFS ENS > AIGEFS > GEFS for the old coverage truth; this
  repeats it on today's truth (PP v5) and adds plain rainfall accuracy.
- **Models (all on the 0.5-deg grid, 00Z inits 2025-07-02..2026-09-30, ERO day windows 12Z-12Z, Days 1-3):**
  GEFS (31 members), AIGEFS (31 members), AIFS ENS and IFS ENS (ECMWF's published exceedance probabilities), AIFS Single
  (deterministic), HRRR (Day 1 only; time-lagged mean of the 18Z and 00Z runs, as the model uses). Cell values are cell
  means (as the model's inputs).
- **Part A, rainfall vs Stage IV** (24-h Stage IV averaged into each 0.5-deg land cell; days missing any source for a
  comparison are dropped from that comparison only, and the common-day count is reported):
  - Probabilistic: Brier skill score (vs the sample climatology of the same rows) of P(24-h >= 25 mm) and
    P(>= 50 mm), for GEFS, AIGEFS (member fractions), AIFS ENS, IFS ENS (published probabilities).
  - Deterministic: equitable threat score and frequency bias at 25 and 50 mm for AIFS Single, HRRR (Day 1), and the
    GEFS and AIGEFS member means.
  - Per lead; all / warm (Jun-Sep) / cool. Each model minus GEFS with a day-block bootstrap 95% CI (seeds 147, 2).
- **Part B, impact skill vs PP v5** (target: PP v5 >= SLGT at the cell; also >= MRGL):
  - Each model alone: a leave-one-month-out logistic on that model's own features [logit P(>=25 mm), logit P(>=50
    mm), and their 5x5 neighbourhood maxima; deterministic models: log1p of the 24-h total and its 5x5 max], plus
    the FFG-relative peak rate where the live model uses one (AIFS Single, AIGEFS, HRRR). Score: Brier skill vs
    climatology, and ROC area.
  - Added value: the same logistic with all models (Days 2-3: GEFS + AIGEFS + AIFS ENS + IFS ENS + AIFS Single;
    Day 1 + HRRR), then all-but-one; the drop in BSS is that model's unique contribution, with the bootstrap CI.
  - Reference lines (not competitors): the current first guess (v2.0 backtest, maps applied) and the
    impact-scale shadow, scored the same way.
- **Reading rule (fixed now):** a model "ranks above" another only where the paired CI excludes 0 for both seeds.
  The common logistic is a simple stand-in for the live stack, so Part B ranks the information in each model,
  not its weight in the deployed model; any change to inputs would be its own pre-registered section.
- **Caveats stated now:** one 15-month period; PP v5 is built partly from data related to the model's training truth;
  ECMWF probabilities are on ECMWF's 0.25-deg grid averaged to 0.5 deg (as live); AIGEFS has gaps before Jun 2025
  (outside the period) and the live outage since 12/04 does not touch the backtest.

### 147 result (2026-12-05): AIFS ENS is the most skilful global input; HRRR dominates Day 1 impact skill
`python -m scripts.s147_models build` then `python -m scripts.s147_models` -> output/s147_models.txt. 4.74 M rows,
valid 2025-07-02..2026-10-02.

**Part A, rainfall vs Stage IV** (Brier skill of P(24-h >= 25 mm); in brackets P(>= 50 mm)). Every model minus GEFS
has a CI above 0 on both seeds unless noted.

| Model | Day 1 | Day 2 | Day 3 |
|---|---|---|---|
| AIFS ENS | .332 (.176) | .293 (.146) | .246 (.123) |
| AIGEFS | .286 (.142) | .248 (.121) | .200 (.092) |
| IFS ENS | .280 (.147) | .239 (.109) | .200 (.097) |
| GEFS | .234 (.101) | .191 (.067) | .155 (.053) |

- Day 1 warm season: IFS ENS is not better than GEFS (CI includes 0); AIFS ENS and AIGEFS are.
- Deterministic, ETS at 25 mm (frequency bias): Day 1 HRRR .295 (.90), AIFS Single .261 (.44), AIGEFS mean .215 (.36),
  GEFS mean .209 (.44); Days 2/3 AIFS Single .222 / .191, AIGEFS mean .175 / .143, GEFS mean .153 / .118.
- AIGEFS member mean in the warm season is the weakest deterministic field: Day 1 ETS .096 vs GEFS mean .134
  (CI below 0), bias .15 at 25 mm and .03 at 50 mm (heavy amounts smoothed away). Its member probabilities still beat GEFS.

**Part B, information vs PP v5 SLGT+** (leave-one-month-out logistic on each model's own features; BSS):

| Model alone | Day 1 | Day 2 | Day 3 |
|---|---|---|---|
| HRRR | .206 | - | - |
| AIFS ENS | .075 | .083 | .082 |
| AIFS Single | .065 | .065 | .054 |
| GEFS | .056 | .057 | .054 |
| AIGEFS | .049 | .057 | .049 |
| IFS ENS | .037 | .047 | .048 |
| all together | .220 | .072 | .068 |
| [ref] first guess (v2.0) | .271 | .239 | .220 |
| [ref] impact-scale shadow | .322 | .285 | .252 |

- Unique contribution (all minus all-but-one, CI above 0 on both seeds marked): Day 1 HRRR +.153 *, AIFS ENS +.004 *,
  IFS ENS +.003 *, others ~0; Days 2 and 3 AIFS ENS +.014 * (both), every other model ~0 (GEFS, AIGEFS, IFS ENS,
  AIFS Single CIs include 0).
- **Reading:** for rainfall, AIFS ENS > AIGEFS ~ IFS ENS > GEFS at every lead; the forecaster's doubt about AIGEFS
  holds for its smoothed member mean (summer), not for its member probabilities. For impact, once AIFS ENS is in,
  the other global models add no measurable information in this simple stand-in; Day 1 impact skill is mostly HRRR.
  The first guess and shadow sit far above any QPF-only combination (FFG, dryness, region, rules), so QPF source is
  not the main lever at Days 2-3; mesoscale guidance (REFS to 60 h, RRFS to 84 h) is the candidate for Days 2-3.
  This ranks information, not the deployed stack's weights; any input change is its own pre-registered section.
  Consistent with the live AIGEFS outage (since 12/04) costing little.
- **Follow-up started:** RRFS deterministic capture (scripts/rrfs_capture.py; nightly + backfill from 2026-08-13,
  NOAA ops bucket), capture only, for a later RRFS / REFS Days 1-3 test.

## 148 Office factor in the impact calibration: shrink thin offices (pre-registered 2026-12-07, before any number; forecaster OK)
- **Why:** the forecaster finds the impact layer far too hot in western Washington (Olympics / coast), e.g. the 12/07
  init Day 3 (valid 12/09) at .57-.65 there for a moderate atmospheric river where the public Day 3 ERD carries a MRGL
  and expects mainly river response (river flooding is not impact truth here). Descriptive check (no selection):
  backtest MDT+ cells (>= .40) in western WA (45.75-49N, 125-121.75W) verify PP v5 SLGT+ on 20% / 15% / 41% and
  MDT+ on 5% / 8% / 20% (Days 1/2/3), with our MDT+ on 4 / 8 / 8 days vs PP v5 MDT+ on 2 days.
- **Mechanism found:** the calibration feature "office factor" = log((impact cell-days + 5 g) / (Stage IV > FFG
  cell-days + 5)), g = national ratio. SEW has 52 impact cell-days against 1 exceedance cell-day (factor 2.25, the
  largest; PQR 16 vs 0 -> 1.42): in the rain forest Stage IV almost never exceeds FFG, so the ratio is a
  small-denominator artifact, driven by two events (Dec 2025 30, Mar 2026 18 cell-days). With an average factor the
  12/09 Olympic coast value drops .65 -> ~.52 and the western Olympics .57 -> ~.36. The base model is also high there
  (v2.0 .59-.75); this section only addresses the factor.
- **Variants** (the factor rule only; everything else as deployed; the calibration refit leave-one-month-out exactly
  as section 115 candidate C, the factor computed from the training months):
  - CUR: as deployed (pseudo-count 5).
  - CAP1: CUR clipped to [-1, +1].
  - MIN30: offices with < 30 exceedance cell-days in the training months get the national factor log(g).
  - K50: pseudo-count 50 instead of 5.
  - WREG: offices whose land cells are mostly west of 104W share one pooled West factor (pseudo-count 5); East as CUR.
- **Check first:** CUR must reproduce data/processed/s115_C.npz (max |diff| < 1e-6) or the section stops.
- **Scoring:** each variant through the deployed chain (s133_d45 shadow: remap, area rules, AIFS steps, severity
  override), category CSI vs PP v5 on backtest valid dates 2025-07-02..2026-09-30, Days 1-5. Areas: West (land,
  lon <= 104W), national land, and the western WA box above.
- **Pass (all required):**
  1. Western WA box, Days 1-3 together: our MDT+ cells that verify below PP v5 SLGT fall by >= 50% vs CUR.
  2. West SLGT+ and MDT+ CSI each >= CUR - .005 at each of Days 1-3.
  3. National SLGT+ CSI >= CUR - .005 and MDT+ CSI >= CUR - .01 at each of Days 1-3; Days 4-5 national SLGT+
     >= CUR - .005.
- **Selection:** among passing variants the highest West (SLGT+ + MDT+) CSI summed over Days 1-3; within .002 the
  simpler in the order CAP1, MIN30, K50, WREG. None pass -> keep CUR and report.
- **Seed check:** chosen minus CUR, national SLGT+ and MDT+ CSI, Days 1-3, day-block bootstrap (1000, seeds 148 and 2);
  deploy only if both seeds' 95% lower bounds are >= -.01. Deploy = refit models/impact_overlay.json with the chosen
  rule on all months (fit-time consistency assert), re-upload static.tar.gz, docs in the same commit.
- **Descriptive (no selection):** the 12/07 init Day 3 western WA values under the chosen rule; how many offices each
  variant changes by > .25.

## 148 Result (run 2026-12-07; scripts/s148_office_factor.py; output/s148_office_factor.txt) - PASS, MIN30 deployed
- Check: CUR reproduces s115_C exactly (max |diff| 0). West offices (majority of land west of 104W): 31 of 115.
- Factor changes (full sample): CAP1 14 offices (SEW/PQR -> +1.00); MIN30 6 (SEW/PQR -> national -.07); K50 29
  (SEW +.66, PQR +.22); WREG 25 (West pooled +.11).
- Category CSI vs PP v5 (West SLGT+ / MDT+ | national SLGT+ / MDT+), CUR -> MIN30:
  Day 1 .317/.104 | .335/.163 -> .322/.121 | .337/.163; Day 2 .290/.119 | .299/.143 -> .298/.119 | .302/.141;
  Day 3 .267/.117 | .253/.130 -> .270/.117 | .258/.135; Days 4-5 national SLGT+ .208/.151 -> .222/.160.
- Western WA box, our MDT+ cells verifying below PP v5 SLGT, Days 1-3: CUR 84, CAP1 56, MIN30 23, K50 37, WREG 22;
  cells >= .55: CUR 11/11/19 -> MIN30 5/1/12.
- Rule: CAP1 fails (1)-(3); WREG fails West and national CSI (West SLGT+ .280/.268/.242); MIN30 and K50 pass; pick
  MIN30 (West SLGT+ + MDT+ sum 1.247 vs 1.236).
- Seed check (MIN30 - CUR, national, seeds 148 / 2): Day 1 SLGT+ +.002 (-.001..+.004 / -.001..+.005), MDT+ .000
  (-.008..+.008 both); Day 2 SLGT+ +.003 (-.000..+.005), MDT+ -.002 (-.009..+.004 / -.008..+.004); Day 3 SLGT+ +.005
  (+.002..+.009), MDT+ +.005 (-.003..+.015). All lower bounds >= -.01 -> deploy.
- Deployed 2026-12-07: models/impact_overlay.json refit on all months with MIN30 (`python -m scripts.s148_office_factor
  deploy`; the same procedure with CUR reproduces the old file exactly, max coef diff 0; apply-path consistency 0).
  Offices now on the national factor: SEW, PQR, OTX, PDT, BOI, MLB, BTV, TBW. The refit also moves the Pacific|cool
  stratum offset (-.84 -> -.46 at Day 1): part of the old SEW factor was regional, so the region keeps some of it.
- Descriptive, 12/07 init Day 3 (valid 12/09), calibrated + remap before area rules: Olympic coast and Bellingham
  .65 -> .52, western Olympics .57 -> .42; east of 104W max change .014. 12/06 Day 1 TN case: Cincinnati .48 -> .42,
  Nashville .56 -> .48, national cells >= .40 81 -> 74 (without the AIFS-dependent rules, both versions).
- **Reading:** the artifact factor is gone and the 55% in the Olympics goes with it, but MDT can remain there in a
  wet AR because the base model (v2.0 .6-.75 on the coast) and the Pacific cool offset still rate a several-inch rain
  forest day as likely impact. That is a separate question (base model / West cool calibration), not tested here.

## 149 PP v5.1: density-only HIGH needs severity evidence (forecaster decision 2026-12-09; definition change, not a product test)
- **Why:** prelim PP v5 for valid 2026-12-06 (TN / N AL) had a 6-cell HIGH (35-35.5N, 85-86.5W) reached by impact
  density alone (PP-I >= .70), with no CATASTROPHIC or CONSIDERABLE tag. Forecaster review of the case: not a HIGH;
  a high-end MDT at most, and at least an MDT. In v5 the density route was the one path to HIGH that skipped the
  severity check the East MDT rule already uses.
- **Rule (scripts/s124_pp.pp_v5, HIGH_SEV = .15):** a HIGH cluster with fewer than 3 CATASTROPHIC tags within 2 cells
  must reach gauss(sev, 2.5) >= .15 somewhere in the cluster (sev = weighted CONSIDERABLE, serious reports,
  CATASTROPHIC; the same field and threshold as v5's tag-density MDT route). Otherwise its p >= .70 cells are MDT
  (floored at MDT, not sent through the MDT gate). HIGH_SEV = None reproduces v5 exactly (checked: identical to the
  saved v5-ext build, 1856 days). The threshold is v5's existing one, not chosen on these cases.
- **Effect:** backtest 2025-07..2026-10: HIGH days 17 -> 15 (2025-11-15 S CA, 2026-09-02 W NY; in-cluster severity
  .07 / .10); v5-ext 2021-09..2026-09: 56 -> 44. Density-only HIGHs kept: 2025-07-14 NJ/PA (.24), 2025-12-24 S CA
  (.28), 2026-07-28 NJ (.30). 12/06 (.11): 6 HIGH cells -> MDT. MRGL / SLGT unchanged everywhere; MDT+ loses only the
  MDT ring that nesting drew around the removed HIGHs (12 cells 2025-11-15, 3 cells 2026-09-02).
- **Not applied to v5-hist (2007-2019, s138):** no damage tags before ~2014, so severity evidence is too thin (175 ->
  116 HIGH days if applied). s138 calls pp_v5(high_sev=None). Saved data/processed/pp_v5ext.npz and pp_v5hist.npz
  stay v5 builds (HIGH research 137 / 140 / 142 used them); output/s125_scorecard_v5.txt predates v5.1.
- **Live:** pp_live uses pp_v5, so the site PP layer uses v5.1 from the next nightly; provisional days rebuild.

## 150 Stage-1 nudger (N2_phys_cap) through the deployed impact chain, cool season vs PP v5.1 (pre-registered 2026-12-09, before any number; forecaster asked)
- **What:** the forecaster's Antigravity experiment (local, outside the repo): a LightGBM residual on the v2.0 stack
  logit (init_score), physics-only and capped (depth 3, 7 leaves, <= 150 iterations; inputs incl. storm motion,
  CAPE, LLJ, PWAT, rain-axis focus, AIFS-vs-AI-GEFS disagreement; lat / lon / d60 excluded). Its out-of-fold (LOMO)
  Days 1-3 predictions for seeds 0 / 1 / 2, already run through the deployed first-guess chain (R-east + 36c + gate),
  are used as they are: no refit, no new features. Its earlier scoring used the pre-148 office factor and PP v5.
- **Arms:** B0 = the deployed first guess (S.ml_grids); PC_s0 / s1 / s2 / avg3 = the nudger, Days 1-3 replaced,
  Days 4-5 unchanged. Each arm goes through the deployed chain: s148 candidate C with MIN30 (LOMO by month) ->
  s133 shadow rules -> impact map; scored vs PP v5.1, 2025-07-02..2026-09-30, national SLGT+ (.15) / MDT+ (.40).
- **Reproduction check (stop if it fails):** the nudger run's own B0 seed-0 live-chain grids must equal S.ml_grids
  Days 1-3 (max |diff| < 1e-6).
- **Pass rule (all must hold, PC_avg3 vs B0):** (1) full sample, each of Days 1-3: SLGT+ CSI >= B0 - .005 and MDT+
  >= B0 - .01; (2) cool season (Oct-May, the calibration's season split), each of Days 1-3: SLGT+ >= B0 - .005, and
  MDT+ summed over Days 1-3 >= B0's sum; (3) full-sample (SLGT+ + MDT+) CSI summed over Days 1-3 >= B0 + .01;
  (4) seed check: PC_s0, s1 and s2 each beat B0 on (3) (sum difference > 0); (5) bootstrap over valid days (seeds 150
  and 2, 1000 draws): Days 1-3 SLGT+ and MDT+ CSI difference lower bound >= -.01.
- **Descriptive (not in the rule):** Dec-Feb split; cool-season false MDT area (MDT+ cells where PP < SLGT); held-back
  Jul-Sep 2026.
- **Caveat stated up front:** N2_phys_cap was chosen among nudger variants on this same 2025-26 sample (its held-back
  months included), so a pass here is not out-of-sample evidence.
- **If pass:** fit the final model, replay it on the 12/06 00Z inputs (kept locally) and look at the maps with the
  forecaster before any live wiring (live has no EC CAPE: its no-EC fallback applies). **If fail:** record it; no
  live work.

## 150 Result (run 2026-12-09; scripts/s150_nudger.py; output/s150_nudger.txt) - FAIL, no live work
- Reproduction: the nudger run's B0 equals the deployed first guess exactly (1176 Days 1-3 grids, max |diff| 0).
- Full sample SLGT+ / MDT+ CSI, B0 -> PC_avg3: Day 1 .337/.161 -> .332/.153; Day 2 .302/.139 -> .310/.134; Day 3
  .258/.133 -> .274/.142. Summed gain +.014 (rule 3 pass); every seed positive (+.005 / +.009 / +.006, rule 4 pass).
- Cool season (Oct-May): Day 1 MDT+ .088 -> .074 (cool MDT+ sum .306 vs .315) -> rule 2 FAIL. Bootstrap: Day 1 SLGT+
  -.005 (CI -.008..-.002) and Day 1 MDT+ -.008 (CI -.018..+.000) -> rule 5 FAIL.
- Reading: the nudger helps Days 2-3 (Day 3 SLGT+ +.015, CI clear of 0) and hurts Day 1, where HRRR is already in the
  stack. Dec-Feb (descriptive, ~50 days) is mixed-to-positive, not the cool-season loss the BSS months suggested; the
  cool-season loss is Day 1 MDT in Oct-Nov / Mar-May. A Days 2-3-only nudger is a post-hoc idea from this result: it
  would need its own pre-registration and a test on data not used here (prospective, or after refit on new months).

## 151 PP v5.2: tighter MRGL halo; West HIGH density on unweighted impacts (forecaster decisions 2026-12-09; definition change, not a product test)
- **Why (halo):** forecaster: v5 MRGLs look a little too big. The v5 MRGL halo (gauss(I, 4.0) >= .05 added as MRGL)
  added ~26% to MRGL+ area for almost no extra impact coverage. Options shown as maps on 4 backtest days (sigma 4
  current / sigma 3 / sigma 4 at .08 / no halo); the forecaster chose sigma 3.
- **Why (West HIGH):** valid 2026-12-01 S CA: PP had no HIGH although the forecaster judges it one. West of 104W,
  warning-only impact cells count half (v5 rule 2); on 12/01 that held PP-I to .42 (.79 unweighted) despite 9
  serious-report cells and 31 CONSIDERABLE tags. A first variant (full weight near severity evidence, all categories)
  raised West SLGT/MDT on dozens of monsoon days and was dropped. The kept variant changes only the HIGH check.
- **Rules (scripts/s124_pp.pp_v5):** MRGL_HALO = (3.0, .05): MRGL where gauss(I, 3.0) >= .05. WEST_FULL = True: in
  the West, the HIGH density check (>= .70) uses unweighted impacts; the v5.1 severity requirement (gauss(sev) >= .15
  in the cluster) still applies; MRGL/SLGT/MDT keep the half weight. MRGL_HALO = (4.0, .05), WEST_FULL = False,
  HIGH_SEV = None reproduce v5.
- **Effect, backtest 2025-07..2026-10 (457 days), v5.1 -> v5.2:** MRGL+ 286 -> 259 cells/day; impacts inside MRGL+
  97.1% -> 98.0%; SLGT+ identical every day; East MDT+ identical; HIGH cells/day .65 -> .73, HIGH days 15 -> 15.
  West HIGH changes (forecaster reviewed the list, all judged right): 2026-12-01 S CA 0 -> 14 cells, 2025-12-24 S CA
  6 -> 13, 2026-09-29 SE AZ 29 -> 58, 2023-01-09 CA 39 -> 41, 2023-03-10 CA AR 0 -> 10, 2023-08-20 Hilary 36 -> 62;
  nothing else changes except the MDT ring nesting draws around these HIGHs.
- **v5-hist (s138):** halo applies; the West HIGH change does not (west_full=False, same reason as 149: no tags
  before ~2014). Saved pp_v5ext.npz / pp_v5hist.npz stay v5 builds; output/s125_scorecard_v5.txt predates v5.1/v5.2.
- **Live:** pp_live uses pp_v5, so the site PP layer uses v5.2 from the next run; provisional days rebuild.

## 152 Stage-2 impact nudger inside the deployed Candidate C, vs PP v5.2 (pre-registered 2026-12-09, before any number; forecaster asked)
- **What:** the forecaster's Antigravity Stage-2 experiment (B0_Told_S2, reported "GO" on its own harness) rebuilt inside
  our deployed chain. Its harness refit its own Candidate C (no MIN30 office factor) and scored against PP v5, so its
  numbers are not ours. Here: in every leave-one-month-out fold of s148.candidate_c(..., "MIN30") (the deployed
  calibration, truth S.load_truth as deployed), a LightGBM nudger is trained with init_score = the fold's Candidate C
  logit, then isotonic-recalibrated on the fold's training rows (as candidate_c does), Days 1-3. Days 4-5 untouched.
- **Nudger (fixed before running, copied from the experiment):** objective binary, lr .03, 7 leaves, depth 3,
  min_data_in_leaf 3000, L1 2, L2 50, feature/bagging fraction .8; features = Candidate C logit, base logit, p, urban,
  d30, office factor, is_cool + 17 physics columns (cl_speed, corfidi, llj_speed, rain_motion, peak_frac,
  comb_cape_max, ec_ens_cape_mean, pwat_mean, aifs_tot_n7max, aifs_axis_focus_24h/6h, aifs_minus_ag_qpf24h,
  aifs_24h_to_ffg6, ffg6, aifs_pk6_x_logcape, r_aifs_pk6_x_pwat, hrrr_minus_aifs_24h) + 6 stack inputs (r_hrrr_pk1,
  r_hrrr_pk3, r_aifs_pk6, r_ag_pk6, aifsens_ep_p50, aigefs_std), read from the experiment's feature cache (forecast
  fields only). Rounds per fold: early stopping (patience 25, max 200) on 2 inner months of the training months (3rd
  and 9th), 0 rounds if no logloss gain; then refit on all training months. Seeds 0, 1, 2; PC_avg3 = mean probability.
- **Scoring and pass rule:** exactly section 150's (scripts/s150 scoring through s133 shadow rules), but vs PP v5.2:
  (1) full sample, each of Days 1-3: SLGT+ CSI >= B0 - .005 and MDT+ >= B0 - .01; (2) cool season (Oct-May), each
  of Days 1-3: SLGT+ >= B0 - .005, and MDT+ summed over Days 1-3 >= B0's sum; (3) full-sample (SLGT+ + MDT+) CSI
  summed over Days 1-3 >= B0 + .01; (4) each seed's summed gain > 0; (5) day-block bootstrap (1000, seeds 152 and 2)
  2.5% bound of PC_avg3 - B0 >= -.01 for SLGT+ and MDT+ each day. All must hold.
- **Reproduction check (stop if it fails):** B0 rebuilt here must equal the deployed-chain candidate_c output used in
  section 150 (same function, same inputs; max |diff| < 1e-6 on the calibrated rows).
- **If PASS:** final fit + 12/06 and 12/01 replays for forecaster review before any live work. **If FAIL:** recorded,
  the nudger line is closed until RRFS/REFS or new inputs give it something new.

## 153 RRFS support check for Day 1 MDT (pre-registered 2026-12-09, before any number on the test days; forecaster asked)
- **Why:** 12/06 Day 1 (look only, not a test): our northern MDT (OH Valley) busted while the southern one verified.
  HRRR did not separate them; RRFS run-max 24-h QPF / FFG6 did (median about 1.1 on cells PP verified MDT+, .66 on
  cells PP had below SLGT). A gate at RRFS max >= .8 x FFG6 raised that day's MDT+ CSI .27 -> .31. RRFS has only
  ~115 days (00Z runs from 2026-08-14), too few to train on, so this is a one-threshold rule, threshold fixed from
  the 12/06 look and tested on days that exclude 12/06.
- **Rule (Day 1 only):** a cell where our impact first guess is >= .40 (MDT+) keeps it only if the 00Z RRFS Day 1
  (f012-036) cell-max APCP >= .8 x FFG6 (same init's FFG, same units as the 12/06 look); otherwise it is set to .39
  (SLGT). Cell missing RRFS or FFG: unchanged. Nothing else changes (SLGT+ identical by construction).
- **Test days:** Day 1 valid 2026-08-14..12-03 (last day with a final PP on 12/09), excluding 12/06 (outside anyway).
  Part A (backtest), valid 08-14..09-30: the deployed chain rebuilt (s148 candidate_c MIN30 -> s133 shadow rules, as
  in 150), PP v5.2 from s124 pp_backtest. Part B (live), valid 10-14..12-03: the published Day 1 fg_imp grids (site
  map/<init>.json; earlier inits are hindcasts, used as published), PP v5.2 rebuilt with scripts.pp_live.build.
  Days without an RRFS file are dropped for both arms.
- **Pass (all must hold), Day 1 MDT+ cell CSI vs PP v5.2 summed over days, gate G vs current B0:**
  (1) pooled A+B: G - B0 >= +.01; (2) each part separately: G >= B0; (3) day-block bootstrap of the pooled
  difference (1000 resamples, seeds 153 and 2): 2.5% bound >= -.01; (4) hits kept: G's MDT+ hit cells >= 80% of B0's,
  and days with any MDT+ hit lose at most 10% of B0's.
- **Reported, not used to decide:** 3x3-neighbourhood RRFS max; thresholds .6 / 1.0; false-MDT cells (MDT+ where PP <
  SLGT); cool (Oct-Dec) vs warm split; the 12/06 numbers again for reference.
- **If PASS:** a live Day 1 rule in the impact chain after forecaster OK (RRFS 00Z is in the 07Z nightly; missing RRFS
  = no gate). **If FAIL:** recorded; RRFS stays display-only (a "CAM support" marker on MDT areas) and the check is
  re-run when the cool season adds cases.

**153 Result (output/s153_rrfs_gate.txt): FAIL on every criterion; RRFS stays display-only.**
- 90 test days (A 48, B 42; B lost 9 days in late Nov / early Dec whose PP is not final yet). Day 1 MDT+ CSI vs PP
  v5.2, B0 -> G: pooled .153 -> .122 (bootstrap 95% -.059..-.004, both seeds); A .157 -> .119; B .137 -> .133;
  Nov-Dec .204 -> .203. G removed 460 of 1052 MDT+ cells, cutting false MDT (PP < SLGT) 253 -> 127 but hits
  293 -> 191: the removed cells verified at 22% vs 32% for kept ones, too little separation. Hit days 18 -> 18.
- Reported: 3x3-neighbourhood RRFS max is neutral (.153 / .153; it removes almost nothing); thresholds .6 / 1.0
  give .141 / .104. Warm-season convection (part A) is where the gate hurts most (RRFS placement); cool-season
  cases (Nov-Dec, 3 hit days) are too few to say anything.
- 12/06 was one case where RRFS separated hit from bust; over 90 days it does not. Re-run when the cool season has
  added cases (same rule, same threshold, new days only).

## 154 Olympics / Pacific NW AR check: MDT needs climatologically unusual GEFS QPF (pre-registered 2026-12-09, before any number; forecaster asked)
- **Why:** after 148 (MIN30) the base model still rates routine Olympic / western WA AR days at MDT (12/09 Day 3
  .42-.52). Orographic cells get big QPF on ordinary wet days; what marks a flash-flood day there is QPF that is
  unusual for that cell and season. We already have that measure: E1 of section 137, the percentile of the GEFS
  5-member mean 24-h QPF against its own 2002-2019 reforecast climate (same cell, same lead, +/- 15 days;
  data/processed/s137_mclim.npz, inputs data/processed/sev5_inputs). (The forecaster's colleague's ERA5 PW / IMFC
  percentile idea is the same principle; its files need a new package, so E1 goes first.)
- **Rule (fixed now, threshold not tuned):** region = land cells at lon <= -120.5 and lat >= 41.5 (western WA / OR
  and the far NW CA coast); cool season (Oct-May valid); Days 1-3. A first-guess cell >= .40 keeps MDT+ only if the
  3x3-neighbourhood max of E1 >= .97; otherwise it is set to .39 (SLGT). Day 1 uses the lead-2 climate (the climate
  has leads 2-4). Missing GEFS input: unchanged. Outside the region / season nothing changes.
- **Test sample:** Part A, the deployed chain rebuilt as in 150 (s148 candidate_c MIN30 -> s133 shadow), valid
  2025-10-01..2026-05-31, Days 1-3, PP v5.2 from pp_backtest. Part B, the published fg_imp (site map/<init>.json),
  valid 2026-10-14..2026-11-11 where GEFS inputs exist locally (init <= 11/09) and PP v5.2 (pp_live.build) is final.
- **Pass (all, region cells, Days 1-3 pooled, gate G vs current B0, vs PP v5.2):** (1) false MDT+ cells (PP < SLGT)
  down >= 30%; (2) MDT+ hit cells kept >= 85%; (3) MDT+ CSI G >= B0; (4) day-block bootstrap (1000; seeds 154, 2)
  2.5% bound of the CSI difference >= -.01; (5) no region day with PP HIGH loses all its MDT+ hits.
- **Reported, not used to decide:** each lead; thresholds .95 / .99; cell-only E1; the list of region MDT+ days with
  E1 and PP category; descriptive E1 on PP MDT+ vs PP < SLGT region cells over v5-ext 2021-09..2025-06 (no first
  guess there).
- **If PASS:** a narrow live rule after forecaster OK (Days 1-3, region only; E1 needs the GEFS 00Z inputs already in
  the nightly). **If FAIL:** recorded; next candidate is the ERA5 PW / IMFC percentiles.

**154 Result (output/s154_pnw_e1.txt): FAIL (criterion 1); no change.**
- 611 region grids (part A 530, part B 81; part B had no region MDT+). Region MDT+ Days 1-3 pooled vs PP v5.2:
  B0 111 cells, 17 hits, 62 false (PP < SLGT), CSI .070; G 108 / 17 / 62, CSI .071. The gate removed 3 cells.
- Why: the false region MDT days were not routine wet days. E1 (3x3 max) was .996-1.000 on every one of them
  (2025-12-08, 12-16, 12-18 Days 1-3, 2026-03-13): GEFS QPF there was at or beyond the top of its own 2002-2019
  climate. 12/18/25 alone gave 38 Day 1 MDT+ cells, all non-hits (PP max SLGT). The verifying AR (12/09-12/10/25)
  had E1 .993-1.000 too. QPF extremeness does not separate the busts from the hit.
- Descriptive (v5-ext cool 2021-09..2025-06): region PP MDT+ cells have Day 2 E1 median .984 (75% >= .97), PP < SLGT
  cells median .510 (3.0% >= .97). E1 says when rain is extreme; it does not say whether extreme rain floods.
- So the Pacific NW busts are an impact-response problem (snow level / rain-snow line, antecedent state, warning
  practice), not "routine AR rated high". The ERA5 PW / IMFC percentile idea measures the same extremeness and is
  unlikely to separate these cases; a freezing-level / snow-level check on the bust days is the more promising look.

**152 Result (output/s152_stage2.txt): FAIL on rule (2), the cool season; everything else passes. No live work.**
- Reproduction exact (B0 = s148 candidate_c MIN30, max |diff| 0). Early stopping ran to ~190-199 of 200 rounds in
  almost every fold (the nudger keeps finding signal).
- Full sample, SLGT+ / MDT+ CSI, B0 -> PC_avg3: Day 1 .337/.163 -> .345/.179; Day 2 .302/.141 -> .318/.156; Day 3
  .258/.135 -> .285/.145. Summed gain +.093 (rule +.010); seeds +.089 / +.089 / +.090; day-block bootstrap 2.5%
  bounds all >= .000 (SLGT+ +.004..+.021, MDT+ +.000..+.005). Jul-Sep 2026: Day 1 MDT+ .183 -> .205, Day 3 SLGT+
  .290 -> .326.
- Cool season (Oct-May): SLGT+ holds (.267/.236/.208 -> .269/.248/.221) but MDT+ summed over Days 1-3 drops .311 ->
  .296 (Day 1 .089 -> .077, Day 3 .133 -> .121; Day 2 .089 -> .098). Dec-Feb is mixed (Day 1 MDT+ .138 -> .133,
  Days 2-3 up). Rule (2) FAIL.
- The gain is mostly warm-season MDT coverage: Day 1 MDT+ cells 3362 -> 4451 (PP MDT+ 4483, so B0 underforecast MDT
  area), false MDT (PP < SLGT) 576 -> 767. In the cool season the extra MDT area (324 -> 437 Day 1) is mostly false.
- Not done (would be choosing on the test): applying the nudger only Jun-Sep. Any warm-only version needs its own
  pre-registration and a sample it was not chosen on (prospective, summer 2027) or the forecaster's call.

## 155 Decision: Stage-2 impact nudger, warm season only, by forecaster judgment (2026-12-09)
- **Decision (forecaster):** no prospective shadow. Deploy the 152 nudger (PC_avg3: 3 seeds averaged) for valid dates
  Jun 1 - Sep 30 only; Oct-May keeps the current chain (152 failed the cool-season MDT rule). Dormant until
  2027-06-01. The season restriction was chosen after seeing 152, so it is a judgment call, not a test pass; 152's
  warm-season numbers (Jun-Sep, SLGT+/MDT+ Day 1 .353/.173 -> .362/.194, Day 2 .316/.148 -> .334/.164, Day 3
  .269/.135 -> .299/.149) are in-sample for the season choice.
- **Final fit (fixed now):** the 152 procedure on all 15 months (Jul 2025 - Sep 2026), Days 1-3, seeds 0-2; rounds
  per seed / day by the same inner early stopping (months 3 and 9 held, patience 25, max 200); isotonic on the
  nudged training probabilities; deployed Candidate C coefficients and MIN30 office factor unchanged.
- **Before activation (all required):** live inputs added to the nightly (ECMWF HRES CAPE and ENS CAPE, 12Z of D-1,
  sections 48 / 48b; ingredient, AIFS, AIGEFS, HRRR, FFG fields already live); a parity run (live code path on
  archived 2026 Jun-Sep inits reproduces the 152 nudged grids, max |diff| < 1e-4); missing-input behaviour checked
  (AIGEFS out, ECMWF CAPE missing) and reported; one-switch rollback (model JSON flag). Docs in the same commit.


**155 result: deployed dormant (2026-12-09).**
- **Final fit:** done (scripts/s155_nudger_fit.py). Early-stopped rounds were 197-200 of the 200 cap on all 9
  seed/day fits, the same cap 152 used, so the cap is binding (noted, not changed).
- **Parity** (scripts/s155_parity.py -> output/s155_parity.txt; 93 Jun-Sep 2026 grids, every 4th init):
  - The 17 physics inputs, rebuilt by the live code (scripts/impact_nudger.extra_grids) from the per-init files, match
    the training cache exactly (max diff 0, no missing-value mismatches).
  - The Candidate C logit path matches impact_overlay.calibrate exactly.
  - The nudged probability from rebuilt inputs vs cache inputs: max |diff| 0 -> PASS.
  - Wording correction to the pre-registration: the 152 grids came from leave-one-month-out models, so the final fit
    cannot reproduce them literally. The check above (same inputs -> same output) is what can be checked.
  - Not checked exactly: the six U2 columns come live from the live stack design (saved by live_v20 as
    nudger_u2_day<d>.npz). For the AIGEFS spread column the live AI-field path and the backtest file differ by
    ~1e-5 in absolute value (one init checked), which is negligible.
- **Missing inputs** (same grids, nudged MDT >= .40 cells kept vs the full-input run; Candidate C keeps 70%):
  - ECMWF CAPE missing: 23% kept (MDT collapses).
  - Ingredient fields missing: MDT cells triple (2257 -> 7056).
  - AIGEFS missing: 97% kept. HRRR missing (Day 1): 100% kept, +2% cells.
  - All physics inputs missing: 14% kept.
  - The training data never had missing ECMWF CAPE or ingredient fields. So the live code falls back to Candidate C
    for the whole init when any of v2.0 inputs / ingredients / ECMWF HRES CAPE / ECMWF ENS CAPE is missing, and for a
    day when one of those fields is more than half missing over the cells or the U2 columns are absent (e.g. the
    16Z update run). The fallback and the reason are written to meta_impactov.json "nudger".
- **Live wiring:**
  - scripts/live_impact_overlay.py calls scripts/impact_nudger.live_cal, whose grid replaces Candidate C ahead of the
    unchanged MDT remap / area rules / severity override (impact_overlay.apply_init_detail cal_override).
  - It fetches ECMWF HRES + ENS CAPE (previous 12Z run) and builds the ingredient file when absent; this happens only
    on enabled months.
  - Rollback: delete models/impact_nudger/ENABLE.
  - Off-season check: a November init through the changed code gives the same grids as before (max diff 1.5e-8,
    float32 rounding).
- **Section 55b seasonal stack switch turned off** (models/V20_SEASONAL.json months [], old months kept in
  months_before_s155). The forecaster wants the best possible summer model, and the nudger is the better-supported
  of the two:
  - The nudger was fitted and tested on the non-switched base, and it already uses ECMWF ENS CAPE.
  - The 55b switch had a 2025-vs-2026 split and no urban columns, and the two were never tested together.
  - Turning both on would put the nudger on a base it never saw.

## 156 PP-IS v5.3: flash-flood report source (data fix, forecaster OK 2026-12-09)
**Finding.** The UFVS "LSRFLASH" layer is the same data as the "USGS" gauge layer:
- WPC's ero_verif daybyday server returns byte-identical files for the two layers. Checked live for 11/27/26, 9/28/26
  and 7/14/25, and in our archive on every non-empty day back to 2024-06-22 (393 days, no exception).
- So the layer PP v5 and the section 114 truth used as flash-flood reports was really USGS gauge exceedances.
- 27% of its points had < 0.25 in of Stage IV within 25 km, and 41% repeat on the next day: gauges stay above flood
  stage, including tidal ones.
- Example: a tidal gauge on the lower Raritan (NJ) gave the same MRGL on 11/27 and 11/28/26, with no warnings and
  0.08 / 0.00 in of rain.

**Change (v5.3).**
- Warning-level impacts become FFW cells (majority timing) | rain-driven IEM flash-flood LSRs within 40 km. This is the
  section 137 v5-ext source, already checked against v5 there.
- The UFVS LSRFLASH layer is dropped. Report-only cells (rain-checked flood LSRs) are unchanged, and so are all v5.2
  rules.
- Live: scripts/pp_live.py, with s115l_truth.truth(ufvs_flash=False). PP_VERSION "v5.3" rebuilds every archived site
  day once.
- Backtest: s124_pp.pp_backtest, FLASH_SRC "iem"; "ufvs" reproduces v5.2.

**Backtest effect (Jul 2025 - Sep 2026):**
    reconstruction check (UFVS layer through v53_inputs vs truth_v5): mismatched cells 0
    backtest days 457; days with any PP change 139
      MRGL+ cells 118581 -> 115791 (-2.4%)
      SLGT+ cells 36028 -> 35562 (-1.3%)
      MDT+ cells 4547 -> 4503 (-1.0%)
      HIGH cells 334 -> 331 (-0.9%)
      MDT+ days 152 -> 152; HIGH days 15 -> 15
      days whose MDT/HIGH presence flips (v, MDT cells v5.2 -> v5.3, HIGH cells): []

**Training truths:**
- **First guess:** trained on the UFVS coverage truth (ufvs_v2w), which counts USGS on purpose. The duplicate layer is
  a union of identical points there, so nothing changes.
- **Impact calibration (Candidate C) and the section 152/155 nudger:** trained on the section 114 impact truth, where
  2.9% of the cells (543 of 18,908, on 162 of 457 days) are there only because of the gauge points.
- No refit now. The effect is small, and these are scored against PP rather than the raw truth. A refit on the cleaned
  truth, with a pre-registered comparison, is listed for the next impact-layer refit, and should come before the nudger
  activates on 2027-06-01.

## 157 Intensity in the impact calibration (pre-registered 2026-12-13, before any number; forecaster asked)
**Why.** The 12/13 00Z run put a Day 2 impact-scale HIGH (.72) over north-central Florida (valid 12/14) where WPC had
a 25% Slight. The coverage first guess there was .69 (near-certain widespread 2-3 in of ensemble rain, CAPE 600-900
J/kg), but the peak 6-h AI rain was only .26-.39 x the 6-h FFG (~5 in). Candidate C has no intensity input: its
dominant term is logit(coverage p), and the JAX office factor (+.83, 6th of 115) lifted .69 to ~.67-.72. The
forecaster judged MDT justifiable there but not HIGH, and asked for a fix in the calibration itself rather than a rule
that removes HIGH.

**Arms (Days 1-3; Days 4-5 stay on the incumbent in every arm, since their inputs have no intensity fields):**
- **C0** the deployed Candidate C (MIN30 office factor, s148), leave-one-month-out as in s148.
- **C1** C0 + intensity terms: log(clip(r, .05, 3)) with r = max(AIFS, AIGEFS) peak 6-h QPF / 6-h FFG (the map's
  r_pk6), and min(CAPE, 3000) / 1000 (GEFS max CAPE, the map's cape); a missing-value indicator for each, with the
  missing value set to 0.
- **C2** C1 + office factor x log-intensity interaction (the office factor's effect may depend on intensity).
- **C3** C2 fitted on the cleaned impact truth: the s114 I truth with the UFVS LSRFLASH (= USGS gauge copy) cells
  replaced by rain-driven IEM flash LSRs (s124_pp.v53_inputs, the PP v5.3 source); the office counts use the same
  cleaned truth. This is the pre-June refit item from section 156.
- Same logistic + isotonic form, same LOMO-by-month folds as s148.

**Reproduction check (stop if it fails):** C0 from the new code equals s148 candidate_c(..., "MIN30") on every row
(max |diff| < 1e-6).

**Scoring:** each arm through the deployed impact chain (s133_d45.shadow: MDT remap, area rules, guard, QPF floor,
severity override), Days 1-3, valid 2025-07-02 .. 2026-09-30, vs PP v5.3, national land. Metrics: SLGT+ (.15) and
MDT+ (.40) CSI; false MDT+ cells (forecast >= .40, PP < SLGT) where r < .5 ("low-intensity false MDT+"); HIGH (.70)
hits / false (PP < MDT) cells.

**Pass rule (a candidate vs C0; all must hold):**
1. Full sample, each of Days 1-3: SLGT+ CSI >= C0 - .005 and MDT+ CSI >= C0 - .01.
2. Cool season (Oct-May), each of Days 1-3: SLGT+ >= C0 - .005; MDT+ summed over Days 1-3 >= C0's sum - .005.
3. Target: low-intensity false MDT+ cells, Days 1-3 summed, at least 20% below C0; false HIGH cells (Days 1-3) not
   above C0.
4. Bootstrap over valid days (seeds 150 and 2, 1000 draws each): Days 1-3 SLGT+ and MDT+ CSI difference lower bound
   >= -.01. The fits are deterministic (no random seed), so the two bootstrap seeds are the seed check.

**Selection:** among passing candidates, the largest full-sample (SLGT+ + MDT+) CSI summed over Days 1-3; within
.005 of the best, C3 is preferred (it also carries the cleaned truth), otherwise the simpler of C1 / C2. None pass ->
recorded, no live change.

**After a pass (descriptive, not in the rule):** replay the 12/13 00Z Day 2 Florida case; Dec-Feb split; held-back
Jul-Sep 2026. Deployment is the forecaster's judgment (no shadow; section 155 precedent).

## 157 Result (run 2026-12-13; scripts/s157_imp_intensity.py; output/s157_imp_intensity.txt) - NONE PASS, no live change
- Reproduction: C0 equals s148 candidate C (MIN30) exactly (max |diff| 0). No missing r / CAPE on Days 1-3 rows.
- Fitted terms (Days 1-3 means): log r -.09 to -.26 (negative: once the coverage probability is known, higher AI peak
  6-h / FFG means slightly *fewer* impacts - the coverage model already uses r); CAPE +.15 to +.24; office x log r
  -.01 to -.10.
- Summed full-sample (SLGT+ + MDT+) CSI, Days 1-3: C0 1.335, C1 1.366, C2 1.367, C3 1.369 (gains mostly Days 2-3 SLGT+).
- Every candidate fails rule 2 (cool-season Day 1 MDT+: C0 .090 -> .073 / .081 / .068), rule 3 (low-intensity false
  MDT+ 2101 / 1989 / 2915 vs 2105; false HIGH 219 / 192 / 240 vs 235) and rule 4 (Day 2 MDT+ CI lower bounds -.011
  to -.014).
- C3 (cleaned truth) raises low-intensity false MDT+ by 38%: the IEM flash LSRs add impact cells (91,965 -> 95,546
  rows), so the calibration runs hotter. Not a finding against the cleanup itself; a note for the pre-June refit.
- Descriptive: in the cool season, the impact-scale chain's HIGH never verified at any lead (C0 Day 1 0/25 cells,
  Day 2 0/18, Day 3 none issued; PP HIGH cool-season cells 13, all at Day 1 dates). The 12/13 Florida Day 2 HIGH is
  in a population with no verified cool-season HIGH.
- Reading: AI peak 6-h QPF / FFG is not an intensity signal the calibration can use beyond what the coverage model
  already has. The calibration's top end (.70+) is learned mostly from warm-season cases; season enters only as an
  intercept per region.

## 157b Season-split impact calibration (pre-registered 2026-12-13, before any number; forecaster asked)
**Why.** 157: cool-season impact-scale HIGH never verified (0/43 cells), and the calibration's top end is learned
mostly from warm-season cases (season is only a per-region intercept). Second look at the same 2025-26 sample, so a
pass is weaker evidence than a prospective one.

**Arms (Days 1-3; Days 4-5 incumbent; MIN30 office factor; LOMO by month as s148):**
- **C0** deployed Candidate C (as 157).
- **C4** separate cool (Oct-May) and warm (Jun-Sep) fits: logistic and isotonic both trained only on the test
  month's season (other months of that season).
- **C5** shared logistic (as C0), isotonic step fitted on the test month's season only.

**Scoring:** as 157 (deployed chain, PP v5.3, Days 1-3, 2025-07-02 .. 2026-09-30), plus cool-season false MDT+ cells
(forecast >= .40, PP < SLGT) and cool-season false HIGH cells (forecast >= .70, PP < MDT), Days 1-3 summed.

**Pass rule (vs C0; all must hold):** 157 rules 1, 2 and 4 unchanged; rule 3 replaced by: cool-season false HIGH
cells at most half of C0's, and cool-season false MDT+ cells not above C0's.

**Selection:** among passing, the largest full-sample (SLGT+ + MDT+) CSI summed over Days 1-3; within .005, C5 (the
smaller change). None pass -> recorded, no live change. After a pass: replay the 12/13 00Z Day 2 Florida case.

## 157b Result (run 2026-12-13; scripts/s157b_season_cal.py; output/s157b_season_cal.txt) - NONE PASS, no live change
- Reproduction: C0 equals s148 candidate C exactly. Summed full-sample CSI: C0 1.335, C4 1.332, C5 1.334.
- Both fail rule 3 in the wrong direction: cool-season false HIGH 56 (C4) / 67 (C5) vs 24; cool-season false MDT+
  383 / 489 vs 291. Both fail rule 4 (bootstrap); rules 1-2 pass.
- The season-only calibration runs *hotter* in the cool season (Days 1-3 cool rows >= .70: 113 / 111 vs 43). Cool-season
  Day 2 MDT+ CSI rises (.090 -> .110 / .117) while false HIGH doubles.
- Reading: on the impact truth the model is trained on (any FFW / flash report / rain-checked report within the cell),
  a cool-season coverage .70 really does carry a high chance of *some* impact. PP v5.x HIGH, however, needs high-end
  density / severity (149), which never happened in the cool season at Days 2-3. The impact-scale ladder applies a
  P(any impact) >= .70 threshold for HIGH, so no recalibration of P(any impact) can make it mean high-end. Together
  with 137-142 (no Days 2-3 HIGH signal found), HIGH on the impact scale is a definition problem, not a calibration one.

## 157c Impact-scale HIGH needs Model B severity, as PP HIGH does (pre-registered 2026-12-13, before any number; forecaster asked)
**Why.** 157 / 157b: impact-scale HIGH is P(any impact) >= .70, while PP v5.1 HIGH needs high-end severity evidence
(149). Make the forecast use the same kind of definition.

**Arms (Days 1-3; the deployed chain, then the HIGH step last; Days 4-5 unchanged):**
- **C0** deployed impact-scale chain (s133_d45.shadow on deployed Candidate C).
- **S1** a cell keeps a value >= .70 only where Model B severity >= that lead's tau (the existing HIGH-gate / rule V
  thresholds, s115i_sev.TAU: Day 1 .405, Day 2 .40, Day 3 .133 - not chosen here); otherwise min(value, .69).
- **S2** cluster form, as PP v5.1: each 8-connected cluster of cells >= .70 keeps HIGH if any of its cells has
  severity >= tau; otherwise all its cells become min(value, .69).
- Known up front (115i.2): in the backtest, severity >= tau occurs in 7 Day 1 cells and 0 Day 2 cells, so S1 / S2
  will remove almost all Days 1-2 HIGH. MRGL / SLGT / MDT+ are unchanged by construction (checked).

**Scoring:** Days 1-3, 2025-07-02 .. 2026-09-30, vs PP v5.3: HIGH hits (forecast >= .70 and PP HIGH), forecast HIGH
cells, false HIGH (PP < MDT), HIGH CSI; full and cool season; HIGH days.

**Pass rule (vs C0):** (1) MDT+ / SLGT+ identical (construction check); (2) false HIGH cells, Days 1-3 summed, at
least 30% below C0; (3) HIGH CSI summed over Days 1-3 >= C0's; (4) cool-season false HIGH not above C0. Counts are
too small for a bootstrap rule; day-block bootstrap of the HIGH CSI difference (seeds 150, 2) is reported.
**Selection:** among passing, the higher summed HIGH CSI; within .005, S2 (matches the PP definition). None pass ->
recorded, no live change.

## 157c Result (run 2026-12-13; scripts/s157c_high_sev.py; output/s157c_high_sev.txt) - NONE PASS, no live change
- MDT+ / SLGT+ unchanged (construction check passes).
- Model B severity reached its lead's tau in **none** of the 603 impact-scale HIGH cells (Days 1-3), so S1 and S2
  remove every HIGH: false HIGH 235 -> 0, but HIGH hits 110 -> 0 (summed HIGH CSI .208 -> 0; rule 3 FAIL). Day 1 /
  Day 2 HIGH CSI loss CIs exclude 0.
- Descriptive, C0 impact-scale HIGH by season: warm Days 1 / 2 / 3 hits 69 / 28 / 13 of 343 / 139 / 78 cells (CSI
  .118 / .067 / .036); cool 0 of 25 / 18 / 0 cells on 16 HIGH days (PP cool-season HIGH cells: 13, all Day 1 dates).
- Reading: Model B severity and impact-scale HIGH never coincide, so severity cannot be the HIGH gate at these taus.
  Warm-season impact-scale HIGH has modest real skill; cool-season HIGH has none in this sample (small: 43 cells).

## 158 Layer audit of the impact-scale chain (pre-registered 2026-12-13, before any number; forecaster asked)
**Why.** 157 / 157b / 157c all failed on the same case type (cool-season Florida Day 2 impact-scale HIGH). Rather than a
fourth fix, measure what each layer of the impact-scale chain actually earns against PP-IS. The coverage first guess
(MRGL / SLGT, the model's core) is not under review. Descriptive; no live change from this section by itself.

**Layers (Days 1-3; the live order):** raw coverage first guess (fg) -> Candidate C calibration (logit p, urban, d30,
region|season) -> office factor (MIN30) -> mdt_remap (Day 2 t .35, Day 3 t .30) -> S(15) SLGT small-area -> D MDT
small-area -> K2 (keeps D-removed MDT groups with AIFS >= 2 in) -> M line (.025 -> MRGL) -> guard G' -> QPF floor ->
severity override V. Days 4-5 are out of scope (no AIFS, no V; fewer layers).

**Arms.**
- Add-one ladder: L0 raw fg; L1 calibration without the office factor (column dropped, LOMO by month as 115);
  L2 L1 + office factor (= deployed Candidate C, the 157 C0 predictions); L3 + mdt_remap; L4 + all area / guard / floor
  rules; L5 + V (= the live chain; must equal s133_d45.shadow exactly, else STOP).
- Remove-one from the live chain (L5): -office (L1 calibration through the whole chain), -remap, -S, -D (D and K, since
  K acts only on D-removed groups), -K, -M, -G', -Q (QPF floor), -V. Rules re-implemented with switches; all switches on
  must equal impact_overlay.rules exactly, else STOP.

**Scoring:** 2025-07-02 .. 2026-09-30 vs PP v5.3 (FLASH_SRC iem), same keys as 157. CSI at MRGL+ (.05 / PP >= 1),
SLGT+ (.15 / 2), MDT+ (.40 / 3), HIGH (.70 / 4); forecast cells and bias; false MDT+ (>= .40 where PP < SLGT) and false
HIGH (>= .70 where PP < MDT). Full, cool (Oct-May), warm (Jun-Sep).

**Significance:** day-block bootstrap (1000 resamples, seeds 158 and 2) of CSI(live) - CSI(removed), per lead day and
level; "significant" = the 95% CI excludes 0 for both seeds.

**Per-layer verdict (remove-one, full period).** Target levels: office - SLGT+ / MDT+ / HIGH; remap - MDT+; S - SLGT+;
D, K, V - MDT+; M - MRGL+; G' - MRGL+ / SLGT+; Q - SLGT+.
- **EARNS**: removing it significantly lowers a target level on at least one day, and significantly raises no level on
  any day.
- **HARMS**: removing it significantly raises some level on some day, and lowers none significantly.
- **MIXED**: both. **NEUTRAL**: neither.
- Season flag (reported, not a verdict): the same test run within cool and within warm; a layer that earns in one
  season and harms in the other is marked season-dependent.

**Decision rule.** Of the 9 layers above the calibration (office, remap, S, D, K, M, G', Q, V): if 4 or fewer EARN, the
recommendation is to rebuild the upper end (MDT / HIGH) as its own model trained on the scoring truth with intensity
inputs, at the pre-June impact-truth refit, keeping only the layers that earn. If 5 or more EARN, keep the earners and
remove HARMS / NEUTRAL layers at the refit. Also reported: L1 vs L0 (does the calibration itself beat the raw coverage
grid on PP-IS at SLGT+ / MDT+ / HIGH). Any change to the live maps still needs its own decision; none is made here.

## 158 Result (run 2026-12-13; scripts/s158_layer_audit.py; output/s158_layer_audit.txt) - 4 of 9 earn: rebuild recommended, no live change
- Checks: the live chain (L5) equals s133_d45.shadow and rules_sw (all on) equals impact_overlay.rules exactly (max
  |diff| 0). 1164 Days 1-3 grids.
- Verdicts (remove-one, full period): office EARNS, remap EARNS, S EARNS, M EARNS; D, K, Q, V NEUTRAL; G' HARMS (small,
  MRGL+ -.001 to -.003). Season check: D harms in the cool season and earns in the warm; G' the reverse.
- Pre-registered decision: 4 of 9 earn (the threshold), so the recommendation is to rebuild the upper end (MDT / HIGH)
  as its own model at the pre-June refit, keeping only the earning layers.
- Add-one ladder: the calibration alone (no office factor) does not beat the raw coverage grid on PP-IS (MRGL+ -.006 to
  -.010, Day 3 SLGT+ -.034, Day 3 HIGH -.049; only Day 1 MDT+ +.019). Nearly all of the chain's gain over the raw grid
  comes from the office factor (+.03 / +.04 at MRGL+ / SLGT+, all days) and mdt_remap (Day 2 / 3 MDT+ +.015 / +.032).
- The two earners for MDT / HIGH carry the false alarms: the office factor adds 1148 false MDT+ and 78 false HIGH
  cells (Days 1-3); remap adds 1093 false MDT+. D removes 1962 false MDT+ cells at no CSI cost (NEUTRAL by the CSI
  rule but useful). V changes nothing at any level; Q and K change almost nothing.
- HIGH: the raw coverage grid has higher HIGH CSI than the live chain at Days 2 / 3 (.087 / .058 vs .062 / .035), and
  is the only arm with any cool-season HIGH hits (CSI .053 / .057 / .033; 13 PP HIGH cells). Live MDT+ CSI .161 /
  .142 / .135 vs raw .134 / .101 / .085.
- Reading: the impact-scale upper end is mostly the office factor (where impacts get reported) and a stretch of MDT
  coverage, not a model of consequence. The office factor is scored on PP built from the same report stream, so part of
  its gain may be reporting climatology rather than flood skill.

## 159 Rebuild phase 0: clean impact truth and the lower-chain refit (pre-registered 2026-12-13, before any number; UPPER_END_REBUILD.md phase 0)
**Why.** The section 114 impact truth (I) keeps UFVS LSRFLASH cells, which are byte copies of the USGS gauge layer
(156); Candidate C was fitted on it. PP v5.3 already replaced them with IEM rain-driven flash-flood LSRs. This is the
must-do refit before 2027-06-01, and the first phase of the upper-end rebuild. It also answers the office-factor
question (UPPER_END_REBUILD.md 5.4).

**Truth.** I_clean = s157_imp_intensity.cleaned_truth (s124_pp.v53_inputs per day: FFW | IEM flash LSR cells, with the
report-only cells kept). Check: impact rows 95,546 (the 157 C3 count); otherwise STOP.

**Arms (Days 1-3; Candidate C features, MIN30 office factor, LOMO by month, as deployed):**
- **C0** deployed fit on the old truth (157 C0 predictions).
- **P0** the same fit on I_clean (office counts from I_clean too).
- **P0n** P0 with the office-factor column dropped (as 158 L1), for the office question only.

**Lower-chain rule (P0 vs C0, each through the live chain s133_d45.shadow, vs PP v5.3, 2025-07-02 .. 2026-09-30):**
non-inferiority at MRGL+ and SLGT+: the day-block bootstrap CI (1000 resamples, seeds 159 and 2) of CSI(P0) - CSI(C0)
has lower bound >= -.01 on each of Days 1-3, for both seeds. MDT+ / HIGH, false MDT+ / HIGH reported (that end is being
rebuilt). **Pass:** the I_clean fit becomes the lower chain of the rebuild, deployed with phase 4 (not now). **Fail:**
recorded; the lower chain keeps the deployed fit and the difference is reported to the forecaster.

**Office question (independent truth).** Truth: FFW CONSIDERABLE / CATASTROPHIC tag cells (ffw_truth.npz "sig") for the
valid day, dilated one cell (3x3). Score: AUC of the calibrated value (before the chain) over all Days 1-3 land rows, P0
vs P0n, per lead day; day-block bootstrap of the AUC difference (1000 resamples, seeds 159 and 2, ties handled exactly).
- **Real skill:** CI > 0 for both seeds on at least 2 of 3 days.
- **Not shown:** otherwise, unless **negative:** CI < 0 for both seeds on at least 2 of 3 days.
Not shown or negative -> the office factor is documented as reporting climatology (model card) and stays out of the
upper end (already the design). Caveat stated with the result: sig tags come from the same offices' warnings, so they
are independent of LSR report density but not of office warning habits.

## 160 Rebuild phase 1: do forecast ingredients separate high-end from ordinary events? (pre-registered 2026-12-13, before any table is built; UPPER_END_REBUILD.md 3.2a)
**Why.** 137-142 showed GEFS rainfall alone, over 13 years of v5-hist, does not identify HIGH (142: the model learned
where / when HIGH is common). The rebuild's severity model is only worth building if the ingredients 142 never had
(instability, moisture, moisture flux, storm motion vs Corfidi vectors) add real conditional skill. This tests that,
once, before any model is built.

**Data.**
- Rows: the 142 candidate population (land cells with GEFS ensemble-mean 24-h QPF >= model-climate 90th percentile at
  that lead; s142_highmodel.feats), Days 1-3, kept only where an event is nearby: **PP >= SLGT within 1 cell** (the
  conditioning set).
- Truth: v5-hist 2008-2019, v5-ext 2021-09 .. 2025-07-01, PP v5.3 after (s142_highmodel.truths).
- Targets (separately): **MDT** = PP >= MDT within 1 cell; **HIGH** = PP HIGH within 1 cell.
- Ingredients: GEFS control member c00 at the day's two times (18Z, 06Z), reforecast (gefs_refcst_ingr/refi_*, 2007-2019)
  and operational (opi_*, 2021 on), same fields and processing. Per cell and day:
  - CAPE max, PWAT max, q850 max;
  - 850-mb wind speed max (LLJ) and moisture flux q850 x |V850| max;
  - cloud-layer mean wind (mean of 850 / 700 / 500 / 300 vectors) speed;
  - Corfidi upwind (|mean - V850|) and downwind (|2 mean - V850|) speed minima;
  - 850-500 shear;
  - 3x3 maxima of PWAT and moisture flux.

**Feature sets (LightGBM, Model B / 142 settings, 300 rounds, no monotone constraints on ingredients):**
- **B** where / when baseline: latitude, longitude, day-of-year sin / cos.
- **R** 142 rainfall set without season / longitude (F9 + percentiles + neighbourhood maxima + extent).
- **RI** R + ingredients (no location or season).

**Split:** develop 2008-2017; test once 2021-09-01 .. 2026-09-30 (2018-2019 unused; no threshold here). Seeds 101, 202.

**Gate (per lead day and target):** on the test rows, AUC(RI) - AUC(B) and AUC(RI) - AUC(R) each have a day-block
bootstrap 95% CI > 0 (1000 resamples, seeds 160 and 2; both model seeds); and in each season (cool Oct-May, warm
Jun-Sep) the point AUC(RI) - AUC(R) >= -.01.
- Pass for a target at a lead -> the severity model for that target / lead is built in phase 2.
- **HIGH fails at all leads** -> impact-scale HIGH goes to the section 6 fallback (none issued).
- **MDT fails at all leads** -> the upper end is coverage-only (section 6) and the rebuild stops at the lower chain.

Descriptive: top features by gain, warm-season MCS-day hits (the 140b-142 misses), and the 12/14/26 FL case is out of
period (not scored).

## 159 Result (run 2026-12-13; scripts/s159_clean_truth.py; output/s159_clean_truth.txt) - lower chain PASS; office factor REAL SKILL
- Truth check: clean impact truth has 95,546 impact rows (as pre-registered).
- Clean-truth Candidate C (P0) mean coefficients Days 1-3: logit p +1.07 / +1.10 / +1.11, urban +.78 / +.76 / +.70,
  d30 +.29 / +.27 / +.26, office +.84 / +.85 / +.82 (close to the deployed fit).
- Lower-chain rule, P0 - C0 through the live chain vs PP v5.3: MRGL+ -.000 / -.003 / -.002, SLGT+ +.001 / +.003 / +.011
  (Day 3 SLGT+ CI +.007..+.015). Every MRGL+ / SLGT+ CI lower bound >= -.01: **PASS**. MDT+ / HIGH: no significant
  change. The clean-truth fit becomes the lower chain of the rebuild (deployed with phase 4).
- Office question: AUC vs FFW CONSIDERABLE / CATASTROPHIC cells (dilated 1 cell) with vs without the office factor:
  +.0125 / +.0147 / +.0158 (CIs about +.011 .. +.018, both seeds): **REAL SKILL**. The 158 reading "possibly reporting
  climatology" is not supported on this independent truth (caveat: tags come from the same offices' warnings, so office
  warning habits are not excluded). Design consequence: the office factor stays in the lower chain without the caveat,
  and enters the upper-end severity work only as a tested candidate feature (phase 2), not as a free boost.

## 160 Result (run 2026-12-13; scripts/s160_ingredients.py; output/s160_ingredients.txt) - MDT+ PASS Days 1-3; HIGH PASS Day 1 only
- Table: Days 1 / 2 / 3: 278,708 / 267,499 / 253,768 conditional rows (PP >= SLGT within 1 cell). Rows dropped for a
  missing ingredient file: 2,091 / 1,816 / 1,948, all from inits 2019-10-01 .. 2019-12-31 (the 2018-19 window, unused)
  plus 2016-04-05 (one development day absent from the 2026-10-30 cool-season pull). The test period is complete.
- The 142 candidate population needs the GEFS model climate; s137_mclim.npz had leads 2-4 only. Lead 1 was added by the
  same code (s137_highsep climate1); the stored leads are unchanged (NaN-aware equality checked; backup
  data/processed/s137_mclim_pre160.npz).
- Test AUC 2021-09 .. 2026-09 (seed 101 / 202), RI vs B (where / when) and vs R (142 rainfall-only):
  | Target | Day | RI | B | R | RI - B CI | RI - R CI | cool / warm RI - R | Verdict |
  |---|---|---|---|---|---|---|---|---|
  | MDT+ | 1 | .661 / .662 | .566 / .562 | .636 / .636 | > 0 | +.009..+.040 | +.030 / +.022 | PASS |
  | MDT+ | 2 | .651 / .652 | .574 / .575 | .632 / .631 | > 0 | +.008..+.033 | +.032 / +.007 | PASS |
  | MDT+ | 3 | .652 / .653 | .573 / .573 | .632 / .631 | > 0 | +.006..+.036 | +.020 / +.020 | PASS |
  | HIGH | 1 | .816 / .816 | .640 / .633 | .779 / .780 | > 0 | +.006..+.073 | +.039 / +.035 | PASS |
  | HIGH | 2 | .815 / .814 | .660 / .653 | .793 / .794 | > 0 | -.009..+.052 | +.025 / +.022 | FAIL (vs R) |
  | HIGH | 3 | .792 / .791 | .636 / .637 | .763 / .762 | > 0 | -.012..+.074 | +.014 / +.034 | FAIL (vs R) |
- Top features (gain) with location and season excluded: extent and neighbourhood rainfall first, then 3x3 moisture
  flux, PWAT, cloud-layer mean wind speed and CAPE. Unlike 142, the model is not leaning on where / when.
- **Pre-registered outcome:** severity models are built in phase 2 for MDT+ at Days 1-3 and HIGH at Day 1. HIGH at
  Days 2-3: ingredients beat where / when, but the gain over rainfall-only (+.02-.03) is not significant, so no HIGH
  severity model at those leads. Reading of the rule (the pre-registration named a fallback only for "all leads"):
  the section 6 fallback applies at the leads that failed, i.e. **no impact-scale HIGH at Days 2-3** in the rebuild.
- Modest absolute skill for MDT+ (AUC about .65) - the ingredients sharpen MDT+ placement; they do not make it easy.

## 161 Rebuild phases 2-3: severity models, category map, head-to-head vs the live chain (pre-registered 2026-12-13, before any number; UPPER_END_REBUILD.md 3.2-3.3, 5.2)
**Severity models (frozen before scoring).** LightGBM on the s160 RI features (142 rainfall set + c00 ingredients; no
location / season), Model B / 142 settings, 300 rounds, seed 101, trained on every s160 conditional row with valid date
< 2025-07-02 (2008-2019 and 2021-09 .. 2025-07-01; the scoring window is never seen). Targets: s_M = P(PP >= MDT within
1 cell | PP >= SLGT within 1 cell) at Days 1-3; s_H = P(PP HIGH within 1 cell | ...) at Day 1 only (160). Applied to
every 142 candidate cell (GEFS mean 24-h QPF >= model-climate p90) in the scoring window; other cells s = 0.

**Rebuilt impact-scale grid (Days 1-3).** c = clean-truth Candidate C value (159 P0, LOMO).
- Lower chain: c, then S(15) SLGT small-area and the M line (G', Q, K, remap, V retired per 158); values capped at .39.
- MDT where (c >= a1 and s_M >= b1) or c >= a2; then the D small-area rule (live D_n per day); MDT cells take
  clip(c, .40, .69).
- HIGH (Day 1 only) where MDT and c >= a3 and s_H >= b3, in groups of >= 3 cells (as PP HIGH); value .70.
- Threshold grids: a1 {.15, .20, .25, .30, .35}, b1 {.2, .3, .4, .5, .6}, a2 {.40, .50, .60, off}; a3 {.30, .40, .50},
  b3 {.05, .10, .15, .20, .30}, plus "no HIGH".
- Fit: leave-one-month-out on PP v5.3 (2025-07-02 .. 2026-09-30). For each held month and day: (a1, b1, a2) maximizing
  MDT+ CSI on the other months, then (a3, b3 or none) maximizing HIGH CSI there (Day 1). The held month is scored with
  those thresholds. Selected thresholds reported per fold.

**Comparison (vs the live chain C0 through s133_d45.shadow, same keys), day-block bootstrap 1000, seeds 161 and 2.**
- (1) MRGL+ and SLGT+ CSI: CI lower bound of rebuilt - live >= -.01 at each of Days 1-3.
- (2) MDT+ CSI: CI lower bound >= -.01 at each of Days 1-3.
- (3) False MDT+ cells (forecast >= .40, PP < SLGT), Days 1-3 summed: <= 0.8 x live.
- (4) False HIGH cells (>= .70, PP < MDT), summed: <= 0.5 x live; cool-season false HIGH <= live.
- (5) Day 1 HIGH CSI >= live Day 1 HIGH CSI - .01.
- Days 2-3 HIGH are removed by 160; the live chain's Days 2-3 HIGH hits are reported as the cost, not a criterion.
- **PASS = all of (1)-(5).**
- Pass: the rebuilt upper end is offered to the forecaster for deployment on judgment (phase 4: no shadow, docs,
  static upload, before 2027-06-01).
- Fail: recorded, no live change; the failing criteria decide what is tried next.
- Descriptive: the same comparison against FFW significant tags (cells >= .40 hit / miss); by season; the 12/14/26 FL
  Day 2 case if its inputs are available.

## 161 Result (run 2026-12-13; scripts/s161_rebuild.py; output/s161_rebuild.txt) - FAIL (criteria 2-5), no live change
- Severity models trained on 2008-2019 + 2021-09 .. 2025-07-01; inputs available for 1160 of 1164 scoring grids.
- LOMO thresholds went to the permissive corner almost every fold: MDT where c >= .40, or c >= .30 (Day 3: .20) with
  s_M >= .2 (the lowest b1, about the conditional base rate). Day 1 HIGH: c >= .50 and s_H >= .05 (also near the base
  rate). Maximizing CSI on few events rewarded more MDT / HIGH, so the severity model widened the upper end instead of
  sharpening it.
- Rebuilt vs live, Days 1 / 2 / 3: MRGL+ +.002 / -.002 / -.001, SLGT+ +.003 / +.004 / +.011 (criterion 1 pass); MDT+
  -.004 / -.015 / -.036 (CI lower -.017 / -.029 / -.058: criterion 2 FAIL); false MDT+ 2752 vs 2132 (+29%: FAIL);
  false HIGH 402 vs 235 (FAIL); Day 1 HIGH CSI .037 vs .111 (FAIL). Days 2-3 HIGH removed: 41 live hit cells lost,
  93 live false-HIGH cells gone. Against FFW significant tags the rebuilt MDT+ cells land on sig-near cells slightly
  less often than live (38 / 37 / 32% vs 42 / 38 / 34%).
- Reading: the ingredient signal is real (160) but too weak (conditional AUC about .65 for MDT+) to place MDT better
  than the live chain's coverage-based MDT with remap. The live chain stays the best MDT tool tested. Per the
  pre-registration: recorded, no live change. What survives the rebuild work:
  - the clean-truth lower chain (159, passed);
  - 160's finding that Days 2-3 HIGH has no ingredient signal beyond rainfall;
  - 157c: cool-season impact-scale HIGH 0 / 43;
  - 158: the raw coverage grid scores better HIGH than the live chain at Days 2-3.

## 162 Where do the live impact-scale MDT / HIGH areas go wrong? (descriptive, run 2026-12-13; scripts/s162_placement.py; output/s162_placement.txt)
Context: the forecaster's view (2026-12-13) is that PP-IS is a little hot but legitimate. The model may sit above WPC
when impacts justify it, so the defect to fix is being wrong, not frequency. Scored as areas (8-connected): verified =
PP >= MDT within 2 cells (HIGH areas: PP HIGH); wrong = PP <= SLGT within 2 cells. Days 1-3, 2025-07-02 .. 2026-09-30.
- MDT+ areas 549: verified 295, wrong 254 (Days 1 / 2 / 3 wrong 66 / 93 / 95).
- HIGH areas 150: PP HIGH 20, PP MDT only 74, wrong 56.
- Verified vs wrong (medians):
  | Level | Size, verified vs wrong | Office-driven (not >= threshold without the office factor) | Raw coverage peak | AI peak 6-h / FFG |
  |---|---|---|---|---|
  | MDT+ | 20 vs **4** cells | 43% vs **58%** | .60 vs .49 | .20 vs .18 |
  | HIGH | 8 vs **2** cells | 25% vs **57%** | (no clear difference) | .28 vs .26 |
- Wrong share by region x season, MDT+:
  - cool season: SE 12 / 12, NE 5 / 5, MDWST 6 / 7, Pacific 38 / 76;
  - warm season: West-other 54%, SE 55%, MDWST 46%, NE 30%, Plains 24%.
- Reading: the wrong MDT / HIGH are mostly small isolated spikes made by per-cell multipliers (office, urban) on
  moderate coverage. The truth and the ERO probability are neighbourhood quantities. Intensity does not separate
  right from wrong. The 12/14/26 FL Day 2 HIGH (one cell .72, JAX office factor, cool season) is this pattern.

## 163 MDT / HIGH must hold at neighbourhood scale (pre-registered 2026-12-13, before any number; follows 162)
**Rule (demote-only; MRGL / SLGT untouched; nothing promoted).** f = live chain on the calibrated grid c; fs = the
same chain on c smoothed with a land-normalized Gaussian (sigma s cells). Where f >= .40, the category is min(cat(f),
cat(fs)), with the value capped at the top of that category (.39 / .69). Arms: live; N1 (s = 1); N1.5 (s = 1.5);
N2.5 (s = 2.5, the PP-I smoothing).

**Primary measures (the forecaster's definition of best, as decisions; Days 1-3 summed, 2025-07-02 .. 2026-09-30, PP
v5.3, areas as 162):**
- wrong MDT+ areas and wrong HIGH areas (PP <= SLGT near);
- verified MDT+ areas (PP >= MDT near) and PP-HIGH-verified HIGH areas retained.

**Pass (each arm vs live):**
- (1) wrong MDT+ areas <= 0.7 x live;
- (2) wrong HIGH areas <= 0.6 x live;
- (3) verified MDT+ areas >= 0.9 x live;
- (4) PP-HIGH-verified HIGH areas >= 0.8 x live;
- (5) cell CSI MDT+ and HIGH: day-block bootstrap CI lower bound (rebuilt - live) >= -.01 at each of Days 1-3 for
  MDT+, and >= -.02 for HIGH summed over Days 1-3 (seeds 163, 2);
- (6) cool-season wrong MDT+ areas <= 0.5 x live.

**Selection:** among passing arms, the largest sigma whose verified MDT+ areas are within 2% of the best passing
arm's (prefer the PP scale). None pass -> recorded, no live change.

**Descriptive:** the published 12/01/26 (SoCal) and 12/13/26 (FL Day 2) grids through the same rule (on the site's
calibrated grid fg_imp_pre, approximate: no AIFS / severity rules).

## 163 Result (run 2026-12-13; output/s163_neighbourhood.txt) - NONE PASS, no live change
- Live: MDT+ areas 549 (verified 295 / wrong 254), HIGH areas 150 (PP HIGH 20 / wrong 56).
- N1: MDT+ 203 (139 / 64), HIGH 19 (8 / 2). N1.5: MDT+ 139 (104 / 35), HIGH 5. N2.5: MDT+ 63 (50 / 13), HIGH 1.
- Every arm passes the false-alarm criteria (1), (2), (6) by a wide margin, and every arm fails the retention criteria
  (3), (4), (5). N1 keeps 47% of verified MDT+ areas and 40% of PP-HIGH-verified HIGH areas, and cell CSI MDT+ drops
  .017-.032.
- Published cases (approximate chain): 12/01 Day 1 SoCal HIGH (2 cells) is removed by every arm; 12/14 FL Day 2 HIGH
  is demoted and its MDT kept (N1 24 cells, N2.5 16).
- Reading: smoothing the forecast removes wrong spikes but also removes real peaks. A smoothed forecast is an expected
  field, and PP is a realization, which has peaks. So the neighbourhood scale alone cannot set magnitude; the right
  and wrong upper-end areas do not differ in shape enough for a spatial rule to separate them.

## 164 Two-tier upper end: MDT / HIGH as an impact decision on top of the coverage (pre-registered 2026-12-13, before any number)
Follows PRODUCT_PHILOSOPHY.md. MRGL / SLGT stay the live chain's coverage (capped at .39). MDT / HIGH become a separate
question per cell: given a forecast heavy-rain signal here, will PP reach MDT / HIGH nearby?
- **Rows (forecast side, not truth-conditioned):** the 142 candidate cells (GEFS mean 24-h QPF >= model-climate p90),
  Days 1-3. Truth is s142 truths(): v5-hist 2008-2019, v5-ext 2021-09 .. 2025-07-01, PP backtest after.
- **Features:**
  - 142 rainfall set (14 columns) and the 11 c00 ingredients of 160;
  - object context: candidate cells grouped 8-connected; object size, object max nb_mean, object mean pct_mean,
    object max pwat_nb3 and mflux_nb3;
  - no latitude, longitude or season terms, so the model learns from physics, not location (142 lesson).
- **Targets:** yM = PP >= MDT within 1 cell; yH = PP HIGH within 1 cell.
- **Fit:** LightGBM (LGB_PARAMS, 300 rounds) on 2008-2019; isotonic recalibration on 2021-09 .. 2025-07-01; tested
  once on 2025-07-02 .. 2026-09-30 (the live scoring window).
- **Map:**
  - tier 1 = min(live chain, .39);
  - MDT where tier 1 >= .15 and pM >= .50 ("more likely than not", no tuned threshold), value .40 + .29 x (pM - .5) / .5;
  - HIGH where MDT and pH >= .50 (value .70).
- **Arms:** primary P (as above). Descriptive: P40 (thresholds .40), PR (no ingredients).

**Pass (primary vs live; Days 1-3 summed; areas as 162, verified = PP >= MDT within 2 cells, wrong = PP <= SLGT):**
- (1) share of MDT+ areas verified >= .70 (live .54);
- (2) wrong MDT+ areas <= 0.5 x live;
- (3) verified MDT+ areas >= 0.5 x live;
- (4) wrong HIGH areas <= 0.25 x live, and PP-HIGH-verified HIGH areas >= 0.5 x live;
- (5) reliability: observed yM rate in issued MDT cells >= .45; observed yH in issued HIGH cells >= .40 (if any);
- (6) cool-season wrong MDT+ areas <= 0.5 x live.

MRGL+ / SLGT+ are identical to live by construction (reported).

**Descriptive:**
- reliability table of pM / pH in the test window;
- verified small areas (<= 4 cells) kept;
- results split by flavor (object max CAPE >= 500 J/kg "convective" vs below "stratiform") and by season.

The 12/01 and 12/14/26 cases cannot be run (live sev5 / opi inputs end 2026-11). Pass -> offered to the forecaster
for deployment on judgment. Fail -> recorded; the failing criteria say what is missing.

## 164 Result (run 2026-12-13; scripts/s164_two_tier.py; output/s164_two_tier.txt) - FAIL, no live change
- Rows: 2.03 / 2.03 / 2.02 million candidate cells for Days 1 / 2 / 3; 1.7% without an ingredient file.
- The GEFS-only impact model (fit 2008-2019, isotonic 2021-09 .. 2025-07-01) does not transfer to the test window:
  - pM >= .5 at only 45 / 203 / 0 cells (Days 1-3); pH never reaches .5.
  - Primary P drew 13 MDT+ areas (2 verified, 11 wrong) and no HIGH; P40 drew 35 MDT+ areas (12 verified).
  - Test-window reliability is flat: observed PP >= MDT near is about .18-.30 across all pM bins, and .11 for
    pM .5-.7.
- Criteria (1), (3), (4), (5) FAIL; (2) and (6) pass only because almost nothing is drawn.
- Reading: from GEFS rainfall and c00 ingredients alone, "is this impactful?" cannot be told apart from one ordinary
  heavy-rain cell to the next. Where the live coverage is >= SLGT, PP reaches MDT nearby about 20-25% of the time,
  whatever these inputs say. The upper-end information the live chain does have comes from the Model A coverage and
  calibration, not from GEFS / ingredient features.

### 164b Live chain reliability (descriptive; scripts/s164b_live_reliability.py)
Cells with live value >= .05, Days 1-3, 2025-07-02 .. 2026-09-30. Rates are PP >= SLGT in the cell / PP >= MDT within
1 cell / PP HIGH within 1 cell.

| Live value | Rates (all) | Cells |
|---|---|---|
| .15-.25 | .41 / .11 / .01 | 46,659 |
| .25-.32 | .54 / .17 / .01 | |
| .32-.40 | .58 / .21 / .01 | |
| .40-.50 | .76 / .36 / .05 | 6,447 |
| .50-.60 | .82 / .46 / .07 | 2,443 |
| .60-.70 | .90 / .64 / .16 | 716 |
| >= .70 | .92 / .70 / .26 | 603 |

- Cool season: .40-.50 -> MDT near .29; .50-.60 -> .42; >= .70 -> MDT .56, HIGH 0 (43 cells).
- Days 1-3 look alike.
- Reading: the live MDT range (.40-.70) verifies MDT nearby 36-64% of the time, roughly what an MDT claims. HIGH
  values (>= .70) verify as MDT 70% of the time but as HIGH only 26% (0% in the cool season). So the live upper end is
  roughly honest at MDT, about one category hot at HIGH, and somewhat hot at MDT in the cool season. This narrows the
  problem: the live chain's numbers are not broken overall. The HIGH tier, and the cool-season upper end, overstate.

## 165 Reliability step on the live upper end (pre-registered 2026-12-13, before any number; follows 164b)
The forecaster chose option 2 for HIGH: a confident MDT with a real HIGH rate. 164b found the live MDT range roughly
honest nationally but never verifying in the Southeast cool season (68 cells .40-.60, 0 MDT nearby).

**Rule (acts only on live cells >= .40; MRGL / SLGT unchanged; nothing promoted):**
- P_M = P(PP >= MDT within 1 cell) and P_H = P(PP HIGH within 1 cell), each from an L2-penalized logistic regression
  (sklearn default C = 1) on logit(live value) plus region x season offsets. The penalty shrinks the offsets toward
  the national curve.
  - P_M is fit on cells >= .15; P_H on cells >= .40.
  - Leave-one-month-out over the 15 months 2025-07 .. 2026-09; Days 1-3 pooled, with day as an offset.
- Category: MDT if P_M >= .40, otherwise SLGT (.39). HIGH if P_M >= .60 and P_H >= .25.
- MDT value .40 + .29 x min(1, (P_M - .40) / .30); HIGH value .70.

**Arms:**
- R (primary);
- R70: HIGH needs P_M >= .70 (descriptive);
- RN: national curve only, no region x season offsets (descriptive; shows how much rides on the regional terms).

**Pass (R vs live; Days 1-3 summed; areas as 162):**
- (1) wrong MDT+ areas <= 0.7 x live;
- (2) verified MDT+ areas >= 0.85 x live;
- (3) share of MDT+ areas verified >= live + .05;
- (4) wrong HIGH areas <= 0.5 x live, and PP-HIGH-verified HIGH areas >= 0.6 x live;
- (5) cool-season wrong MDT+ areas <= 0.6 x live;
- (6) cell CSI MDT+: day-block bootstrap CI lower bound (R - live) >= -.01 at each of Days 1-3 (seeds 165, 2).

**Descriptive:**
- the SE cool-season areas;
- a leave-out check: rerun R with the SE cool-season months' SE cells excluded from fitting, showing whether a few
  events drive the result.

Pass -> offered to the forecaster for deployment on judgment. Fail -> recorded, no live change.

## 165 Result (run 2026-12-13; scripts/s165_reliability.py; output/s165_reliability.txt) - FAIL (2), (4), (6); no live change
- The fitted reliability is honest out of sample (leave-one-month-out), live cells >= .40:
  - all: mean P_M .36 vs observed .42;
  - SE cool: .07 vs .00;
  - other cool: .44 vs .40;
  - warm: .35 vs .43.
- The SE cool-season demotion does not depend on those few events. Fitted with SE cool excluded (Rx) or with no
  regional terms (RN), only 10 / 5 of the 68 SE cool cells stay MDT.
- Areas, R vs live:
  - MDT+ 349 / 207 verified / 142 wrong (share .59) vs 549 / 295 / 254 (.54);
  - cool wrong 34 vs 67;
  - HIGH 30 / 3 PP HIGH / 6 wrong vs 150 / 20 / 56;
  - cell CSI MDT+ -.04 to -.05 (CI excludes -.01).
- Criteria: (1), (3), (5) ok; (2) verified 70% of live (needed 85%), (4) PP-HIGH HIGH 3 vs 20, (6) FAIL.
- Reading: relabeling the live field honestly removes wrong MDT / HIGH roughly in proportion to right ones, because
  right and wrong upper-end areas carry the same live values. So the live field fixes a trade-off curve between
  false and verified MDT / HIGH. Any relabeling only picks a point on that curve, and moving the curve needs new
  information (CAM input, for example). Criteria (2) and (4) asked for a near-free gain, which the information does not
  allow. Where to sit on the curve is a product decision for the forecaster (PRODUCT_PHILOSOPHY.md section 4).

## 166 Conservative operating point for MDT / HIGH (pre-registered 2026-12-13, before any number; follows 165)
The forecaster's call on the 165 trade-off: lean conservative like WPC, because crying wolf means colleagues will not
use the first guess to upgrade to MDT; but issue somewhat more than WPC does, not much more and not halfway to PP.

**Rule (demote-only; MRGL / SLGT unchanged):**
- Use the 165 R-arm reliability (P_M, P_H, leave-one-month-out).
- On live cells >= .40: MDT if P_M >= theta_M(day); otherwise SLGT (.39). HIGH if MDT and P_H >= theta_H(day).
- The thresholds are set leave-one-month-out so that the share of days with any MDT (HIGH) matches a fixed frequency
  target: 1.35 x the WPC MDT+ / HIGH day counts of 2025-07 .. 2026-09.
  - MDT days per day: Day 1 .20, Day 2 .08, Day 3 .037.
  - HIGH days: Day 1 .015, Day 2 .005, Day 3 .0026.
  - The targets are a product setting, fixed constants. WPC outlooks are never a model input.
- Values: MDT .40 + .29 x min(1, (P_M - theta_M) / .30); HIGH .70.

**Pass (day-level decisions; Days 1-3; PP within 2 cells):**
- (1) MDT days with PP >= MDT nearby: >= .75 pooled and >= .65 at each lead;
- (2) MDT days with PP <= SLGT nearby: <= .15 pooled, and <= .20 in the cool and warm seasons separately;
- (3) HIGH days: >= .90 with PP >= MDT nearby and >= .35 with PP HIGH nearby (pooled; reported only if fewer than 3
  HIGH days);
- (4) MDT-day counts 1.1-1.7 x WPC's at each lead (the operating point landed where intended).

**Reported, not criteria:**
- the same day-level measures for live and for WPC (context, same-data caveat);
- MDT+ and HIGH areas as 162;
- cell CSI;
- PP MDT / HIGH days caught.

**Descriptive:** the published 12/01/26 Day 1 (SoCal) and 12/13/26 Day 2 (FL) live grids through the final rule
(fitted on all months). Pass -> offered to the forecaster for deployment on judgment. Fail -> recorded.

## 166 Result (run 2026-12-13; scripts/s166_operating_point.py; output/s166_operating_point.txt) - FAIL (1)-(3), no live change
- The operating point landed as intended: MDT days 1.39 / 1.52 / 1.50 x WPC (Days 1-3), 132 vs live 278 vs WPC 92.
  Median thresholds theta_M .54 / .65 / .66.
- Day-level MDT precision (PP >= MDT within 2 cells):

  | | Pooled | Day 1 | Day 2 | Day 3 | Cool |
  |---|---|---|---|---|---|
  | OP | .67 | .65 | .71 | .73 | .50 |
  | live | .68 | .67 | .67 | .70 | .45 |
  | WPC (context, same-data caveat) | .70 | .66 | .74 | .80 | .56 |

  Wrong MDT days (PP <= SLGT nearby): OP .33, live .32, WPC .30.
- PP MDT days caught: OP 89, live 189, WPC 64, of about 448.
- HIGH:
  - OP 12 days, 17% PP HIGH nearby, 92% MDT+ nearby;
  - live 114 days, 14% / 63%;
  - WPC 5 days, all PP HIGH nearby.
  - OP catches 2 of 41 PP HIGH days, live 16, WPC 5.
- Published cases: 12/14/26 FL Day 2 -> no MDT (P_M max .22 vs theta .64). 12/01/26 SoCal Day 1 -> MDT kept on 39 of
  48 cells, HIGH removed (P_H max .13).
- Reading: criteria (1) and (2) were set stricter than WPC's own day-level precision against PP (.70 / .30). Per MDT
  day, the model is about as reliable as WPC at Day 1 and a little below at Days 2-3, at any operating point. Lowering
  the frequency changes the volume of MDT days, not how often each one is right. So "crying wolf" was mostly volume
  (278 MDT days vs WPC 92) plus HIGH (114 days at 14%).
- At HIGH, no relabeling of the live field approaches WPC (fitted P_H stays below about .3, even for 12/01). The HIGH
  tier needs new information. Recorded as FAIL per the pre-registration; whether to deploy the operating point on
  judgment is the forecaster's decision.

## 167 "HIGH potential" flag instead of a model-issued HIGH (pre-registered 2026-12-13, before any number; follows 166)
The forecaster's direction:
- keep MDT as the live chain draws it (a borderline MDT like 12/14/26 FL is acceptable);
- keep a visible signal for real high-end events like 12/01/26 Southern California;
- stop the model claiming HIGH it cannot back up.

**Rule:**
- Live MDT+ cells are unchanged, except live HIGH is shown as MDT (.69).
- A cell is flagged "HIGH potential" where live >= .40 and the 165 R-arm P_H (leave-one-month-out) >= kappa.
- kappa = .10 (primary). The live >= .40 mean P_H is .06; 12/01 CA scores .13 and 12/14 FL .03. kappa .08 and .15
  are descriptive.

**Pass (flag days, Days 1-3 pooled, 2025-07 .. 2026-09; PP within 2 cells of flagged cells):**
- (1) share of flag days with PP HIGH nearby >= .28 (2 x the live HIGH days' .14);
- (2) share with PP >= MDT nearby >= .85;
- (3) flag days <= 40 (rare enough to mean something);
- (4) PP HIGH days caught >= 8 of 41 (half of live's 16);
- (5) cool-season flag days with PP >= MDT nearby >= .70 (if at least 3 such days).

**Reported:** by lead and season; live HIGH and WPC HIGH days for context; the 12/01 and 12/14 published grids (fit
on all months). Pass -> offered for deployment on judgment with live MDT unchanged. Fail -> recorded.

## 167 Result (run 2026-12-13; scripts/s167_high_flag.py; output/s167_high_flag.txt) - FAIL (1), (2), (3), (5); no live change
- kappa .10: 125 flag days, 8% with PP HIGH nearby, 72% with PP >= MDT nearby, 10 of 41 PP HIGH days caught.
  Cool season: 17 days, PP HIGH 0%, MDT+ 65%.
- Other settings: kappa .08 gives 143 days at 8%; kappa .15 gives 73 days at 11%.
- Context: live HIGH 114 days at 14% (16 caught); WPC HIGH 5 days at 100% (same-data caveat).
- Cases: 12/01/26 CA Day 1 flagged on 11 cells (P_H .13); 12/14/26 FL Day 2 not flagged (.03).
- Reading: P_H separates the two cases but not high-end days in general. It is built only from the live value plus
  region, season and day, so it mostly says "warm season and a high live value", which live HIGH already says. With
  the present inputs, no relabeling of the live field (163, 165, 166, 167) finds HIGH-level discrimination. Earning
  HIGH needs new information:
  - CAM input (REFS hindcast) for the convective high end;
  - for the stratiform / AR high end like 12/01, AR-specific inputs (IVT, duration, terrain), not yet tried.

## 168 AR / IVT / duration / terrain inputs for the high end, phase 0 signal test (pre-registered 2026-12-13, before any number)
Forecaster decision after 163-167: keep the live map as is, and work on AR inputs (target case 12/01/26 Southern
California, a stratiform / orographic high-end event). Like 160, this asks first whether the information exists.

**Features (from the c00 ingredient archives refi / opi; 12-h steps f18 .. f126):**
- IVT vector ~ (1/g) sum(q V dp) over 850 / 700 / 500 hPa with dp 225 / 175 / 200 hPa (approximate; no 925 / 1000
  level in the archive).
- Per cell and ERO day (18Z, 06Z):
  - ivt_max;
  - ivt_nb3 (3 x 3 max);
  - ivt_dur: number of 12-h times with 3 x 3 max IVT >= 250 kg/m/s among the 4 times from 12 h before to 12 h after
    the day;
  - upslope_max: max of IVT . grad(median cell elevation), positive part;
  - static relief_log and slope_p90 (s132).

**Test:** the 164 forecast-side rows (GEFS mean 24-h QPF >= model-climate p90), Days 1-3. Targets PP >= MDT / PP HIGH
within 1 cell. LightGBM (LGB_PARAMS, 300 rounds) fit on 2008-2019; tested once on 2021-09 .. 2026-09-30. Models:
A = 164 RIO features; B = A + the IVT set. Paired day-block bootstrap AUC(B) - AUC(A), seeds 168 and 2.

**Gate (signal exists):**
- primary subset West (regions Pacific and WEST other): CI lower bound > 0 at both seeds for HIGH at Day 1 or Day 2,
  or for MDT+ at two of Days 1-3;
- CONUS-wide results reported.

**Descriptive:**
- IVT features for the 12/01/26 CA days (Days 1-3 ahead) vs the 12/14/26 FL Day 2, placed against the historical
  West / SE distributions of PP HIGH vs other rows;
- the West HIGH sample size.

Pass -> phase 1: build the AR term into the upper end (separately pre-registered). Fail -> recorded; the CA-type HIGH
then waits for other inputs.

## 168 Result (run 2026-12-13; scripts/s168_ivt.py; output/s168_ivt.txt) - PASS (via MDT+); no HIGH signal
- IVT features built for all rows (0 missing).
- MDT+ gains, AUC(B) - AUC(A):

  | | Day 1 | Day 2 | Day 3 |
  |---|---|---|---|
  | West | +.004 (CI lo +.001) | +.009 (+.004) | +.010 (+.003) |
  | CONUS | +.008 (+.005) | +.012 (+.009) | +.013 (+.010) |

  These are the largest and most consistent gains any added input has shown in these tests, and they grow with lead.
- HIGH: no gain. West Day 1 / 2 / 3: -.001 / +.008 (CI lo -.001) / -.001; CONUS +.002-.003, CIs straddle 0.
  - The West HIGH sample is very small: 139-146 positive rows in 2008-2019, a handful of events.
  - Row AUC for HIGH is already .97-.99, so precision, not ranking, is the HIGH problem.
- Cases (max over region land cells):
  - 12/01/26 CA, Days 3 / 2 / 1: IVT 878 / 945 / 904, duration 4 / 4 / 3, upslope 7256 / 7403 / 7028. West PP-HIGH
    rows: median IVT 507 (p90 911), upslope 992, against 165 / 349 / 160 for other West rows.
  - 12/14/26 FL Day 2: IVT 1668 (above the SE PP-HIGH p90 of 1455), upslope 1750 (SE PP-HIGH median 200).
  - So by these features both cases look like their regions' high-end history; IVT does not settle the FL case.
- Per the gate, signal exists, so phase 1 follows: does it move the 165 trade-off curve?

## 169 Does IVT move the MDT trade-off curve of the live map? (phase 1; pre-registered 2026-12-13, before any number)
165 showed the live field fixes a false-vs-verified MDT trade-off; only new information can move it. 168 found IVT
information for MDT+.

**Method:** the 165 reliability set-up on live cells >= .15, leave-one-month-out, 2025-07 .. 2026-09, Days 1-3.
- R: penalized logistic on logit(live) + region x season + day offsets (= 165).
- RI: R + log1p(ivt_nb3 / 100), ivt_dur, log1p(upslope_max / 100) from 168.
- Curve: on live cells >= .40, MDT where P_M >= theta, otherwise SLGT (demote-only), for theta = .20, .22, ..., .80;
  for each theta, count wrong and verified MDT+ areas (as 162).

**Pass:** RI's curve lies above R's, both conditions:
- (1) at R's 165 operating point (theta .40), RI reaches at least 10% more verified areas at the same or fewer wrong
  areas (curves linearly interpolated in wrong-area count);
- (2) at that point RI has at least 15% fewer wrong areas at the same or more verified areas.

**Descriptive:**
- HIGH: P_H with the same added terms; flag days at kappa matched to the 167 volume (125 days) and their PP HIGH
  rate (167 had .08);
- the 12/01 CA and 12/14 FL published grids under RI at theta .40.

Pass -> RI becomes the candidate reliability step for a later deployment decision. Fail -> recorded.

## 169 Result (run 2026-12-13; scripts/s169_ivt_curve.py; output/s169_ivt_curve.txt) - FAIL, no live change
- Brier on live cells >= .40: P_M .2326 (R) vs .2309 (RI); P_H .07803 vs .07932.
- Curves overlap. At R's theta .40 point (142 wrong, 207 verified), RI reaches 208 verified at 142 wrong (needed 228)
  and 141 wrong at 207 verified (needed 121).
- HIGH flag at the 167 volume (125 days): PP HIGH nearby .08 for both R and RI.
- Cases under RI at theta .40: 12/01 CA keeps MDT on 42 of 48 cells at Day 1 (46 / 53 at Day 3, 25 / 34 at Day 2),
  P_H max .13; 12/14 FL Day 2 drops to SLGT (P_M max .21).
- Reading: the IVT information that helped the GEFS-only rows in 168 is already carried by the live coverage (Model A
  and calibration), so it does not move the live trade-off curve. With 163-169, the 0.5-degree global-ensemble
  information is used up at the upper end. The CA-type HIGH and the convective high end need information of a
  different kind: CAM input (RRFS / REFS hindcast), or impact-side inputs such as burn scars and soil state. Live map
  unchanged per the forecaster's decision.

## 170 Does antecedent soil moisture move the MDT trade-off curve of the live map? (pre-registered 2026-12-13, before any number)
Sections 93-95 tested CPC soil moisture only as a coverage input (no pass). Here it is tested as information for the
MDT decision.
- **Method:** identical to 169 with the IVT terms replaced by CPC soil-moisture percentile terms (init - 2 days, vs
  2015-2024 within +-15 days; scripts/cpc_soil.py): pct / 100 and dry = pct < 20.
- **Pass:** criteria (1) and (2) of 169 against R.
- **Descriptive:**
  - the SE cool-season live cells >= .40: the soil percentile distribution and P_M under RS vs R;
  - the HIGH flag at the 167 volume.

The 12/14/26 case cannot be scored (the soil archive ends 2026-10-04; the live file can be fetched for display only).

## 170 Result (run 2026-12-13; scripts/s170_soil_curve.py; output/s170_soil_curve.txt) - FAIL, no live change
- Curves overlap with R. At 142 wrong, RS reaches 206 verified (needed 228); at 207 verified it has 139 wrong (needed
  121).
- P_M Brier .2331 vs .2326; HIGH flag at the 167 volume: .09 vs .08 PP HIGH nearby.
- SE cool-season live MDT cells (68) sat on very dry soils: percentile quartiles 6 / 11 / 17. That fits the
  forecasters' "heavy rain on dry ground" explanation, but the region x season term already captures it (P_M .069
  either way; observed 0).
- Reading: antecedent soil adds nothing to the live MDT decision beyond region and season; FFG and the coverage already
  carry most of it (as 94-95 found for coverage). The run header printed "Section 169" (copied script); corrected in the
  output file and the script.

## 171 Is the upper-end trade-off partly a truth artifact? CREST streamflow as an evaluation-only truth (pre-registered 2026-12-13, before any number)
165-170 found that right and wrong live MDT / HIGH areas carry the same values. That could be real, or partly because
PP-IS (built from warnings and reports) labels the upper end noisily. An independent, physically based truth can
tell the two apart. This is evaluation only: nothing is trained on it.

**Data:**
- MRMS FLASH CREST maximum unit streamflow (public AWS archive, from 2020-10), hourly snapshots 13Z .. 12Z of each ERO
  day, 2025-07-02 .. 2026-09-30.
- Each 0.5-degree cell takes the max over its 1-km pixels and the 24 hours (m3/s/km2).
- data/processed/crest_usf/usf_<date>.npz; raw files are not kept.

**CREST-PP (CP):**
- the PP recipe on streamflow: impact cells I_c = cell max >= U;
- probability = the land-normalized Gaussian (sigma 2.5, s124 gauss) of I_c;
- categories at .05 / .15 / .40 / .70 (no severity rule).
- U is set once so that the window's total CP >= MRGL cell count equals PP v5.3's >= MRGL count (frequency-matched; no
  physical threshold chosen by eye).

**Measures (Days 1-3; areas as 162; PP = PP v5.3):**
- (a) Agreement between the truths: day-level MDT+ and HIGH days (2 x 2 tables); for live MDT+ areas, the share of
  PP verdicts (verified / wrong) that CP reproduces.
- (b) Live MDT+ areas scored against CP: share verified, share wrong.
- (c) The 165 R-arm trade-off curve scored against CP.

**Pre-declared reading:**
- "Partly a truth artifact" if both:
  - live MDT+ share verified is >= .10 higher under CP than under PP;
  - >= 30% of live MDT+ areas that are wrong under PP are verified under CP.
- "Trade-off is real" if CP reproduces >= 70% of PP's verified / wrong verdicts on live MDT+ areas and the shares
  verified differ by < .05.
- Anything else is "mixed", reported as such.

**Descriptive:** SE cool-season live MDT areas under CP; the 12/01/26 CA and 12/14/26 FL days (pulled through
2026-12-15 when available).

## 171 Result (run 2026-12-13; scripts/crest_usf_pull.py, scripts/s171_crest_truth.py; output/s171_crest_truth.txt) - MIXED (pre-declared label)
- Data: 529 days of CREST pulled, 24 hourly files each, 0 problems. U = 3.90 m3/s/km2 (CP >= MRGL cells 117,219 vs PP
  114,336).
- The truths agree on where rain mattered but not on the upper end:
  - SLGT+ days: PP 294, CP 319, both 268.
  - MDT+ days: PP 151, CP 61; cells 4,439 vs 1,166.
  - HIGH days: PP 14, CP 1.
  - Streamflow exceedances are spatially scattered at 1 km, so the PP recipe rarely builds MDT / HIGH density from them.
- Live MDT+ areas (549):
  - under PP 295 verified / 254 wrong; under CP 122 / 427; verdict agreement .65.
  - **Only 9 of the 254 PP-wrong areas (4%) verify under CP.** By streamflow the wrong areas are also wrong; PP is not
    mislabeling them.
  - 182 of 295 PP-verified areas are not verified under CP; that mostly reflects CP's much rarer MDT (scale), not a
    verdict on the areas.
- Splits:
  - cool season: CP verifies 3% (CREST barely registers cool-season events here);
  - SE cool (12 areas): PP 0 verified, CP 3 of 12 (.25).
- The 165 curve under CP is lower throughout (share verified .23-.49 vs .55-.75), with the same shape.
- Cases: 12/01/26 CA reaches CP SLGT at most in the West (max unit streamflow 40 m3/s/km2, but isolated), so a
  streamflow truth would not have labeled the LA area HIGH; this matches the WPC review's note that FLASH's strongest
  signals were elsewhere.
- Reading: there is no sign that the false-alarm side of the trade-off is a PP artifact; wrong areas are wrong by both
  truths. CREST with the PP recipe cannot serve as an MDT / HIGH truth (scale mismatch). Not pursued further as a
  truth; the data stay for case review.

## 172 Do HRRR rate and FFG exceedance separate right from wrong live MDT areas? (pre-registered 2026-12-13, before any number)
**Question:** sections 165-171 found that verified and wrong live MDT+ areas carry the same live values, and that no
0.5-degree global-ensemble input (IVT, duration, upslope, soil) moves the trade-off. HRRR is the only CAM input the
live chain has. Does its rainfall rate or FFG exceedance separate verified from wrong live MDT+ areas, beyond the live
value itself? No retraining; the areas are the ones already scored in 165-171.

**Decision rule (set by the forecaster before the run):** if HRRR does not separate them, the upper end has reached the
limit of what the inputs carry; ship the 166 operating point and Enhanced.

**Scope:** Day 1 only. The HRRR set (time-lagged 18Z D-1 + 00Z D, `v20_inputs_2run`) covers only the Day 1 window;
Days 2-3 have no CAM input. Window 2025-07-02 .. 2026-09-30, live chain as in 171 (Candidate C + shadow rules), truth
PP v5.3. Areas: 8-connected live cells >= .40; verified = PP >= MDT within 2 cells, wrong = PP <= SLGT within 2 cells
(as 162-171).

**Area features** (max over the area dilated by 1 cell, to allow placement error): `hrrr_pk1` (peak 1-h rate, cell
max), `hrrr_pk3`, `hrrr_tot`, `r_hrrr_pk1`, `r_hrrr_pk3`, `r_hrrr_tot` (ratios to FFG 1/3/6 h), `p_hrrr_n5`.
Baseline: logit(area max live value), log(size), cool-season flag.

**Tests:**
- (a) Univariate AUC (verified vs wrong) for each feature, 95% CI from 1000 day-block bootstraps.
- (b) Area logistic, leave-one-month-out: baseline vs baseline + all HRRR features (standardized, C = 1). AUC gain
  with day-block bootstrap CI (1000 draws, seeds 0-2 reported).
- (c) Operating check: demote (to .39) areas whose out-of-fold (b) probability is below the threshold that removes 30% of
  wrong areas; count verified areas lost, for the HRRR model and the baseline model.

**PASS** (all of):
1. (b) AUC gain >= .05 with the bootstrap 95% lower bound > 0, in all three seeds;
2. (c) at 30% of wrong areas removed, the HRRR model loses <= 10% of verified areas and at least 10 fewer verified
   areas than the baseline model at the same 30%.

Otherwise FAIL. HIGH (live >= .70 Day 1 areas vs PP HIGH) is descriptive only (too few cases). Descriptive cases:
12/01/26 CA and 12/14/26 FL if live HRRR files exist.

## 172 Result (run 2026-12-13; scripts/s172_hrrr_areas.py; output/s172_hrrr_areas.txt) - FAIL
- Day 1, 396 grids: 169 live MDT+ areas, 103 verified / 66 wrong; all have HRRR.
- (a) Univariate AUCs are weak (CIs mostly near .5 at the low end): live max value .54, log size .65, `hrrr_pk1` .62,
  `r_hrrr_pk1` .63, `p_hrrr_n5` .63, `hrrr_pk3` .60, `r_hrrr_pk3` .58, `hrrr_tot` .53, `r_hrrr_tot` .50. Verified areas
  have somewhat higher peak 1-h rates (median 69 vs 57 mm) but they are also larger, and size carries the same signal.
- (b) Leave-one-month-out: baseline (live value, size, season) AUC .614; + HRRR .566; gain -.048 (95% CI about
  [-.11, +.01], all three seeds). Criterion 1 fails.
- (c) Removing 30% of wrong areas loses 26/103 verified with the baseline and 24/103 with HRRR. Criterion 2 fails.
- Descriptive, HIGH: 80 live Day 1 HIGH areas, 8 with PP HIGH nearby; those 8 have higher HRRR peak rates (1-h median 96
  vs 67 mm; 3-h ratio to FFG .72 vs .49). Too few to act on; noted for the REFS era.
- Reading: HRRR's rate and FFG exceedance do not separate right from wrong live MDT+ areas beyond the live value and
  size (HRRR is already an input to the coverage model). With 165-171, the upper end has reached the limit of what the
  current inputs carry. Per the forecaster's pre-set rule: ship the 166 operating point and Enhanced.

## 173 Deployment: the 166 MDT / HIGH operating point and Enhanced groundwork (2026-12-13, deploy on judgment)
- Basis: 166 failed its own pre-registered criteria (they were stricter than WPC's day precision vs PP), but sections
  165-172 show the inputs cannot tell right from wrong upper-end areas, so the upper end is a frequency choice. The
  forecaster's rule before 172: if HRRR does not separate them, ship 166 and Enhanced. 172 failed, so both ship. Stated
  plainly: this is a deployment on judgment, not on a passed test.
- What changes: the impact-scale layer (the default map), Days 1-3, last step (`scripts/op166.py`,
  `models/op166.json`, called from `scripts/live_impact_overlay.py` for the 00Z run and the 16Z / ~17Z updates).
  Coverage (MRGL / SLGT) and Days 4-5 are unchanged; the issued coverage first guess is unchanged.
- Final fit on all 1164 Day 1-3 grids (2025-07-02 .. 2026-09-30): theta_M .535 / .659 / .682 (166 leave-one-month-out
  medians .54 / .65 / .66); theta_H .348 / .315 / .835. In-sample MDT days 79 / 31 / 14 of 396 / 386 / 382; HIGH days
  6 / 3 / 4 (166 out-of-fold: 132 MDT days, 12 HIGH days).
- Expected (166 backtest): MDT days 278 -> ~130 at the same share verified (.67 vs live .68, WPC .70 in context);
  wrong MDT days fall with them; HIGH from 114 days at 14% HIGH nearby to ~12 at 17%; cool-season Southeast MDT
  mostly removed (12/14/26 FL Day 2 -> SLGT); 12/01/26 SoCal MDT kept, HIGH lost.
- Parity: on 10 archived runs (copies) the live output equals `op166.apply` on the saved `pre166` field (float32
  rounding only); Days 4-5 carry no `pre166` and are unchanged; any failure in the step falls back to the unchanged
  layer and is logged in `meta_impactov.json` ("op166").
- Enhanced: `ero/categories.py` merged; `ENH_LOW` stays None (off) until WPC publishes a numeric definition, so no
  output changes. Map export identical with it off (build time and code-hash key only).
- Rollback: create `models/OP166_OFF` (then `run_health write` and re-upload the static bundle); the previous field is
  `pre166` in every Day 1-3 `day{d}_impactov.npz`.
- **Rolled back the same night (2026-12-13, forecaster decision; `models/OP166_OFF`, static bundle re-uploaded before
  the first night used it).** A replay found 166 removed the 12/06/26 Tennessee MDT at Days 2 and 1 (57 and 70 cells;
  P_M about .30 vs theta .66 / .54); WPC never issued MDT and the event verified MDT. Backtest: real MDT days (PP MDT+
  nearby) caught 189 live vs 82 with 166; those where WPC had no MDT 132 vs 51; with a PP HIGH 28 vs 16. The 107 lost
  were mostly Days 2-3 warm-season Midwest / Plains / Northeast, 65 with PP MDT areas of 20+ cells. With precision
  unchanged (.67 vs .68), 166 removed hits and false alarms at the same rate, including most of the MDTs that beat WPC,
  which the forecaster values most. The impact layer is back to its pre-166 values; `scripts/op166.py` stays dormant.

## 174 Are MRGL / SLGT too large in low-instability, rain-under-FFG setups? (pre-registered 2026-12-14, before any number)
**Why:** live 12/14/26 Day 2: impact-scale MRGL on ~200 cells and SLGT on 32 over the Mid-Atlantic / NC-VA where WPC
had MRGL on 18, with CAPE ~60 J/kg and peak 6-h QPF ~.2 x FFG. Out of sample (125, Oct-Nov 2026) the impact layer's
MRGL / SLGT CSI is level with or below WPC's, while its overall MRGL area is not larger than PP's (bias .84), which
points to placement by regime rather than overall size.

**Regime (fixed before this test; section 72 / `scripts/support72.regime_of`):** R = GEFS c00 day-max CAPE < 250 J/kg
and peak 6-h QPF < 0.5 x 6-h FFG, the peak being max(AIFS ENS, AIGEFS) (`r_aifs_pk6`, `r_ag_pk6` in
`v20_inputs_2run`); O = everything else with both inputs present.

**Data:** live impact-layer chain (as 165-172; leave-one-month-out calibration), Days 1-3, 2025-07-02 .. 2026-09-30,
truth PP v5.3; land cells with both regime inputs.

**Measures, per day and pooled, for MRGL+ (>= .05) and SLGT+ (>= .15):**
- area bias = forecast cells / PP cells at that level, within R and within O;
- verification rate = share of forecast cells with PP at that level or above within 1 cell, in R vs O;
- WPC's issued categories scored the same way (context only).
- 95% CIs from 1000 day-block bootstraps (seeds 0-2).

**Pre-declared reading:** "over-forecast in R" if, pooled over Days 1-3, for both MRGL+ and SLGT+:
1. the area bias in R has a 95% lower bound > 1.25 in all three seeds, and
2. the verification rate in R is <= 0.75 x the rate in O.
"Not over-forecast" if the R bias upper bound < 1.25 for both levels. Otherwise "mixed".
Splits reported: cool / warm season, East (NE, SE, MDWST) / Plains / West.

**Consequence:** "over-forecast" -> a separate pre-registered refit of the impact calibration with CAPE and the
QPF / FFG ratio as inputs (no new area rule). "Not over-forecast" -> large R areas are earning their place; no change.

## 174 Result (run 2026-12-14; scripts/s174_regime_r.py; output/s174_regime_r.txt) - MIXED (pre-declared label)
- 1164 Days 1-3 grids, all with regime inputs.
- **MRGL+:**
  - In R: bias 1.34 (95% CI about [1.25, 1.43], lower bound not > 1.25 in all seeds), verification .51.
  - In O: bias 1.39, verification .63.
  - The impact layer's MRGL is about a third larger than PP's everywhere, not specifically in R. R cells verify less
    often (.51 vs .63; ratio .81, above the .75 line).
  - WPC in the same R cells: bias 1.68, verification .40.
- **SLGT+:**
  - In R: bias .88 (CI [.77, 1.01]), verification .56.
  - In O: bias .82, verification .64.
  - Not too large in R; slightly small. WPC in R: bias 1.02, verification .41.
- **Weakest spot: East cool season in R.**
  - MRGL+: bias 1.55, verification .41, the same as WPC there (1.55 / .37).
  - SLGT+: bias .51, verification .41 (WPC .67 / .26).
  - Low verification in this regime is shared with WPC, not model-specific.
- **Other splits:**
  - Warm-season West R SLGT runs large (1.42, verification .45).
  - Cool-season West R is well sized (MRGL .92, verification .67).
- **Reading:**
  - Over the backtest, impact-layer MRGL / SLGT in regime R are not larger than WPC's and verify more often.
  - The 12/14 Mid-Atlantic map (model much larger than WPC) is a case, not the average pattern.
  - MRGL broadness (bias ~1.35) is general.
  - The calibration refit is not triggered.
- **Caveats:**
  - PP is built from the impact data the model is calibrated to, which favours the model in these comparisons.
  - The out-of-sample Oct-Nov 2026 period (where MRGL / SLGT CSI was level with or below WPC) is not in this backtest.

## 174b Descriptive follow-up: low-instability MRGL / SLGT this fall vs last fall (run 2026-12-14; scripts/s174b_recent_r.py; output/s174b_recent_r.txt)
- **Why:** 174 ended at 2026-09-30; the forecaster has noticed large MRGL / SLGT in low-instability, rain-under-FFG
  setups recently. Not pre-registered; descriptive only, no change can come from it.
- **Data:**
  - 2026: published impact layer, WPC 08Z and PP from the public map JSONs (Oct 14 .. early Dec, 174 Day 1-3 grids; recent
    PP days may be preliminary).
  - 2025: the backtest chain on the same calendar window (171 grids).
  - Low-CAPE = GEFS c00 day-max CAPE < 250 J/kg (the QPF / FFG ratio is not archived locally for every recent run).
- **Result:** cells "size / verified", where size is forecast cells / PP cells and verified is the share of forecast
  cells with PP at that level within 1 cell.

  | Area, setup, level | 2025 model | 2025 WPC | 2026 model | 2026 WPC |
  |---|---|---|---|---|
  | East low-CAPE, MRGL+ | 3.64 / .23 | 5.99 / .19 | 1.77 / .39 | 1.60 / .43 |
  | East low-CAPE, SLGT+ | .97 / .17 | 2.82 / .32 | 1.00 / .48 | .74 / .58 |
  | All regions low-CAPE, MRGL+ | 1.33 / .50 | 1.74 / .39 | 1.30 / .51 | 1.43 / .50 |
  | All regions other setups, MRGL+ | 1.32 / .55 | 1.56 / .57 | 1.06 / .69 | 1.03 / .70 |

- **Reading:**
  - The forecaster's impression holds, modestly and only in the East low-instability setup: this fall the model's
    MRGL / SLGT there run larger than WPC's (MRGL 1.77 vs 1.60; SLGT 1.00 vs .74) and verify less often (.39 vs .43;
    .48 vs .58).
  - Last fall the model was smaller than WPC there and verified more often.
  - The model itself has hardly changed between the falls in size or verification (all-region low-CAPE MRGL 1.33 / .50
    vs 1.30 / .51); WPC drew much tighter areas this fall. Year-to-year weather differences are large.
  - Other setups: the model and WPC are about level in 2026.
  - About 60 days and few systems per fall: indicative only.
- **Next:** re-check at the end of the cool season (2027-03-31) with a pre-registered rule. If East low-instability
  MRGL / SLGT verification is still below WPC's, refit the impact calibration with CAPE and the QPF / FFG ratio as
  inputs (archive the ratio inputs for every run until then).

## 174c Descriptive: why low-instability Mid-Atlantic / Northeast MRGL shrinks at Day 1 (run 2026-12-14; scripts/s174c_mrgl_line_lead.py; output/s174c_mrgl_line_lead.txt)
- **Why:** the forecaster sees large MRGL / SLGT in low-instability, rain-under-FFG Mid-Atlantic / Northeast setups at
  Days 2-5 that relax by Day 1. Descriptive only, not pre-registered.
- **Data:** published maps for valid 2026-10-16 .. 12-14; cells in 35-45.5N, 69-81.5W with GEFS c00 day-max CAPE < 250.
- **Cells by lead, summed over 59 valid dates:**

  | Field | Level | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 |
  |---|---|---|---|---|---|---|
  | Impact layer (published) | MRGL+ | 441 | 599 | 551 | 605 | 627 |
  | PP | MRGL+ | 426 | 439 | 429 | 426 | 460 |
  | Impact layer (published) | SLGT+ | 124 | 129 | 101 | 51 | 15 |
  | PP | SLGT+ | 89 | 96 | 97 | 97 | 96 |

  - Day 1 MRGL is about PP's size; Days 2-5 run 1.25-1.45x PP. SLGT has no Day 1 relaxation.
- **Mechanism:**
  - Nearly all of the extra MRGL comes from the MRGL-line rule (`M(t)`, 115b: cells from .025 to .05 raised to MRGL,
    one t for all leads, chosen on the old truth against WPC's MRGL+ POD).
  - Cells it adds: Day 1 +101 (on 311 pre-rule cells), Day 2 +292, Day 3 +278, Day 4 +502, Day 5 +439.
  - The coverage guard adds 4-29 per lead.
  - Longer-lead impact probabilities are flatter, so more cells fall in the .025-.05 band and the rule promotes them.
  - At Day 1 the field is sharper (HRRR in the base, shorter lead), so the rule adds less.
- **Candidate (needs its own pre-registration):** a lead-dependent MRGL line, chosen per lead to match PP's MRGL+
  frequency on the backtest, with an MRGL+ CSI non-inferiority check.

## 175 Lead-dependent MRGL line (pre-registered 2026-12-14, before any number)
**Why:** 174c found that the MRGL-line rule (`M_t` = .025 for every lead; cells from t up to .05 raised to MRGL) adds
far more MRGL at Days 2-5 than at Day 1. Low-CAPE Mid-Atlantic / Northeast MRGL is about PP-sized at Day 1 and
1.25-1.45x PP at Days 2-5. The line was chosen once (115b) on the old truth against WPC's MRGL+ detection rate, and
never by lead.

**Candidates:** per lead d = 1..5, t_d in {.010, .015, .020, .025, .030, .035, .040, .045, .050}. .050 means no
promotion; .025 is live. Everything else in the chain is unchanged.

**Data:**
- backtest 2025-07-02 .. 2026-09-30, Days 1-5, live impact chain (leave-one-month-out calibration, `s157_preds` C0);
- truth PP v5.3; land cells.

**Selection (per lead):**
- Day 1 keeps .025 (judged about right; it is the reference).
- For Days 2-5, t_d is the candidate whose pooled MRGL+ area bias vs PP (forecast cells / PP cells) is closest to the
  Day 1 bias at .025; on a tie within .02, the value nearer .025 wins.

**PASS** (all of):
1. MRGL+ cell CSI vs PP at the chosen t_d is >= live CSI - .005 at every changed lead (day-block bootstrap lower bound
   of the difference > -.010, seeds 0-2).
2. Pooled Days 2-5 MRGL+ CSI is not lower than live.
3. SLGT+ and above are unchanged (by construction; checked).

**Reported:**
- MRGL+ POD and bias by lead, live vs chosen, with WPC's issued MRGL+ POD as context (Days 1-3);
- the East low-CAPE (< 250 J/kg) subset;
- a descriptive approximation on the fall 2026 published maps, from the pre-rule field at 1% precision.

**If PASS:** offer the forecaster the per-lead lines as a narrow change to `models/impact_overlay.json`
(`M_t_day`), deploy on judgment with docs. **If FAIL:** record it; no change.

## 175 Result (run 2026-12-14; scripts/s175_mrgl_line.py; output/s175_mrgl_line.txt) - PASS
- 1899 grids (Days 1-5). The identity (final field for any t = rule-off chain with t .. .05 raised) matched the full
  chain on 48 of 48 sampled grids; SLGT+ is unchanged by the rule.
- Live MRGL+ bias vs PP grows with lead: 1.24 / 1.42 / 1.48 / 1.60 / 1.76 (Days 1-5).
- Chosen lines (matching Day 1's 1.24): Day 1 .025 (kept), Day 2 .030, Day 3 .035, Day 4 .035, Day 5 .040.
- Criterion 1, MRGL+ CSI at every changed lead, with the bootstrap 95% lower bounds of the difference in brackets:
  - Day 2: .411 -> .413 ([-.001]);
  - Day 3: .392 -> .394 ([-.000]);
  - Day 4: .362 -> .368 ([+.002]);
  - Day 5: .336 -> .341 ([-.000]).
  - Every lead clears the line in all three seeds.
- Criterion 2: pooled Days 2-5 MRGL+ CSI .3736 -> .3788.
- Bias Days 2-5 -> 1.24 / 1.23 / 1.24 / 1.24.
- MRGL+ POD falls: .70 -> .65 (Day 2), .70 -> .63 (Day 3), .69 -> .60 (Day 4), .69 -> .57 (Day 5). WPC's MRGL+ POD
  for context: .64 (Day 2), .59 (Day 3).
- East low-CAPE: bias 1.51 / 1.61 / 1.83 / 2.11 -> 1.28 / 1.27 / 1.27 / 1.31, CSI equal or up.
- Fall 2026 published maps (approximate; the pre-rule field is stored at 1% precision, too coarse to resolve .025 vs
  .030):
  - bias Day 3 1.30 -> 1.09, Day 4 1.40 -> .97, Day 5 1.46 -> 1.14;
  - CSI Days 2, 3 and 5 up slightly, Day 4 .353 -> .340.
- Reading: one MRGL line for all leads made long-lead MRGL progressively too broad. Per-lead lines make the MRGL area
  consistent with Day 1 at equal or better CSI, at the cost of some MRGL detection at Days 3-5. Offered to the
  forecaster as a narrow change (`M_t_day` in `models/impact_overlay.json`).
- **Deployed 2026-12-14 (forecaster OK):** `rules.M_t_day` in `models/impact_overlay.json` (read by
  `scripts/impact_overlay.rules`; falls back to `M_t` .025 when absent). Applies to the 00Z impact layer and the 16Z /
  ~17Z updates.
- **Parity on copies of 10 archived runs (old vs new config):** Day 1 identical; every other difference is a cell the
  old line promoted to exactly .05 that now keeps its value (.025 up to the new line); nothing else changed.
- **MRGL+ cells removed on those Oct-Nov runs:** Day 2 15%, Day 3 12%, Day 4 34%, Day 5 40%.
- **Rollback:** delete `M_t_day` from the config (previous file kept locally), then `run_health write` and re-upload
  the static bundle.

## 176 Regime-dependent MRGL line (pre-registered 2026-12-16, before any number)
**Why:** the forecaster has seen the same case several times this fall: a broad Day 1-3 MRGL in the East with light
to moderate rain (~.7 in / 24 h), peak 6-h rain ~20% of FFG and almost no CAPE (e.g. Day 1 valid 2026-12-16,
Pennsylvania to Maine, where WPC had nothing). Flooding there is not impossible, but not MRGL-likely. On that day 50
of the 64 MRGL cells came only from the MRGL-line rule (calibrated 2.5-5% raised to 5%). 174 found MRGL in regime R
verifies worse than elsewhere (.51 vs .63) at about the same size; 175 left the Day 1 line at .025.

**Change tested:** in regime R cells only (`support72.regime_of`: GEFS c00 day-max CAPE < 250 J/kg and
max(AIFS ENS, AIGEFS) peak 6-h rain < .5 x FFG6), the MRGL line is t_R instead of the lead's live line. Outside R
nothing changes. Days 1-3 only (the regime inputs exist only there; Days 4-5 already have the higher 175 lines).

**Candidates:** t_R = max(lead line, x), x in {.030, .035, .040, .045, .050}. x = .050 means no MRGL promotion in R.
Live: Day 1 .025, Day 2 .030, Day 3 .035 everywhere.

**Data:**
- backtest 2025-07-02 .. 2026-09-30, Days 1-3, live impact chain incl. the 175 per-lead lines (leave-one-month-out
  calibration, `s157_preds` C0);
- truth PP v5.3; land cells; grids without regime inputs keep the live chain.

**Selection:** among candidates meeting criterion 1, the one with the highest pooled Days 1-3 MRGL+ CSI; within .001
of the best, the higher x wins (fewer weak MRGLs; the forecaster prefers that).

**PASS** (all of):
1. Pooled Days 1-3 MRGL+ CSI vs PP >= live - .002, and >= live - .005 at each of Days 1-3; day-block bootstrap
   (seeds 0-2) lower bound of the pooled difference > -.010.
2. In regime R, the share of MRGL+ cells within 2 cells of PP MRGL+ (verification) rises.
3. SLGT+ unchanged (by construction; checked).

**Reported:**
- MRGL+ bias / POD / CSI by lead, all cells and East-R cells, live vs chosen; WPC issued MRGL+ in R as context;
- the cool season (Oct-May) and warm season separately;
- PP MRGL+ cells in R lost from our MRGL (missed events), by region.

**If PASS:** offer the forecaster the regime line as a narrow config change (the live layer would need the CAPE and
ratio grids the map already computes). **If FAIL:** record it; no change.

## 176 Result (run 2026-12-16; scripts/s176_regime_mrgl.py; output/s176_regime_mrgl.txt) - PASS
- 1164 Days 1-3 grids; identity check 0 mismatches on 30 grids; all grids had regime inputs; SLGT+ unchanged.
- **Pooled Days 1-3 MRGL+ CSI** (live .4131): x .030 .4134, .035 .4141, .040 .4143 (best), .045 .4137, .050 .4134.
  All five candidates meet criterion 1. By lead, the largest drop is -.0010 (Day 3 at .050).
- **Selection as pre-declared:** all five are within .001 of the best, so the highest x wins: **x = .050** (no MRGL
  promotion in regime R).
- **Criterion 2:** R-cell MRGL+ verification .614 -> .672 (WPC issued MRGL+ in R, context: .485). PASS.
- **Size:** MRGL+ bias Days 1-3 1.24 -> 1.14 (cool season 1.17 -> 1.03); POD .65 -> .63.
- **East R cells** (CSI / bias / POD), live -> .050:
  - Days 1-3: .309 / 1.27 / .53 -> .295 / .85 / .42;
  - cool season: .244 / 1.35 / .46 -> .234 / .88 / .36;
  - at x = .040 instead: .305 / 1.01 / .47.
- **PP MRGL+ cells in R no longer covered at .050:** West other 3324, Midwest 2116, NE 1386, Plains 1294, SE 795,
  Pacific 683 (fewer than half at .040).
- **Reading:** the rule settles the choice at .050, but the .001 tie band was wider than every difference between
  candidates, so in effect it picked the most aggressive line. .050 swings East R MRGL from 1.27x PP to .85x
  (under-forecast). .040 has the best CSI and leaves East R at about PP size. Both are offered to the forecaster
  with that trade stated; no live change without the forecaster's OK.

**176 forecaster decision and deploy (2026-12-16).** The forecaster's rule for MRGL / SLGT: the most accurate option
is the best one (MDT / HIGH come down to impacts). So **x = .040** (best pooled CSI), not the tie-break pick .050.
- **Live CAPE check** (`python -m scripts.s176_regime_mrgl live`; output/s176_regime_mrgl_live.txt): the live layer
  reads CAPE from `data/processed/ingr_inputs` (GEFS mean CAPE, max over the day), not the c00 two-time CAPE above.
  The two agree on 94% of cells at CAPE < 250. Rerun with the live CAPE: .040 still has the best pooled CSI (+.0013;
  Days 1-3 +.0025 / +.0008 / +.0007); R verification .606 -> .642; East R bias 1.30 -> 1.01.
- **Deployed:** `rules.M_t_R` = .04, `M_t_R_days` = [1, 2, 3] in `models/impact_overlay.json`.
  `scripts/live_impact_overlay.py` builds the regime-R grid from the run's ingr_inputs and v20_inputs_live_2run
  files. Missing inputs or any failure fall back to the live line, recorded in `meta_impactov.json` as `regime_r`.
  The 16Z / ~17Z updates use the same 00Z inputs.
- **Parity on copies of 10 archived runs (old vs new):**
  - Days 4-5 identical; the only differences are cells promoted to exactly .05 that now keep their value (< .04).
  - MRGL+ cells removed: Day 1 12%, Day 2 6%, Day 3 5%.
- **What it does not touch:** MRGL from the guard rule (G': the impact category is never more than one below the
  coverage category), which made 28 of the 59 Day 1 Northeast MRGL cells on 2026-12-16 and the 16Z-update SLGT in
  Maine. That is section 177.
- **Rollback:** remove `M_t_R` from the config, then `run_health write` and a static upload.

## 177 Regime-dependent guard (pre-registered 2026-12-16, before any number)
**Why:** the guard rule G' (115e) keeps the impact category at least one below the coverage first guess, up to SLGT:
coverage SLGT -> impact at least MRGL; coverage MDT+ -> impact at least SLGT. The coverage scale runs about one
category hot, most of all in broad rain shields. On 2026-12-16:
- the guard made 28 of the 59 Day 1 Northeast MRGL cells (00Z);
- in the 16Z update it set 5 Maine cells to exactly .15 (SLGT) with ~1 in of rain, peak 6-h rain ~30% of FFG, CAPE
  20-40 J/kg and snow on the back end. The forecaster thinks no area belongs there.

176 cannot reach these cells.

**Change tested:** in regime R cells (as deployed in 176, live CAPE source), Days 1-3:
- G-mrgl: the guard floor tops out at MRGL (coverage MDT+ no longer forces SLGT);
- G-off: no guard.

Outside R, and at Days 4-5, nothing changes. All other rules, including 175/176, as live.

**Data:** backtest 2025-07-02 .. 2026-09-30, Days 1-3, live chain (`s157_preds` C0), truth PP v5.3, land cells.

**Selection (forecaster rule for MRGL / SLGT: the most accurate wins):** the score is the mean of pooled Days 1-3
MRGL+ CSI and SLGT+ CSI vs PP. The candidate with the highest score among those meeting criterion 1 is chosen. If no
candidate beats live by more than .0005, live stays.

**PASS** (all of):
1. MRGL+ and SLGT+ CSI each >= live - .002 pooled and >= live - .005 at each of Days 1-3; day-block bootstrap (seeds
   0-2) lower bound of the pooled score difference > -.010.
2. The chosen candidate's score beats live by more than .0005.
3. MDT+ unchanged (the guard never sets MDT; checked).

**Reported:**
- MRGL+ / SLGT+ bias, POD and CSI by lead, all cells and East R cells;
- cool and warm season;
- PP SLGT+ and MRGL+ cells in R no longer covered.

**If PASS:** deploy on the forecaster's standing rule (narrow config change; code wired dormant beforehand).
**If FAIL:** record it; no change.

## 177 Result (run 2026-12-16; scripts/s177_regime_guard.py; output/s177_regime_guard.txt) - FAIL, no change
- 1164 Days 1-3 grids; chain check 0 mismatches; MDT+ unchanged by construction (checked).
- **Score (mean of MRGL+ and SLGT+ CSI):** live .3569; G-mrgl .3568 (-.0001); G-off .3572 (+.0003). Both meet
  criterion 1 but neither beats live by more than .0005, so live stays.
- **Effect size:** G-off removes guard-floored MRGL in R. Of the PP MRGL+ cells in R, 694 are no longer covered
  (MRGL+ CSI +.0008). Capping the floor at MRGL uncovers 167 PP SLGT+ cells in R (SLGT+ CSI -.0002). In the 00Z
  backtest chain the guard rarely binds in regime R.
- **Descriptive:** in the East R cool season, SLGT+ is *under*-forecast in the backtest (bias .58, POD .17), and MRGL+
  is about PP-sized after 176 (1.17).
- **Not covered:** the 2026-12-16 Maine SLGT came from the 16Z HRRR update. Its coverage jump made the guard set .15.
  The update chain is not in this backtest (00Z chain only), so 177 says nothing about update-specific behaviour.

## 178 Intensity refit below MDT only (pre-registered 2026-12-16, before any number)
**Why:** the forecaster (2026-12-16) wants to stop broad low-instability, under-FFG MRGL / SLGT ("a few of these
cases recently"). 176 trimmed the MRGL line; 177 (guard) did nothing. The remaining lever is the calibration.
157 fitted it with intensity terms (C1: + log peak-6h AI rain / FFG6 and CAPE; C3: C1 on the cleaned impact truth).
Both raised SLGT+ CSI but failed 157's MDT rules (cool-season Day 1 MDT+, low-intensity false MDT+).
Since 12/16 the forecaster's rule is that MRGL / SLGT are judged on accuracy and MDT / HIGH on impacts. So this
test uses the 157 fits only below the MDT line and leaves MDT+ exactly as live.

**Caveat:** this is a second look at 157's leave-one-month-out predictions (`s157_preds.npz`), whose summed CSI was
seen, so a pass is weaker evidence than a fresh fit.

**Candidates (Days 1-3; Days 4-5 unchanged):** with t_d the live MDT remap point (Day 1 .40, Day 2 .35, Day 3 .30)
and C0 the live calibration:
- H1: calibrated value = C0 where C0 >= t_d, else min(C1, t_d - 1e-6);
- H3: the same with C3.

So every calibrated MDT+ cell is identical to live, and no new MDT+ is possible. All rules as live (175, 176, guard).

**Data:** backtest 2025-07-02 .. 2026-09-30, Days 1-3, truth PP v5.3, land cells.

**Score:** mean of pooled Days 1-3 MRGL+ and SLGT+ CSI vs PP (as 177).

**PASS** (all of, for the chosen candidate):
1. Score gain over live > +.002, with day-block bootstrap (seeds 0-2) lower bound > 0.
2. MRGL+ and SLGT+ CSI each >= live - .005 at each of Days 1-3.
3. MDT+ cells identical to live (checked).

**Selection:** the passing candidate with the higher score; within .001, H1 (it needs no truth change).

**Reported:**
- MRGL+ / SLGT+ bias, POD and CSI by lead and season, all cells and East R cells;
- the 2026-12-16 Day 1 Northeast case, approximately (calibration only, from the published inputs), if feasible.

**If PASS:** offer it. A live deploy needs the C1 / C3 coefficients refitted on all months and the intensity inputs
at run time (the same files 176 reads). **If FAIL:** record it; no change.

## 178 Result (run 2026-12-16; scripts/s178_refit_below_mdt.py; output/s178_refit_below_mdt.txt) - PASS (H1)
- 1164 Days 1-3 grids; chain check 0 mismatches; MDT+ identical to live (checked).
- **Score (mean of MRGL+ and SLGT+ CSI):**
  - live .3569;
  - H1 .3627 (+.0058; bootstrap lower bounds +.0034 to +.0038);
  - H3 .3630 (+.0061).
  - Both pass. H3 is within .001, so H1 is chosen (no truth change).
- **H1 by lead:**
  - MRGL+ CSI +.0021 / +.0018 / +.0015;
  - SLGT+ CSI +.0040 / +.0100 / +.0170 (Day 3 SLGT+ .258 -> .275).
  - Pooled bias MRGL+ 1.19 -> 1.21, SLGT+ .83 -> .87. Cool-season SLGT+ CSI .243 -> .256.
- **Where it moves:** the intensity terms add SLGT where CAPE / rain-vs-FFG are high and take it away where they are
  low. In East R cells, H1 trims more:
  - MRGL+ bias 1.01 -> .90, SLGT+ .73 -> .56;
  - but accuracy there dips slightly (MRGL+ CSI .273 -> .269, SLGT+ .213 -> .193).
  - PP cells in R no longer covered: MRGL+ 2571, SLGT+ 1692.
  - The overall gain comes from higher-intensity setups.
- **Evidence caveat:** second look at 157's leave-one-month-out predictions (as pre-registered).
- **Deploy needs:**
  - H1 (C1) coefficients refitted on all months, Days 1-3;
  - the live calibration reading the run's `v20_inputs_live_2run` ratio and `ingr_inputs` CAPE (the same files and
    definitions 157 trained on and 176 reads);
  - the C0 / C1 hybrid at the MDT remap point.
  - Offered to the forecaster; no live change yet.

**178 deploy build (2026-12-16; forecaster OK to deploy).**
- **All-months fit** (`python -m scripts.s178_fit write`): Days 1-3 intensity coefficients, log r -.23 / -.16 / -.07
  and CAPE +.24 / +.15 / +.18, as in 157. The live apply path (`impact_overlay.calibrate_c1`) reproduces the fit
  exactly (max |diff| 0). Stored as "days_c1" with `rules.H1_days` [1, 2, 3].
- **Live behaviour** (`impact_overlay.h1_hybrid`): used where the run's ratio and CAPE inputs exist and the nudger did
  not replace the calibration.
  - Missing inputs -> plain calibration.
  - Any error -> plain calibration (logged in `meta_impactov.json` as `h1`).
  - Each run also saves `prob_c0`, the same chain on the plain calibration, for live verification.
- **Copies of 10 archived runs:**
  - Days 4-5 identical; MDT+ identical on every run.
  - `prob_c0` equals the old output exactly.
  - A run without inputs (20261101) was unchanged; a deliberately broken model file fell back and was logged.
  - Oct-Nov MRGL+ / SLGT+ cells: Day 1 +1% / -21%, Day 2 -3% / -9%, Day 3 -7% / -15%.
- **2026-12-16 Day 1 Northeast** (00Z inputs; published reproduced exactly, 59 MRGL+):
  - with 176: 43;
  - with 176 + 178: 47.
  - 178 does not reduce this case: most of what is left comes from the guard (coverage SLGT -> impact MRGL).
- **Deployed 2026-12-16 (forecaster OK after seeing the 12/16 case):** static bundle with "days_c1" and
  `rules.H1_days`. Rollback: remove `H1_days` (or "days_c1") from the config, then `run_health write` and a static
  upload. **Live check:** compare `prob` with `prob_c0` against PP at the 2027-03-31 re-check (174b).

## 179 West lead consistency and West MDT (pre-registered 2026-12-18, before any number)
**Why:** the forecaster (2026-12-18) did not like the Pacific Northwest run-to-run behaviour for 12/18 and 12/19.
- 12/18: about .39 at Days 5-4, then nothing at Days 2-1.
- 12/19: MRGL / small SLGT at Days 5-4, then MDT at Day 3, then .39 at Day 2.

A look at the published runs, 10/18-12/19, Pacific Northwest land: MRGL+ cells summed over 30 days with all five leads
were D5 823, D4 695, D3 492, D2 456, D1 234. The QPF barely changed between leads. The Days 4-5 model (E2) has no FFG
input; the Days 1-3 model does, and Pacific Northwest FFG is about 4-5 in / 6 h. The 12/19 Day 3 MDT had peak 6-h AI
rain about .12 x FFG6 and CAPE about 20.

**Data:** backtest 2025-07-02 .. 2026-09-30, `s157_preds.npz` C0 through the live chain (`s133_d45.shadow`), truth
PP v5.3, land cells. West = regions "Pacific" and "WEST other". Live runs since 10/14 against provisional PP are a
check only, not used for selection.

**179a (descriptive):** West MRGL+ / SLGT+ / MDT+ forecast cells, bias, POD and CSI by lead (Days 1-5), all months and
cool season (Oct-May), backtest and live.

**179b (candidate: West Days 4-5 scale):** on Days 4-5 in West cells, both the calibrated value and the raw coverage
(which drives the guard) are multiplied by k, then the live chain runs.
- k in {.5, .6, .7, .8, .9}; region sets {Pacific} and {Pacific + WEST other}. Other regions and Days 1-3 are unchanged.
- **Score:** mean of West MRGL+ and SLGT+ CSI pooled over Days 4-5.
- **PASS** (chosen candidate):
  1. score gain >= +.005, day-block bootstrap (seeds 0-2) lower bound > 0;
  2. West MRGL+ and SLGT+ CSI each >= live - .005 at Day 4 and at Day 5;
  3. cool-season score gain >= 0.
- **Selection:** best score among passing; within .002, the larger k (smaller change), then the Pacific-only set.

**179c (candidate: West MDT needs intensity, Days 1-3):** West cells with final value >= .40 and peak 6-h AI rain
ratio (max of AIFS and AIGEFS, as 176) < x are set to .39 (SLGT), with x in {.25, .35, .50}.
- MRGL+ and SLGT+ are unchanged by construction (checked).
- **PASS:** West MDT+ CSI >= live and West MDT+ forecast cells fall. Within .005 of the best CSI, the larger x.
- West MDT is rare, so every West MDT day in the backtest is listed (valid, lead, cells, peak ratio, PP max on and
  near the cells). With fewer than 10 West MDT days the result is descriptive and a deploy is a judgment call.

**If PASS:** offer it to the forecaster. **If FAIL:** record it; no change.

## 179 Result (run 2026-12-18; scripts/s179_west.py; output/s179_west.txt) - 179b FAIL, 179c FAIL, no change
- 1,899 grids (Days 1-5), backtest 2025-07-02 .. 2026-09-30.

**179a, West MRGL+ bias by lead (backtest):**

| Lead | All months | Cool season |
|---|---|---|
| Day 1 | 1.07 | .80 |
| Day 2 | 1.03 | .76 |
| Day 3 | 1.03 | .75 |
| Day 4 | 1.01 | .82 |
| Day 5 | 1.04 | .83 |

- In the backtest, Days 4-5 are not systematically wider than Days 1-3 in the West.
- Cool-season Days 4-5 under-forecast SLGT+ (bias .44 / .31).
- Live runs 10/14-12/18 against provisional PP (62 valid days) differ:

| Lead | Live MRGL+ bias | Live SLGT+ bias |
|---|---|---|
| Day 1 | .78 | .74 |
| Day 2 | 1.05 | .91 |
| Day 3 | 1.03 | .65 |
| Day 4 | 1.31 | .45 |
| Day 5 | 1.41 | .44 |

So this season Days 4-5 are wide at MRGL and Day 1 is narrow; the backtest does not show that pattern.

**179b (West Days 4-5 scale): FAIL.** Every candidate lowers the score.
- Pacific k .9: -.0015; Pacific k .5: -.0104; West sets: -.012 to -.120.
- Cool-season gain is negative throughout.
- On the live runs, scaling also lowers MRGL+ CSI (Day 4 .379 -> .335-.345; Day 5 .341 -> .322-.331). So the extra
  Day 4-5 area holds hits as well as misses.
- Caveat: the live candidates are re-chained from the published pre-rule grid, which differs from the published
  Days 4-5 field in 1,754 West category cells (regional maps). So the live comparison is approximate.

**179c (West MDT needs peak 6-h ratio >= x): FAIL.**

| Candidate | West MDT+ CSI | Forecast cells |
|---|---|---|
| live | .121 | 3,760 |
| x .25 | .086 | 839 |
| x .35 | .052 | 415 |
| x .50 | .024 | 128 |

- 57 West MDT days. Many low-ratio West MDTs verified MDT+ in PP: cool-season Pacific cases (12/09-12/10/2025, ratio
  about .2) and monsoon cases (ratio .1-.2).
- Rain / FFG6 does not separate West MDT hits from misses, so the 12/19 Day 3 MDT (ratio about .12) is not unusual
  against history.

**Extra descriptive check (not pre-registered, no selection): did 176 + 178 cost the Pacific region?**
- Pacific cool-season MRGL+ CSI: Day 1 .465 -> .453, Day 2 .465 -> .455, Day 3 .453 -> .449; bias about .96 -> .88.
- Pacific cool-season SLGT+: unchanged within .007.
- WEST other: mixed, within about +/-.01.
- This is a small loss, recorded for the 2027-03-31 re-check. A Pacific exemption from the 176 line would need its own
  pre-registration.

**Conclusion:** no backtest evidence for a West lead or MDT fix. The 12/18-12/19 swings look like this season's
behaviour, not a model-structure bias: live Days 4-5 are wide at MRGL and live Day 1 is narrow. Re-check at
2027-03-31 together with 174b / 178, with final PP.

## 180 Learning curve for the Days 1-3 coverage stack (pre-registered 2026-12-18, before any number)

**Question.** Is the v2.0 Days 1-3 stack still data-limited? If skill still rises with more training days, the
planned April 2027 refit (full 2026-27 cool season) should pay off, and an earlier refit might be worth it. If it is
flat, data volume is not the bottleneck. Research only; nothing live changes.

**Design.** Same rows, features (v1.0 base + add-ons + v2.0 2-run columns), labels (official masked UFVS) and fitter
(lr_fit(1.0), seed-0 negative sampling) as the live v2.0. Each arm keeps a random fraction f of the training *valid
days* (f = 0.50, 0.75, 1.00; seeds 0, 1, 2 for f < 1). Calibration: isotonic on the arm's own in-sample training
predictions (the same rule for every arm). Days 1-3 fitted separately.
- **A (warm, held back):** train on the fit period (inits to 2026-06-30), test on the held-back inits 2026-07-01 on.
- **B (cool, leave-one-month-out):** for each of Nov 2025, Dec 2025, Jan, Feb, Mar 2026, train on the other fit-period
  months, test on that month; pooled.

**Metric.** Primary: fair categorical BSS (fit_v20.cat_table), Days 1-3 pooled. Secondary: MRGL+ (>= .05) CSI.

**Decision rule.**
- "Still climbing" if, in both A and B, mean BSS rises from f .50 to .75 *and* from .75 to 1.00, with the .75 -> 1.00
  gain larger than the seed SD of the .75 arm.
- "Flat" if the .75 -> 1.00 gain is within the seed SD (or negative) in both A and B.
- Anything else: "mixed", reported as such.
- Implication: climbing -> keep the April refit (the +65 Oct-Dec days are ~+14%); consider moving it earlier only if
  B's .75 -> 1.00 gain is >= .005 BSS. Flat or mixed -> April refit stays as planned, with no extra urgency.

## 180 Result (run 2026-12-18; scripts/s180_learning_curve.py; output/s180_learning_curve.txt) - FLAT

| Test | f .50 | f .75 | f 1.00 | gain .50->.75 | gain .75->1.00 | seed SD (.75) | MRGL+ CSI (.50/.75/1.00) |
|---|---|---|---|---|---|---|---|
| A warm held-back (96 days) | .1208 | .1225 | .1228 | +.0018 | +.0003 | .0011 | .151 / .150 / .151 |
| B cool LOMO Nov-Mar (101 days) | .1915 | .1966 | .1954 | +.0051 | -.0012 | .0013 | .199 / .203 / .201 |

Fair categorical BSS, Days 1-3 pooled; f < 1 is the mean of seeds 0-2.

**Verdict: FLAT** in both tests (pre-registered rule): going from 75% to 100% of the training days adds nothing
beyond seed noise. Halving the data costs a little (about .002 warm, .005 cool), so the curve has levelled off
somewhere around 9-12 months of data. Caveat: this is the linear stack on fixed inputs; it says nothing about richer
models that could use more data, or about new regimes the Oct-Dec 2026 days might add.

**Implication:** no case for an early refit. The April 2027 refit stays as planned; its value will come mainly from
final truth and from more cool-season *variety* (events), not from row count.

## 181 MDT ceiling for low instability and low rain rate, by season and East / West (pre-registered 2026-12-21, before any number)
**Why:** the forecaster (2026-12-21, on the ERO desk) found the 12/21 run's Days 3-4 MDT far hotter than the setup
supports: a fast, low-CAPE system with 2-3 in totals and modest rates got Day 3 MDT over about half of the issued SLGT
and Day 4 MDT (to .64) where the issued outlook was MRGL. The existing low-instability rules did not act: G-conv / D2b
needs CAPE < 50 (Days 1-3), the Days 4-5 G cap needs CAPE < 50 and peak 6-h < 1 in, and 179c (West only, ratio only)
failed. The forecaster's point: a first guess that the desk must routinely discount is not a good first guess. Their
hunch (stated as a hunch): an East cool-season version may be the one that helps.

**Candidate rule (applied after the whole live chain, Days 1-5):** a land cell with final value in [.40, .70) is set to
.39 (top of SLGT) if CAPE_max < c and the peak 6-h rain ratio < x.
- Days 1-3: CAPE = `ingr_inputs` `{d}_cape_max`; ratio = max(AIFS, AIGEFS) peak 6-h / FFG6 (`v20_inputs_2run`, as 176).
- Days 4-5: CAPE = `d45_inputs` `{d}_cape_max`; ratio = max(AIGEFS, GEFS) peak 6-h (`d45_inputs`, in) / init-time FFG6
  (`v20_inputs_2run` `1_ffg6`, mm).
- Missing inputs -> cell unchanged. HIGH (>= .70) is left to Model B and unchanged. MRGL+ and SLGT+ unchanged by
  construction (checked).
- Grid: c in {100, 250, 500} J/kg x x in {.35, .50, .75}.

**Strata (judged separately):** East cool, East warm, West cool, West warm. West = regions Pacific + WEST other (as 179);
East = all other land. Cool = Oct-May, warm = Jun-Sep (as 179).

**Data:** backtest 2025-07-02 .. 2026-09-30, Days 1-5, s157 C0 through the live chain exactly as s179 (176 regime line,
178 H1, Days 4-5 via s133 shadow); truth PP v5.3, land cells.

**Score (per stratum):** MDT+ CSI vs PP, pooled over Days 1-5.

**PASS for a stratum** (chosen candidate):
1. MDT+ CSI gain >= +.005 over live, with day-block bootstrap (seeds 0-2) 2.5th-percentile lower bound > 0;
2. MDT+ CSI >= live - .01 at Days 1-3 pooled and at Days 4-5 pooled (no lead group made materially worse);
3. at least 10 valid days in the stratum where the candidate changes a live MDT cell; fewer -> descriptive only.
- **Selection within a stratum:** best CSI among passing; within .003 of it, the candidate changing the fewest cells.
- Strata are decided independently; the deployable rule is the union of passing strata, each with its own (c, x).
  A pass in only one stratum is the expected shape if the hunch is right; no stratum is favoured in advance.

**Reported:**
- per stratum and lead group: MDT+ forecast cells, hits, CSI, bias, POD for live and every candidate;
- for the chosen candidates, the share of removed MDT cells with PP >= SLGT (removed cells were still at least SLGT-worthy);
- descriptive (not for selection): published runs since 2026-10-14 vs provisional PP, and the 12/21 run Days 3-4 (cells
  that would change, by area).

**If PASS:** offer it to the forecaster; deploy on their OK (no shadow), with rollback. **If FAIL:** record it, no
change; the gauge-only impact-truth refit (must-do before June 2027) is the next lever.

## 181 Result (run 2026-12-21; scripts/s181_mdt_ceiling.py; output/s181_mdt_ceiling.txt) - FAIL in all four strata, no change
- 1,899 grids (Days 1-5); ingredient inputs present on every grid; MRGL+ / SLGT+ unchanged (checked).

**Backtest, MDT+ CSI vs PP v5.3, pooled Days 1-5 (live -> best candidate):**

| Stratum | Live CSI | Live MDT fcst cells (hits / PP MDT obs) | Best candidate | Why it fails |
|---|---|---|---|---|
| East cool | .007 | 295 (9 / 1,048) | c<100: unchanged | only 2-5 changed days (needs 10); c<250+ lowers CSI |
| East warm | .120 | 6,277 (2,221 / 14,506) | c<100 x<.35: +.000 | no gain; c<250 -.002, c<500 -.015 |
| West cool | .139 | 939 (322 / 1,698) | c<100 x<.35: -.023 | removed cells 77-83% PP >= SLGT (real events) |
| West warm | .084 | 3,039 (568 / 4,288) | c<100 x<.35: -.002 | removed cells 45-68% PP >= SLGT |

- In the backtest the model is **not** hot at MDT in the East cool season: 295 MDT cells over 854 grids, bias .28.
  There is almost nothing for a ceiling to remove, so the East-cool hunch cannot be tested on the backtest.
- West: as 179c, low-CAPE / low-ratio West MDTs often verify (cool-season Pacific events).

**Descriptive: published runs 10/14-12/21 vs provisional PP (67 valid days; not for selection):**
- East Days 1-3: 586 MDT cells on 30 of 207 grids, 2.8 per grid, about 8x the backtest East-cool rate per grid.
  - With PP: 79 of 474 hit PP MDT+ (17%); 259 (55%) had PP >= SLGT.
  - 12/21 Day 3 alone has 112 cells.
  - The ceilings would remove 25 (c<100 x<.35) to 103 (c<500 x<.75).
- East Days 4-5: MDT on only 3 grids.
  - 12/02 Day 5 and 12/03 Day 4 verified well: 73 of 92 hit PP MDT+. The ceilings would have removed 54-80 of those.
  - 12/21 Day 4: 80 cells, not yet verifiable.
- West: Days 1-3 248 of 504 hit PP MDT+; Days 4-5 49 of 55. The ceilings would change little (15 / 0 cells).

**Conclusion:** no ceiling passes; no change. A CAPE / rate ceiling would also have removed the verified 12/02-12/03
Days 4-5 East MDT. The real finding is a **backtest-to-live gap**: live East Days 1-3 MDT this cool season is far more
frequent, and far less often verified, than the backtest model's. The next step is to find where in the live chain those
cells come from (calibration, H1 / mdt_remap, V' severity restore, K2, nudger) before any new rule. That needs its own
pre-registration. The gauge-only impact-truth refit (must-do before June 2027) stays the structural lever.

## 182 Where live East MDT comes from (pre-registered 2026-12-21, before any number; descriptive, no selection)
**Why:** 181 found live East Days 1-3 MDT this cool season (10/14-12/21) about 8x more frequent per run than the
backtest model's East cool-season MDT, and 17% verified against provisional PP. Before any new rule, find the step.

**Data:** published runs 2026-10-14 .. 2026-12-21 (site JSON: `fg` coverage first guess, `fg_imp_pre` = impact
calibration after H1 and the MDT remap, before the area rules / guard / QPF floor / V'; `fg_imp` final). Backtest
comparison: s157 coverage grids and C0 for valid dates 2025-10-14 .. 2025-12-31 (same calendar window) and all
cool-season months. East land cells, Days 1-3 (Days 4-5 reported alongside, same steps where fields exist).

**182a, step attribution of each live final MDT+ cell:**
- rules-made: `fg_imp_pre` < .40 (created after calibration: K2, V', area rules);
- remap-made: `fg_imp_pre` >= .40 but the calibrated value before the remap < .40 (inverse of `mdt_remap` with the
  day's t: Day 2 .35, Day 3 .30);
- calibration-made: calibrated value >= .40 before the remap.

**182b, upstream:** per run, East land cells with coverage first guess >= .40 and >= .55, live vs backtest (same
window and all cool months), and the calibrated value at a fixed coverage value (is the coverage model hotter, or the
calibration?).

**182c, inputs:** live East MDT+ cells per run split by run health (complete vs degraded / AI ensemble lagged or
missing), from the run status.

**Reported:** counts and shares; the 12/21 run Days 3-4 by the same steps. **Use:** names the step for a separate,
pre-registered fix. No live change from 182.

## 182 Result (run 2026-12-21; scripts/s182_mdt_source.py; output/s182_mdt_source.txt) - descriptive
**182a: every live East MDT+ cell (10/14-12/21) comes from the calibration step; none from the rules.**

| Lead | MDT+ cells | Calibrated >= .40 | Made by the MDT remap | Made by the rules |
|---|---|---|---|---|
| Day 1 | 172 | 100% | 0 (t .40) | 0 |
| Day 2 | 190 | 66% | 34% (t .35) | 0 |
| Day 3 | 224 | 42% | 58% (t .30) | 0 |
| Day 4 | 128 | 100% | - | 0 |
| Day 5 | 44 | 100% | - | 0 |

- 12/21 run: Day 3 112 cells = 65 remap + 47 calibration; Day 4 80 cells, all calibration.

**182b: the coverage model is not hotter live; the calibration's top end is.**
- East cells per run with coverage >= .40, live vs backtest all cool months:
  - Day 1: 8.4 vs 9.1;
  - Day 2: 4.8 vs 4.1;
  - Day 3: 4.1 vs 2.4.
  - The backtest's same calendar window (Oct-Dec 2025) was quiet: 1.0 / .5 / .5.
- Mean calibrated value (before the remap) at coverage .55-.70, live vs backtest cool months:
  - Day 1: .402 vs .361 (share >= .40: 58% vs 41%);
  - Day 2: .462 vs .376 (76% vs 44%);
  - Day 3: .444 vs .372 (57% vs 28%).
  - At .40-.55 live is about +.03 higher; below .40 the two agree.
- Caveat: the published coverage grid tops out at .69, so live coverage >= .70 sits in the .55-.70 bin, which inflates
  that bin's live mean. The .40-.55 bin and the remap share are not affected.
- Note: the backtest C0 is leave-one-month-out. Live uses the final all-months fit, plus the 148 office factor
  (since 12/07) and 178 H1 below the remap point.

**182c: inconclusive.** The AIGEFS field is in the published JSON only on the last few runs (6 of 207 Days 1-3 grids),
and a 12-h lag is not visible there.

**Reading:** the hot live East MDT is made in two places:
1. the Days 2-3 MDT remap (t .35 / .30), which turns calibrated .30-.40 into MDT and makes 34% / 58% of Days 2-3 MDT;
2. a calibration top end that is higher live than the leave-one-month-out backtest at the same coverage.

Both are candidates for a pre-registered fix. The next check is whether the live all-months calibration (with office
factor) is hotter than the OOF calibration on the *same* backtest inputs (isolates fit vs inputs).

**182d (diagnostic, added before 183; no selection):**
- The live calibration is reproduced exactly from each run's own inputs: `day{d}_modelb20.npz` prob, d30 recomputed
  from the cloud Stage IV daily file. 12/21 Day 3 (115 MDT cells), 12/12 and 11/24 Days 1-3: max |diff| 0. The cloud
  Stage IV daily file has no missing days since 2025-06.
- The live all-months fit vs the leave-one-month-out C0, on the same backtest cool-month inputs (East): means within
  about .01 in every coverage bin. So the fit is not the cause.
- Live d30 (East, 10/14-12/21): mean -.09, p90 +.75, against backtest cool months -.31 / +.41. Wetter, but with
  coefficient about .3 that is about +.07 logit: small.
- The published coverage grid is the issued first guess, capped at .69 below HIGH. The 182b top bin therefore mixes
  in cells whose uncapped coverage is >= .70.

**Reading:** no bug. The live chain does what it was built to do. East cool-season MDT has low precision in the
backtest too: 9 of 295 forecast cells hit PP MDT+, CSI .007. It was simply rare there, because the 2025 cool season was
quiet: East coverage >= .40 averaged 1.0 / .5 / .5 cells per run, Oct-Dec 2025. This season is active, so the same
weak MDT shows up often.

## 183 MDT needs a severity signal; Days 2-3 remap (pre-registered 2026-12-21, before any number)
**Why:** 181 / 182 show the live East MDT is made by the calibration (plus the Days 2-3 remap), not by intensity rules.
East cool MDT has low precision even in the backtest. The ERO SOP (and the forecaster's rule since 12/16) is that MDT /
HIGH are for impacts. Model B severity (100-yr rain within 100 km; Days 1-3, tau .405 / .40 / .133) is the system's
impact-severity signal, so an MDT without any severity support is the obvious suspect.

**Candidates (Days 1-3, applied after the live chain as in s181; land cells with final in [.40, .70)):**
- S(k): set to .39 if Model B severity < k x tau_d, with k in {.25, .50, 1.0}. Missing severity -> unchanged.
- R: set to .39 if the calibrated value before the MDT remap is < .40 (MDT made only by the Days 2-3 remap).
- R+S(.50).

MRGL+ / SLGT+ unchanged by construction (checked). Days 4-5 unchanged (no severity there).

**Strata, data, truth:** as 181: East / West x cool (Oct-May) / warm. Backtest 2025-07-02 .. 2026-09-30, Days 1-3,
s157 C0 through the live chain, severity from `sev_grids()`, truth PP v5.3.

**PASS for a stratum** (chosen candidate):
1. MDT+ CSI pooled Days 1-3 >= live - .002, and the day-block bootstrap (seeds 0-2) 2.5th percentile of the CSI
   change > -.010 (non-inferior);
2. MDT+ forecast cells reduced by >= 25%;
3. >= 10 valid days with a changed cell.
- **Selection within a stratum:** highest MDT+ CSI among passing; within .002, the one with fewer MDT forecast cells.
- Strata decided independently; deployable rule = union of passing strata.

**Reported:** per stratum and lead, MDT+ fcst / hits / CSI / bias for live and every candidate; removed cells with
PP >= MDT and PP >= SLGT. Descriptive: published runs 10/14-12/21 vs provisional PP (live severity from
`day{d}_modelb20.npz`), and the 12/21 Day 3.

**If PASS:** offer to the forecaster; deploy on their OK with rollback. **If FAIL:** record it, no change.

## 183 Result (run 2026-12-21; scripts/s183_mdt_severity.py; output/s183_mdt_severity.txt) - FAIL in all strata, no change
- 1,164 Days 1-3 grids, severity on all; MRGL+ / SLGT+ unchanged (checked).

**Severity rule S(k):**
- East cool: removes all 9 East cool hits (CSI .010 -> 0).
- Warm season and West: CSI -.03 to -.14. Many verified MDTs have severity below tau.
- Live East: the S rules lower precision (PP >= MDT 17% -> 0-10%).
- Model B severity does not separate good from bad MDT.

**Remap off (R):**
- East cool: CSI -.001 and MDT cells -26%, but only 7 changed days (needs 10).
- East warm: -.021 (Day 3 .152 -> .102). West: -.011 / -.019.
- Live East: precision 17% -> 19%.

**Diagnostic after 183 (not for selection):**
- Impact truth under backtest MDT cells:
  - East cool .22, the same as East cool SLGT cells;
  - East warm .51.
- Regular-flood-LSR-only share of the truth:
  - East .01-.02;
  - West cool .24 (the gauge / LSRREG truth issue matters in the West cool season, not the East).
- The C0 reliability on impact truth is good in East cool up to .50 (forecast .44 / observed .43). So the calibration
  is calibrated to its own truth.
- Calibrated >= .40 groups, Days 1-3, by size:
  - East warm groups of 10-79 cells: PP >= MDT .32-.45, PP >= SLGT .86-.93;
  - East cool groups of 10-39 cells: PP >= MDT .21-.24, PP >= SLGT .76-.77;
  - only 6 East cool groups of 20+ cells in the whole backtest;
  - small East cool pockets (1-9 cells): impact .38-.47 but PP >= MDT .05, so the area rule is right to remove them.
- **Reading:** the same impact probability means less PP-category density in the East cool season (sparser,
  more isolated impacts). The probability -> MDT conversion, not the probability, is what is off there.

## 184 Higher MDT bar in the East cool season (pre-registered 2026-12-21, before any number)
**Candidate:** East land cells, valid month Oct-May, Days 1-5: a final value in [.40, t_EC) is set to .39, with
t_EC in {.45, .50, .55, .60}. HIGH, MRGL+ and SLGT+ unchanged (checked). Other strata unchanged.

**Evidence (pooled; the backtest alone has too few East cool MDT groups):**
- (B) backtest 2025-07-02 .. 2026-09-30 East cool, Days 1-5, live chain as s181, truth PP v5.3;
- (L) published runs 2026-10-14 .. 2026-12-21, final `fg_imp`, East, Days 1-5, provisional PP (valid days with PP).

**Score:** MDT+ CSI vs PP on B + L pooled (cell counts summed).

**PASS** (chosen t_EC):
1. pooled CSI gain >= +.005, with day-block bootstrap (valid days, seeds 0-2) lower bound > 0;
2. non-inferior on each source: CSI on B >= live - .005, and on L >= live - .005;
3. >= 10 changed valid days pooled.
- **Selection:** best pooled CSI among passing; within .003, the smaller t_EC (smaller change).

**Reported:** fcst / hits / CSI by source and lead group; removed cells with PP >= MDT / >= SLGT; the 12/02-12/03
Days 4-5 East MDT (verified) and the 12/21 Days 3-4.

**Caveat:** L uses provisional PP, and the forecaster's 12/21 complaint motivated the test, so L is not independent of
the motivation. A pass is a judgment-call deploy, offered with that caveat. **If FAIL:** no change.

## 184 Result (run 2026-12-21; scripts/s184_east_cool_mdt.py; output/s184_east_cool_mdt.txt) - FAIL, no change
- B 854 grids, L 325 grids; MRGL+ / SLGT+ / HIGH unchanged (checked).

**Pooled MDT+ CSI (live .063):** every raised bar loses.

| t_EC | Pooled CSI | Live-run CSI (L) |
|---|---|---|
| live | .063 | .125 |
| .45 | .048 | .094 |
| .50 | .011 | .017 |
| .55 | .006 | - |
| .60 | .002 | - |

- The live East MDT hits sit mostly at .40-.50.
- It would also have removed the verified 12/02 Day 5 / 12/03 Day 4 MDT (44 / 48 cells -> 0-4 at t .50).

**This season's live East MDT is not too frequent against provisional PP:**
- Days 1-3: 474 forecast cells vs 494 PP MDT cells (bias about .96), CSI .089.
- Days 4-5: 92 vs 306, CSI .225.
- The errors are placement (precision 17% at Days 1-3), not size.

**Conclusion of 181-184:** no ceiling (CAPE / rate, severity, remap, higher East-cool bar) improves MDT skill in any
stratum. Removing MDT costs real hits everywhere. Within this system the lever is placement (better mesoscale inputs:
the REFS / RRFS hindcast route), not frequency. The 12/21 Days 3-4 case is scored when PP is final.

**Correction to the 181-184 conclusion (2026-12-21, after the forecaster questioned it):** "placement, not frequency"
is wrong for the East cool season. The bias near 1 came from pooling, and one event (valid 2026-12-06) dominated it:
- live East Days 1-3: 474 MDT cells, 79 hits; without 12/06, 334 cells and 17 hits (5%);
- backtest East cool Days 1-3: 295 MDT cells, 9 hits (3%);
- the 12/21 run had 112 (Day 3) and 80 (Day 4) East MDT cells; the largest East cool-season PP MDT+ day is 65 cells
  (12/06; provisional PP), 34 in the backtest.
The MDT areas are too large and overconfident there. Pooled-cell CSI hid this. The test results themselves stand.

## 185 East cool-season MDT at Days 3-5, event by event (pre-registered 2026-12-21, before any candidate number)
**Why:** 181-184 scored pooled cells, so one event decided them. Forecaster: Day 3 looks well placed but about one
category hot; Day 4 follows a slow GEFS and is up to two categories hot.

**Already seen before writing this:** the correction numbers above, and MDT area / hits by forecast size and lead.
So this is a guide for a forecaster decision, not independent proof.

**Scope:** East land cells, valid month Oct-May, Days 3-5 only. Everything else is untouched by construction.
**Data:** backtest (as 184) and published runs 10/14-12/21 with provisional PP.

**Candidates** (changed cells go to .39 = SLGT, to be marked "higher-end potential"; MRGL+ / SLGT+ areas unchanged):
- **R** (Day 3): MDT only where the calibrated value before the Day 3 remap is >= .40.
- **CAP** (Days 3-5): no MDT. HIGH, if any, is left alone.
- **AG** (Days 4-5, live runs only; no backtest field): MDT only where AIFS ENS P(24-h >= 1 in) >= .80.

**Events:** valid days with any live-rule MDT in scope; consecutive valid days are one event.
**Event score:** mean |forecast category - PP category| over the cells the live rule calls MDT, averaged over an event's
grids. Each event counts once.

**Supported if**, separately for Day 3 and Days 4-5: (1) mean event score improves; (2) at least 2 of 3 events improve;
(3) at least 5 events. Fewer than 5 events = "not enough cases": report only.
**Always listed:** every event, with MDT cells, hits, PP >= SLGT, hits lost, and what 12/06 and the 12/21 run become.
**Decision:** the forecaster's, with the list in hand.

## 185 Result (run 2026-12-21; scripts/s185_east_cool_events.py; output/s185_east_cool_events.txt) - Day 3 SUPPORTED; Days 4-5 not enough cases
**Day 3: 12 events (14 grids), 214 MDT cells, 10 hits (5%).**

| Candidate | Mean event score (lower is better) | Events better / same / worse | MDT cells kept | Hits kept |
|---|---|---|---|---|
| live | 1.81 | - | 214 | 10 |
| R (no Day 3 remap) | 1.16 | 11 / 1 / 0 | 80 | 8 |
| CAP (no MDT) | 0.93 | 11 / 1 / 0 | 0 | 0 |

- 12/21 run Day 3: 112 East MDT cells live, 47 under R.
- R thins every part of the area; it does not choose the most defensible part (Pennsylvania / New Jersey / New York
  keeps 10 of 15, the Panhandle / southwest Georgia side 4 of 19).

**Days 4-5: one event (valid 12/06) and it verified:** 92 MDT cells, 73 hits. CAP would have made it worse. There is no
backtest case. AG could not be scored: the archived 12/06 runs have no AIFS ENS field. 12/21 run Day 4 under AG: 80 -> 46.

**Caveats:** the live truth is provisional PP; the Day 3 error pattern was partly seen beforehand; 183 rejected "remap
off" on pooled cells over Days 1-3. **Status:** nothing live changed; Day 3 R is offered for a forecaster decision.

## 186 East cool season: which areas should rank highest? Local history by season, and CAPE (pre-registered 2026-12-21, before any number)
**Why (forecaster):** the 12/21 Day 3 map keeps MDT over PA / NJ / NY rather than the FL Panhandle / S AL / SW GA side.
Traced: the first guess is about equal (.56 vs .53); the impact calibration's urban + office terms lift PA / NJ / NY
(calibrated .52 vs .36). The office history pools all months, and CAPE is not in the first guess or in the calibration
at MDT level.

**Already known:** 157 (CAPE + rain/FFG) and 157b (season-split fits) failed on pooled category CSI. Not tested before:
an office history computed by season, and any score of ranking within a day.

**Candidates** (candidate C form, MIN30 office rule, leave-one-month-out, Days 1-3; used only on East land in Oct-May):
- **C0** live calibration.
- **N** no office term.
- **OS** office term from same-season months, shrunk to that office's all-month rate with 30 pseudo cell-days.
- **OSX** OS + separate cool-season urban and office weights.
- **CP** C0 + the 157 intensity columns (log rain/FFG, CAPE).
- **OSXC** OSX + the 157 columns + a cool-season CAPE weight.

**Data:** (B) backtest cool-season valid days, leave-one-month-out; (L) published runs 10/14-12/21 (first guess and
inputs as run; fits on all backtest months, which end before most of them), provisional PP.

**Primary score:** mean within-day AUC for PP >= SLGT among East cells with first guess >= .25, over days with at least 5
cells of each class (Days 1-3 pooled; Day 3 also shown). It measures ranking only, so an overall shift cannot win.
**Supported if:** (1) B + L pooled AUC gain over C0 has a day-block bootstrap lower bound > 0 (seeds 0-2); (2) gain >= 0
on B and on L separately; (3) B Brier score vs the impact truth (all East cool cells) not worse than C0 by > 1%.
**Selection:** largest pooled gain; within .003, the simpler (order N, OS, CP, OSX, OSXC).
**Reported:** mean forecast vs observed impact and PP >= SLGT by office group (PHI / CTP / OKX; MOB / TAE / FFC; GSP;
RNK / LWX) in the cool season; Day 3 event score as 185 with and without the remap; the 12/21 Day 3 replay by area.
**Use:** a supported candidate is offered to the forecaster together with 185 R; nothing goes live from this section.

## 186 Result (run 2026-12-21; scripts/s186_local_history.py; output/s186_local_history.txt) - no candidate supported
119 day-leads (100 backtest, 19 live). Pooled within-day AUC: C0 .600; N .564; OS .601; CP .608; OSX .596; OSXC .597.
- **OS** (seasonal office history): +.0007, lower bounds about -.014. **CP** (CAPE + rain/FFG): +.0079, lower bounds
  about -.005, and negative on live runs. **N** (no office term): clearly worse (-.036).
- So the local-history explanation is not the fix, although the office term does lift PA / NJ / NY.
- Baseline check: the refit C0 differs from the s157 C0 by .0006 on average (isolated cells up to .28 at isotonic
  steps, different solver). All arms use the same refit.

**186 follow-up by region (EXPLORATORY: found after looking, not pre-registered; scripts/s186b_mdt_by_region.py).**
East cool season, final MDT cells, backtest + live runs with provisional PP:

| Region | Leads | MDT cells | PP >= MDT | PP >= SLGT |
|---|---|---|---|---|
| NE (VA to Maine) | Days 1-5 | 123 | 0 | 10 |
| SE | Days 1-2 | 133 | 64 | 113 |
| SE | Day 3 | 91 | 1 | 53 |
| SE | Days 4-5 | 69 | 69 | 69 |
| MDWST | Days 1-5 | 194 | 17 | 147 |

- The NE cells come from three events only (3/16/26, 11/06/26, 11/26/26). Wider support: NE first guess >= .25 on
  live Days 1-3 is 420 cells on 11 days with no PP >= MDT.
- NE did have cool-season PP MDT on 3/31/26 (12 cells) and 5/24/26 (9); the model drew no MDT there on either day.
- **Combined option:** (a) NE Oct-May: MDT shown as SLGT with higher-end potential, Days 1-5; (b) SE / MDWST Oct-May:
  Day 3 without the remap (185 R). On all past cases: 610 -> 417 MDT cells, hits 151 -> 149. The 12/06 event keeps
  every hit.
- 12/21 run: Day 3 112 -> 16 MDT cells (SE 13, MDWST 3); Day 4 80 -> 2.
- **Status:** nothing live changed; offered for the forecaster's judgment.

**186 follow-up, longer history check (2026-12-21, forecaster's question): option (a) is WITHDRAWN.**
- The region table above uses only 2025-07 onward. The reconstructed PP (v5-ext, 2021-09 to 2026-09; v5-hist, 2007-2019)
  shows real NE cool-season MDT events: v5-ext has 18 NE MDT+ days in 1,216 cool-season days, including 12/18/2023
  (121 NE cells, 57 HIGH), 1/9/2024 (92, 19 HIGH; WPC also had MDT), 5/13/2025 (60) and 10/26/2021 (46). v5-hist adds
  many more (for example 10/31/2019, 1/25/2010).
- So the 185 / correction text "largest East cool-season PP MDT+ day is 65 cells" holds only for 2025-07 onward.
- 0 of 123 cells from three events cannot support a blanket NE rule; a rule would have hidden the 12/2023 and 1/2024
  type of event. The region boundary is also a hard edge (about 36.25N, 80.75W) through the southern Blue Ridge.
- 185 R (Day 3, no remap) does not depend on region and still stands as an option.
- Next: compare the big NE cool-season events with the false alarms (rain, rain / FFG, wetness, snowmelt).

## 188 Days 4-5 less dependent on the GEFS (pre-registered 2026-12-21, before any candidate number)
(Section 187 is the East cool-season display change for Days 3-5: forecaster judgment, written up when it goes live.)

**Question (forecaster, 2026-12-21):** the Days 4-5 blend (E2) leans on the GEFS-only base model (logit weight .73 on
Day 4, .68 on Day 5). When the GEFS is out of step with the other ensembles, the map follows it. Can that be reduced
without losing skill?

**Candidates**, same rows and leave-one-month-out as E2 (66), before the West / low-CAPE limits, which are not changed:
- **E2** live blend (reference).
- **NB** the blend without any GEFS term (base, gefs_agree, gefs_agree_nmax, gefs_missing): AIFS ENS, AIGEFS, EPS, add-on A.
- **MIX** average of E2 and NB in logit space.
- **LOW** MIX where it is lower than E2, otherwise E2 (only lowers, when the GEFS is higher than the rest).

**Scoring:** each arm gets the same recalibration to the impact truth (logistic on its logit + region x season, then
isotonic, leave-one-month-out). Primary: Brier skill vs the impact truth, Days 4-5 pooled.
**Supported if:** (1) East Oct-May skill is higher than E2 with P(better) >= 80% at seeds 0-2 (7-day blocks);
(2) skill over all regions and months is not lower; (3) none of East warm / West cool / West warm has P(better) < 10%.
**Selection:** highest East cool skill among the supported; within .0005, MIX, then LOW, then NB.
**Reported, not deciding:** what verified (impact truth, PP v5.3) where E2 is far above NB, which tests the
"GEFS out of step" idea directly; cells and PP hit shares at .15 / .25 / .40; a replay of the 12/21 run if a candidate passes.
**Limits:** one cool season (Oct 2025 - May 2026). Nothing goes live from this section without the forecaster's OK.

## 187 East cool-season MDT limits on Days 3-5 (forecaster decision 2026-12-21; live from the 12/22 00Z run)
**Not a pre-registered test.** Day 3 rests on 185 (R supported). Days 4-5 is forecaster judgment, chosen after seeing the cases.
Last step of the impact layer, valid months Oct-May, never in Pacific / WEST other (`scripts/east_cool.py`):
- **Day 3:** MDT that exists only because of the .30 -> .40 remap is shown at .39 (185 R).
- **Days 4-5:** each connected area of values >= .25 is judged as a whole; if more than half of its cells are in the
  Northeast, all of it is shown at .24 (plain SLGT). Other areas are unchanged.
- Cells that lose MDT are hatched on the map as "higher-end potential". Probabilities before the step are kept (`pre_ec`), and
  the prospective Days 4-5 MDT log (135) uses them. Any failure leaves the map unchanged. Rollback: `ENABLED = False`.

**Record behind the Days 4-5 choice** (East Oct-May, backtest + live with provisional PP), PP SLGT+ in the .25-.40 band:
SE 87% (121 cells, 13 days), PLAINS 71% (100, 13), MDWST 53% (168, 9), NE 0% (31, 4). So a 25% cap for the whole East,
considered first, is not supported and was dropped. MDT outside the NE has one past event (12/06), which verified, so it stays.
**Effect on 451 past Days 4-5 maps:** 5 change (3/16/26 twice, 11/06, 11/26, 12/14): 31 cells lowered, none verified SLGT+.
12/06 is unchanged. **12/21 run (copy test):** Day 3 MDT 112 -> 47; Day 4 80 -> 0, no 25% left in the East; West unchanged.
**Costs:** Day 3 R lost 2 of 10 past hits; a real NE event on the scale of 1/9/2024 would show as a hatched SLGT on Days 4-5.
Day 3 still shows 55% cells where the calibration itself is that high.

## 188 Result (run 2026-12-21; scripts/s188_d45_gefs.py; output/s188_d45_gefs.txt) - no candidate supported
385 valid days (2025-07-05 to 2026-10-04). Brier skill vs the impact truth (P(better than E2), seeds 0-2):

| Stratum | E2 (live) | NB no GEFS | MIX | LOW |
|---|---|---|---|---|
| All | .0709 | .0564 (0%) | .0685 (2-3%) | .0701 (21-22%) |
| East cool | .0557 | .0434 (0%) | .0535 (12-13%) | .0559 (59-60%) |
| East warm | .0670 | .0555 (0%) | .0664 (31-32%) | .0678 (80-81%) |
| West cool | .1095 | .0489 (0%) | .0958 (3-4%) | .0991 (0-1%) |
| West warm | .0617 | .0457 (0%) | .0560 (3-4%) | .0575 (4-6%) |

- The GEFS base carries real skill; removing or halving it is worse everywhere.
- **The "GEFS out of step" idea has support where the gap is large** (reported, not deciding): East cells >= .15 with E2 more
  than 1 logit above the model without the GEFS. Cool: 142 cells, 14 days, forecast .24, observed impact .05, PP SLGT+ 13%
  (vs 36-37% at smaller gaps). Warm: 759 cells, 85 days, forecast .21, observed .11. Below a 1-logit gap E2 is about right in
  the warm season; in the cool season it is high from about +.5 (.22 forecast, .14 observed).
- Next candidate (needs its own pre-registration): lower E2 only where the gap exceeds a set size, East only.

## 189 East cool-season MDT on Days 3-5 needs instability or wet ground (pre-registered 2026-12-21, before any 2007-2019 number)
**Why:** after 187, Day 3 of the 12/21 run still shows a Northeast MDT area (17Z update 13 cells, up to .68) with GEFS-mean CAPE
of 20-50 J/kg. The forecaster asked for something that fixes such a case without hurting others. RRFS / REFS do not reach these leads.
**Exploratory findings that produced the rule (post hoc, 2021-10 to 2026-12, not evidence for it):**
- A CAPE floor alone keeps the past model MDT hits but would also block real low-CAPE events: 28% of East cool-season PP MDT
  cells (days with 15+ cells) had Day 4 GEFS-mean CAPE < 150 (12/2023, 1/2024, 2/2025).
- Rain amount alone does not separate this run from those events. Soil moisture does better: with CAPE < 150 and Day 4 GEFS rain >= 1.5 in,
  PP MDT+ was 5-15% of cells below the 80th soil percentile and 26-39% above it.
- Cutoffs (150 J/kg, 80th percentile) were chosen on these data.
**Rule (fixed here):** East (as 187), Oct-May, Days 3-5: a cell in [.40, .70) after the 187 step is shown at .39 (hatched) if the GEFS-mean
CAPE (180-0 mb, max of the 5 6-hourly times of the valid day) is < 150 J/kg AND the GEFS-mean 0-10 cm soil moisture at the start of the
valid day is below the 80th percentile of that cell's Oct-May values. Missing soil or CAPE -> unchanged. HIGH, SLGT and MRGL unchanged.
**Independent test:** GEFSv12 reforecast control member, Day 3 (F60-F84), valid Oct-May 2007-2019, against PP v5-hist (used for "does
this happen", not for scoring the model; the ML model cannot be rerun for those years). Percentiles from the reforecast's own Oct-May days.
Differences from live: one member rather than the mean, and surface rather than 180-0 mb CAPE.
**PASS** (East cells, CAPE < 150, Day 3 rain >= 1.5 in), all of:
1. PP MDT+ rate below the 80th soil percentile is at most half the rate above it, and the upper 97.5% day-block bootstrap bound of the
   ratio is < 1 (seeds 0-2);
2. PP MDT+ rate below the 80th percentile is <= 15%;
3. the ratio is < 1 in at least two thirds of the cool seasons that have any PP MDT+ cell in the sample.
**Reported:** the same with rain >= 1.0 in, NE and non-NE separately, the real events the rule would have lowered (cost), and the effect
on every past model MDT map (backtest + live), with hits lost.
**If PASS:** build on a copy, show before / after, live only on the forecaster's OK. **If FAIL:** no change.

## 189 Result (run 2026-12-21) - PASS on the 2007-2019 test, narrowly on criterion 1; DEPLOYED with 189b and 189c from the 12/22 00Z run (forecaster's OK)
All 3,162 Oct-May days 2007-2019 were read. (A first download stopped after 359 days, 2007-2008, and its partial score, ratio .53, was seen
before the full one. The rule and the criteria were not changed.)
| East, CAPE < 150, rain >= 1.5 in | Cells | Days | PP MDT+ | PP SLGT+ |
|---|---|---|---|---|
| soil below the 80th percentile | 19,056 | 1,189 | 4.6% | 18% |
| soil at or above it | 8,739 | 752 | 9.4% | 31% |
1. Ratio .49 (needs <= .50), upper bound .71-.72 (seeds 0-2): pass, narrowly. 2. 4.6% <= 15%: pass. 3. Ratio < 1 in 11 of 14 seasons: pass.
Rain >= 1.0 in: ratio .41. For comparison, CAPE >= 150: 9.5% not wet, 23.7% wet.
- **Not NE:** 4.1% vs 9.8% (ratio .42). **NE: 6.8% vs 7.0% (ratio .96): wet ground does not separate the NE cases.**
- **Cost:** 21% of real MDT cells with rain >= 1.5 in (all CAPE) are in the lowered class, e.g. most of 10/8/2009, 12/1/2010, 4/16/2011, 12/21/2013 and
  10/31/2019. The rule stops at Day 3, so Days 1-2 can still show them.
**Past model MDT maps** (exact rule, same-run CAPE and soil, after the 187 step, with PP): Day 3 131 -> 117 cells, hits 17 -> 17; Days 4-5
102 -> 97, hits 73 -> 73. 12/06/2026 keeps all its hits.

### 189b No wet-ground exception in the Northeast (post hoc: decided after the 189 result, so not covered by its pass)
**Why:** a second round of rain wets the ground by itself. Used on Day 3, the 189 rule would keep 61 of the 80 cells that the 12/21 run had for
12/24, 98% of them in the NE with CAPE near 70. NE cells with CAPE < 150 had PP MDT+ on 5-7% (rain 1.5-2 in), 7-11% (2-2.5 in) and
10-24% (over 2.5 in) in 2007-2019. In 2021-2026 the wet class was higher (35-69%), but on 3-9 days, mostly 1/2024.
**Rule:** in the NE an MDT on Days 3-5 needs CAPE >= 150, wet ground or not. Past model NE MDT after 187 with PP: 28 cells, 2 events, 0 hits.
With 189 + 189b, past maps: Day 3 131 -> 113 cells, hits 17 -> 17; Days 4-5 102 -> 97, hits 73 -> 73.
**Cost:** events like 12/18/2023 and 1/9/2024 would show as a hatched high-end SLGT until Day 2.

### 189c Heavy rain on wet ground keeps an MDT, Day 3 outside the Northeast (post hoc: chosen after the 189 result and after seeing the 12/21 run)
**Why:** the forecaster was concerned that areas that may really be upgraded were lost. On 12/21 Day 3 the 187 step, not 189, removed every MDT cell
on the southern Appalachian escarpment (calibrated just under .40), where the GEFS mean had 3-4.5 in on wet ground in long-duration upslope flow.
**Evidence, 2007-2019, outside the NE:** rain >= 3 in on wet ground: PP MDT+ 35% (day-block 95% range 23-45%; 1,641 cells, 265 days); with CAPE < 150
alone 29% (16-42%). The other kept cells (wet or CAPE, 1.5-3 in): 11% (9-13%). NE with CAPE < 150 and 3-4 in on wet ground: 12%, so the NE is left out.
**Rule:** Day 3, not NE: >= 3 in GEFS-mean 24-h rain and soil at or above the 80th percentile keeps an MDT, and gives back one that only the 187 step
removed. Cutoffs of 2-3.5 in were looked at; 3 in was taken as the round value.
**Past model maps:** gives back 3 cells (12/13 and 12/14/2026, 0 hits, provisional PP), so it is untested on real model hits. 12/21 run: 4 cells back.
**Looked at, not taken:** giving back every remap-only MDT with both CAPE and wet ground: +85 past cells, +13 hits, all from 5/25-26/2026; 15 other days had none.

## 190 Pacific Northwest Days 4-5: does a cool-season Slight need wet ground? (pre-registered 2026-12-21, before any 2007-2019 number for this region)
**Why:** since 10/14 the Days 4-5 maps drew SLGT in the Pacific Northwest on 8 (Day 4) and 7 (Day 5) valid days; provisional PP had not even
MRGL there on any of them, and most were gone by Day 3. Sections 154 and 179 showed that rain extremeness and a plain scale-down do not help.

**Exploratory look that produced the idea (not evidence):** Pacific Northwest Day 4-5 SLGT+ areas, 2025-26 backtest and this season. GEFS rain is
the same for busts and hits (about 0.8-1.5 in). Mean soil-moisture percentile (0-10 cm, start of the valid day): PP SLGT+ cases .71-.82 (three
storms), busts mostly .08-.70 (highest .76).

**Independent test:** GEFSv12 reforecast control, Day 3, Oct-May 2007-2019 (data/processed/s189_refcst) vs PP v5-hist. Region: land, 45N and
north, 120W and west. Cells with 24-h rain >= 1.0 in. Wet = soil at or above the cell's own Oct-May 70th percentile.
**PASS (all):**
1. PP SLGT+ rate on not-wet cells <= half the rate on wet cells;
2. the upper bound (95%, season-block bootstrap, 2000 draws, seeds 0-1) of that ratio is < 1;
3. not-wet rate below wet rate in at least 2 of 3 seasons that have any PP SLGT+ in these cells;
4. at least 75% of the PP SLGT+ cells are on wet ground (what the rule would keep).

Reported only: MRGL+; 60th / 80th percentile; rain >= 1.5 in; Oct-Dec and Jan-May separately.
**Then, if it passes (candidate rule):** Oct-May, this region, Days 4-5: a SLGT+ cell that is not wet is shown at .14 (MRGL). Check on the 2025-26
backtest against PP v5.3 (SLGT+ hits kept >= 85%, SLGT+ CSI not lower) and on this season's runs (context only). Days 1-3 reported only.
Nothing goes live without the forecaster's OK.

**190 Result (scripts/s190_pnw_soil.py; output/s190_pnw_soil.txt): FAIL, on criterion 2 only.** PP SLGT+ on 0.73% of not-wet cells vs 2.52% of wet
cells, ratio .29 (criterion 1 met); upper bounds .96 / 1.05 (criterion 2 needs both < 1: not met); 5 of 7 seasons (met); 139 of 174 hit cells on
wet ground, 80% (met). Only 14 storm days carry the SLGT+ cells. MRGL+: 4.3% vs 8.0%, ratio .54 (.88 / .90).

### 190b Replication, Oct-May 2021-10 to 2025-05 (written after the 190 result, before any number from this period)
A second sample after a near miss is weaker evidence than a first pass, so it must stand on its own. Same region, rain and 70th-percentile
definitions; operational GEFS ensemble mean at Day 4 (dataset_d15m) vs PP v5-ext; each cell's percentile from these same months.
**Replicates if:** ratio <= .5 here, and 190 + 190b pooled has both upper bounds (seeds 0-1) < 1. Otherwise no rule is offered on this basis.
The effect of the candidate rule on the 2025-26 backtest and on this season is computed either way, as description only.

**190b Result (scripts/s190b_pnw_soil.py; output/s190b_pnw_soil.txt): REPLICATES.** PP SLGT+ on 0 of 335 not-wet cells vs 51 of 1,218 wet cells
(4 storm days). Pooled with 190: ratio .24, upper bounds .57 / .56. MRGL+ pooled ratio .48 (.73 / .73).

**Candidate rule on our own maps (scripts/s190c_pnw_rule.py; description):**

| Days 4-5, Pacific Northwest | SLGT+ cells | hits | CSI | bias |
|---|---|---|---|---|
| 2025-26 backtest, now | 374 | 83 | .153 | 1.48 |
| 2025-26 backtest, with the rule | 341 | 83 | .163 | 1.35 |
| This season (provisional PP, context), now | 392 | 0 | - | - |
| This season, with the rule | 292 | 0 | - | - |

- It loses no backtest hit, but removes only about a quarter of this season's false cells and none of the bust days completely.
- Days 1-3 would lose 6 of 104 hits (CSI .167 -> .165; chain without the 176 / 178 steps): not a candidate there.
- **Status: not live; offered to the forecaster as a small, safe improvement, not as the fix.**

**Where the high Days 4-5 numbers come from (exploratory).** Valid 11/10: v1.0 base .16, v1.2 .44, E2 .60 at Day 4; .07 / .26 at Day 3 with the same
GEFS rain. The stack step raises busts and hits alike (AIGEFS spread, low-threshold ECMWF ENS terms); there is no input error. E2 first guess in this
region, cool season: .39 forecast vs .22 observed, .69 vs .50 (official label). Section 66 already recorded E2 as slightly worse in the West cool season.
**Next candidate (needs its own pre-registration):** v1.2 instead of E2, or soil moisture as a stack input, for the West cool season at Days 4-5.

### 190d Review of 10/14 - 12/19/2026 (67 valid days, published maps before 187 / 189, provisional PP; exploratory)
- Too high: 11/26 Northeast (59-73 SLGT and 12-30 MDT cells on Days 1-3, PP MRGL only; first guess max already .69), 12/13-12/14 Southeast, 10/29 Plains.
- Missed at every lead: 10/23 NM, 10/30 W TX, 10/31 Gulf Coast, 11/04 TN / GA. GEFS-mean rain over the flooded cells was only 0.1-0.6 in. For 10/31 the
  RRFS had local maxima of about 5-7 in at Days 1-3 (highest Stage IV pixel about 16 in, not quality-checked), but the REFS probability of exceeding FFG was 16% at most.
- REFS P(rain > FFG) added to the final map (leave-one-day-out, 45-46 days): Day 2 CSI at equal size MRGL+ .319 -> .364, SLGT+ .282 -> .294, Day 1 no change;
  every interval includes zero. Not enough days yet; keep capturing.
- The city / office boosts are not clearly at fault: averaged by day, boosted and unboosted SLGT+ areas verify the same (about 40%), and the final map ranks
  cells as well as or better than the first guess.

## 191 Pacific Northwest only: lower the impact scale in the cool season (pre-registered 2026-12-21, before any candidate was scored)
**Why (seen before writing this):** bias against PP v5.3, Oct-May 2025-26, live chain. Pacific Northwest box (land, 45N+, 120W and west): MRGL+ 1.47 on
Days 1-3 and 2.83 on Days 4-5; SLGT+ .92 and 1.48. The rest of the West is too low (Days 4-5 SLGT+ .34 S OR / N CA, .35 S CA / S NV, .04 Four
Corners / Rockies). Section 179b scaled the whole Pacific region, which mixes the two, and failed. So the size of the box bias is known; whether a
correction improves skill, and by how much, is not.

**Candidates (box only, Oct-May):** calibrated value and raw coverage are multiplied by k_dry on cells below their own 70th-percentile soil moisture
(section 190 definition) and by k_wet on the others, then the live chain runs. k_dry in {1, .85, .7, .5, .35}, k_wet in {1, .85, .7, .5}, k_dry <= k_wet.
No soil value -> k_wet. Judged separately for Days 4-5 (191a) and Days 1-3 (191b; the 176 / 178 steps are left out on both sides).
**Score:** mean of MRGL+ and SLGT+ CSI in the box, pooled over the leads. **Selection:** highest score; within .003 the smaller change.
**PASS (all):**
1. nested leave-one-month-out (the pair is chosen on the other months): pooled score gain >= +.010;
2. chosen pair: day-block bootstrap (2000 draws, seeds 0-1) 2.5% bound of the gain > 0;
3. SLGT+ hits kept >= 85%, and no storm (valid day with 5+ PP SLGT+ cells in the box) loses all its SLGT+ hits at a lead where it had 5 or more;
4. MRGL+ CSI and SLGT+ CSI each not lower.
This season's published runs are context only (provisional PP has no box MRGL+ at all, so any cut looks good there).
Nothing goes live without the forecaster's OK.

**191 Result (scripts/s191_pnw_scale.py; output/s191_pnw_scale.txt).**

| Box, backtest | Pair (dry / wet) | MRGL+ CSI | MRGL+ bias | SLGT+ CSI | SLGT+ bias | SLGT+ hits | Verdict |
|---|---|---|---|---|---|---|---|
| 191a Days 4-5 | now | .190 | 2.83 | .153 | 1.48 | 83 | |
| | **.35 / .85 (chosen)** | .246 | 1.87 | .164 | 1.03 | 72 | **PASS** |
| | .35 / 1 (dry only) | .233 | 2.04 | .164 | 1.34 | 83 | |
| 191b Days 1-3 | .35 / 1 (chosen) | .269 -> .292 | 1.47 -> 1.19 | .167 -> .166 | .92 -> .84 | 99 of 104 | FAIL (criteria 2 and 4) |

191a: nested gain +.032, lower bounds +.0086 / +.0087, no storm lost. The chosen k_dry is the edge of the tested range. This season (context,
approximate re-chain): false SLGT+ cells 392 -> 251, MRGL+ 949 -> 710; so most of this season's false area would still be drawn. NOT live; offered.

## 192 Rest of the West, Days 4-5: raise the impact scale in the cool season? (pre-registered 2026-12-21, before any candidate was scored)
**Why (seen before writing this):** Days 4-5 SLGT+ bias, Oct-May: backtest .34 (S OR / N CA), .35 (S CA / S NV), .04 (Four Corners / Rockies); this season
.16 / .50 / .24 against provisional PP, while 46-87% of the SLGT+ cells we do draw verify.
**Candidates, each box on its own:** A = West, 38-45N, W of 119W; B = West, south of 38N, W of 114W; C = West, E of 114W. Calibrated value and raw coverage times
k in {1, 1.15, 1.3, 1.5, 1.75, 2, 2.5}, then the live chain. A cell that was below .40 is held at .39, so the step never makes a new MDT.
**Score** as 191; selection: highest score, within .003 the smaller k.
**PASS (all):** (1) nested leave-one-month-out gain >= +.010; (2) day-block 2.5% bound > 0 at both seeds; (3) MRGL+ and SLGT+ CSI each not lower, bias of
each <= 1.25; (4) this season's published runs (out of sample, provisional PP, approximate re-chain): score not lower, and neither CSI lower by more than .01.
Nothing goes live without the forecaster's OK.

**192 Result (scripts/s192_west_up.py; output/s192_{A,B,C}.txt): FAIL in all three boxes**, each on one criterion, although the score rises in both seasons
for every k up to 2 (A and C: the chosen k makes MRGL+ too wide, bias 1.43 / 2.01; B: k 2.5 is best last season but lowers this season's score).

### 192b Second look: raise only what is already MRGL (written after the 192 result, before scoring; same data, so weaker evidence)
One fixed setting, no selection: **k = 1.5** in boxes A, B and C together, Oct-May, Days 4-5, applied only to cells whose live value is already MRGL+; the MRGL+ area is
unchanged by construction, and no new MDT is made (.39 limit). k = 2 is reported only.
**PASS (all):** (1) SLGT+ CSI higher in each box in both seasons; (2) boxes pooled: day-block 2.5% bound of the SLGT+ CSI gain > 0 at seeds 0-1 in both seasons;
(3) SLGT+ bias <= 1.25 in each box and season; (4) of the added SLGT+ cells, at least 1 in 3 verify SLGT+ in each season, pooled.
Nothing goes live without the forecaster's OK.

**192b Result (scripts/s192b_west_promote.py; output/s192b_west_promote.txt): PASS on all four criteria** (second look at the same data as 192).

| West outside the Pacific Northwest box, Days 4-5 | SLGT+ CSI now | x1.5 | SLGT+ bias A / B / C | added cells | on PP SLGT+ / MRGL+ |
|---|---|---|---|---|---|
| Oct-May 2025-26, PP v5.3 | .185 | .255 | .34 / .35 / .04 -> .73 / .60 / .20 | 732 | 43% / 71% |
| 10/14-12/19/2026, provisional PP | .189 | .279 | .16 / .50 / .24 -> .53 / 1.10 / .65 | 957 | 39% / 69% |

Lower bounds of the CSI gain: +.036 / +.036 and +.031 / +.033. Every box gains in both seasons. The MRGL+ area is unchanged. Cost: whole days of false SLGT, mainly 10/29-10/31 and
11/16-11/17/2026. NOT live; offered.

## 193 Slight line by region, season and lead, Days 1-5 (pre-registered 2026-12-21, before any candidate was scored)
**Why (seen before writing this):** SLGT+ bias of the live chain by region: Days 4-5 .08-.68 almost everywhere in both seasons of the year (WEST other warm 1.10) while MRGL+ bias is
mostly 1.0-1.4; SE cool too low at every lead (backtest .69 / .53 / .48 / .18, this season .61 / .62 / .37 / .36); WEST other warm 1.28-1.36 on Days 1-3.
**Change tested:** final values in [.05, .40) are multiplied by k and kept inside [.05, .39]. The MRGL+ area and every MDT+ cell stay exactly as they are; only the
SLGT line (and the .25 shade) moves. k in {.7, .85, 1, 1.25, 1.5, 1.75, 2}.
**Groups (36):** region (Pacific without the Pacific Northwest box, WEST other, MDWST, NE, PLAINS, SE) x season (Oct-May, Jun-Sep) x lead (Days 1-2, 3, 4-5).
The Pacific Northwest box is left out (section 191).
**Selection in a group:** highest SLGT+ CSI; within .003 the k nearest 1. **A group is adopted if all hold:**
1. nested leave-one-month-out SLGT+ CSI gain >= +.010;
2. day-block bootstrap (4000 draws, seeds 0-1): 0.5% bound of the gain > 0 (strict because of 36 groups);
3. SLGT+ bias after the change between .5 and 1.2, or closer to 1 than before without passing 1.2;
4. Oct-May groups: this season's published maps (out of sample, provisional PP) SLGT+ CSI not lower. Jun-Sep groups have no independent season: they are
   reported as candidates for the June 2027 refit, not offered now.
Nothing goes live without the forecaster's OK.

**193 Result (scripts/s193_slight_line.py; output/s193_slight_line.txt).** 2 of 36 groups adopted, both Oct-May, Days 4-5: Pacific without the Pacific Northwest box (k 2, SLGT+ CSI
.227 -> .327; this season .324 -> .344) and WEST other (k 2, .054 -> .182; this season .136 -> .262). This agrees with 192b, which used other boxes and scaled an earlier step.
- SE Oct-May improves in both seasons at every lead group but fails criterion 3: the CSI-best k draws too much (bias 1.24 / 1.82 / 1.35).
- MDWST, PLAINS and NE Days 4-5 Oct-May: too wide at the CSI-best k, and MDWST gets worse this season. No change.
- Jun-Sep: no group meets criteria 1-3. No candidate for the June 2027 refit from this test. The WEST other excess on Days 1-3 is not improved by a smaller k.

### 193b SE, Oct-May: size-matched setting (written after the 193 result, before scoring; same data, so weaker evidence)
For each lead group k = the largest tested value whose backtest SLGT+ bias is <= 1.2 (chosen by size, not by CSI). **Adopted per lead group if:** backtest CSI gain has a 0.5% bound
> 0 at both seeds; this season's CSI is not lower and its bias is <= 1.3; and at least 1 in 3 of the added SLGT+ cells verify SLGT+ in each season.

**193b Result (output/s193b.txt): not adopted.** SE Oct-May gains in both seasons at every lead (CSI .179 -> .208, .142 -> .189, .048 -> .158; bounds > 0), but only 28 / 25 / 26% of the
added cells verify last season (1 in 3 was required; this season 37 / 44 / 37%). National effect of the West Days 4-5 change alone (k 1.5): SLGT+ CSI .119 -> .139
last season, .195 -> .240 this season.

## 194 The West Days 4-5 change against UFVS and event by event (pre-registered 2026-12-21, before any UFVS number for this change)
**Why:** forecaster: UFVS alone ignores impacts, PP alone is broad. So a change is checked three ways: UFVS for the honesty of the probabilities, PP for the category, and
each event counted once so that one storm cannot decide it.
**Change:** Oct-May, Days 4-5, regions Pacific (without the Pacific Northwest box) and WEST other: final values in [.05, .40) times 1.5, kept in [.05, .39].
**PASS (all):**
1. UFVS (full, frozen-precipitation mask; within 40 km as posted): the added SLGT cells are observed >= 15% of the time in each season (the definition of SLGT);
2. events: valid days with 8+ SLGT cells in the West in PP or in either map. Neighbourhood CSI against PP SLGT+ (hit = within 2 cells) is better in more events than
   it is worse, in each season, and the mean over events is higher in each season;
3. no season has more events that go from no SLGT area (< 8 cells) to a false one (8+ cells, none within 2 cells of PP SLGT+) than events that gain hits.
This season uses valid days to 12/14 for UFVS (later days are not final). **Reported only:** UFVS frequency of the current SLGT+ and MDT+ cells by region, and of the Pacific
Northwest cells that section 191a would lower.

## 195 Blend with the previous run, Days 1-4 (pre-registered 2026-12-21, before any candidate was scored)
**Why:** the final map uses one GEFS cycle; averaging with the previous day's map for the same valid day is a cheap larger ensemble and reduces run-to-run jumps. 33a tested a
filter (delete what the last run did not have), not a blend.
**Change tested:** s = (1 - w) logit(p, lead d) + w logit(p, lead d+1, previous init), p clipped to [.002, .98], w in {0, .2, .35, .5}. The MRGL and SLGT lines on s are set so
that the number of cells per level equals the current map's number over the training months (same area, so only placement is judged). Cells now MDT+ stay MDT+; no new MDT.
**Groups (8):** Day 1, 2, 3, 4 x Oct-May, Jun-Sep. All land. Truth PP v5.3. Only valid days with both leads.
**Selection:** w with the highest mean of MRGL+ and SLGT+ CSI; within .002 the smaller w. **A group is adopted if all hold:** (1) nested leave-one-month-out gain of that mean
>= +.005 (w and lines from the other months); (2) 0.5% day-block bound > 0 at seeds 0-1; (3) neither level loses more than .002; (4) Oct-May: this season's published maps, with
the backtest lines and w, mean CSI not lower. Nothing goes live without the forecaster's OK.

**195 Result (scripts/s195_prev_run_blend.py; output/s195_prev_run_blend.txt): FAIL in all 8 groups.** At equal area the previous run adds no placement skill: the best weight is 0 in 7 of 8
groups (.2 for Day 2 Oct-May, nested gain +.001), and SLGT+ CSI falls steadily with the weight on Days 3-4. This season's maps look a little better on Days 1 and 3 (68 days), which does not
change the verdict. No change.

**194 Result (scripts/s194_ufvs_events.py; output/s194_ufvs_events.txt): PASS on all three criteria.**

| West without the Pacific Northwest box, Days 4-5, Oct-May | added SLGT cells | UFVS observed | events better / worse | mean neighbourhood CSI | new false areas / events gaining hits |
|---|---|---|---|---|---|
| 2025-26 | 874 | 33.8% | 32 / 12 | .240 -> .367 | 9 / 46 |
| 10/14-12/14/2026 (62 UFVS days) | 1140 | 26.8% | 21 / 3 | .164 -> .315 | 16 / 24 |

Counted once per valid day: better 20, worse 5; and 13 / 1. Events of this season run to 12/19 against provisional PP. NOT live; offered.
**Reported only, section 191a cut in the Pacific Northwest (scripts/s194b_pnw_cut_ufvs.py):** UFVS frequency of the SLGT cells it removes 20% / 1% (last / this season; n 153 / 153), of those it
keeps 40% / 0%. Pooled the removed cells are at about 10%, i.e. MRGL odds, but last season alone they met the SLGT definition (mainly 12/08-12/09/2025). Removed MRGL cells: 7% / 5%, at
the MRGL limit. The dry-ground-only version removes SLGT cells at 27% / 1%. So the cut is right on PP and on this season, and only borderline on UFVS last season.

**Decision 2026-12-21:** the section 191a cut (Pacific Northwest, Days 4-5, Oct-May) goes live from the 12/22 00Z run (forecaster OK; scripts/west_cool.py). The section 194 raise for the
rest of the West stays off. Description of why it helps (backtest / this season, cells that verified PP SLGT+, Days 4-5): median first guess .13 / .11, after the impact calibration .06 / .07;
46% / 47% of them are in our MRGL and only 19% / 21% in our SLGT, so the storms are mostly found but graded one level low. The three best days give 29% / 65% of the added hits.

## 196 The raise only in Southern California, Arizona and New Mexico (pre-registered 2026-12-21, before scoring without the big days)
**Why:** the forecaster finds a case for S CA, AZ and NM but not for the whole West; three days carried 65% of this season's added hits in section 194.
**Change:** as section 194 (final values in [.05, .40) x 1.5, kept in [.05, .39], Oct-May, Days 4-5) in two boxes only, within the regions Pacific / WEST other:
SCA = lon <= -114.5, lat < 37.5 (with southern Nevada); AZNM = lon > -114.5, lat < 37.
**Already seen (194, all days):** share of added cells on PP SLGT+: SCA 47% / 27%, AZNM 40% / 37% (last / this season). So this is a stress test on known data, not independent evidence.
**Scored without the three valid days with the most added hits, per season, both boxes together. PASS (all):**
1. PP SLGT+ CSI higher in each box in each season;
2. both boxes: 2.5% day-block bound of the CSI gain > 0 at seeds 0-1 in each season;
3. UFVS observes the added cells >= 15% of the time in each box in each season;
4. valid days counted once (neighbourhood CSI as in 194): more better than worse in each season;
5. on all days, SLGT+ bias <= 1.25 in each box and season.
**Reported only:** northern California / southern Oregon and the interior, same measures; k 1.25 and 1.75. Nothing goes live without the forecaster's OK.

**196 Result (scripts/s196_southwest_raise.py; output/s196_southwest_raise.txt): FAIL** on criteria 2 (this season's bound -.019), 3 (AZNM: UFVS 10% / 8%) and 5 (SCA bias 1.27 this season).

| Box, Days 4-5, x1.5 | added cells on PP SLGT+ (last / this season) | UFVS observed | PP CSI all days | PP CSI without the 3 biggest days |
|---|---|---|---|---|
| S CA | 47% / 27% | 39% / 28% | .271 -> .350; .359 -> .365 | .254 -> .330; .285 -> .293 |
| AZ / NM | 40% / 37% | 11% / 12% | .041 -> .159; .122 -> .202 | .000 -> .072; .078 -> .108 |
| N CA / S OR (reported only) | 32% / 35% | 44% / 47% | .157 -> .202; .126 -> .231 | .175 -> .219; .126 -> .235 |
| interior (reported only) | 6% / 39% | 31% / 38% | .000 -> .012; .179 -> .329 | .000 -> .000 in both |

**Limits section 194:** its pooled UFVS pass hid that the added AZ / NM cells flood at MRGL, not SLGT, frequency in both seasons, and the interior gain comes from the biggest days only.
**Exploratory, found after the fact (scripts/s196b_by_box_events.py):** northern California south of 42N gains in both seasons on both truths: CSI .172 -> .226 (11 days better, 1 worse) and
.130 -> .268 (5 better, 0 worse), day-block bounds +.009 / +.036. Southern Oregon gains nothing. One of four boxes picked after seeing the numbers, so weaker evidence. Nothing goes live.
**What the UFVS hits are (exploratory, scripts/s196c_hit_types.py; output/s196c_hit_types.txt; last season / this season to 11/29).** CORRECTED the same day: the first version used the
UFVS "LSRFLASH" layer as flash flood reports, but that layer is a copy of the USGS gauges (section 156). With the NWS storm reports, added cells near a flash flood report: N CA coast
(west of 122.5W) 3% / 0%, N CA inland 3% / 7%, S CA 9% / 4%, AZ / NM 21% / 11%, Pacific Northwest box 1% / 0%. Near another flood report: N CA coast 21% / 46%, inland 36% / 70%. So N CA
flooding is mostly not flash flooding, as the forecaster expected, but not absent. The N CA raise is not offered; REST stays False.

## 197 Audit of the verification layers (2026-12-21; forecaster asked; measurement, no live change)
**Question:** does each layer contain what its name says, on the right day, and do our truths use it correctly?

| Layer | Verdict | Evidence |
|---|---|---|
| UFVS LSRFLASH ("flash flood reports") | WRONG CONTENT | same size as the USGS file in every served copy (all lead / issue names, about 900 days); 39% of its points repeat the next day; 0% of 18,900 real flash flood reports are in it |
| UFVS LSRREG (regular flood reports) | OK | 93% of FLOOD reports within .1 deg (coordinates are rounded); about 1% of flash flood reports |
| UFVS USGS | OK as gauges | includes gauges that stay high for days |
| UFVS ST4gFFG, ST4gARI | right day | cells rank .89 in our own Stage IV 6-h rain on the day itself, .56-.69 one day off |
| UFVS ST4gARI, missing files | PARTIAL GAP | 98 of 529 valid days since 7/2025 have no file; 3 exist under another name; most are quiet days, but 8% have 100+ of our own 5-yr exceedance points |
| Flash Flood Warnings | OK | 95% of flash flood reports are in a warned cell that day, 21-24% one day off; no bad durations. A cell counts if a warning touches it: 37% of warned cells are < 5% covered |
| NWS reports, FLASH FLOOD | OK | 33 of 33,012 mention a non-rain cause. 1,234 are debris flows, counted as flash floods |
| NWS reports, FLOOD | SMALL ERRORS | about half of the "river" class (180 of 365 since 7/2025) is only loosely worded ("minor flooding" on a road); 90 of them had 1 in+ of rain |

**Which of our truths miss the real flash flood reports** (share of cells near one that the truth counts): Storm Events labels (first-guess base) 93%; section 114 impact truth 86%; UFVS
v2 / v2w (first-guess stack, official score) **69%**. PP v5.3 already uses the real reports. The gap in UFVS cells is largest in AZ / NM Oct-May (32%), S CA (20%), AZ / NM (18%) and the NE (18%) Jun-Sep.
**Effect on this week's results:** section 196 still FAILS (this season's bound -.019, S CA bias 1.27, AZ / NM 11% without the biggest days), but AZ / NM is no longer clearly Marginal: 22% / 18% on all
days instead of 11% / 14%. The section 191a cut is unchanged (removed SLGT cells 20% last season; 6% to 11/26 this season). Refiling the river reports changes PP by +0.4% MRGL+, +0.6% SLGT+, +1.3%
MDT+ on the 58 affected days.
**Not shown:** whether WPC's own scores lack the reports. In its served practically perfect files, isolated flash-report clusters reach 5% in 5 of 39 and regular-report clusters in 7 of 38.
**Scripts:** s197_ufvs_flash_gap, s197b_layer_identity, s197c_wpc_pp_knows, s197d_rain_warning_check, s197e_river_words. **Next (each needs its own pre-registration or OK):** UFVS truth with the real reports
for scoring, then as a refit target for the first-guess stack; the wording fix for river reports as a PP version change; scoring by event and by region as the default.

## 198 Refit on truths that include the real flash flood reports (pre-registered 2026-12-21, before any fit or score)
**Why.** Section 197: the UFVS file named flash flood reports is a gauge copy, so the first-guess stacks (Days 1-3 v2.0, Days 4-5 E2) and their regional maps were trained on a truth that counts only
69% of cells near a real flash flood report. The impact calibration was also fitted on the old impact truth (section 159 passed the clean one for its lower chain but it was not deployed).

**Truth.** UFVS-c = the training truths as they are (ufvs_v2_masked; v2w for the West cool-season maps) OR land cells within 40 km of a rain-driven NWS flash flood report. Nothing is removed.

**Arms** (same rows, inputs, folds, fitter, calibration map, regional maps, gates; all leave one month out, Jul-Oct 2026 held back as before; valid 2025-07-02 .. 2026-09-30):
- LIVE: stacks and maps on the current labels; impact calibration on the old impact truth. Must reproduce the stored live backtest first.
- A: LIVE first guess; impact calibration on the clean impact truth (159's).
- B: stacks and maps on UFVS-c; impact calibration on the clean impact truth.
Each goes through the same live chain (178 hybrid, remap, area rules, severity override; without the East and Pacific Northwest cool-season steps, which only lower cells and are the same for all arms).

**Scores.**
- (1) First guess, arm B stacks vs current stacks, fair BSS on Flash Flood Warnings alone (a truth neither label set contains): Days 1-3 and Days 4-5 pooled, seeds 0-2.
- (2) End product vs PP v5.3: CSI at MRGL+, SLGT+, MDT+; Days 1-5 pooled, by lead day, and by region x season (6 regions, Oct-May / Jun-Sep). 7-day blocks, 1000 resamples, seeds 0-2.
PP v5.3 and the clean impact truth share sources, so (2) favors A and B over LIVE in one respect: it measures agreement with the category truth in use, not an independent truth. (1) is the independent check.

**Rules, for an arm to be offered for deployment:**
- (a) B only: (1) not worse: P(worse) < 50% for both lead groups on every seed.
- (b) SLGT+ CSI pooled Days 1-5 higher than LIVE with P(better) >= 90% on every seed; MRGL+ pooled not lower by more than .002.
- (c) No lead day where the 95% interval of the MRGL+ or SLGT+ change reaches below -.01.
- (d) No region x season group with an SLGT+ loss above .02 and P(worse) >= 90%.
- (e) MDT+ pooled: interval not below -.01, and false MDT+ cells (PP below SLGT) up by no more than 5%.
- (f) Then, before any deployment, a replay of this season (from 2026-10-14) through the live code: the same categories where nothing should change, no new glaring areas, and SLGT+ CSI not lower vs UFVS-c.
**Choice:** B if it passes; else A if it passes; else nothing changes. Reported, not rules: UFVS-c frequency of SLGT cells, bias, official UFVS scores.

## 198 Result (run 2026-12-21; output/s198_first.txt, s198_end.txt) - A FAIL and B FAIL on rule (e): too many false Moderates; everything else passes
- **Reproduction:** not bit-exact. Median difference from the stored live backtest under 1e-4, mean about 0, single cells up to .37 (Days 4-5). Cause found: the solver stops at a slightly different
  point with 2 threads than with more (largest coefficient change .05), the same size as a seed change. All arms were fitted with 2 threads, so the comparison is paired; the rebuilt arm is the LIVE reference.
- **(1) First guess refit vs Flash Flood Warnings alone, seeds 0-2: better on every seed.** Days 1-3 fair BSS .0843 / .0843 / .0849 -> .0869 / .0869 / .0867; Days 4-5 .0391 / .0390 / .0389 -> .0399 /
  .0401 / .0405; P(worse) 0% everywhere. Also not worse on UFVS as served (Days 1-3 +.0005..+.0009, Days 4-5 +.0012..+.0014). Rule (a) PASS.
- **(2) End product vs PP v5.3** (1,899 grids; CSI, bias): SLGT+ LIVE .263 (.76), A .268 (.80), B .267 (.80), P(better) 100% on every seed for both; MRGL+ .391 -> .392 / .392; MDT+ .110 for all.
  Rules (b), (c), (d) PASS for both. Largest losses: MDWST Oct-May SLGT+ .191 -> .175 (A) / .180 (B), inside the .02 rule. Largest gain: WEST other Oct-May .190 -> .205 / .210.
- **(e) FAIL:** false MDT+ cells 2,248 -> 2,744 (A) / 2,725 (B), +22% / +21% (allowed 5%). The Moderate cutoffs (128 / 140) were set on the old calibration, whose values are a little lower.

## 198b The same refits with the Moderate frequency held (pre-registered 2026-12-21, AFTER seeing 198; same data, so exploratory in that sense; before any 198b number)
**Candidates:**
- **B3:** B with the Days 1-3 MDT remap points raised so that the calibrated MDT+ cell count per lead equals LIVE's over the backtest. No truth is used to set them. Days 4-5 keep .40.
- **B2:** B below MDT; LIVE's own MDT+ cells exactly (new cells >= .40 are set to .39). Needs both model sets live.
- **A2:** A below MDT; LIVE's own MDT+ cells exactly.
**Rules:** (b)-(e) of 198 unchanged ((a) is already decided for the B stacks). **Choice:** B3 if it passes, then B2, then A2. B comes first because its first guess is better on warnings, which are in neither
label set; B3 comes before B2 because it is one model set. Rule (f), the replay of this season, still applies before any deployment.

## 198b Result (run 2026-12-21; output/s198b_run.txt) - B3, B2 and A2 all pass (b)-(e); B3 is the choice by the registered order, pending the replay (f)
- **Remap points:** Day 1 .40 -> .40, Day 2 .35 -> .3635, Day 3 .30 -> .3277 (matched to LIVE's calibrated MDT+ count; Day 2 lands 5% below it because of ties in the calibrated values).
- **B3 vs LIVE, PP v5.3, Days 1-5:** SLGT+ CSI .263 -> .267 (bias .76 -> .79), P(better) 100% on every seed; MRGL+ .391 -> .392 (bias 1.21 -> 1.25); false MDT+ cells 2,248 -> 2,189.
- **Cost of B3, stated plainly:** MDT+ CSI .110 -> .106, interval -.0074..-.0005. It is inside the registered limit (-.01) but it is a real, small loss. B2 has none by construction but needs both model sets live.
- **Also:** MDWST Oct-May SLGT+ .191 -> .180 (P(worse) 98%, inside the .02 rule). The gains are small overall; Day 3 SLGT+ (+.010) and WEST other Oct-May (+.020) are the largest.
- **Caveat:** 198b was designed after 198 on the same data, so these numbers are not an independent confirmation. Nothing is live.

## 198 (f) Result: replay of this season (run 2026-12-21; output/s198d_score.txt, s198e_check.txt) - B3 PASSES; not live, waiting for the forecaster's OK
- **Setup:** 25 archived 00Z runs, 10/14-11/09 (valid 10/14-11/13, 125 day-grids), through the live code (first guess, maps, gates, impact chain, East and West steps) with the live models and with B3 as real
  model files. The training data end 10/04, so this season is out of sample. The replay reproduces the archived first guess exactly on every run made with the current stack (10/25 on); earlier runs used an older one.
- **SLGT+ CSI:** PP v5.3 .185 -> .205 (P(better) 92%, 95% -.007..+.037); UFVS with the reports .137 -> .150 (97%, -.001..+.019). Higher at every lead day on both truths. Smallest gain with any
  3 days removed +.005 / +.009. MRGL+ .328 -> .337 / .164 -> .169. MDT+ about even (.066 -> .069 / .027 -> .028).
- **Where:** nearly all of it is WEST other (SLGT+ cells 1,220 -> 1,599; PP CSI .206 -> .246; share right 59% -> 57%). Elsewhere flat or slightly lower on few cells: SE .115 -> .104, NE .200 -> .161
  (72 -> 36 cells), Plains .159 -> .156, Pacific .256 -> .249. Pacific Northwest box unchanged (5 -> 6 cells).
- **Large area changes (>= 40 cells and 1.5x):** three. Two West Day 5 Slights grew and verified about as well as before (PP Slight+ inside 55 -> 91 of 142, 30 -> 57 of 79); one Midwest Day 2 false Marginal shrank 109 -> 61.
- **Limits:** one month, a few storms, mostly Southwest. The 12/19-12/22 event is not in it (its inputs are only in the cloud state), so the effect on that event is unknown.
- **If approved:** stack_v20_hfa_u_2run, lowrate_cal (+ _hfa_u), stack_e2, d45_fixes, impact_overlay. The June nudger was fitted on the old calibration and must be refitted before 2027-06-01.

## 198 storm check (cloud diag run 2026-12-22 01:25Z; scripts/s198g_storm.py) - HELD, not deployed
- **Setup:** the live models and B3 on the 12/19, 12/20 and 12/21 00Z runs with the live run's own inputs. The harness reproduces the archived first guess to under 1e-4 on every day.
- **Northeast Days 3-4: not hotter.** 12/21 run, NE region: Day 3 SLGT+ 91 -> 79 cells, 25%+ 64 -> 48; Day 4 192 -> 193, no 25%+ in either. Moderates 18 -> 14 cells on Day 3, none on Day 4 in either.
- **Reason for the hold:** the 12/21 Day 2 Slight in southern Louisiana / Mississippi (20 cells live) disappears. B3's first guess there is slightly HIGHER (up to .30 vs .26), but its impact calibration gives lower values,
  the area >= .15 shrinks, and the 15-cell size rule then removes what is left (values held at .149). The model already draws too few cool-season Slights in the Southeast (backtest bias .41).
- **Next:** score valid 12/22 (Day 2) and 12/23-12/24 (Days 3-4) for both when the truth is in, then decide. No live file was changed.

## 199 The 198 refit (B3) only in the interior West, Oct-May (pre-registered 2026-12-22, before any 199 number)
**Why:** B3's gain was nearly all in region WEST other (inland of 117W to about 104.5W); it lost a Louisiana Slight. **Known bias of this test:** the region was picked after seeing 198's results by region (backtest
Oct-May SLGT+ .190 -> .210, bias .40 -> .56; replay .206 -> .246), so passing the plain scores proves little. The rules below ask harder questions of the same data, and unseen runs are used where they exist.
**Candidate W:** the live product everywhere, except B3's final value in WEST other on Oct-May valid days, Days 1-5. Jun-Sep stays live: the live model already draws 1.25x too many Slights there and B3 1.40x.
**Rules (all in WEST other, Oct-May valid days, Days 1-5 pooled, unless stated):**
- (a) Backtest, PP v5.3: SLGT+ CSI higher with P(better) >= 90% on 3 bootstrap seeds, and still higher with any one month left out and with any one 3-day block left out.
- (b) Truths WITHOUT the added reports: SLGT+ CSI vs UFVS as served and vs Flash Flood Warnings alone, both with P(worse) < 50%.
- (c) MRGL+ CSI P(worse) < 90%; share of MDT+ cells that verify (PP MDT+) not down more than 3 points; false MDT+ cells (PP below Slight) up <= 5% of the nationwide count.
- (d) SLGT+ bias stays <= 1.0.
- (e) Events (Slight areas >= 8 cells): new false areas (no PP Slight within about 100 km) no more than events newly caught or caught better.
- (f) Season replay (10/14-11/13): SLGT+ CSI higher on PP, UFVS with reports and UFVS as served, and not lower on any of them with any 3 days removed.
- (g) Seam: grids that gain a jump of two or more categories across the region border <= 1% of grids.
**Also:** runs from 11/10 on that neither fit nor choice has seen, if there is enough interior West activity to test; at least the count of false Slights. **Choice:** W if all pass; otherwise nothing. The storm-check hold on the
East is unaffected, and going live needs the forecaster's OK.

## 199 Result (run 2026-12-22; output/s199.txt) - FAIL on (b) and (c); nothing deployed
- **Passes (a), (d), (e), (f), (g).** Backtest SLGT+ vs PP v5.3 .190 -> .210 (95% +.007..+.038; with the worst month out +.016), bias .40 -> .56; replay .206 -> .246 (UFVS with reports .149 -> .175, as served .137 -> .155);
  7 events caught better, 0 worse, 5 new false areas; seam jump on 1 of 854 grids.
- **Fails (b):** vs Flash Flood Warnings alone SLGT+ .112 -> .111, P(worse) 59% (limit 50%): no gain on the truth least related to the added reports (UFVS as served does gain, .047 -> .057).
- **Fails (c):** share of MDT+ cells that verify 39% -> 36% (28 of 72 -> 31 of 87; limit 3 points).
- **Also:** Day 1 is worse (.283 -> .270, P(worse) 88%); the gain is Days 2-4, mostly Day 3 (.200 -> .258). The added Slight cells verify less often than the old ones (55% -> 48% overall).
- **Unseen runs since 11/10:** the interior West had PP Slights on 11/19 (5 cells), 12/01 (49) and 12/02 (59). The 12/01-12/02 event is run with both versions next (inits 11/27-12/02). One event; it is reported and cannot change this FAIL.

## 199b The unseen 12/01-12/02 Southwest event (run 2026-12-22; output/s199b.txt) - B3 better on it; 199 stays FAIL
- **Setup:** inits 11/27-12/02 rebuilt in the cloud from the public archives, then both versions through the live code on the same inputs. The rebuilt first guess differs from the archived one by up to .2 in single
  cells (cause not traced; probably inputs that were late or later revised), so this compares the two versions, not what was issued.
- **Interior West, valid 12/01-12/02 (10 grids), PP v5.3:** SLGT+ CSI .383 -> .410 (right / drawn 284/486 -> 322/567), MRGL+ .604 -> .614, MDT+ .209 -> .263 (39/106 -> 49/115, so the MDT+ share right went up, 37% -> 43%).
  Largest single gain: Day 1 on 12/02, Slight cells right 1 -> 11 of 59. False Slight cells 202 -> 245.
- **Rest of the country, all valid days of these runs (12/01-12/06):** SLGT+ .374 -> .360, MRGL+ .469 -> .483, MDT+ .686 -> .704.
- **Reading:** one event, same direction as the backtest and the replay for the interior West; again no Slight gain elsewhere. By the pre-registration it cannot overturn the FAIL. Status: parked, off.

## 200 RRFS as a model input on Day 2, learned from five years of HRRR (pre-registered 2026-12-22, before any 200 score; forecaster asked)
- **Why:** 120 failed because REFS weights were learned on Aug-Sep only. HRRR has the same hourly rain back to 2021. So the rain-to-flooding step is learned on HRRR at Day 2 range, and RRFS is put through it. RRFS is
  never used to fit a weight against flooding.
- **Data:** 12Z HRRR f25-48 (the day after the run), valid 2021-09-17 on; 00Z RRFS f37-60 (Day 2), inits 2026-08-13 on (scripts/s200_pull.py). Hourly rain as 0.5-deg cell mean and max.
- **Step A:** LightGBM, live Stage A settings, one run's rain features + month + location (no antecedent rain, so nothing from after the run can leak in); trained on HRRR valid <= 2025-06-30, rounds by early stopping
  on 2025-01..06.
- **Step B (Day 2):** logistic on [logit live raw Day 2 stack (out of fold), logit Step A, its 5x5 maximum, 1-h and 3-h peak / FFG], labels as live. Fitted on HRRR, valid 2025-07-02..2026-08-12. Then the live maps, gates
  and impact step, unchanged. Control C: the same logistic with the live stack alone (separates RRFS from plain recalibration).
- **Known mismatch:** HRRR f25-48 is 12 h fresher than RRFS f37-60, so Step B may trust RRFS a little too much. No RRFS day: the live value stays.
- **Two versions:** U = RRFS as it is; M = RRFS rain features quantile-mapped to HRRR's (pooled land cells, valid 08-14..10-13, no flood data used). The better one on valid 08-14..09-30 (Brier skill vs UFVS with reports) is
  the candidate; the other is reported only.
- **Test:** Day 2, valid 10/15-12/19 (inits 10/14-12/18), live chain as of 12/22 rebuilt for every init. The Oct-Nov days were used for REFS in 120, never for this.
- **Rules (all):**
  - (a) Step B on HRRR beats control C, leave one month out, valid 2025-07..2026-08-12: Brier skill, P(worse) < 10%.
  - (b) Test days, raw Day 2 probability vs UFVS with reports: beats live and control C, P(worse) < 20% each, and still beats live with any one month left out.
  - (c) Final outlook vs PP v5.3: SLGT+ CSI higher, P(better) >= 80%, still not lower with any 3 days removed; MRGL+ P(worse) < 80%.
  - (d) Final outlook vs Flash Flood Warnings alone: SLGT+ CSI P(worse) < 50%.
  - (e) False MDT+ cells (PP below Slight) up <= 10%; SLGT+ bias no more than the larger of 1.1 and live.
- **Reported, not used to decide:** Oct / Nov / Dec, East / West, the HRRR stand-in itself on the test days (not available at run time), Days 1 and 3.
- **Limits stated now:** about 65 days with few events. A pass makes it a candidate for the forecaster to approve, not a live change. A fail means waiting for the hindcast or spring.

### 200 Result (run 2026-12-22; output/s200a.txt, s200b.txt) - FAIL on (b); nothing deployed; (c)-(e) not run
- **Data:** Step A trained on 1,384 HRRR days (389 rounds). RRFS and HRRR rain are close on 61 shared days (24-h total mean 2.34 vs 2.23 mm, 99th percentile 32.2 vs 31.8; hourly peak 99th percentile 71.8 vs 64.5).
- **(a) PASS:** HRRR stand-in, 337 days: Brier skill .1693 (control) -> .1768, P(worse) 0%.
- **Choice days** (08-14..09-30, 48): live .1593, control .1597, U .1718, M .1717 -> candidate U (RRFS as it is).
- **(b) FAIL:** test days (10-15..12-19, 64) vs UFVS with reports: live .2605, control .2606, U .2603; P(worse than live) 52%. Oct .161 -> .164, Nov .311 -> .299, Dec .273 -> .291. The HRRR stand-in, 12 h fresher, reaches
  only .2638 on the same days, so little of this is RRFS itself.

### 200b By season (exploratory, after the FAIL; output/s200d.txt)
| Raw Day 2 probability | Days | Skill vs UFVS with reports | P(worse) | Skill vs warnings | P(worse) |
|---|---|---|---|---|---|
| HRRR, Jun-Sep | 163 | .1458 -> .1559 | 0% | .0736 -> .0760 | 20% |
| **RRFS, 08-14..09-30** | 48 | **.1593 -> .1718** | 0% | **.0698 -> .0861** | 0% |
| HRRR, Oct-Dec | 89 | .2847 -> .2817 | 70% | -.5552 -> -.4523 | 0% |
| HRRR, Jan-Mar | 33 | .2292 -> .2302 | 42% | -.7027 -> -.7145 | 64% |
| HRRR, Apr-May | 52 | .1510 -> .1560 | 4% | -.0590 -> -.0879 | 100% |
| RRFS, 10-15..12-19 | 64 | .2605 -> .2603 | 52% | -.0789 -> -.0063 | 0% |
- **Reading:** hi-res rain helps Day 2 in the warm season, in HRRR (163 days) and RRFS (48 days, weights never fitted on RRFS), East and West. In the cool season it does not improve the flood probability; it lowers it
  (15%+ cells 4,571 -> 3,786), which agrees better with warnings.
- **Next:** a Jun-Sep Day 2 candidate with its own pre-registration, scored on the final outlooks (scripts/s200_chain.py and `final`, written but not run), decided before 2027-06-01. Aug-Sep 2026 has been looked at, so
  June 2027 on is the only unseen RRFS warm season. Cool season: not retried on these days.

## 201 NBM 24-h rain probabilities as a model input, Days 1-5 (pre-registered 2026-12-23, before any 201 score)
- **Why:** the National Blend's calibrated 2.5-km rain probabilities have never been tried here. They blend far more ensembles than our stack, are corrected for terrain, reach Day 5, and are archived back to 2020. The 18Z
  cycle posts about 02:25Z, before our 05Z run, and f(18+24d) is exactly our 12Z-12Z Day d.
- **Data:** P(24-h rain > 1, 2, 3, 5 in) and the 90th percentile, 0.5-deg cell mean and max (scripts/s201_pull.py), 00Z runs 2025-06-30..2026-12-18. The NBM changed version in mid-2026 (fewer fields); not corrected for.
- **Step added after the live raw first guess (per lead), fitted to the labels used live (UFVS as served):**
  - A = logistic on [logit live, logit of the four cell-mean and the 2 / 3 / 5 in cell-max probabilities, log 90th percentile];
  - B = small LightGBM on the same plus location and month, starting from the live logit (15 leaves, rate .03, 200 rounds, 2,000 rows per leaf, fixed);
  - C = control, logistic on the live logit alone (separates the NBM from plain recalibration).
- **Fit days:** valid 2025-07-02..2026-10-04, where the live value is already out of sample. Scored leave one month out. Candidate = A or B, whichever has the higher Brier skill pooled over leads there; the other is
  reported only.
- **Test days:** valid 10/15-12/19, Days 1-3 (live rebuild of every init). Days 4-5 have only the 25 October-November inits rebuilt, so they are reported there and judged on the fit days.
- **Rules:**
  - (a) Each lead, fit days, vs UFVS with reports: Brier skill above live and control, P(worse) < 10% each. A lead that fails is dropped.
  - (b) Days 1-3 kept leads pooled, test days, vs UFVS with reports: P(worse than live) and P(worse than control) < 20%; no kept lead more than .002 below live; still better than live with any one month left out.
  - (c) Equal area vs PP v5.3 (same number of cells at .05 and .15 as live): Days 1-3 test days, mean of MRGL+ and SLGT+ CSI higher with P(better) >= 80%, and SLGT+ alone not lower. Days 4-5: the same on the
    fit days with P(better) >= 90%.
  - (d) vs Flash Flood Warnings alone: P(worse than live) < 50% (Days 1-3 on test days, Days 4-5 on fit days).
- **Reported, not used to decide:** each season, East / West, .40 at equal area.
- **Limits stated now:** the test days were used for other candidates (120, 200), never for the NBM. A pass still needs the final outlooks (maps, gates, impact step) checked and the forecaster's approval; nothing goes live.

## 202 Keep a small MDT the previous run already had, Days 1-2 (pre-registered 2026-12-23, before any 202 score)
- **Why:** on 12/22 a Day 2 MDT disappeared in the next map because its area fell just under the 15-cell minimum. 115l found that previous-run agreement does not separate good small MDTs from bad ones, so no accuracy gain is
  expected. The question is whether keeping them removes some run-to-run flips at no cost.
- **Rule H(m):** Day d (1, 2): a MDT area removed by the size rule, with at least m cells, keeps its values when the previous run's final outlook for the same valid day had a MDT within 60 km. m = 1, 5, 10.
- **Data:** the 198 live-chain backtest maps (valid 2025-07..2026-09), PP v5.3. East cool-season MDT limits (189) are not in these maps, so the previous Day 3 map can have a few MDTs that would now be hatched only.
- **Rules (Days 1-2 pooled):** (a) MDT+ CSI no more than .001 lower; (b) false MDT+ cells (PP below Slight) up <= 5%; (c) share of kept cells with PP MDT+ at least .9 x the live MDT cells' share; (d) dropped MDTs
  (previous-run MDT areas with no MDT within 60 km in the new run) down by >= 20%; (e) at least 10 kept areas, else not decidable. Candidate = the smallest m that passes all.
- **Limits stated now:** overnight-to-overnight only. The 12/22 case was overnight-to-update at the same lead, which has no backtest maps here. Nothing goes live from this alone.

### 202 Result (run 2026-12-23; output/s202.txt) - FAIL for all three sizes; the size rule stays
| Rule | Areas kept | Cells | PP Moderate or higher | PP Slight or higher | MDT+ CSI | False MDT+ cells | Dropped MDT areas |
|---|---|---|---|---|---|---|---|
| Live | - | - | .31 (all live MDT cells) | - | .1562 | 1364 | 57 of 203 |
| H(1) | 64 | 459 | .12 | .64 | .1557 | 1527 | 20 |
| H(5) | 38 | 402 | .12 | .66 | .1557 | 1500 | 27 |
| H(10) | 21 | 290 | .11 | .64 | .1557 | 1467 | 39 |
- (a), (d), (e) pass; (b) false MDTs and (c) hit share fail. The size rule removes areas that verify as a Slight, not a Moderate, even when the previous run had them. A softer size rule is not supported. Showing them as
  hatching (display only) stays open for the forecaster.

## 203 Average of three stack seeds (pre-registered 2026-12-23, before any 203 score)
- **Why:** the live stack is one random seed, and seed-to-seed differences are about as large as the gains we chase. Averaging seeds is cheap at run time (small tree models).
- **Candidate:** mean logit of the three existing out-of-sample seeds of the live recipe (early_detect_preds_s198[d45]_a0_s0..2), Days 1-5, against seed 0 (the live seed). Valid 2025-07-02..2026-10-04.
- **Rules, for Days 1-3 and Days 4-5 separately:** (a) Brier skill vs UFVS with reports above every single seed on each lead, P(worse than seed 0) < 10% on each lead; (b) equal area vs PP v5.3 (seed 0's cell counts at .05
  and .15): mean MRGL+ / SLGT+ CSI higher than seed 0 on each lead and P(better) >= 80% on at least half of the leads; (c) vs warnings alone P(worse) < 50% on each lead.
- **Limits stated now:** the out-of-sample files use the old labels as live does; the maps after the stack are fitted to one seed and would need a check before any deploy.

### 203 Result (run 2026-12-23; output/s203.txt) - FAIL; one seed stays
| Lead | Brier skill, seeds 0 / 1 / 2 | Average | P(worse than seed 0) | SLGT+ CSI, equal area | P(better), MRGL+ / SLGT+ mean |
|---|---|---|---|---|---|
| Day 1 | .2085 / .2084 / .2085 | .2086 | 7% | .298 -> .297 | 4% |
| Day 2 | .1663 / .1661 / .1658 | .1662 | 63% | .272 -> .273 | 93% |
| Day 3 | .1433 / .1434 / .1432 | .1435 | 19% | .252 -> .253 | 99% |
| Day 4 | .1019 / .1017 / .1016 | .1018 | 90% | .213 -> .213 | 70% |
| Day 5 | .0793 / .0794 / .0792 | .0793 | 17% | .168 -> .169 | 70% |
- Rule (a) fails on Days 2-5. The seeds differ by only .0001-.0005 in skill, so there is almost no seed noise to average out. Not worth three times the files.

## 204 Summer impact nudger refitted on corrected flood reports (pre-registered 2026-12-23, before any 204 score)
- **Why:** the nudger that switches on 2027-06-01 (155) was trained on impact labels that count some gauge-only cells as flash flood reports (156, 197). It has to be refitted before June. Its tree count also sat at the 200
  cap in every fit.
- **Arms (Jun-Sep, Days 1-3, live first guess, leave one month out, three seeds averaged, section 152 procedure):** B = live calibration without the nudger; OLD = nudger on the old labels (what would switch on);
  NEW = calibration and nudger on the corrected labels (s157 cleaned_truth); NEW6 = NEW with a cap of 600 trees.
- **Scoring:** through today's live rules (s178 chain: .35 / .30 remap, size rule, AIFS exception, severity step), valid Jul-Sep 2025 and Jun-Sep 2026, vs PP v5.3, plus Flash Flood Warnings alone.
- **Rules for NEW (and NEW6) to replace OLD:** (a) SLGT+ CSI at least OLD - .005 and MDT+ at least OLD - .01 on each lead; (b) SLGT+ and MDT+ CSI summed over the leads at least OLD's - .005; (c) that sum at least .01 above B;
  (d) SLGT+ vs warnings, summed over the leads, not below OLD by more than .005; (e) false MDT+ cells <= 1.1 x OLD. NEW6 is taken over NEW only if it passes and its sum is at least .005 higher.
- **Limits stated now:** it replaces wrong labels, so the bar is "no worse", not "better". It stays on the live first guess: if 198 B3 or an NBM step goes live first, the final fit has to be repeated on that base (same script).
  Nothing goes live; the final fit is made only after the forecaster decides on those.

### 201 Result (run 2026-12-23; output/s201.txt) - FAIL on (c) and (d); nothing deployed
- **(a) and (b) pass easily.** Candidate B (LightGBM). Brier skill vs UFVS with reports, live -> B:

  | Lead | Fit days (leave one month out) | Test days, Oct-Dec |
  |---|---|---|
  | Day 1 | .2085 -> .2188 | .2682 -> .2887 |
  | Day 2 | .1663 -> .1793 | .2605 -> .2745 |
  | Day 3 | .1434 -> .1563 | .2448 -> .2526 |
  | Day 4 | .1019 -> .1199 | .1290 -> .1592 (25 days) |
  | Day 5 | .0793 -> .0947 | .0829 -> .1052 (25 days) |
- **(c) fails:** at equal area on the test days SLGT+ CSI vs PP v5.3 goes down on Days 1-3 (.266 -> .256, .279 -> .271, .272 -> .256; P(better) 7-27%). On Days 4-5 MRGL+ rises (.324 -> .333, .301 -> .311) but SLGT+ falls
  (.213 -> .207, .168 -> .163). **(d) fails:** worse against warnings on every lead.

### 201b Why (exploratory; output/s201b.txt)
- **Most of the gain is location and month, not the NBM.** Test-day flood skill with location + month only: Day 1 .2834, Day 2 .2655, Day 3 .2466; with the NBM only: .2735, .2571, .2386 (live .2682, .2605, .2448).
- **Reading:** the step learns where and when UFVS tends to count flooding (mostly the West). That raises the UFVS score and lowers agreement with PP and with warnings. A better UFVS Brier score alone is therefore not a
  reason to change the first guess; the PP and warning checks have to stay in every test.

## 205 NBM on impact labels, after the impact calibration (pre-registered 2026-12-23, before any 205 score)
- **Why:** 201 trained on UFVS. The final categories are about impacts, so the same NBM fields are tried on impact labels (Flash Flood Warning or rain-driven flash report, s157 cleaned_truth), without location or month.
- **Base K:** the live impact calibration before the area rules (Candidate C, leave one month out: s198 cal<lead>_a0_old C0).
- **Arms:** small LightGBM (201 B settings) starting from logit K. N1 = [logit K, logit live first guess, the 8 NBM columns]; N0 = the first two only (what plain recalibration gives). Out of sample in five month groups.
- **Test days:** valid 10/15-12/19, Days 1-3, calibration recomputed with the live model file; the arms are fitted once on all fit days. Days 4-5: fit days only (25 test days reported).
- **Scoring:** equal area (K's cell counts at .05, .15, .40) vs PP v5.3; 7-day block bootstrap on fit days, 3-day on test days.
- **Rules, each lead on its own:** (a) fit days: mean MRGL+ / SLGT+ CSI above K with P(better) >= 95%, and above N0; SLGT+ alone not lower; .40 level not more than .01 lower; (b) vs warnings alone, Brier, P(worse than K) < 50%;
  (c) Days 1-3: on the test days the mean MRGL+ / SLGT+ CSI above K with P(better) >= 80% and SLGT+ not lower.
- **Limits stated now:** chosen after seeing 201 on the same days, so the test days are no longer blind for the NBM in general. A passing lead still needs the area rules, a replay and the forecaster's approval.

### 204 Result (run 2026-12-23; output/s204.txt) - NEW and NEW6 FAIL on (e) only
| Jun-Sep, Days 1 / 2 / 3 | SLGT+ CSI | MDT+ CSI | SLGT+ vs warnings | MDT+ cells drawn | False MDT+ | Sum of CSI |
|---|---|---|---|---|---|---|
| B (no nudger) | .351 / .314 / .267 | .171 / .149 / .136 | .202 / .179 / .158 | 9,136 | 1,841 | 1.388 |
| OLD (switches on in June) | .361 / .332 / .297 | .191 / .164 / .148 | .210 / .187 / .169 | 12,293 | 2,505 | 1.493 |
| NEW (corrected labels) | .361 / .335 / .303 | .187 / .164 / .145 | .210 / .189 / .173 | 13,877 | 3,169 | 1.496 |
| NEW6 (cap 600 trees) | .362 / .335 / .303 | .190 / .173 / .147 | .212 / .192 / .174 | 14,722 | 3,413 | 1.509 |
- The corrected labels contain about 4% more impact cells (real flash reports UFVS missed), so every probability rises a little and more cells cross the Moderate line.

### 204b Moderate line matched to OLD's count (pre-registered 2026-12-23, after the 204 result, before any 204b score)
- As in 198b (B3): per lead, the calibrated value that maps to .40 is moved so NEW / NEW6 have as many calibrated cells at the line as OLD (Jun-Sep out-of-sample days; no flood data used). Nothing else changes.
- **Rules:** 204 (a)-(e) unchanged, and the same choice rule between NEW and NEW6.

### 205 note before any score (2026-12-23)
- Data loading only: the test days' dryness is now read from the cached grids or computed in memory. The first version called the live refresh from several processes at once and damaged the local
  data/processed/st4_cell_daily.npz; it was rebuilt from the daily files (8,672 days, all compared; 24 days differ from the earlier copy by later Stage IV revisions). The cloud copy used by the nightly was never touched.

### 204b Result (run 2026-12-23; output/s204b.txt) - NEW and NEW6 PASS every rule; NEW6 is the choice (recipe only, nothing live)
| Jun-Sep, Days 1 / 2 / 3 | Moderate line | SLGT+ CSI | MDT+ CSI | SLGT+ vs warnings | False MDT+ | Sum of CSI |
|---|---|---|---|---|---|---|
| OLD | .40 / .35 / .30 | .361 / .332 / .297 | .191 / .164 / .148 | .210 / .187 / .169 | 2,505 | 1.493 |
| NEW | .413 / .3675 / .307 | .361 / .335 / .303 | .186 / .162 / .146 | .210 / .189 / .173 | 2,696 | 1.493 |
| **NEW6** | .4138 / .3858 / .3067 | .362 / .335 / .303 | .188 / .164 / .146 | .212 / .192 / .174 | 2,672 | 1.499 |
- **Reading:** correcting the labels costs nothing and helps warnings a little. The size of the gain is small (+.006 summed over six scores); the reason to do it is that the labels are right.
- **Before 2027-06-01:** final fit with NEW6's recipe on whichever first guess is live then, the matched Moderate line for Jun-Sep valid days, a parity run as in 155, and the forecaster's OK.

### 205 Result (run 2026-12-23; output/s205.txt) - only Day 4 passes; Days 1, 2, 3, 5 FAIL
| Lead | Fit days: MRGL+ / SLGT+ CSI, K -> N1 | P(better) | Warnings P(worse) | Test days: MRGL+ / SLGT+ | P(better) | Verdict |
|---|---|---|---|---|---|---|
| Day 1 | .412 -> .417 / .329 -> .337 | 100% | 22% | .364 -> .369 / .272 -> .266 | 46% | FAIL (c) |
| Day 2 | .402 -> .403 / .301 -> .305 | 100% | 58% | .394 -> .401 / .314 -> .319 | 96% | FAIL (b) |
| Day 3 | .376 -> .377 / .258 -> .261 | 88% | 94% | .382 -> .386 / .287 -> .276 | 7% | FAIL |
| Day 4 | .352 -> .353 / .224 -> .233 | 100% | 8% | (25 days) .322 -> .324 / .185 -> .180 | 35% | PASS |
| Day 5 | .328 -> .329 / .164 -> .169 | 87% | 70% | (25 days) .294 -> .288 / .144 -> .136 | 0% | FAIL |
- **Reading:** on impact labels the NBM helps a little on the fit days at every lead, but the fall days do not confirm it. One pass in five leads can be chance.

### 205b Day 4 on unseen days (pre-registered 2026-12-23, before those Day 4 maps exist)
- The Day 4-5 first guess for the 11/10-12/18 runs has not been rebuilt before. It is rebuilt now in the cloud with the live models, and the 205 arms fitted on all fit days are applied unchanged. Valid 11/14-12/19.
- **Rule, Day 4:** mean MRGL+ / SLGT+ CSI at equal area vs PP v5.3 above K with P(better) >= 80%, SLGT+ not lower, warnings P(worse) < 50%. Pass = offered to the forecaster; fail = the NBM is closed as an input until next summer.
  Day 5 reported only.

### 198h B3 vs live on valid 11/14-12/19 (pre-registered 2026-12-23, before any of these scores)
- **Why:** B3 is held over one lost Louisiana Slight. The same cloud rebuild runs B3 next to live, which gives about five weeks nobody has scored for it (199b looked at one December event, interior West only).
- **Data:** inits 11/10-12/18, Days 1-5, final outlooks through the live code, valid 11/14-12/19 (the first replay ended 11/13).
- **Rules (Days 1-5 pooled, 3-day blocks):** (a) SLGT+ CSI vs PP v5.3 higher, P(better) >= 80%, not lower with any 3 days removed; (b) SLGT+ vs UFVS with reports and vs warnings alone, each P(worse) < 50%; (c) false MDT+ cells
  <= 1.1 x live and MDT+ CSI no more than .01 lower; (d) outside the interior West (WEST other), SLGT+ CSI vs PP no more than .01 lower.
- **Meaning:** pass = recommend it to the forecaster once the 12/22-12/24 storm is scored; fail on (d) only = the interior-West version (199) is the one to look at; otherwise B3 stays off.

### 205b Result (run 2026-12-23; output/s205b.txt) - FAIL; the NBM is closed as an input until next summer
- Day 4, 36 unseen days (11/14-12/19): MRGL+ .338 -> .348, SLGT+ .290 -> .279, .40 level .383 -> .262, P(better) 47%, warnings P(worse) 99%. Day 5: .310 -> .308, .238 -> .218. The one pass in 205 does not repeat.

### 198h Result (run 2026-12-23; output/s198h.txt) - FAIL on (a); B3 stays off
| Days 1-5, valid 11/14-12/19 (179 day-grids) | Live | B3 | P(better) |
|---|---|---|---|
| MRGL+ CSI vs PP v5.3 | .380 | .386 | 90% |
| **SLGT+ CSI vs PP v5.3** | .310 | .313 | **60%** (needs 80%) |
| MDT+ CSI vs PP v5.3 | .283 | .310 | 88% |
| SLGT+ vs UFVS with reports | .230 | .235 | 86% |
| SLGT+ vs warnings alone | .198 | .199 | 58% |
- With the worst 3 days removed the SLGT+ change is -.003. (b), (c) (false MDT+ 97 -> 86) and (d) (outside WEST other .301 -> .299) pass.
- **By lead, SLGT+:** Day 1 .318 -> .327, **Day 2 .354 -> .332 (P(better) 18%, cells 757 -> 607)**, Day 3 .302 -> .306, Day 4 .327 -> .346, Day 5 .245 -> .249. The Day 2 loss is the same behaviour as the lost Louisiana
  Slight on 12/21. Plains .194 -> .152, Midwest .376 -> .408, others flat.
- **Check:** the live maps equal the section 200 rebuild on 38 of 39 runs; 12/18 differs (9 final cells in another category, cause not traced). Live and B3 use the same inputs within each job.
- **Reading:** not worse than live, not clearly better. Still to come: the 12/22-12/24 storm. A pass there alone would not overturn this FAIL.

### 199c Interior West only, same days (exploratory; output/s199c.txt)
- SLGT+ vs PP .373 -> .398, MDT+ .209 -> .263, MRGL+ .417 -> .406, SLGT+ vs warnings .192 -> .181 (P(worse) 65%). Nearly all of it is the 12/01-12/02 event already counted in 199b (right cells 284 -> 322 there, 292 -> 331
  here), so this is not new evidence. It misses on warnings again, as in 199. Parked.

### 198i Northeast cool-season Slights (exploratory, 2026-12-23; no rule proposed)
- On 11/14-12/19 only 7 of 260 Northeast Slight cells verified (PP v5.3). It is storms, not a steady habit: 11/26 (183 cells over Days 1-4, 0 right; PP had 108 Marginal cells), 12/14 (68, 0 right); last season 3/16 (204, 1
  right). 11/06, 3/26 and 3/31 were mostly right.
- Rain, soil wetness, FFG and NBM rain odds do not separate the hits from the misses in these nine storms. Add the 12/22-12/24 storm before looking again.

## 200c Does the summer RRFS / HRRR gain hold on PP v5.3? (pre-registered 2026-12-23, before any 200c score)
- **Why:** 200b found a Jun-Sep Day 2 gain on UFVS with reports and on warnings. 201 showed a UFVS gain can disappear on PP, and PP was never checked for 200b.
- **Setup:** section 200 Step B exactly, fitted and scored on Jun-Sep days, leave one month out (HRRR stand-in); RRFS days 08-14..09-30 use weights from HRRR months other than the day's own. Compared with the live raw Day 2.
- **Rule (keep it as the June 2027 candidate):** equal area vs PP v5.3, mean MRGL+ / SLGT+ CSI higher with P(better) >= 90% for HRRR and >= 80% for RRFS, SLGT+ not lower in either, warnings P(worse) < 50% in both.
  Fail = the idea is dropped as designed, not carried to June.

### 200c Result (run 2026-12-23; output/s200c.txt) - PASS; kept as the June 2027 Day 2 candidate, nothing live
| Day 2, Jun-Sep, equal area vs PP v5.3 | Days | MRGL+ | SLGT+ | .40 level | P(better) | Warnings skill, P(worse) |
|---|---|---|---|---|---|---|
| HRRR stand-in (f25-48) | 212 | .376 -> .386 | .275 -> .294 | .100 -> .117 | 100% | .0751 -> .0777, 24% |
| RRFS (f37-60) | 48 | .351 -> .361 | .273 -> .286 | .101 -> .115 | 100% | .0732 -> .0888, 0% |
- Unlike the NBM step (201), this gain is there on UFVS with reports, PP v5.3 and warnings. **Limits:** raw first guess, before the maps, gates and impact step; the RRFS days (Aug-Sep 2026) were already looked at in 200b; HRRR
  f25-48 is 12 h fresher than RRFS f37-60. **Still needed before June:** the final outlooks (s200_chain, `final`) with the summer nudger of 204b, a live RRFS feed with a fallback to today's model, and the forecaster's OK.

## 200d Same step on Day 3 with RRFS f61-84 (pre-registered 2026-12-23, before any 200d score)
- **Setup:** RRFS Day 3 rain through the same Step A, and the Day 2 Step B weights of 200c (HRRR months other than the day's own) applied unchanged to the live raw Day 3 with Day 3 FFG. No refit is possible: HRRR stops at 48 h.
  Valid 08-15..09-30.
- **Rule (Day 3 joins the June candidate):** equal area vs PP v5.3 as in 200c with P(better) >= 80%, SLGT+ not lower, warnings P(worse) < 50%.

### 200d Result (run 2026-12-23; output/s200c.txt) - PASS; Day 3 joins the June 2027 candidate, nothing live
- RRFS f61-84, 47 days (08-15..09-30), Day 2 weights unchanged: MRGL+ .324 -> .335, SLGT+ .239 -> .254, .40 level .062 -> .071, P(better) 98%; UFVS with reports .1332 -> .1434; warnings .0630 -> .0755, P(worse) 3%.
- Same limits as 200c: raw first guess only, one late summer.

## 200e The summer step through the impact calibration and rules (pre-registered 2026-12-23, before any 200e score)
- **Setup:** the 200c / 200d probabilities and the live raw ones, each through the live small-area rule, impact calibration (live model file, not refitted), and today's area rules (s178 chain). Final categories compared as drawn.
- **Rule (the candidate goes to the forecaster in spring as an outlook change, not only a probability change):** SLGT+ CSI vs PP v5.3 higher with P(better) >= 90% (HRRR Day 2) and >= 80% (RRFS Days 2-3 pooled); MRGL+ no more
  than .002 lower; false MDT+ cells <= 1.1 x live in each. If only the false-MDT rule fails, a matched Moderate line (as 204b) is the registered next step.

### 200e Result (run 2026-12-23; output/s200e.txt) - FAIL as built (false Moderates; RRFS Slight gain too small)
| Final outlook vs PP v5.3 | MRGL+ | SLGT+ (P better) | MDT+ | MDT+ cells | False MDT+ |
|---|---|---|---|---|---|
| HRRR Day 2, 212 days | .425 -> .433 | .330 -> .351 (100%) | .149 -> .165 | 3,049 -> 4,944 | 675 -> 1,140 |
| RRFS Day 2, 48 days | .394 -> .405 | .335 -> .341 | .138 -> .160 | 968 -> 1,229 | 347 -> 404 |
| RRFS Day 3, 47 days | .363 -> .375 | .302 -> .302 | .135 -> .146 | 959 -> 1,297 | 311 -> 374 |
- RRFS Days 2-3 pooled SLGT+ P(better) 67% (80% needed). The impact calibration was fitted on the live probabilities and was not refitted here; the new ones run higher.

## 200f Day 2 again with the impact calibration refitted on the new probabilities (pre-registered 2026-12-23, after 200e, before any 200f score)
- **Arms, Day 2, leave one month out, live labels and recipe (s157 C0):** L = live probabilities; H = the HRRR step on Jun-Sep days, live elsewhere; U = H, but the RRFS step on its 48 days. For H and U the Moderate line is moved so the
  Jun-Sep calibrated count equals L's (no flood data used). Then today's area rules.
- **Rules:** H on the 212 days: SLGT+ CSI higher with P(better) >= 90%; U on the 48 RRFS days: P(better) >= 80%; MRGL+ no more than .002 lower and false MDT+ <= 1.1 x L in both. Day 3 has no HRRR stand-in to calibrate on, so it is
  not tested. This is the last variant on these days; pass or fail, the next look is June 2027 data.

### 200f Result (run 2026-12-23; output/s200f.txt) - FAIL on RRFS Slights; the summer step is not ready, closed on these days
| Final outlook vs PP v5.3, Day 2, calibration refitted | MRGL+ | SLGT+ (P better) | MDT+ (P better) | False MDT+ |
|---|---|---|---|---|
| HRRR step, 212 days | .423 -> .431 | .319 -> .332 (100%) | .148 -> .142 (20%) | 636 -> 576 |
| RRFS step, 48 days | .391 -> .402 | .328 -> .323 (28%) | .135 -> .135 (59%) | 367 -> 299 |
- The refit fixes the false Moderates of 200e and HRRR passes all three rules. RRFS fails: its Slights are no better than today's. Marginals improve in every version (200c-200f).
- **Reading:** the Slight gain is real for HRRR at 25-48 h and unproven for RRFS at 37-60 h. This sample cannot say whether that is the 12 h of extra lead, the different model, or one late summer. The raw-probability passes of
  200c / 200d stand, but they do not make an outlook change.
- **Next:** no more variants on these days. Score again on June 2027 RRFS days. Not a candidate for 2027-06-01 unless new data pass.

## 206 Do Moderate areas cut by the size rule deserve a hatch on the map? (pre-registered 2026-12-23, before any 206 score; display only)
- **Why:** the 12/22 Day 2 update lost a 12-cell Moderate to the 15-cell rule. 202 showed the rule itself should stay. A hatch says "watch for an upgrade", so it must point at more risk than an ordinary Slight does.
- **Data:** 198 live-chain backtest, Days 1-3, valid 2025-07..2026-09, PP v5.3. Cut area = calibrated value >= .40 after the remap, shown at .399.
- **Rule (hatch recommended to the forecaster):** cut cells verify MDT+ at >= 1.5 x the rate of the other Slight cells, P(higher) >= 90% (7-day blocks), and at least 1 in 4 cut areas has a MDT+ cell in it or within 60 km.

### 206 Result (run 2026-12-23; output/s206.txt) - FAIL; no hatch for size-rule cuts
- 988 cut areas (4,276 cells): MDT+ 10.8% against 7.5% for other Slight cells (1.45 x, P(higher) 100%), but only 17% of the areas have a MDT+ cell in or within 60 km (25% needed). SLGT+ 53% against 47%.
- Cells that stop just short of Moderate (calibrated .30-.40) verify MDT+ at 12.2%, so a cut area is no more special than an ordinary high-end Slight. With 202: the 15-cell rule stays, and nothing is added to the map.

## 207 12Z HRRR in the ~17Z Day 2 update, Jun-Sep (pre-registered 2026-12-23, before any 207 score)
- **Why:** the update (stack_u20t1: 12Z GEFS + 06Z AI) has no HRRR on Day 2, although 12Z HRRR f25-48 covers all of Day 2 and is in by ~14Z. In 200c-200f this HRRR step helped the overnight Day 2; RRFS was the part that failed.
- **Setup:** base = out-of-fold T1 Day 2 probabilities (section 86). Step B of section 200 on [T1, HRRR Step A, its 5x5 maximum, peaks / FFG], UFVS labels, leave one month out, Jun-Sep days. The result is mapped to T1's own
  distribution (quantiles from the other months), so no area is added and today's impact calibration applies unchanged. Then the live chain, as in 200e, for both.
- **Rules, final outlook vs PP v5.3:** (a) SLGT+ CSI higher, P(better) >= 90% (7-day blocks); (b) MRGL+ and MDT+ CSI no more than .002 / .010 lower; (c) false MDT+ <= 1.1 x; (d) SLGT+ CSI not lower in 2025 and in 2026 taken alone;
  (e) raw equal area: warnings P(worse) < 50%.
- **Limits known now:** these HRRR days were already looked at in 200b-200f, so a pass makes it a June 2027 candidate that is checked on June 2027 days, not a deployment. One arm only.

### 207 Result (run 2026-12-23; output/s207.txt) - PASS on all five rules; candidate for June 2027, nothing live
| Day 2 update (~17Z), final outlook vs PP v5.3, 212 days | Now (T1) | With 12Z HRRR | P(better) |
|---|---|---|---|
| MRGL+ CSI | .433 | .438 | 100% |
| **SLGT+ CSI** | .331 | **.345** | 100% |
| MDT+ CSI | .165 | .175 | 94% |
| False MDT+ cells | 742 | 689 | |
- Area is unchanged by design (Slight cells 27,623 -> 28,154). SLGT+ by year: 2025 .261 -> .272, 2026 .364 -> .381. Raw equal area: SLGT+ .280 -> .295; UFVS with reports .1549 -> .1624; warnings .0820 -> .0965, P(worse) 0%.
  2025 alone: MDT+ .146 -> .138 and false MDT+ 141 -> 178.

### 207b Double checks (registered 2026-12-23, after 207, before any of these numbers)
- **Timing:** the HRRR run used is the 12Z run on the update's own day, and T1's Day 2 is the same valid day.
- **Controls:** (1) the same refit without any HRRR input, and (2) with HRRR from 7 days earlier, must each keep less than 1/3 of the SLGT+ gain. If not, the gain is the refit, not HRRR.
- **Forward split:** weights and mapping fitted on 2025 only and scored on 2026: SLGT+ CSI higher.
- **Stability:** the SLGT+ gain stays above 0 with any single week removed; no region (s114 list) loses more than .010 where at least 300 Slight cells are drawn.
- The candidate stands only if all of these hold.

### 207b Result (run 2026-12-23; output/s207b.txt) - ALL HOLD; the 207 candidate stands
- **Timing:** T1 Day 2 for valid v comes from init v-1; the HRRR run is 12Z on v-1, hours 25-48 = 12Z v to 12Z v+1. Correct, and in by ~14Z.
- **Controls:** the same refit without HRRR gives .331 -> .331, with HRRR from 7 days earlier .334 -> .334. The gain comes from HRRR.
- **Forward split** (fitted on 2025, scored on 2026, 122 days): SLGT+ .364 -> .379. **Any week removed:** gain +.013 to +.015.
- **Regions, SLGT+:** Midwest .343 -> .367, Northeast .436 -> .455, Southeast .277 -> .299, Plains .305 -> .313, interior West .305 -> .305. None worse.
- **Before it goes live (June 2027):** code in the ~17Z update with a fallback to today's update when HRRR is late, parity run, a check on the first June 2027 days, the forecaster's OK.

## 208 The same step in the Day 2 update, Oct-May (pre-registered 2026-12-23, before any 208 score)
- **Why:** 200b found no cool-season gain for HRRR, but there the new probabilities also drew less area. 207 keeps the area fixed, so the question is only whether HRRR ranks the cells better.
- **Setup:** exactly 207, fitted and scored on Oct-May days (valid 2025-10..2026-05 and 2026-10-01..04), leave one month out. One arm.
- **Rules:** (a), (b), (c), (e) of 207; (d) SLGT+ CSI not lower in Oct-Dec and in Jan-May taken alone. A pass is then checked on the live updates of fall 2026, which are not in this sample, before anything is proposed.

### 208 Result (run 2026-12-23; output/s208.txt) - FAIL; the HRRR step in the update is for Jun-Sep only
- 178 days: SLGT+ .289 -> .291 (P(better) 63%), MRGL+ .390 -> .395, MDT+ .122 -> .112, false MDT+ 50 -> 67. Oct-Dec SLGT+ .342 -> .349, Jan-May .267 -> .266. Raw equal area is no better (SLGT+ .278 -> .275). Not looked at on fall 2026.

## 209 00Z HRRR f37-48 in the overnight Day 2, Jun-Sep (pre-registered 2026-12-23, before the data were pulled)
- **Why:** 00Z HRRR reaches the first half of Day 2 (12Z-00Z, when most summer convection starts) and is in by ~02Z, before the overnight run. It also tests whether the RRFS fail in 200f was the longer lead: the lead is the same, on 212 days
  instead of 48.
- **Data:** 1-h rain f37-48 from the public HRRR archive, reduced to the 0.5-deg grid (scripts/s209_night_hrrr.py). Rain features over these 12 hours go through the Step A model of section 200 unchanged; Step B corrects the scale.
- **Setup and rules:** as 207, with the live raw overnight Day 2 as the base. One arm. A pass needs the 207b checks before it becomes a June 2027 candidate. Same days as 200b-207, so no deployment follows from a pass.

### 209 Result (run 2026-12-23; output/s209.txt) - FAIL on (c) only, by a little (false Moderates 1.12 x, limit 1.10)
- 212 days, final outlook vs PP v5.3: SLGT+ .330 -> .337 (P(better) 99%; 2025 .259 -> .266, 2026 .363 -> .371), MRGL+ .425 -> .431 (100%), MDT+ .149 -> .154 (76%); MDT+ cells 3,049 -> 3,485, false 675 -> 758 (22% of the cells in
  both). Raw equal area: SLGT+ .275 -> .289; UFVS with reports .1485 -> .1540; warnings .0751 -> .0871, P(worse) 0%.
- **Reading:** about half the Slight gain of the midday version, as expected from half the day. At the same lead RRFS had no Slight gain on 48 days, so lead alone does not explain 200f.

### 209b The same with the Moderate line matched (registered 2026-12-23, after 209; a second look, so it needs more to pass)
- **Change:** the Day 2 Moderate line for the candidate is moved so that the number of calibrated cells at or above it equals the live count on the same Jun-Sep days (as 204b and 200f; no flood data used).
- **Rules:** all five of 207, **and** all of 207b (controls, forward split, any week out, regions). No further variant.

### 209b Result (run 2026-12-23; output/s209b.txt, s209b_checks.txt) - FAIL on (c) again; closed
- Moderate line .35 -> .3568. SLGT+ .330 -> .337 and all of 207b hold (without HRRR no gain; week-old HRRR 31% of it; fitted on 2025, 2026 .363 -> .369; any week out +.005 to +.009; no region worse), but false MDT+ is still 675 -> 756.
  HRRR joins calibrated cells into larger areas, so more of them pass the 15-cell rule. By the registration there is no further variant. Look again only with June 2027 days, together with 207.
- Rerunning 207 after the code change gives the same result to within one cell (thread count); same verdict.

## 210 Southeast cool-season Slights again, on the truths 193b did not use (pre-registered 2026-12-23, before any 210 score)
- **Why:** the live Slights in the Southeast are too small in Oct-May at every lead (193; on 11/14-12/19 1,151 cells drawn, 2,490 observed). 193b found a better CSI vs PP in both seasons but was not adopted, because fewer than 1 in 3 added
  cells verified last season. Since then the forecaster set the Slight as a plain flood probability judged by accuracy, and the report layer was corrected (197).
- **Setup:** the 193b factors unchanged (final values .05-.40 in SE, Oct-May: Days 1-2 x1.25, Day 3 x1.5, Days 4-5 x1.75; Marginal area and Moderates untouched). Backtest Oct 2025-May 2026 and the live chain rebuilt for 10/14-12/19 2026.
- **Rules, each season on its own:** (a) SLGT+ CSI vs UFVS with reports higher, P(better) >= 90% (3-day blocks); (b) vs Flash Flood Warnings P(worse) < 50%; (c) the added cells flood (UFVS with reports) at least 15% of the time, the
  meaning of a Slight, and at least half as often as the Slight cells already drawn; (d) by event (rain periods split by a dry day) at least 2 better for each 1 worse vs PP v5.3.
- **A pass** is offered to the forecaster as a choice after the 12/22-12/24 storm is scored with and without it. It is not deployed from this alone.

### 210 Result (run 2026-12-23; output/s210.txt) - FAIL this season on (a) and (c); not offered
| Southeast SLGT+ CSI, Oct-May, Days 1-5 | Last season | This season 10/14-12/19 |
|---|---|---|
| vs PP v5.3 | .132 -> .186 (P(better) 100%) | .259 -> .338 (98%) |
| vs UFVS with reports | .091 -> .128 (100%) | .218 -> .234 (**83%**, 90% needed) |
| vs warnings | .078 -> .093 | .229 -> .225 (P(worse) 47%) |
| Added cells that flood (UFVS with reports) | 18% (drawn now: 26%) | 22% (drawn now: 51%; **half needed**) |
| Events better / worse | 9 / 1 | 5 / 1 |
- **Reading:** the wider Slight covers more of what PP calls a Slight and almost never loses an event, but this season the added cells flood less than half as often as the ones already drawn. They clear the 15% that defines a Slight,
  so this is a trade (more caught, softer edges), not an error in the live map. The largest gain is Day 3 (.241 -> .370 vs PP this season).
- **Next:** the 12/22-12/24 storm is scored both ways for information. No new factors on these days.

### 207c Code for the candidate (2026-12-23; not live)
- `scripts/hrrr_d2.py` holds the frozen weights, the mapping and the download; nothing live imports it. The change to `live_update20.py` is on the local branch `hrrr-midday-day2`.
- **Checks:** same result as 207 on all 212 days except 148 of 735,004 cells in another category (the mapping is stored as 3,401 quantiles); three real downloads give the same peak rain as the stored data; October-May, a missing HRRR
  run, missing FFG and broken features all return today's update unchanged with a note.
- **Still open:** the coverage-scale map of the update (Model B layer) would also get the new Day 2 values and was not scored; the step should be refitted if the update's stack or labels change before June.

### 207d The candidate through the June impact nudger (pre-registered 2026-12-23, before any 207d score)
- **Why:** from 2027-06-01 the impact nudger replaces the plain impact calibration on Jun-Sep days, in the updates too. 207 was scored with the plain calibration.
- **Setup:** the nudger as it stands in models/ (section 155 recipe, old labels, 200 trees), trained leave one month out on the overnight Day 2 as live, then applied to the update without and with HRRR. Same 212 days, same chain.
- **Rules:** (a)-(d) of 207 with the nudger on both sides. If this fails, 207 is not a June candidate as it stands. No other variant.

### 207d Result (run 2026-12-23; output/s207d.txt) - PASS; the candidate also holds with the June nudger on
| Day 2 update with the nudger, 212 days | Now (T1) | With 12Z HRRR | P(better) |
|---|---|---|---|
| MRGL+ CSI vs PP v5.3 | .441 | .444 | 99% |
| **SLGT+** | .336 | **.347** | 100% |
| MDT+ | .166 | .179 | 99% |
| False MDT+ cells | 887 | 866 | |
- SLGT+ 2025 .266 -> .277, 2026 .370 -> .381. In 2025 alone false MDT+ rises 150 -> 202 while MDT+ CSI goes .143 -> .148. The refit reproduces section 204's overnight nudger values exactly (3e-8).

## 211 Scoring plan for the 12/22-12/24 storm (written 2026-12-23 ~06:25Z, before the truth for these days exists)
- **Maps, fixed now:** runs 12/19-12/22, final outlooks for valid 12/22, 12/23, 12/24: LIVE (today's rules), B3 (198 refit), WIDE (LIVE with the 210 Southeast factors). Files storm.npz and run1222.npz. The maps as published at the time
  (ARCH) are shown for context; some were made with older rules.
- **Truth:** PP v5.3 when final (from about 12/27; provisional before), Flash Flood Warnings alone, flash flood reports. River and snowmelt flooding in New England is listed separately, not scored as a miss.
- **Report:** SLGT+ and MDT+ right / drawn / observed by lead for the country, Southeast and Northeast, and the 12/22 Day 2 Moderate that the size rule cut in the midday update.
- **What it can change:** nothing by itself. B3 stays off (198h). WIDE is shown to the forecaster as a choice only if, in the Southeast over the three days, its SLGT+ CSI vs PP is higher and its added cells verify PP Slight at least half as
  often as the cells already drawn. One storm cannot start a new variant.

## 212 RRFS inside the model without a flood hindcast: three ways in (pre-registered 2026-12-23, before any 212 score; forecaster asked)
- **Why:** 120, 200 and 207-209 added a new step after the model, whose weights had to be learned from floods. Here RRFS takes a place the live model already has, so no weight is ever fitted to flooding on RRFS days. Day 1 has never been
  tested with RRFS as an input (153 was a Moderate gate only).
- **New data:** NOAA's public RRFS retrospective (Jul 2023, Jan 8 - Feb 8 2024, May 2024; 93 days, 00Z, hourly rain to f84, one run). Earlier notes called it an older configuration, not for training; here it is only a check.
- **A, the HRRR seat (Day 1):** the live Day 1 model takes the 18Z + 00Z HRRR as a pair. RRFS 00Z f13-36 becomes a third run: every HRRR input is computed for each of the three possible pairs, exactly as live, and averaged.
- **B, the AIFS seat (Days 1-3):** the stack's strongest rain input is the AIFS Single 24-h total. It becomes a blend of AIFS and RRFS rain. The RRFS share (0 to 1 by .1) and its smoothing (none or 3x3 mean) are chosen per lead by the lowest
  squared error of log rain against Stage IV, leave one month out. That is learned from rain, which falls every day, not from floods.
- **AB (Day 1):** both.
- **How:** the live stack weights are kept; the input change moves the live logit before its calibration map. With no change it must return the live value.
- **Days:** valid 2026-08-14..12-19 with every input; warm = to 10-13, cool = from 10-14.
- **Rules, raw first guess at the live area, vs PP v5.3 (each arm and lead):** (a) mean MRGL+ / SLGT+ CSI higher, P(better) >= 95% for the three Day 1 arms, >= 90% for Days 2-3 (7-day blocks); (b) SLGT+ alone not lower; (c) SLGT+ no more
  than .003 lower in the warm or the cool part; (d) skill vs UFVS with reports and vs warnings alone, P(worse) < 50% each.
- **Retrospective check for A:** the HRRR-to-flooding model refitted without the retrospective months; pair average with RRFS against the HRRR pair, and against a control whose third run is the previous 12Z HRRR (separates "another model"
  from "one more run"). Reported by season; A needs skill vs UFVS with reports above the HRRR pair over the 93 days and not lower in winter.
- **If an arm passes:** the final outlooks (calibration, area rules) are the next test, registered separately. Nothing goes live from this.
- **Limits stated now:** the August-December RRFS days were used for Day 2 in 200, never for these arms. One fall, few Moderates.

### 212 additions (written 2026-12-23, still before any 212 score; forecaster asked to check model versions and to favor REFS)
- **Version check:** NOAA calls the retrospective the "final retrospective parallel output used in the evaluation of RRFSv1"; the field evaluated that package April-June 2025. The public workflow log shows no change of physics suite since; it shows new
  observations (WindBorne, GOES-19 lightning), small numerics changes (June 2026) and speedups. So: the version-1 model, not an early prototype, but not identical to operations. Public archives (NOAA, dynamical.org) all start 2026-08-13 or later.
  A rain comparison (RRFS / HRRR ratio, retrospective against 2026, same season) is reported before the retrospective is used for anything.
- **REFS rain, never captured before (only its probabilities):** ensemble mean 6-h rain f18-f60 and localized probability-matched mean (LPMM) 1-h rain f13-f36, 00Z, from the operational bucket.
- **BR, the AIFS seat with REFS (Days 1-2):** as B, with the REFS mean in place of RRFS. **AR, the HRRR seat with REFS (Day 1):** as A, with the REFS LPMM as the third run. **ABR (Day 1):** both.
- **Rule change for the larger number of arms:** Day 1 arms need P(better) >= 97.5% (six arms), Day 2 arms >= 95% (two), Day 3 >= 90% (one). All else as registered. If more than one passes, the largest gain in mean CSI is taken.
- **Known in advance:** the REFS probabilities were used on Aug-Nov days in 120; the REFS rain amounts and these seats were not. REFS contains two HRRR members, so AR adds less new information than its size suggests.

### 212 Result (run 2026-12-23; output/s212.txt, s212b.txt, s212c.txt) - PASS for A (Day 1) and for B and BR (Day 2); Day 3 fails; nothing live
- **Older RRFS runs behave like the operational ones for rain** (RRFS / HRRR 24-h mean: Jul 2023 1.03, Aug-Sep 2026 1.09; winter 2024 .93, Nov-Dec 2026 .90; same pattern in the peaks and in the correlation), so the retrospective is usable.
- **Rain shares, from Stage IV only:** RRFS .3 / .2 / .2 on Days 1-3 with 3x3 smoothing; REFS mean .4 / .3 on Days 1-2, no smoothing. Every left-out month picks the same (Day 3: .1 once). Log-rain error Day 1: AIFS .0862, with RRFS .0830, with REFS .0813;
  Day 2: .0932, .0915, .0905.

| Raw first guess at live's area, vs PP v5.3, valid 08-14..12-19 | MRGL+ | SLGT+ | SLGT+ warm / cool | .40 level | P(better) | UFVS with reports | Warnings | Verdict |
|---|---|---|---|---|---|---|---|---|
| A, RRFS in the HRRR seat, Day 1 | .365 -> .368 | .296 -> .301 | .306 -> .310 / .277 -> .278 | .148 -> .149 | 100% | .2277 -> .2319 | .071 -> .090 | **PASS** |
| B / AB, Day 1 | .367 / .370 | .297 / .300 | | .149 / .147 | 88% / 97% | .2322 / .2348 | .082 / .085 | fail (97.5% needed) |
| AR / BR / ABR (REFS), Day 1 | .365 / .366 / .367 | .300 / .297 / .299 | | .152 / .152 / .155 | 94% / 71% / 96% | .2292 / .2336 / .2356 | .093 / .079 / .090 | fail |
| B, RRFS in the AIFS seat, Day 2 | .345 -> .350 | .273 -> .279 | .270 -> .277 / .279 -> .279 | .159 -> .170 | 100% | .1973 -> .1996 | .041 -> .061 | **PASS** |
| **BR, REFS mean in the AIFS seat, Day 2** | .345 -> .350 | .273 -> **.280** | .270 -> .278 / .279 -> .281 | .159 -> .170 | 100% | .1973 -> .2008 | .041 -> .063 | **PASS, taken** |
| B, Day 3 | .326 -> .328 | .248 -> .250 | .233 -> .236 / .272 -> .270 | .121 -> .126 | 93% | .1748 -> .1747 | .030 -> .046 | fail on (d), P(worse) 53% |
- **Retrospective check of A, 89 days: passes.** Skill vs UFVS with reports, HRRR pair -> with RRFS: all .1539 -> .1638, Jul 2023 .1453 -> .1598, winter .1710 -> .1797, May .1504 -> .1554. Warnings .1096 -> .1258. PP SLGT+ .270 -> .285 (winter .331 -> .331).
  The control (one more HRRR run) gains less on UFVS (.1559), similar elsewhere: part of the gain is simply a third run.
- **Null test:** no input change gives identical CSI. The registered "must return the live value" is not met exactly (2% of cells, up to .10, inside flat steps of the calibration map); adding the change to the live value instead gives the same gains.
- **Limits:** gains are small; same days as the choice of arm; few Moderates.

## 213 The 212 winners in the final outlook, Days 1-2 (pre-registered 2026-12-23, before any 213 score)
- **Candidate:** Day 1 = A (RRFS 00Z as the third run), Day 2 = BR (REFS mean, share .3). The change is added to the live raw value; then a fixed curve per lead maps the candidate's values onto the live distribution (fitted without the scored
  month, no flood data), so the calibration and area rules see the probabilities they were made for. Days 3-5 unchanged.
- **Days:** warm, valid 08-14..09-30, today's rules through the backtest chain (as 207). Cool, valid 10-14..12-19, the live code itself replayed with only the first guess swapped (locally to the 11/09 run, then on the cloud runner), against the same replay
  of live.
- **Rules, each lead on its own, vs PP v5.3 as drawn:** (a) SLGT+ CSI higher, P(better) >= 90% (7-day blocks); (b) MRGL+ no more than .002 lower, MDT+ no more than .010 lower; (c) false MDT+ cells (PP below Slight) <= 1.1 x live; (d) SLGT+ no more than
  .003 lower in the warm or the cool part; (e) SLGT+ CSI vs Flash Flood Warnings alone, P(worse) < 50%.
- **If a lead passes:** shown to the forecaster as a candidate, with before / after for recent days. No variant is tried if it fails. The first independent look is the 12/22-12/24 storm.
- **Limits stated now:** the same days as 212, so this tests whether the gain survives the final steps, not whether it is real.

## 214 How much could a better rain forecast help? Ceiling by lead and season (diagnostic, set up 2026-12-23 before any number; forecaster asked about Day 3, the cool season and REFS probabilities)
- **Question:** the 212 gains were small on Day 3 and in the cool season. Is that because RRFS / REFS rain is not much better, or because better rain would not help the model there?
- **Method:** as 212 B, but the AIFS seat gets the OBSERVED Stage IV total (AIFS 6-h timing kept), and also the average of observed and AIFS. Days 1-3, warm / cool, CSI vs PP v5.3 at live's area, next to the 212 arms.
- **No rule and no candidate:** nobody has the observed rain in advance. It decides only where section 215 spends its tests. The live weights were set for an uncertain forecast, so this understates the true ceiling.
