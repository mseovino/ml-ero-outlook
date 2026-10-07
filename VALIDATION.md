# Validation protocol (DRAFT — for review before any 2026 scoring)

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

Before trusting any number: score WPC's own ERO with our code on ≥ 20 dates and compare category-ring FC to the
values on WPC's verification site (agreement within ~0.03 expected at our 0.5° grid). Done once for 2026-09-28
Day 1 (0.112 / 0.166 / 0.060 vs 0.12 / 0.155 / 0.04).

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
