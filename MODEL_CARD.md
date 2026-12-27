# Model card: ML Excessive Rainfall Outlook first guess

*Generated 2026-12-27 by `scripts/model_card.py` from the model files the live pipeline loads. Narrative is hand-written; every table number is read from `models/`. Re-run after any refit.*

Experimental and unofficial. **No layer uses WPC's issued outlooks as an input**; WPC EROs are used only as the comparison in verification. (One place WPC enters indirectly: Model B's HIGH threshold was set to the 100-yr rain rate observed inside WPC HIGH areas 2021-2024; see section 4.)

## Contents
1. The chain at a glance  2. Base model (v1.0)  3. Main stack (v2.0, Days 1-3)  4. Post-processing and Model B  5. Days 4-5  6. Impact-scale shadow v3.3  7. Truth and verification  8. Limitations  9. File hashes

## 1. The chain at a glance

One 0.5-degree CONUS grid (the GEFS grid; cells are about 50 km), 00Z inits, 12Z-12Z valid days. Each step takes a probability grid and returns one.

```
GEFS (31 mem) ─┐
GEFS ctl+4 mem ┴─ v1.0 base: two LightGBM models, 50/50, smoothed
                     │
AIFS ENS, AIGEFS, ── v2.0 logistic stack (one per lead day) + isotonic calibration      [Days 1-3]
HRRR, AIFS Single,   │
FFG, urban share     │
                     ├─ low-rate regional maps (lower only)
                     ├─ D2b ceiling: low-instability cells capped at Slight
Model B (severity) ──┼─ HIGH gate (Day 1 only)
                     ├─ small-area rule  ──────────────► First guess (UFVS coverage scale)
                     │
impact calibration ──┴─ shadow v3.3 rules ──────────────► Impact-scale first guess (default map)

Days 4-5: E2 stack (v1.0 base + AI ensembles + previous-day 12Z ECMWF ENS) + regional maps + cap
```

Category thresholds everywhere: MRGL >= 5%, SLGT >= 15%, MDT >= 40%, HIGH >= 70%.

## 2. Base model (v1.0): two gradient-boosted tree models, averaged

| | v2 half (`ero_lgbm.txt`) | v3 half (`ero_v3_final.txt`) |
|---|---|---|
| Algorithm | LightGBM binary classifier | LightGBM binary classifier (63 leaves) |
| Ensemble input | GEFS operational, all 31 members | GEFS control + 4-5 members (reforecast-compatible) |
| Training years | operational GEFS 2021-01..2025-12 (2025 was the forward test before the final refit) | GEFSv12 reforecast 2002-07..2019 + operational 2021..2025-12 |
| Label | MRMS heavy-rain/flood label, per-region scaled to UFVS coverage (calibrated Jun-Dec 2024) | flood/flash reports OR Stage IV > region-scaled 5-yr ARI within 40 km |
| Extra inputs | | Stage IV antecedent rain (24/72 h), `e31_` copies of the 31-member features |

Each predicts, per cell and lead day, the chance of a UFVS-type excessive-rainfall occurrence within 40 km. They are averaged 50/50 (fixed before testing) and smoothed (Gaussian, 1 cell). On the 2025 forward test the blend scored Brier skill .105 / .087 / .063 (Days 1-3) vs WPC best-case .090 / .062 / .043 (`EXPERIMENTS.md`).

v3 label scaling by region (multiplier on the 5-yr ARI threshold; >1 = harder to trigger): MDWST 1.15, NE 1.15, NGP 1.15, PCST 1.75, ROCK 1.5, SE 0.9, SGP 1.0, SW 2.0.

Input families (90 features in the v2 half, 112 in the v3 half): ensemble QPF mean / max / spread and exceedance probabilities (0.5-3 in, 6-h and 24-h, with 1-3 cell neighbourhoods); moisture (PWAT, PWAT anomaly, RH 850/700); instability (CAPE, CIN); moisture flux and convergence at 850 hPa, IVT, low-level jet inflow; storm motion and Corfidi vectors; 250-hPa jet and divergence, 500-hPa vorticity; terrain (elevation, slope, upslope flux); soil moisture; day-1/2 trends; location, region, season, lead day.

Top features by share of split gain, v2 half (90 features):

| Feature | Gain share |
|---|---|
| pnb3_24_ge1in | 13.9% |
| cape_mean | 10.1% |
| qpf_mem_std | 7.5% |
| pnb3_6_ge1in | 6.1% |
| pnb2_24_ge1in | 5.9% |
| lon | 4.4% |
| qpf_mean24_max3 | 3.0% |
| lat | 2.8% |
| soilw | 2.8% |
| qpf_mean24 | 2.3% |
| doy_cos | 2.3% |
| doy_sin | 2.2% |

Top features by share of split gain, v3 half (112 features):

| Feature | Gain share |
|---|---|
| qpf_mean24_avg9 | 14.3% |
| pnb2_24_ge1in | 10.0% |
| cape_mean | 8.7% |
| pnb3_24_ge1in | 6.0% |
| qpf_mem_std | 5.7% |
| qpf_mean24_max3 | 5.6% |
| lon | 4.0% |
| pwat_max_max5 | 3.4% |
| lat | 2.7% |
| doy_cos | 2.2% |
| doy_sin | 2.1% |
| soilw | 2.0% |

Tree models have no single weights; gain share is how much each input reduced the training loss across all splits. It shows what the model leans on, not the sign of the effect.

## 3. Main stack (v2.0, Days 1-3): `stack_v20_hfa_u_2run.json`

*v2.0 HFA + urban (section 56 U2): + HRRR placement, low-end FFG, forecast antecedent, urban fraction*

**What it is:** one logistic regression per lead day on top of the base probability, followed by an isotonic calibration map. Logistic means the weights below are directly readable: `p = iso( 1 / (1 + exp(-(intercept + sum(coef x input)))) )`.

**Trained on:** 00Z inits 2025-07-02..2026-10-06; coefficients fitted on inits through 2026-06-30, with Jul-Oct 2026 held back for the pass/fail check (VALIDATION section 56 and the sections it cites). Target: the UFVS coverage truth (40 km, 12Z-12Z) with the frozen-precipitation mask. The isotonic map was learned on out-of-fold (leave-one-month-out) predictions.

**How to read the weights:** inputs enter on different scales (probabilities as logits, QPF as log1p inches, rate/FFG ratios clipped 0-5, flags 0/1), so compare signs and rough size within a scale, not across scales. Correlated inputs (a field and its 5x5 max, HRRR total and peak) share credit, so an individual small or negative weight is not evidence the field is useless. HRRR columns are Day 1 only (zero on Days 2-3).

| Input | Scale | What it is | Day 1 | Day 2 | Day 3 |
|---|---|---|---|---|---|
| intercept |  |  | +0.127 | -0.442 | -0.188 |
| `base` | logit(p) | v1.0 base probability (50/50 GEFS LightGBM blend, smoothed) | +0.571 | +0.705 | +0.686 |
| `aifsens_ep_p25` | logit(p) | AIFS ENS P(24-h QPF > 25 mm) | +0.018 | +0.034 | +0.037 |
| `aifsens_ep_p50` | logit(p) | AIFS ENS P(24-h > 50 mm) | -0.004 | -0.018 | -0.009 |
| `aifsens_ep_p100` | logit(p) | AIFS ENS P(24-h > 100 mm) | +0.001 | -0.022 | +0.024 |
| `aigefs_p25` | logit(p) | AIGEFS member fraction 24-h > 25 mm | -0.006 | -0.013 | -0.004 |
| `aigefs_p50` | logit(p) | AIGEFS member fraction 24-h > 50 mm | -0.014 | -0.033 | -0.040 |
| `aigefs_mean` | value | AIGEFS member-mean 24-h QPF (in) | +0.140 | +0.040 | -0.198 |
| `aigefs_std` | value | AIGEFS member spread of 24-h QPF (in) | +0.734 | +1.292 | +0.814 |
| `gefs_agree` | logit(p) | GEFS fraction of 31 members with 24-h QPF > 25.4 mm | -0.008 | -0.028 | -0.033 |
| `aifsens_ep_p25_nmax` | logit(p) | AIFS ENS P(24-h QPF > 25 mm), 5x5-cell max | +0.002 | +0.035 | +0.057 |
| `aifsens_ep_p50_nmax` | logit(p) | AIFS ENS P(24-h > 50 mm), 5x5-cell max | -0.017 | -0.010 | -0.017 |
| `aifsens_ep_p100_nmax` | logit(p) | AIFS ENS P(24-h > 100 mm), 5x5-cell max | -0.014 | +0.027 | +0.014 |
| `aigefs_p25_nmax` | logit(p) | AIGEFS member fraction 24-h > 25 mm, 5x5-cell max | +0.040 | +0.059 | +0.068 |
| `aigefs_p50_nmax` | logit(p) | AIGEFS member fraction 24-h > 50 mm, 5x5-cell max | -0.015 | -0.010 | -0.021 |
| `aigefs_mean_nmax` | value | AIGEFS member-mean 24-h QPF (in), 5x5-cell max | -0.620 | -0.986 | -0.765 |
| `aigefs_std_nmax` | value | AIGEFS member spread of 24-h QPF (in), 5x5-cell max | +0.504 | +0.682 | +0.565 |
| `gefs_agree_nmax` | logit(p) | GEFS fraction of 31 members with 24-h QPF > 25.4 mm, 5x5-cell max | -0.013 | -0.024 | -0.044 |
| `aifsens_missing` | value | AIFS ENS missing flag | -0.091 | +0.468 | +0.445 |
| `aigefs_missing` | value | AIGEFS missing flag | +0.086 | +0.544 | +0.477 |
| `gefs_missing` | value | GEFS-31 missing flag | +0.000 | +0.000 | +0.000 |
| `A_t2w` | as listed | 2-m temperature (warmth; precip-type add-on, /10 C) | +0.583 | +0.832 | +0.804 |
| `A_frozen` | as listed | frozen-precip fraction | -1.293 | -1.083 | -0.851 |
| `A_fzl_km` | as listed | freezing level (km) | -0.438 | -0.460 | -0.405 |
| `lp_hrrr` | as listed | Day 1 HRRR model probability (LightGBM on the time-lagged 18Z+00Z HRRR set) | +0.189 | +0.000 | +0.000 |
| `lp_hrrr_n5` | as listed | same, 5x5-cell max | +0.025 | +0.000 | +0.000 |
| `l_hrrr_tot` | as listed | HRRR total QPF, log1p(in) | -0.299 | +0.000 | +0.000 |
| `l_hrrr_pk1` | as listed | HRRR peak 1-h QPF, log1p(in) | +0.963 | +0.000 | +0.000 |
| `l_hrrr_pk3` | as listed | HRRR peak 3-h QPF, log1p(in) | -0.301 | +0.000 | +0.000 |
| `r_hrrr_pk1` | as listed | HRRR peak 1-h / 1-h FFG (0-5) | -0.006 | +0.000 | +0.000 |
| `r_hrrr_pk3` | as listed | HRRR peak 3-h / 3-h FFG (0-5) | +0.170 | +0.000 | +0.000 |
| `r_hrrr_tot` | as listed | HRRR total / FFG (0-5) | +0.232 | +0.000 | +0.000 |
| `l_aifs_tot` | as listed | AIFS Single 24-h QPF, log1p(in) | +1.742 | +2.478 | +2.600 |
| `l_aifs_pk6` | as listed | AIFS Single peak 6-h QPF, log1p(in) | +1.070 | +0.692 | +0.916 |
| `r_aifs_pk6` | as listed | AIFS Single peak 6-h / 6-h FFG (0-5) | +0.597 | +0.214 | +0.313 |
| `r_ag_pk6` | as listed | AIGEFS peak 6-h / 6-h FFG (0-5) | +0.337 | +0.737 | +0.541 |
| `l_ffg6` | as listed | 6-h FFG, log1p(in) | +0.379 | +0.328 | +0.176 |
| `miss_hrrr` | as listed | HRRR missing flag | +0.000 | +0.000 | +0.000 |
| `miss_aifs` | as listed | AIFS Single missing flag | +0.000 | +0.000 | +0.000 |
| `miss_ffg` | as listed | FFG missing flag | -0.102 | -0.038 | -0.006 |
| `h_hrrr_tot_n3` | as listed | HRRR total, 3x3 max (placement) | -0.053 | +0.000 | +0.000 |
| `h_d_hrrr_gefs` | as listed | HRRR minus GEFS mean QPF (log) | +0.170 | +0.000 | +0.000 |
| `h_d_hrrr_gefs_n3` | as listed | same, 3x3 max | +0.569 | +0.000 | +0.000 |
| `f_ffg1_q05` | as listed | 1-h FFG 5th percentile nearby (low-end FFG) | -1.197 | -0.855 | -0.991 |
| `f_ffg3_q05` | as listed | 3-h FFG 5th percentile nearby | -1.015 | -1.112 | -0.869 |
| `f_r_aifs_pk6_q05` | as listed | AIFS peak 6-h / low-end 6-h FFG | +0.780 | +0.521 | +0.374 |
| `f_r_hrrr_pk1_q05` | as listed | HRRR peak 1-h / low-end 1-h FFG | -0.071 | +0.000 | +0.000 |
| `a_gefs_prev` | as listed | GEFS QPF on the previous lead day (forecast antecedent) | +0.000 | -0.317 | -0.169 |
| `a_gefs_prev_n3` | as listed | same, 3x3 max | +0.000 | -0.086 | +0.151 |
| `a_aifs_prev` | as listed | AIFS QPF on the previous lead day | +0.000 | +1.059 | +0.566 |
| `u_frac` | as listed | urban fraction of the cell | +0.715 | +0.696 | +0.772 |
| `u_frac_n3` | as listed | urban fraction, 3x3 mean | -0.074 | +0.081 | -0.007 |
| `u_x_r_aifs_pk6` | as listed | urban x AIFS rate/FFG | +0.080 | +0.027 | +0.054 |
| `u_x_r_ag_pk6` | as listed | urban x AIGEFS rate/FFG | +0.071 | +0.035 | +0.068 |

The section 55b Jun-Sep stack switch (`stack_v20_hfa_ens_2run.json`) is off: OFF since 2026-12-09 (VALIDATION 155): the Jun-Sep impact nudger was fitted and tested on the non-switched base and already uses ECMWF ENS CAPE; the two were never tested together. Restore months_before_s155 to re-enable. Earlier: F-ens on top of HFA on Jun-Sep valid days (section 55b).

## 4. Post-processing (Days 1-3) and Model B

**Low-rate regional maps** (`lowrate_cal.json`, section 56 (refit on HFA + urban): 36b R-east): a 2-parameter logit map `logit p' = a + b logit p` per region and lead day, applied **lower only** (never raises) and only in the low-rate regime (Day 1: HRRR probability < .10, HRRR peak 1-h < 0.5 x FFG and peak 3-h < 0.35 x FFG; Days 2-3: AI peak 6-h under half of FFG and CAPE < 500 J/kg) on cells >= 5%. Applied in NE, SE, MDWST, plus a cool-season (Oct-May) West map. The regional maps are off for June-September valid dates (144). Truth `ufvs_v2_masked`.

| Map | a | b |
|---|---|---|
| 1_NE | -0.609 | 0.885 |
| 1_SE | -0.497 | 0.875 |
| 1_MDWST | -0.134 | 0.983 |
| 2_NE | -0.330 | 1.089 |
| 2_SE | -0.486 | 0.802 |
| 2_MDWST | -0.170 | 0.911 |
| 3_NE | -0.156 | 1.132 |
| 3_SE | -0.515 | 0.766 |
| 3_MDWST | -0.183 | 0.927 |
| 1_WEST (months 10-5) | -0.479 | 1.141 |
| 2_WEST (months 10-5) | -0.275 | 1.321 |
| 3_WEST (months 10-5) | -0.328 | 1.245 |

**D2b ceiling** (`doctrine_gate.json`, section 42): where CAPE < 50 J/kg and Day 1 HRRR peak 1-h < 12.7 mm (Days 2-3: AI peak 6-h < 25.4 mm), the probability is capped at 0.39 (Slight). Exempt: WEST west of 117W; Model B HIGH candidates.

**Model B (severity; `modelb_v04d_r100_lgbm.json`):** a separate LightGBM per lead day predicting whether Stage IV 24-h or 6-h rain reaches the NOAA Atlas 14 100-yr amount within 100 km. Trained on the GEFSv12 reforecast 2002-2019 (QPF quantile-mapped to the operational GEFS) plus operational GEFS 2021-2024 (control + 4 members, identical features in both); 2025 was its test year. Isotonic-calibrated on leave-one-year-out predictions. Threshold tau = calibrated severity whose training cells reach the 100-yr rate seen inside WPC HIGH areas 2021-2024 (the only WPC-derived number in the system; it sets a rate, it is not an input). HIGH is allowed on Day(s) [1] only. VALIDATION.md section 32: v0.4d default until v0.5 passes; Day 2 HIGH off (not robust in section 30d); Day 3 HIGH off 2026-10-22 with the user's OK (out-of-sample record: 0 of 6 Day 3 HIGH areas had 100-yr rain within 100 km, verified below Day 3 MDT; EXPERIMENTS.md desk diagnostics).

**HIGH gate:** HIGH appears only where the first guess is >= 40% **and** Model B severity >= tau over a connected area of at least 3 cells; there the probability becomes at least 70%. Anywhere else a first-guess value >= 70% is held at 69% (MDT). So HIGH needs both layers to agree.

| Day | tau | Leave-one-year-out AUC | 100-yr rate in WPC HIGH (sets tau) |
|---|---|---|---|
| 1 | 0.405 | 0.920 | 0.51 |
| 2 | 0.400 | 0.913 | 0.43 |
| 3 | 0.133 | 0.901 | 0.19 |

Model B Day 1 inputs (13) by gain share (`g5_` = GEFS 5-member: P(24-h / 6-h > 50 / 100 mm), member max, mean, 5x5 max; Atlas 14 missing flag; season):

| Feature | Gain share |
|---|---|
| g5_rmax24_n5 | 79.1% |
| month_sin | 7.2% |
| month_cos | 4.5% |
| g5_rmax6_n5 | 4.1% |
| g5_rmax24 | 2.5% |
| g5_mean24_in | 2.4% |
| g5_rmax6 | 0.1% |
| a14_missing | 0.1% |
| g5_p50_6 | 0.1% |
| g5_p50_24 | 0.0% |
| g5_p100_24 | 0.0% |
| g5_p100_6 | 0.0% |
| g5_missing | 0.0% |

**Small-area rule:** isolated outlined areas (>= 5% cells grouped with a 60-km buffer) with fewer than 15 cells and a peak under .25 are removed.

## 5. Days 4-5 (`stack_e2.json`)

*E2 (section 66): core+A+EPS12 low thresholds*. Same logistic-plus-isotonic form as section 3 with 34 inputs: the v1.0 base, the AI ensembles, precip-type add-on, and the previous day's 12Z ECMWF ENS (data/ai/ifsens_ep12_<init>.npz (previous day's 12Z EPS, steps 24-48 .. 120-144)). Then the regional maps `w_maps_e2` and a low-instability cap (CAPE < 50 J/kg and peak 6-h < 1.0 in -> .14, east of 117W), not applied where the AIGEFS 24-h mean is >= 0.75 x the local 2-yr daily Stage IV (section 118).

| Input | What it is | Day 4 | Day 5 |
|---|---|---|---|
| intercept |  | +0.178 | +0.175 |
| `base` | v1.0 base probability (50/50 GEFS LightGBM blend, smoothed) | +0.725 | +0.682 |
| `aifsens_ep_p25` | AIFS ENS P(24-h QPF > 25 mm) | +0.081 | +0.072 |
| `aifsens_ep_p50` | AIFS ENS P(24-h > 50 mm) | +0.035 | +0.018 |
| `aifsens_ep_p100` | AIFS ENS P(24-h > 100 mm) | +0.029 | +0.003 |
| `aigefs_p25` | AIGEFS member fraction 24-h > 25 mm | -0.001 | -0.005 |
| `aigefs_p50` | AIGEFS member fraction 24-h > 50 mm | -0.034 | -0.019 |
| `aigefs_mean` | AIGEFS member-mean 24-h QPF (in) | +0.109 | -0.023 |
| `aigefs_std` | AIGEFS member spread of 24-h QPF (in) | +0.671 | +0.805 |
| `gefs_agree` | GEFS fraction of 31 members with 24-h QPF > 25.4 mm | -0.024 | -0.028 |
| `aifsens_ep_p25_nmax` | AIFS ENS P(24-h QPF > 25 mm), 5x5-cell max | +0.073 | +0.073 |
| `aifsens_ep_p50_nmax` | AIFS ENS P(24-h > 50 mm), 5x5-cell max | +0.001 | +0.024 |
| `aifsens_ep_p100_nmax` | AIFS ENS P(24-h > 100 mm), 5x5-cell max | +0.035 | +0.008 |
| `aigefs_p25_nmax` | AIGEFS member fraction 24-h > 25 mm, 5x5-cell max | +0.040 | +0.052 |
| `aigefs_p50_nmax` | AIGEFS member fraction 24-h > 50 mm, 5x5-cell max | -0.030 | -0.015 |
| `aigefs_mean_nmax` | AIGEFS member-mean 24-h QPF (in), 5x5-cell max | -0.328 | -0.394 |
| `aigefs_std_nmax` | AIGEFS member spread of 24-h QPF (in), 5x5-cell max | +0.542 | +0.361 |
| `gefs_agree_nmax` | GEFS fraction of 31 members with 24-h QPF > 25.4 mm, 5x5-cell max | -0.059 | -0.051 |
| `aifsens_missing` | AIFS ENS missing flag | +0.635 | +0.802 |
| `aigefs_missing` | AIGEFS missing flag | +0.554 | +0.375 |
| `gefs_missing` | GEFS-31 missing flag | +0.000 | +0.000 |
| `A_t2w` | 2-m temperature (warmth; precip-type add-on, /10 C) | +0.740 | +0.643 |
| `A_frozen` | frozen-precip fraction | -0.409 | -0.217 |
| `A_fzl_km` | freezing level (km) | -0.577 | -0.521 |
| `eps_p1` | ECMWF ENS (previous 12Z) P(24-h > 1 mm) | +0.033 | +0.047 |
| `eps_p5` | ECMWF ENS (previous 12Z) P(24-h > 5 mm) | +0.042 | +0.040 |
| `eps_p10` | ECMWF ENS (previous 12Z) P(24-h > 10 mm) | +0.031 | +0.026 |
| `eps_p20` | ECMWF ENS (previous 12Z) P(24-h > 20 mm) | +0.007 | +0.008 |
| `eps_p25` | ECMWF ENS (previous 12Z) P(24-h > 25 mm) | -0.004 | -0.005 |
| `eps_p50` | ECMWF ENS (previous 12Z) P(24-h > 50 mm) | -0.006 | -0.003 |
| `eps_p100` | ECMWF ENS (previous 12Z) P(24-h > 100 mm) | -0.027 | +0.005 |
| `eps_p10_nmax` | ECMWF ENS (previous 12Z) P(24-h > 10 mm), 5x5 max | +0.045 | +0.059 |
| `eps_p25_nmax` | ECMWF ENS (previous 12Z) P(24-h > 25 mm), 5x5 max | -0.032 | -0.043 |
| `eps_p50_nmax` | ECMWF ENS (previous 12Z) P(24-h > 50 mm), 5x5 max | -0.031 | -0.027 |
| `eps_missing` | ECMWF ENS missing flag | +0.021 | -0.094 |

## 6. Impact-scale first guess v3.3 (`impact_overlay.json`, default map since 2026-12-01)

**Why it exists:** the first guess is calibrated to UFVS *coverage* (rain over FFG, ARI exceedance, any report), which runs about a category hot and broad against how EROs are issued. The shadow re-maps it to an *impact* truth so its categories read like an issued outlook.

**Impact truth (VALIDATION 114):** flash flood warning polygons, flash-flood LSRs, and flood LSRs with Stage IV >= 1 in within 25 km (rain-driven only), 40-km neighbourhood, 12Z-12Z.

**Step 1, calibration.** Per lead day: logistic regression, then isotonic map, fitted on valid days 2025-07-02..2026-10-04, where the impact truth cache ends (leave-one-month-out for scoring; final fit on all of it). Source: VALIDATION 115/115c/115e; C fitted on all months 2025-07..2026-10; rules 115e (S15, D20, M.025, guard capped at SLGT); QPF floor 115g Q2b (raw >= .30 and AIFS >= 2 in -> SLGT); v3.2 rule V' (115j): Model B severity >= tau and calibration >= .40 -> restore calibrated MDT; v3.3 rule K2 (115l): D-removed MDT groups with AIFS Single >= 2 in keep their calibrated values; office factor MIN30 (148, 2026-12-07); per-lead MRGL line M_t_day (175, 2026-12-14); regime-R MRGL line M_t_R .04 Days 1-3 (176, 2026-12-16); intensity calibration below MDT H1 (178, 2026-12-16).

| Input | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 |
|---|---|---|---|---|---|
| intercept | -0.813 | -0.608 | -0.584 | -0.488 | -0.374 |
| logit(first-guess p) | +1.043 | +1.088 | +1.095 | +1.128 | +1.160 |
| urban share (3x3) | +0.890 | +0.819 | +0.784 | +1.084 | +1.091 |
| 30-day wetness | +0.327 | +0.285 | +0.267 | +0.415 | +0.379 |
| office warning factor | +0.846 | +0.864 | +0.831 | +0.814 | +0.776 |
| stratum MDWST|cool | -0.026 | -0.107 | -0.062 | +0.031 | +0.033 |
| stratum MDWST|warm | +0.375 | +0.295 | +0.312 | +0.431 | +0.412 |
| stratum NE|cool | -0.633 | -0.571 | -0.568 | -0.664 | -0.658 |
| stratum NE|warm | +0.413 | +0.486 | +0.485 | +0.400 | +0.364 |
| stratum PLAINS|cool | +0.370 | +0.220 | +0.174 | -0.035 | -0.073 |
| stratum PLAINS|warm | +0.318 | +0.277 | +0.298 | +0.269 | +0.261 |
| stratum Pacific|cool | -0.460 | -0.297 | -0.336 | -0.245 | -0.151 |
| stratum Pacific|warm | -0.740 | -0.604 | -0.613 | -0.394 | -0.322 |
| stratum SE|cool | -0.246 | -0.303 | -0.248 | -0.596 | -0.601 |
| stratum SE|warm | +0.430 | +0.438 | +0.401 | +0.172 | +0.115 |
| stratum WEST other|cool | -0.928 | -0.713 | -0.741 | -0.556 | -0.506 |
| stratum WEST other|warm | +0.315 | +0.272 | +0.315 | +0.699 | +0.752 |


**Step 1b, warm-season impact nudger (VALIDATION 152 / 155; Days 1-3, valid months [6, 7, 8, 9]; first active 2027-06-01).** A LightGBM correction (3 seeds, each with its own isotonic map, averaged) to the calibration logit above. Inputs: the calibration's own inputs, 17 physics fields (storm motion, Corfidi vector, low-level jet, peak-rain timing, GEFS/ECMWF CAPE, PWAT, AIFS QPF shape and FFG ratios, AIFS minus AIGEFS, HRRR minus AIFS) and 6 stack inputs. It falls back to the plain calibration when ECMWF CAPE, the ingredient fields or the stack inputs are missing (results in `meta_impactov.json` "nudger"). Rollback: delete `models/impact_nudger/ENABLE`. Oct-May is unchanged: the nudger failed the cool-season MDT rule in 152.
Reading it: the first-guess logit weight near 1 means the ranking is kept and the level is shifted; strata terms are region x season offsets (cool = Oct-May); 30-day wetness = log((Stage IV 30-day total + 5) / (normal + 5)), so a positive weight means recently wet ground raises the impact chance; positive office factor = an office with more impact reports/warnings per Stage IV > FFG cell.

**Office warning factor** = log((impact cells + 5 g) / (Stage IV > FFG cells + 5)), g = national ratio (global -0.07); shrunk toward the national rate for offices with few events. Highest: GJT +1.79, PSR +1.33, MAF +1.25, PHI +0.90, SLC +0.85, JAX +0.83, FGZ +0.82, LUB +0.69. Lowest: UNR -2.80, TFX -2.21, RIW -2.05, BIS -2.02, MFR -2.01, FGF -1.87, GGW -1.69, ABR -1.44.

**Step 2, rules, in order:**

| Rule | Setting | What it does |
|---|---|---|
| S | 15 cells | isolated SLGT smaller than this -> MRGL |
| D | 20 cells; Day 2: 15; Day 3: 20 | isolated MDT smaller than this -> SLGT unless peak >= .70 |
| MDT remap | Day 2: 0.35 -> .40; Day 3: 0.3 -> .40 | impact-scale MDT: this calibrated value maps to MDT (.15 and .70 fixed, piecewise linear; VALIDATION 128) |
| K | AIFS >= 2.0 in | a MDT group removed by D keeps its calibrated values when AIFS Single 24-h QPF reaches this anywhere in it (Days 1-3; 115l) |
| H1 | Days 1-3 below the MDT remap point: calibration with log(peak 6-h AI rain / FFG6) and GEFS CAPE terms (`days_c1`, VALIDATION 178, since 2026-12-16); at and above the remap point the plain calibration, so MDT+ never changes; falls back to the plain calibration when inputs are missing | intensity-aware MRGL / SLGT |
| M | Day 1 .025, Day 2 .030, Days 3-4 .035, Day 5 .040 (`M_t_day`, VALIDATION 175, since 2026-12-14; was .025 at every lead); .040 at Days 1-3 in regime R, CAPE < 250 and peak 6-h AI rain < .5 FFG6 (`M_t_R`, VALIDATION 176, since 2026-12-16) | cells from the line up to 5% are raised to MRGL |
| buffer | 60 km | how close features must be to count as one area |
| guard | cap_slgt | never more than one category below the first guess, capped at SLGT |
| QPF floor | first guess >= 0.3, AIFS >= 2.0 in | at least SLGT |
| V' | calib | Model B severity >= tau and calibrated >= .40 -> keep the calibrated MDT |
| East cool | Oct-May, not Pacific / WEST other (`scripts/east_cool.py`) | last step, since 2026-12-22 (VALIDATION 187): Day 3 MDT needs a calibrated .40 (no remap boost), else .39; Days 4-5 areas >= .25 mostly in the Northeast are shown at .24; cells that lose MDT are hatched as higher-end potential; since the same run (189): MDT on Days 3-5 also needs GEFS CAPE >= 150 or soil moisture >= the 80th percentile (Northeast: CAPE only), and Day 3 rain >= 3 in on wet ground outside the Northeast keeps it |
| East long record | Oct-May, Day 3, not Northeast / Pacific / WEST other (`scripts/east_long.py`, `east_long.npz`) | since the 2026-12-25 00Z run (VALIDATION 281), in place of the Day 3 rules of the row above: a cell at .40-.70 before the East step stays MDT where the mean of two standardised log-odds (our value; a ridge logistic model of PP Moderates 2007-2019 on GEFS rain, rarity, extent, CAPE, moisture, IVT, upslope, recent rain, place and month) reaches one bar set to the old rules' number of MDT cells, else .39 and hatched; missing inputs -> the old rules; `pre_el` keeps their map |
| Pacific Northwest cool | Oct-May, Days 4-5, lat >= 45N and lon <= 120W (`scripts/west_cool.py`) | last step, since 2026-12-22 (VALIDATION 191a): the calibrated value and the first guess are multiplied by .35 on dry ground and .85 on wet ground (GEFS soil moisture >= the 70th percentile) and the area rules run again; values only go down |
| West Coast by area | Oct-May, Days 1-3, California, Oregon, Washington (`scripts/west_area.py`, `west_area.npz`) | after the Pacific Northwest step (VALIDATION 251): in each of seven areas the calibrated value is averaged with a logistic model of PP Moderates 2007-2025 (GEFS rain, moisture transport, instability, rarity, recent rain); a Moderate needs the area's bar (80% of last winter's number of Moderate cells) and at least a Slight. Los Angeles / San Diego: High only where that model alone gives 80% or more. Oregon / Washington Slights (251g): below a bar on our value averaged with the long-record chance of a PP Slight a Slight is shown as a Marginal (keeps 80% of last winter's Slight cells). Day 3: fewer than 8 Moderate boxes in northern California (Bay Area + rest of N California) are shown as Slights (294a) |
| REFS step | Days 1-3, from the 2026-12-24 00Z run (`scripts/live_refs.py`, `scripts/refs_last.py`, `refs_last.npz`) | the last step but one (VALIDATION 227-237): logit p + 2.3 x (REFS odds of rain above guidance, smoothed 2 cells, minus their mean at the same outlook level), mapped back onto the seasonal distribution of the live map; only cells below .40, capped at .399 (Moderates: next row). RRFS fills guidance gaps and is the fallback; `pre_refs` keeps the values before it; off switch `models/REFS_LAST_OFF`. Slight CSI vs PP v5.3 on months its tables never saw: overnight Day 1 .334 -> .352, Day 2 .324 -> .342 (Aug-Dec 2026 only, about 120 days) |
| REFS on Moderates | Oct-May, overnight Days 1-3, from the 2026-12-28 00Z run (`scripts/refs_moderates.py`, `refs_moderates.npz`) | inside the REFS step (VALIDATION 301b, 302): the same score with Moderates included, ranked onto the live distribution, decides which boxes are Moderate (up or down); capped at .69, so no new High, and Highs stay; Moderate areas under 4 boxes (grouped within 60 km) become .399; Marginals and Slights stay as the REFS step leaves them. Oct-Dec 2026, days already seen: 71% of Moderate areas near a PP Moderate against 52%, PP areas found 25 against 23 of 47. Not in the daytime updates (265). One score on valid 12/20-12/26 to come |
| Dry-day step | Day 1 (overnight and the Day 1 update), Oct-Apr, east of 95W, from the 2026-12-26 00Z run (`scripts/dry_day.py`) | after the REFS step (VALIDATION 295, 295b): Marginal / Slight cells become .049 where the GEFS mean, the HRRR and the AIFS all have less than 0.30 in in the cell and its eight neighbors; MDT / HIGH never change; `pre_dry` keeps the values before it. 2021-2026: 5 of 482 such cells had a flash flood warning or report |
| No High in the Northeast | Days 1-3 (overnight and updates), Oct-May, 38.5N and up, 80.5W and east, from the 2026-12-28 00Z run (`scripts/final_checks.py`) | the last step (VALIDATION 311, forecaster's decision, not a tested gain): a High area mostly in the Northeast is drawn as Moderate (.69); Highs elsewhere stay; `pre_final` keeps the values before it |
| Held boxes stay Slight | Days 1-3 (overnight and updates), all year, from the 2026-12-28 00Z run (`scripts/final_checks.py`) | with the step above (VALIDATION 311b, a repair on thin evidence): a cell the low-instability rule held at .39 that a later step raised to .40 or more becomes .399; not in the West Coast areas; Oct-May areas left with fewer than 4 cells go too |
| Northern California Moderates | Days 2-3 (overnight and updates), Oct-May, Bay Area + rest of N California (areas 2 and 3 of 251), from the 2026-12-28 00Z run (`scripts/final_checks.py`, `north_place.npz`) | with the steps above (VALIDATION 320b): at most 18 MDT cells, those with the highest past rate of PP Moderates (30 days, 2007-2024); the others become .399; HIGH stays and counts. Days already seen: size 1.93x -> 1.40x PP, right or next to it 41% -> 51%, no PP Moderate map-day lost (15 of 18); most of the gain is from the 2024-25 copy. A higher bar failed (320) |
| OP166 | theta_M .54 / .66 / .68, theta_H .35 / .31 / .84 (Days 1 / 2 / 3) | OFF since the same night (`models/OP166_OFF`, rolled back 2026-12-13). When on: last step, Days 1-3: cells >= .40 keep MDT only where P(PP MDT nearby) from value + lead + region x season reaches theta_M (else .39); HIGH where P(PP HIGH nearby) also reaches theta_H (VALIDATION 166, 173; `models/op166.json`) |

**Scoring (VALIDATION 125, 128, 131):** category CSI against PP-IS v5, a forecaster-reviewed practically perfect ERO. Backtest Jul 2025 - Oct 2026, Day 1 / 2 / 3: SLGT+ .334 / .299 / .252, MDT+ .165 / .122 / .071 (`output/s125_scorecard_v5.txt`). WPC's issued EROs are scored the same way for context only: PP v5 is built from the same impact data the model trains on. The rules were chosen on this same sample, so the prospective rolling scorecard is the real test.

## 7. Truth and verification

- **Coverage truth (training and live scoring of the first guess):** WPC UFVS daily observations (Stage IV > FFG, Stage IV > ARI, flash and flood LSRs, USGS), rasterized with a 40-km rule; frozen-precip mask. Final scores wait for the final UFVS posting (valid + 5 days).
- **Impact truth (shadow):** section 6. Sensitivity truths (strict, rain 0.5 / 2.0 in, broad) are always reported alongside.
- **Comparison:** WPC 08Z/09Z Day 1-3 EROs (Days 4-5: the issued Day 4/5) for the same valid day.
- **Every test is pre-registered** in `VALIDATION.md` before it runs, with seed checks; failures stay in the record.

## 8. Limitations

- The first guess is a coverage forecast: expect it a category hot in impact terms; use the shadow layer for issued-ERO-like categories.
- Enhanced (WPC, from 2027-04-05) is not issued yet: `ero/categories.py` holds a switchable Enhanced band (off; no numeric definition published). When on, it is an outline within SLGT and changes no other category.
- GEFS is coarse; Day 1 placement comes mostly from the time-lagged HRRR terms. RRFS / REFS are not inputs of the trained models (archive only since August 2026); they enter as the last step on Marginal and Slight (section 6).
- Training spans July 2025 onward for the stack (AI ensembles start then), so rare MDT/HIGH regimes, burn scars and West-coast atmospheric rivers have few examples.
- Truth is report- and warning-practice-dependent (offices differ; the shadow's office factor models this).
- Model B's HIGH skill is Day 1 only; Days 2-3 HIGH are switched off in the first guess. The finished map can still show High on Days 1-3 (impact calibration, Los Angeles / San Diego rule).
- Experimental: no operational support, may change after any pre-registered test.

## 9. Files the live run loads

| File | SHA-256 (first 12) |
|---|---|
| `models/ero_lgbm.txt` | 99cd0dd942d6 |
| `models/ero_v3_final.txt` | 9dee66502bc6 |
| `models/stack_v20_hfa_u_2run.json` | 26e3f5e6cdb5 |
| `models/stack_v20_hfa_ens_2run.json` | 231b5869487b |
| `models/refs_last.npz` | 7d088eb92745 |
| `models/lowrate_cal.json` | 96397072f7cc |
| `models/doctrine_gate.json` | bec766fc9642 |
| `models/modelb_v04d_r100_lgbm.json` | c3e8c410ea8e |
| `models/modelb_v04d_r100_lgbm_day1.txt` | 3f41ad2d382d |
| `models/modelb_v04d_r100_lgbm_day2.txt` | 30cf1df97806 |
| `models/modelb_v04d_r100_lgbm_day3.txt` | 1136523ed586 |
| `models/stack_e2.json` | 18418290ddac |
| `models/d45_fixes.json` | 6a4401f7b463 |
| `models/impact_overlay.json` | 02ff19691b42 |
| `models/impact_nudger/nudger.json` | 216af8d89278 |

Most of `models/` is not in the git repository (it ships in the public `static` release); hashes let you confirm which version a run used (`meta_*.json` in each run records them too).
