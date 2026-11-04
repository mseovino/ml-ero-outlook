# Doctrine proposal: regional treatment of D2b low-instability cells (v2, 2026-11-04; forecaster's decisions carried in)

Status: **proposal; no live change.** Evidence: VALIDATION.md section 89. That is the Step 1 audit (sample A = live
history 2025-07..2026-10, discovery) and the Step 2 held-out test (sample B = 2007-2019 reforecast, cool season,
FFW), which passed. Section 84 stays frozen and independent.

**The key doctrine distinction:**
- **Tier A tests whether the first-guess rainfall probability should be reduced.**
- **Tier B communicates lower expected consequences without reducing that probability.**

## Principles
1. Likelihood and consequence stay separate. A low consequence is never expressed by quietly lowering the probability.
2. Regional, not universal.
3. Forecaster discretion is preserved: the first guess is guidance, and the category is the forecaster's call.

## Evidence by region (D2b-regime cells vs other cells at matched probability)
**A** = live history: ratios of observed-to-expected, regime / other, per probability band .15-.25 / .25-.40 / >= .40.
Coverage = FFG; impact = FFW or reports. Discovery sample, regional rows small; band intervals not computed regionally.

**B** = reforecast, cool season, FFW only. Standardized ratio with 7-day-block 90% interval (frozen weights, 5,000
replicates, seed 8902). This is a reported-only regional addendum, not part of the B12 verdict. The pooled PASS is
West-dominated and **does not by itself validate any regional change**.

| Region | A coverage (FFG) | A impact | A regime blocks per band (with impact) | B FFW ratio [90%] | B regime blocks per band (with FFW) | Reading |
|---|---|---|---|---|---|---|
| Plains | .76 / .28 / .26 | .23 / .15 / .07 | 20 (2) / 12 (1) / 3 (1) | **.29 [.20, .41]** | 111 (24) / 64 (13) / 17 (4) | coverage and consequence lower |
| Midwest | .60 / .44 / - | .28 / .24 / - | 31 (7) / 12 (3) / 2 (0) | **.41 [.29, .57]** | 119 (29) / 58 (21) / 17 (3) | coverage and consequence lower |
| Northeast | .62 / .44 / .74 | .14 / .10 / .16 | 43 (5) / 15 (2) / 5 (1) | **.36 [.27, .48]** | 265 (44) / 181 (24) / 109 (7) | coverage and consequence lower |
| West (east of 117W) | .85 / 1.37 / 1.41 | .22 / .20 / .15 | 50 (8) / 25 (7) / 14 (5) | **.21 [.12, .31]** | 359 (27) / 303 (24) / 209 (16) | coverage at or above parity; consequence lower |
| Southeast | 1.78 / .73 / 3.26 | .73 / 0 / 0 | 16 (5) / 6 (0) / 1 (0) | .73 [.54, .93] | 109 (39) / 65 (30) / 19 (13) | too little A data; weakest B effect |
| Pacific (west of 117W) | - | - | - | - | - | outside the D2b gate; out of scope |

Notes:
- B's regional upper bounds are below 1 everywhere, and below 0.70 for the Plains, Midwest, Northeast and West.
- Regime blocks with an FFW in the >= .40 band are few outside the West and Northeast (3-4).
- FFW issuance partly depends on QPE vs FFG.
- B has no FFG or UFVS coverage truth, so A is the only source for the coverage side of Tier A.

## Decisions (forecaster, 2026-11-04)
| Item | Decision |
|---|---|
| Consequence note | Forecaster readout only; **not** the public map (experimental decision support, easily misread as a probability change or a precise impact probability) |
| Note content | Qualitative, region-aware, rainfall probability unchanged; no hard-coded "one-fifth". Regional numbers live in supporting forecaster documentation (this table) |
| Tier A candidate | **Marginal ceiling (.14)** for D2b-regime cells, Plains / Midwest / Northeast |
| Tier A validation | Pre-registered non-inferiority check against the current Slight ceiling (.39), on **both** rainfall coverage and impact |
| Tier A season | **October 1 - April 30.** May is outside Tier A until evidence supports it |
| Tier B | West (east of 117W) all seasons, and Tier A regions May-Sep: consequence note only, D2b Slight ceiling unchanged |
| Southeast | No change |
| Adoption | No live change before a successful validation and the forecaster's approval. A failed or inconclusive Tier A check means **no category change**; it does not authorize a Slight-with-note alternative by default |

**Note wording (forecaster):**
> Lower-consequence regime: Low CAPE and low forecast rainfall rates are associated with lower flash-flood warning and
> impact yield than other cells at comparable rainfall probabilities. The rainfall probability is unchanged.

The note shows for D2b-regime cells in Tier A and Tier B regions only, not the Southeast.

## Next steps
1. **Tier A non-inferiority check: pre-registration to be drafted (section 90).** The open design question is the
   data. Sample A is the discovery sample. Sample B has no FFG / UFVS coverage truth and its regime is broader. The
   live period after 2026-10-04 belongs to section 84. The draft will set out these options and their trade-offs
   before anything is run.
2. **Consequence note in the forecaster readout:** wording and placement decided. Implementation awaits the
   forecaster's go, as a display-only change, with no first-guess number changed.
