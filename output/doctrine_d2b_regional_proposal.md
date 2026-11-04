# Doctrine proposal (draft, not adopted): regional treatment of D2b low-instability cells (2026-11-04)

Status: **draft for the forecaster; no live change.** Evidence: VALIDATION.md section 89 (Step 1 audit, sample A =
live history 2025-07..2026-10, discovery; Step 2 held-out, sample B = 2007-2019 reforecast, cool season, FFW, PASS).
Section 84 stays frozen and independent. This proposal is separate from that evidence and needs its own decision and,
for any category change, its own pre-registered check.

## Principles
1. **Likelihood and consequence stay separate.** The probability answers "will rain exceed the threshold near here?".
   The consequence note answers "if it does, how likely is it to matter?". A low consequence is never expressed by
   quietly lowering the probability.
2. **Regional, not universal.** The evidence differs by region, and in one region the two truths point different ways.
3. **Forecaster discretion is preserved.** The first guess offers guidance; the category stays the forecaster's call.

## Evidence by region (D2b-regime cells vs other cells at matched probability)
Ratios of observed-to-expected, regime / other. A = live history (coverage FFG; impact = FFW or reports), per
probability band .15-.25 / .25-.40 / >= .40. B = reforecast cool season, FFW only, standardized.

| Region | A coverage (FFG) | A impact | B warnings (cool) | Regime blocks in A, per band (with impact) | Reading |
|---|---|---|---|---|---|
| Plains | .76 / .28 / .26 | .23 / .15 / .07 | .29 | 20 (2) / 12 (1) / 3 (1) | likelihood **and** consequence lower; small |
| Midwest | .60 / .44 / - | .28 / .24 / - | .41 | 31 (7) / 12 (3) / 2 (0) | likelihood and consequence lower; small |
| Northeast | .62 / .44 / .74 | .14 / .10 / .16 | .36 | 43 (5) / 15 (2) / 5 (1) | likelihood and consequence lower |
| West (east of 117W) | .85 / 1.37 / 1.41 | .22 / .20 / .15 | .21 | 50 (8) / 25 (7) / 14 (5) | **coverage at or above parity; consequence much lower** |
| Southeast | 1.78 / .73 / 3.26 | .73 / 0 / 0 | .73 | 16 (5) / 6 (0) / 1 (0) | too little regime data; weakest B effect |
| Pacific (west of 117W) | - | - | - | - | outside the D2b gate; out of scope |

By season (A, all regions): warm - coverage ~parity (.86 / 1.13 / 1.14), impact .26 / .19 / .06; cool - coverage lower
(.65 / .33 / .47), impact .36 / .23 / .39. B is cool season only.

Caveats:
- A's regional rows are small: 5-50 regime blocks per band, 0-8 with an impact, so regional point estimates are noisy.
  A is also section 83's discovery sample.
- B's pooled 0.13 is West-dominated (83% of its regime rows). Use the regional B values, not the pooled one.
- FFW issuance partly depends on QPE vs FFG.

## Proposed doctrine, by tier
**Tier A - Plains, Midwest, Northeast (cool season Oct-Apr): candidate for a category change, needs a test first.**
- Both truths are lower: rainfall coverage at about .3-.7 of other cells, impact or warning yield at about .1-.4.
- Candidate rule: D2b-regime cells capped at **Marginal** (.14) in these regions in the cool season, instead of the
  current Slight ceiling (.39). This partly reverts to the pre-section-71 cap, for these regions only.
- Not adopted on this evidence. It requires a pre-registered, section-71-style non-inferiority check of the regional
  rule against current D2b, on both truths (FFG coverage and impact), at the live scale, before any live use.
- The 11/02 Dakotas case is the motivating example; it is not evidence in that check.

**Tier B - West east of 117W (all seasons) and warm-season Tier A regions: consequence note only.**
- Rainfall coverage is at or above parity (West, and warm-season pooled), so lowering the probability is not
  supported. The current D2b Slight ceiling stays.
- Add a **consequence note** to D2b-regime cells on the map and readout, for example "low-CAPE / low-rate regime:
  historically ~1/5 of the usual flash-flood impact yield at this probability".
- Display only. It informs the forecaster's category choice and changes no number.

**Tier C - Southeast: no change.** Too little regime data, and the weakest held-out effect.

**Everywhere:** the first guess stays guidance. The note informs the forecaster; it never forces a category.

## What adopting each piece would take
| Piece | Live effect | Requirement before live |
|---|---|---|
| Consequence note (Tier B, could also cover Tier A) | display only | forecaster's OK; wording reviewed; no number changes |
| Regional Marginal ceiling (Tier A, cool season) | changes first-guess categories | pre-registered non-inferiority check on both truths, then forecaster's OK; deploy per the usual manifest / static procedure |
| Southeast | none | - |

## Open questions for the forecaster
- Does the consequence note belong on the public map, or only in the forecaster readout?
- Should Tier A's candidate ceiling be Marginal, or "Slight with the note"? The evidence shows a consequence
  difference; the category is a doctrine judgment.
- Season boundary for Tier A: Oct-Apr (as in sample A) or Oct-May (WPC's cool season in other sections)?
