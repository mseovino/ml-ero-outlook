# What the impact-scale first guess is for (2026-12-13)

This page states what the first guess is meant to say and how "best" is judged. It was written after seven upper-end
fixes in a row failed (VALIDATION 157-163). It supersedes the implicit definition used until then, which was cell
CSI against PP-IS at every category. The forecaster's view is paraphrased here; the examples are illustrations, not
an exhaustive list.

## 1. Two tiers that ask different questions

| Tier | Question | What it is |
|---|---|---|
| MRGL / SLGT | What is the chance of flooding here? | A plain probability (5%, 15%). Most MRGL / SLGT areas produce no impacts, and that is correct. No impact test. |
| MDT / HIGH | Given flooding is likely, will it be impactful, and to an extent widespread impactful? | A judgment about severity and extent, made on top of the coverage. Not a coverage probability turned up past .40. |

The old chain made MDT and HIGH by stretching the same probability that makes MRGL and SLGT (remap, office and urban
multipliers on moderate coverage). Section 162 found that most wrong MDT / HIGH areas are small spikes made that way.

## 2. Numbers mean what they say

- A value has to verify like the value. Only 20 of 150 impact-scale HIGH areas (13%) verified as PP HIGH in
  2025-07 .. 2026-09, for a category that claims at least 70%.
- The upper end was built to match how often PP-IS has MDT / HIGH. A forecast that only weakly separates big events
  from ordinary ones must not match the truth's frequency at the high end; if it does, it has to put high values where
  they will often be wrong.
- With the current inputs, an honest Day 2 value for most heavy-rain setups is in the 25-40% range. A high value
  should appear only where the evidence supports it.
- Being hotter than WPC is fine. PP-IS is a little hot but legitimate, and WPC is conservative, especially at longer
  leads. The defect is being wrong, not being above WPC.
- The ability to issue HIGH stays. The 12/01/26 Southern California case shows the model can find real high-end
  events. Capping or removing HIGH is not a fix.

## 3. Flavors of event (examples, not a complete list)

- Convective: scattered storms that may train. Low probability because of where; escalates through training and high
  rates over urban or flashy terrain; small intense areas. Global 0.5-degree inputs see this poorly, so CAM evidence
  (HRRR, REFS) is needed to support a small high-end area.
- Stratiform / synoptic: widespread steadier rain that may exceed 6-h FFG somewhere. Low probability because of
  whether; escalates through duration, coverage, wet soils and terrain. Global ensembles see this well (the 12/01/26
  case was of this kind).
- Small one- or two-cell MDT / HIGH areas can be right (an urban area under a confident CAM signal, for example).
  Size alone must never disqualify an area; the evidence must support it.

## 4. How best is judged

- MRGL / SLGT: cell CSI and reliability against PP-IS, as before.
- MDT / HIGH, as decisions per area (8-connected, scored within 2 cells as in 162):
  - share of drawn areas that verify (PP >= MDT, PP HIGH for HIGH) and share that are wrong (PP <= SLGT);
  - false MDT / HIGH weigh more than misses (the SOP's strong-confidence bar);
  - verified areas kept, including small ones;
  - reliability of the issued values;
  - cool and warm season separately, and by flavor where it can be told apart.
- Cell CSI at MDT / HIGH is reported but is not the deciding measure.
- HIGH is too rare to judge on one season (14 PP HIGH days in 2025-07 .. 2026-09). Use the long history where
  possible.

## 5. Inputs

The inputs set how high an honest value can go. GEFS and AIFS at 0.5 degrees can find large stratiform high-end
events days ahead. Convective high-end placement needs CAM input; the RRFS / REFS hindcast is the planned source
(UPPER_END_REBUILD.md section 7). Until then the convective upper end should stay honest (low) unless the global
signal is strong.

## 6. A possible separate layer (not built)

Early warning and a near-issuable first guess conflict on one map. A separate "high-end potential" signal ("this setup
resembles past MDT / HIGH events") could fire at Days 2-3 without drawing a HIGH, next to the honest probability map.
It would follow Model A / B separation: no WPC input.
