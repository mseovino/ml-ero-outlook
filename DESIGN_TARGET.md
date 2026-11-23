# One training target instead of more layers (design note, 2026-11-11)

**Goal (forecaster):** a first guess for WPC that detects flash-flood events earlier and does better, without cases like
the 11/11 Day 3 (55-69% over northern California where WPC had nothing). Accept worse scores on official UFVS if that is
the price, but only against a target chosen on purpose.

Numbers below are from VALIDATION.md section 111 (descriptive; backtest Jul 2025 - Oct 2026, Days 1-3, the live chain).

## 1. Why the layers keep coming

The stack is trained and scored on official UFVS. That counts Stage IV > FFG, Stage IV > recurrence interval alone,
reports and USGS. The forecaster's target is FFG exceedance and impacts. Several live layers exist mainly to pull the
product back toward that target after training:

| Live layer | What it does | Exists to correct the target? |
|---|---|---|
| Base (v2 + v3 blend) | Rainfall-exceedance probability, 2002 onward | No (stays) |
| v2.0 HFA + urban stack | AI ensembles, HRRR, FFG ratios, urban | No, but trained on official |
| Low-rate maps (36b R-east, 36c cool-season West) | Lower low-rate regimes; West map fitted on v2w | **Yes** |
| D2b low-CAPE Slight ceiling | Forecaster doctrine | No (judgment, stays) |
| Model B HIGH gate, small-area rule | Severity / category judgment | No (stays) |
| Days 4-5 E2 + 0.14 cap | Separate path | Partly |

Tested and not adopted because they fought the training target: the section 47 West top-end cap, the section 69 v2w map,
and the section 110 Pacific ceiling. Each lost on a score the model had been trained to win.

## 2. The candidate targets

- **Official:** as now.
- **A:** UFVS without recurrence-only hits (FFG exceedance, reports, USGS). This is your 10/14 v2w rule, nationwide.
- **B:** impacts only (FFW or report).
- **C:** blend. An impact hit counts 1; an FFG-exceedance hit with no impact counts 0.5; recurrence-only counts 0.

Proxy (the live chain recalibrated to each target; ranking unchanged, so a real rebuild can do better):

| Product calibrated to | Plain BSS on official | on A | on impacts | Glaring cells (>= 40%, WPC none) | Impact events caught at Day 3 |
|---|---|---|---|---|---|
| live (official) | .166 | .141 | .092 | 684 | 52% |
| A | .153 | .148 | .109 | 519 | 44% |
| **C** | .155 | .139 | **.114** | 583 | 47% |
| B | .135 | .132 | .124 | 280 | 35% |
| WPC SLGT+ | | | | | 23% |

Reading:
- **Earlier detection is already there.** At Day 3 the first guess has 15%+ on 52% of impact events, WPC SLGT+ on 23%.
  Every target keeps a lead over WPC. B gives up the most.
- **C costs little on FFG exceedance (A: -0.002) and gains a lot on impacts (+0.022).** Official falls by 0.011, which is
  the deliberate price.
- **B gains most on impacts (+0.032)** but loses on everything else and detects a third fewer events at Day 3. It also
  leans entirely on reports and FFWs, which you said are not representative in the West.

## 3. What a target cannot do: the 11/11 case

Glaring disagreements are rare: 4% of 40%+ cells, three quarters of them Pacific. In the 11/11-type cells (Pacific, cool
season, Day 3, first guess 55-69%), the backtest has 74 cells on 17 days. They verified official .65, FFG exceedance .46
and impacts .36. Recalibrated to impacts (B), such a cell would still read about .51; to C about .62. On the other days of
this single cool season, similar cells verified impacts about half the time.

So no target choice turns that case into "nothing". With one cool season of data, the honest statement is: when the AI
ensembles agree on a strong AR, history so far says Slight-to-Moderate impact risk. The first guess gives the base rate;
the forecaster's knowledge (snow level, antecedent, basin response) is the adjustment. A map label for these cells can
show that context without changing a number.

## 4. Revised proposal (after two external reviews; pre-registered as VALIDATION.md section 112)

- **Two binary models, not a fractional label.** P(I) = impact (FFW or report); P(U) = impact or FFG exceedance (no
  recurrence-only hits). The combined value C_w = w P(I) + (1 - w) P(U) equals the expected fractional C label exactly.
  Both parts stay real, calibrated probabilities; w becomes a display weight (0.5 primary) that needs no retraining.
- **Semantics.** C_w is a graded excessive-rainfall hazard estimate built from impact probability and impact-or-FFG-
  exceedance probability. It is not a probability of FFG exceedance or of flash flooding. Categories drawn from it at
  5 / 15 / 40 / 70% are C-based guidance; the map notes must say so.
- **Fair baseline.** The same procedure trained on official UFVS, so the test isolates the target.
- **Maps ablation.** No maps vs maps refit month by month on each component's own truth.
- **Retrospective development screen.** These months were already seen in sections 106-111; this winter's live cases
  are the independent check.

The original single-label version is kept below for the record.

### Original proposal (superseded)

1. **Choose C** as the one training target for the Days 1-3 stack. Fractional labels: impact = 1, FFG exceedance only =
   0.5, recurrence only = 0. It is the closest single number to "FFG exceedance and impacts, WPC style" without trusting
   western reports alone.
2. **Rebuild the stack on C** under the DOCTRINE "ship what was scored" rule (one nested fit).
3. **Test whether the low-rate maps are still needed** on top; drop them if not.
4. **Keep the judgment layers** (D2b, Model B, small-area rule).
5. **Pre-register** before any fit:
   - primary: plain BSS on C;
   - reported: A, impacts, official, glaring count, Day 3 detection;
   - rule: better on C and on impacts, A not worse by more than 0.002; official allowed to fall.
6. Base (Model A) unchanged for now. Section 108 tests its label scale separately.

Open choices for the forecaster:
- the 0.5 weight;
- whether C applies nationwide or only where reports are sparse.

## 5. The product definition from WPC training (forecaster, 2026-11-23; paraphrased)

- **Technical definition.** The probability of rainfall exceeding FFG within 25 miles (40 km) of a point, with
  categories at 5 / 15 / 40 / 70%. "Excessive rainfall" traces to a late-1970s NWS memo: rainfall above RFC FFG.
- **In practice.** The ERO is the national flash-flood outlook. Its aim is to help users plan for the daily
  likelihood of flash flooding and its scale and intensity, that is, impacts. FFG is one tool, not the target.
- **FFG is asymmetric.** Low FFG is a good reason to consider an upgrade. High FFG deserves less weight, because
  convective heavy rain often overwhelms it.
- **Truth varies by region.** The same rain has different impacts in different climates (2 in / 3 h in Salt Lake
  City vs Miami). Reporting practice also varies: the same flooded intersection can be logged as "Flood" by one office
  and "Flash Flood" by another.

What this means for us:
- It supports dropping recurrence-only hits (Stage IV > ARI alone). They are neither FFG exceedance nor impacts.
- It supports a target that leads with impacts and carries FFG exceedance as the second component (sections 112-113).
- It warns against a "strict" impact truth based on the LSR type (FLOOD vs FLASH FLOOD), because that label depends on
  the office. FFWs vary by office too. Any impact truth needs a regional-culture caveat.
- The FFG asymmetry matches two of our case types:
  - Florida, November 2026: high FFG overwhelmed by training convection; we lagged.
  - Pacific low-CAPE ARs: a 6-h peak of 0.3-0.4 of FFG, yet we run 55%+.
  A model that weights FFG the same way in convective and stratiform regimes gets both wrong.
- Scale and intensity (Moderate / High) are part of the product, not only occurrence. This is consistent with keeping
  the severity judgment (Model B / forecaster) separate from the probability.
