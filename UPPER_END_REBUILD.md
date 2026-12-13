# Rebuilding the upper end (MDT / HIGH) of the impact-scale first guess (design, 2026-12-13)

**Status 2026-12-13 evening: phases 0-1 done, phases 2-3 FAILED (VALIDATION 161).** The ingredient-based severity
model widened MDT / HIGH instead of sharpening it and lost to the live chain at MDT+ and HIGH. The live chain stays.
Kept from this work: the clean-truth lower chain (159) and the evidence on Days 2-3 HIGH (157c, 158, 160). See the
VALIDATION 161 result for what is open.

Status: **design, no code, no live change.** Every step that produces a number is pre-registered in VALIDATION.md
first. Deadline: in place before 2027-06-01 (the date the warm-season impact nudger activates and the impact-truth refit
is due anyway).

## 1. Why

- 2026-12-13: the impact-scale first guess put a Day 2 HIGH over north-central Florida in the cool season (one cell
  .72), on coverage .69 times a strong office factor. Nothing in the chain knew how hard it would rain. The forecaster
  judged MDT defensible and HIGH not.
- Three fixes inside the current design failed their pre-registered rules: intensity terms in the calibration (157),
  a season-split calibration (157b), and a Model B severity gate on HIGH (157c). 157b showed why: the calibration
  predicts P(any impact), and in the cool season that probability really is high at high coverage. PP HIGH means
  high-end impacts. Calibrating harder can't turn one into the other.
- The layer audit (158) measured what each layer earns against PP-IS v5.3 (Days 1-3, 2025-07-02 .. 2026-09-30):
  - The calibration alone (no office factor) does **not** beat the raw coverage grid.
  - Nearly all the gain comes from the office factor (MRGL+ / SLGT+ / MDT+) and mdt_remap (Days 2-3 MDT+). These same
    two layers add most of the false MDT+ and false HIGH.
  - D, K, Q and V are neutral (V changes nothing at all); G' is slightly harmful. Only 4 of 9 layers earn, so the
    pre-registered outcome is to rebuild the upper end.
  - At HIGH, the raw coverage grid scores better than the live chain at Days 2-3.

**Conclusion:** the upper end today is a reporting-density adjustment plus an MDT stretch, not a model of consequence.
The lower end (coverage, MRGL / SLGT) is where the model's value is, and this rebuild does not touch it.

## 2. What stays and what goes

| Piece | Decision | Why (158 unless noted) |
|---|---|---|
| Coverage first guess (Model A, v2.0 HFA + urban) | **Unchanged** | The core of the product. Never uses WPC outlooks. |
| Candidate C calibration + office factor, for MRGL / SLGT | **Keep, refit on clean truth** (159: passes) | The office factor earns at MRGL+ / SLGT+, and also on independent FFW damage tags (159), so it is not just report density. |
| S (SLGT small-area), M line | **Keep** | Earn, small. |
| D (MDT small-area) | **Keep as a cleanup on the new MDT** | CSI-neutral, but removes ~2,000 false MDT+ cells. |
| mdt_remap, K2, QPF floor, V | **Retire** | Remap only stretches MDT coverage; the new model sets MDT directly. K, Q, V do almost nothing. |
| Guard G' | **Retire** | Slightly harmful overall (helps cool, hurts warm). |
| Office factor as an MDT / HIGH driver | **Not a free boost** | It produced the 12/14 FL HIGH by amplifying coverage. It has real skill on damage tags (159), so it may enter the severity model as a tested feature (phase 2), never as a multiplier on coverage. |
| Model B severity (s71 / s115i) | **Superseded for MDT / HIGH** | Never reached tau at any of 603 impact-scale HIGH cells (157c). |

## 3. The new upper end

### 3.1 Two questions, two models

MDT and HIGH answer two separate questions:

1. **How likely is flooding here?** This already exists: Model A coverage p.
2. **If it floods, how bad?** This is new: the conditional severity s = P(high-end impact | an impact occurs nearby).

The category comes from both, not from p alone: MDT needs p and s together past a modest bar, and HIGH needs both high.
That is how a forecaster reasons ("likely, but not a high-end setup" means MDT, not HIGH), and it is what the
SOP says MDT / HIGH are for.

### 3.2 The severity model (the heavy lifting, on the long record)

- **Training record:** the 15 months of PP-IS hold about 320 HIGH cells per lead (13 in the cool season), far too few
  to train a model. The long record is the only way to learn "how bad":
  - Target: Storm Events significant flash floods (injury / death / >= $1M), 2007-2025
    (data/processed/stormevents_ff_cells.npz), plus FFW CONSIDERABLE / CATASTROPHIC tags (ffw_truth.npz "sig",
    2021-09 on).
  - Fitted conditionally: only on days and cells where an impact occurred nearby. It learns severity given impact,
    not impact frequency, which is what Model B mixed together.
- **Inputs:** forecast-time only and reproducible live:
  - GEFS intensity vs FFG (sev5_inputs: 6-h and 24-h maxima and percentiles, ratios to FFG). These exist now for
    2002-2019 (reforecast) and 2021 onward (operational), with a 2020 gap.
  - Instability (CAPE), PWAT, low-level jet, storm motion and Corfidi vectors. Today's ingr_inputs only start in
    2025-07, so phase 1 first checks whether the GEFSv12 reforecast carries these fields and builds them back to 2002.
    If it can't, the severity model starts with intensity, exposure, antecedent dryness and season only, and the
    ingredients enter at the 2025-26 second stage below.
  - Antecedent dryness (d30).
  - Exposure: urban fraction and population (census_cenpop from section 88).
  - Region and season.

  The AI-model intensity (AIFS / AIGEFS peak 6-h / FFG) exists only from 2025, so it enters as a second-stage
  adjustment fitted on 2025-26, never as a core input.
- **No office factor, no WPC inputs** (Model A/B separation holds).
- **Model form:** gradient boosting or a regularized logistic regression, chosen by the pre-declared comparison
  (5.2). Calibrated out of sample, leave-one-year-out.

### 3.2a What 137-142 already showed (found 2026-12-13 while starting phase 1)

These sections tried long-record GEFS signals for HIGH on the historical truth v5-hist (138: FFW 2007-2019 plus Storm
Events severity, checked against v5-ext; HIGH days 2008-2019: 175):

- **137b / 138:** a rainfall-extremeness signal (excess, extent, member excess) separates HIGH from MDT on days that
  already have a big event (test AUC about .78).
- **140:** on its own, the same signal fires on a third of all days, so it failed.
- **140b / 141:** gated on our own first-guess MDT, it fires about 25 times a year, but catches too few HIGH days.
  Half the misses never had a first-guess MDT; the rest are warm-season MCS days.
- **142:** a LightGBM HIGH model on 13 years of GEFS rainfall failed at Days 2-3. Its top features after the
  neighbourhood mean were longitude and season: it learned where and when HIGH is common, not which days are HIGH.
  Our own first guess (AI ensembles) carried most of the 141 signal.

So the long record with **rainfall-only** GEFS inputs has been tried and does not identify HIGH. The new question is
narrower and different, and phase 1 tests it directly:

1. Do the **ingredients** (instability, moisture, moisture flux, storm motion vs Corfidi vectors, i.e. training and
   backbuilding potential), which 142 never had, add skill over the 142 rainfall-only feature set? The misses that sank
   140b-142 are warm-season MCS days, exactly where ingredients should matter.
2. Do they add skill over a **where / when baseline** (region x season x day-of-year only)? 142's failure mode must be
   ruled out explicitly. Longitude and season are excluded as free features; region | season enters only as the
   baseline being beaten.
3. Is the target **conditional**: given an impact nearby, is it high-end? That is a different target from 142's
   unconditional "PP HIGH within 1 cell".

Use as inputs to the category map: the coverage first guess p, which carries the 141 signal, and the conditional
severity s. If 1-3 fail, the line ends (section 6): MDT from coverage, no impact-scale HIGH.

### 3.3 The category map (fitted on the scoring truth, few parameters)

- MDT where p >= a1 and s >= b1, or p >= a2 (high coverage alone).
- HIGH where p >= a3 and s >= b3.
- D small-area cleanup on MDT.
- MRGL / SLGT unchanged from the kept lower chain.
- The 4-6 thresholds are fitted on PP-IS v5.3 (clean truth), leave-one-month-out. Few parameters on few events is
  what the small sample can support; the model in 3.2 is fitted on 18 years.
- Days 4-5 keep their current path (no AIFS, no intensity detail) until the Days 1-3 version passes.

### 3.4 Relation to section 88 (closed, negative)

Section 88 asked whether *observed* Stage IV / FFG overshoot explains impact severity, and Stage A was negative. Two
observations were recorded but not used as findings: the association was confined to the consequential end
(injury / death / >= $1M), and it was regional. This design asks a different question: does a forecast-time severity
model improve MDT / HIGH placement against PP-IS? It does so with its own pre-registration. Its independent test is the
**2026 Storm Events records** once NCEI publishes them; nothing in the training record extends into 2026. If the
severity model can't separate high-end from ordinary impacts out of sample (5.2 gate 1), this line ends the same way 88
did. In that case the fallback is section 6.

## 4. Order of work

| Phase | Work | Output |
|---|---|---|
| 0 (done 12/13, VALIDATION 159: pass) | **Truth fix (already a must-do):** rebuild the s114 impact truth with IEM flash LSRs in place of the gauge copy (s124_pp.v53_inputs). Refit Candidate C on it for MRGL / SLGT. | Clean truth; refitted lower chain |
| 1 (done 12/13, VALIDATION 160: MDT+ Days 1-3 and HIGH Day 1 pass; HIGH Days 2-3 fail -> none issued at Days 2-3) | Check reforecast availability of the ingredient fields and build them if available; then the severity model on the long record (3.2) with a pre-registered skill gate | s fields 2002-2026 (minus 2020) |
| 2 | Category map (3.3) on PP-IS; pre-registered candidates and selection | Candidate upper end |
| 3 | Pre-registered head-to-head vs the live chain (5.2) plus the case set | Pass / fail |
| 4 | If pass: deploy on judgment (no shadow), update the docs, re-upload static. Refit the s155 warm-season nudger on clean truth for MRGL / SLGT only. | Live before 2027-06-01 |

Target: phases 0-1 in January, 2-3 in February-March, leaving April-May as slack before June.

## 5. How it will be judged

### 5.1 Truths

- Primary: PP-IS v5.3 (clean truth), Days 1-3, LOMO.
- Independent: FFW significant tags and Storm Events significant impacts. These don't come from report density, so
  they guard against "skill" that is just reporting climatology.
- 2026 Storm Events when published: the out-of-sample check on the severity model itself.
- WPC appears only as context, with the same-data caveat. No claims that we beat WPC.

### 5.2 Gates (to be written into the pre-registration before any number)

1. **Severity model:** out of sample (develop 2008-2017, select on 2018-2019, test once on 2021-09 .. 2026-09 as 142),
   the ingredient model's conditional skill at separating high-end from ordinary impacts must beat **both** the
   where / when baseline and the 142 rainfall-only feature set (AUC / BSS difference with a day-block bootstrap CI
   excluding 0, two seeds), and must not lose in either season. Failing this ends the line.
2. **Upper end vs the live chain:** on PP-IS, Days 1-3:
   - MDT+ CSI not worse;
   - false MDT+ and false HIGH clearly lower;
   - HIGH CSI not worse;
   - cool-season false HIGH not above the live chain;
   - MRGL+ / SLGT+ unchanged (construction check).

   Day-block bootstrap, two seeds, as 157 / 158.
3. **Case set** (reported, not tuned to): 12/14 FL Day 2 (expected MDT, not HIGH), 11/19 Brevard FL (a mesoscale HIGH
   this model may still miss without CAM input), 11/11 northern CA Day 3, and the warm-season HIGH hits the live chain
   gets right (the rebuild must not lose them).

### 5.3 Comparison discipline

All candidates (model forms, threshold sets) are run under one pre-declared selection rule with seed checks, not
stopped at the first pass.

### 5.4 The office-factor question

Done (159): the office factor raises AUC against FFW significant tags by .013-.016 at every lead. It is not only
reporting climatology; office warning habits are not excluded.

## 6. If it fails

The fallback is to keep the lower chain and make the upper end simple and honest:
- MDT from coverage plus D cleanup, without remap;
- no impact-scale HIGH at all, with the coverage first guess's HIGH (Model B gate) shown for reference.

This is a design choice made in advance, not a "remove HIGH when X" patch.

## 7. Later inputs

- RRFS / REFS hindcast, if it arrives: a CAM-based severity input for mesoscale high-end events. This is the gap at
  Brevard. It goes into 3.2 as its own pre-registered test.
- Keep capturing live REFS meanwhile.
