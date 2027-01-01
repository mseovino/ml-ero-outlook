# Handoff: state of the ML ERO project (first written 2026-10-07; current state updated 2026-12-27)

For a new Claude Code session: read "Direction" and "Current state" below first, then DOCTRINE.md (decisions and
their status), VALIDATION.md (pre-registered tests and outcomes), AUDIT_CASES.md (live cases) and README.md. Dated
session logs and the October roadmap were moved verbatim to HANDOFF_HISTORY.md on 2026-11-02; where anything there
disagrees with this file, this file wins.

## Direction (forecaster, 2026-11-02)
Stabilize the deployed system, accumulate independent verification, and investigate the gap between flood
likelihood and flood consequence. **Not a broad model-tuning phase.** No deployment change follows from the 11/02
record (it shows correct execution and publication, not better forecasts that day).
**Update 2026-12-13 (forecaster):** after VALIDATION 157 / 157b / 157c failed and the 158 layer audit (4 of 9 layers earn), the impact-scale upper end (MDT / HIGH) will be rebuilt before 2027-06-01 per UPPER_END_REBUILD.md. The coverage first guess (MRGL / SLGT) is the core and is not touched. No more rule / calibration tweaks to the current upper end; the live map is unchanged until the rebuild passes.
**Superseded in part (2026-12-14 to 12-24, forecaster's decisions):** the rebuild phases 2-3 failed (161), and 175, 176, 178, 187 / 189, 191a, 237, 251d and 251g went live since. The table under "Current state" is the live configuration.
| Priority | Work | Decision it informs |
|---|---|---|
| 1 | Each nightly: manifest passes, workflow completes, run health reported; degraded inputs reported as DEGRADED, never treated as equivalent | Is the deployed pipeline healthy? |
| 2 | Final-truth review of the active cases (Dakotas / MN 11/02, Palm Bay both 12Z-12Z periods, KC / SE KS / NE OK), three questions kept apart: (1) exceedance probability right? (2) footprint right? (3) did magnitude / duration produce impacts consistent with the risk? An impact hit does not validate the likelihood, and a UFVS exceedance does not validate the consequence category | Where the model is actually strong / weak |
| 3 | Consequence axis, Stage A (VALIDATION.md section 88): does observed overshoot R_d = Stage IV / FFG over d = 1, 3, 6 h show a dose-response with impacts (reports and damage primary; FFWs secondary, QPE / FFG-dependent)? Storm systems are the sampling unit. Order: archive feasibility -> exposure definition -> Stage A -> Stage B (forecast conditional overshoot) only if Stage A supports it. **A negative Stage A ends the line** | Can overshoot explain impact severity? |
| 4 | Section 81 continues prospectively; rules, sample and endpoint frozen (>= 60 final-UFVS days or 2027-03-01, whichever is later); no early promotion or extension; not altered by T1+Q or by the consequence work | Should FFG-based categories ever be promoted? |
| 5 | Collect cases only: CAPE-conditional calibration of low-rate cells (independent Plains / upper-Midwest cases, replicate on post-10/04 data before pre-registering; section 84), ensemble threshold-exceedance inputs, Moderate-footprint analysis (peripheral area vs real risk WPC does not outline) | Future improvements, none live now |

**Update 2026-12-27, afternoon (305, 306; nothing live changed):** 305: boxes the low-instability rule holds at Slight can come back as Moderate
through the impact calibration (12 of 54 on the Day 2 map for 12/28); right 2 of 45 times. Repair ready, waits for the forecaster. 306: East cool-season
storms that verify as Moderate can be told apart by moisture transport, size and wet ground, not only rain (AUC .83 against .69, 19 winters). As an on/off
rule on the map it fails (306b). Offered: Moderate drawn only at a storm chance of 60% and up in the East, October-May, Days 1-2, below that a hatched
Slight. Waits for a yes; needs live code and tests on copies.
307: what makes a PP Moderate in the East is how widespread the flooding is (40 of 42), not how serious. A forecast of that coverage tells Moderate from
Slight storms better than 306 (AUC .726 against .692 since 2021; rain .634) and gives 12/24 73-79% and 12/28 21%. As an on/off rule (307) and for placing
Moderates (308) it fails on our own maps, which hold one large storm that verified. The offer is now: solid Moderate at 40% and up, else a hatched Slight.
309: over all PP Moderates in the East in the cool season the 40% line catches about 35% (the 52-59% of 307 left out those with little forecast rain). Known
daily rain would catch about 80%, so most misses are rain forecast misses. The forecaster wants the number of Moderates between WPC (5.9 a winter and day)
and PP (11.8): 8.8, where 59% are right and 36% caught. Our own maps already draw near that share (12 against 19), on the wrong days.
310: the HRRR finds more of them on Day 1 than the GEFS (boxes right 40% against 30%), but our Day 1 map already uses it. Exploratory lead: map and HRRR score
together, at the wished number, caught 51% with 74% right on 2021-25 copies, nothing on our own maps. Score once on storms from 12/20 on with final PP.
The 40% rule is no longer advised on top of 301b. Do not quote "80% with known rain" for a fixed number of Moderates: there it is 48%.
311: **live from the 12/28 04:50Z run**: no High in the Northeast, October-May, Days 1-3 (forecaster's decision). 311b: **live from the same run**: boxes the
low-instability rule held at Slight stay Slight, Days 1-3, all year, not in the West Coast areas (forecaster's yes; thin evidence, a repair). `HOLD` in the same file.
312: storm regimes instead of areas for the East cool-season Moderates: the regime is real (at the same rain, unstable air floods 2 to 4 times as often), but separate models or
lines by regime or by area gain nothing, the one model already uses it. 313, Days 4-5: halfway between WPC and PP is far too many there (47% right, 37% in the cool season); the AIFS
ensemble helps only in summer 2026. Nothing to turn on this winter. June 2027 lead: three times as many Moderates on Days 4-5 (73% right), needs a yes.
Scores page (2026-12-27, forecaster's yes): new charts, `scripts/score_record.py` -> `scripts/map_assets/score_record.json`, page code between `// the charts` and `// views` in `map_page.html`. Update by hand:
`V2A_TAG=2run python -m scripts.score_record` (20 s, laptop), commit the json; it goes live with the next run. Regions are the seven ERO verification boxes, not the case archive's nine areas.
314 (reading): on the West Coast, October-May, the UFVS target is mostly rain above a 5-year amount, two thirds of it inside Marginals without a report or gauge, so a UFVS-trained model reads
ordinary atmospheric rivers as Moderates. First place to look in the planned weighted target test.
315 (reading): at the same rain, offices differ by a factor of about two in each kind of warning and report, and the jumps sit at office borders. The label (flash flood or flood) is the least stable part; adding
the kinds up evens part of it out (any of the four: 1.66). In a target or a PP rule, do not weight by label.
317 (reading, waiting for the forecaster): PP already goes by severity; the label rule for California would remove 13 of 52 Moderate days, ignoring the label everywhere would add 3. PP is unchanged.
316 FAILED: a weighted flood target (by kind, by severity, evened out by office) fixes the level on the West Coast before the PP step, but the finished outlook is no better: the PP step already does it. Do not retrain the base model for this.
318 (reading): counted on reported or measured flooding only, the California categories of the first guess flood as often as they promise (13 / 36 / 64%). The first chart of the Scores page shows both counts (`seen` in score_record.json).
319 (reading, waiting for the forecaster): on Days 4-5 in California the impact step shrinks the Slights to a third of PP's. Recommended: the parked raise (x1.5 inside .05-.39) in northern and central California only.
320b: **live from the 12/28 04:50Z run** (forecaster's yes): Moderates in the Bay Area + rest of N California on Days 2-3 limited to the 18 best boxes by place. Look at 12/29 and 12/30 with final PP.

**Update 2026-12-27 (303, 304; nothing live changed):** Google WeatherNext 2 (members) and WeatherNext 3 (hourly, 150 sample nights) were tested on past days for the Moderates, Marginals and Slights: all failed. WeatherNext 2 places heavy rain better than the GEFS and AIGEFS but only level with the AIFS-ENS, which our map already has. With the rain known, October-May has much room left, June-September little. Do not compare arms by area threat at different numbers of boxes. Data kept in `data/processed/wn2`, `wn3`.

**Update 2026-12-23 (site redesign and REFS viewer; display only, no forecast change):**
- **Site:** `scripts/map_page.html` rewritten as one page with four views (Map, Side by side, Scores, About). The site root redirects to `map/`; the old image viewer is `classic.html`. Basemap is our own (`scripts/map_assets/base.json`, `counties.json`; built by `python -m scripts.map_assets_build base`). Scores come from `map/scores.json`, written by `scripts/viewer.py`.
- **REFS viewer:** `scripts/refs_layers.py` + `.github/workflows/refs.yml` (its own job and concurrency group). Files on the site: `map/refs_<valid>_<cycle>.json` (highest window of the day), `map/refsw_<valid>_<cycle>_<hours>.json` (every single window, for the time slider; loaded on demand, kept 2 days) and `map/refs.json` (index), added by a commit on top of gh-pages; every nightly / viewer publish carries them over. Source: AWS `noaa-rrfs-ops-pds`, products ffri, prob, mean (layer `mean`, the plain mean) and lpmm (layer `qpf`, the probability-matched mean; until 2026-12-26 the page wrongly called it "mean rain"). Run it by hand: `git push origin master:refs/heads/refs-now/x`.
- **Snow overlay (12-30, forecaster request; display only):** `snow()` in `scripts/refs_layers.py`: share of the precipitation that falls as snow = REFS members with snow / members with any type, hour by hour, weighted by the hourly mean amount. In the files as `snow` (whole day) and `snow` in `refsw_...` (each window). Page: "Where REFS has snow" (key S) over any layer on Days 1-2, stripes from half and denser from 90%. It changes no value: the flash flood guidance chances still count snow as rain. Known limit: REFS terrain is smooth, so narrow valleys (Yosemite Valley) can show snow when the floor gets rain. Fields missing = no overlay, the other layers still publish (tests/test_refs_snow.py).
- **Rain colors (12-23; REFS mean, GEFS, AIGEFS, AIFS, HRRR):** steps up to 10 inches; the legend shows those above 3 only when the map reaches them. The steps are in three places that must match: `QPF` in `scripts/refs_layers.py`, `QPF_LEVELS` in `scripts/map_export.py`, `RQ` / `PAL.rqpf` in `scripts/map_page.html`. After a change of steps or file format: page first (`run/viewer`), then push to `refs-now/redo`, which builds every REFS file on the site again.
- **Timing:** REFS posts hour by hour, so each valid day is published as soon as its last hour is up (`refs_layers watch`; one start per cycle, the job then waits). Typical posting, 12/02-12/23: 00Z run Day 1 02:55Z, Day 2 03:35Z; 06Z 08:19 / 09:00Z; 12Z 14:42 / 15:20Z; 18Z 20:06 (rest of the day) / 20:41Z. Exact starts: ONE cron-job.org entry for refs.yml, body `{"ref":"master"}` (no `mode`; refs.yml has no inputs), crontab `2 2,8,14,20 * * *` UTC (the forecaster's account), added 12-23 and its test start reached GitHub at 17:37Z; GitHub's own schedule is the fallback. All cron-job.org entries call GitHub's default API version 2022-11-28, which GitHub switches off on 2028-03-10: before then add the header `X-GitHub-Api-Version` with a current version to each entry.
- **Small WPC areas on the site (1-1):** WPC areas that hold no center of a half-degree box vanished (the High of 12/31/2026). `ero.wpc.issued_all` marks the nearest land box for them; display and saved issuances only, the scoring archive is unchanged.
- **Site rebuild time (12-23):** a rebuild took 15-23 min. Two causes fixed: `map_export.main` drew every archived run in full and then used the frozen copy anyway (since 11-29), and `pp_live` asked IEM for the storm reports of every day since 10/15/26, one by one, because 10/15 never got a final UFVS posting (now only the days being built). Same output, checked on saved runs and days. When IEM does not accept connections the step now gives up after about 3 minutes (20 s connect limit); a server that accepts but never answers can still hold it for much longer. Any change to map_export.py still redraws every run once. A day still without a final posting after 30 days is now left as built (10/15 was rebuilt each time, and lost cells when its Stage IV file was missing). New page live 12-23 18:25Z; the REFS files survived that rebuild.
- **REFS archive capture fixed:** NOMADS stopped answering the cloud runner for REFS after the 11/12 00Z cycle (release `refs`), and the nightly step reported it only in its log. `scripts/href_capture.py` now falls back to the AWS copy (`refs_backfill.backfill`, same keys; 11/30 00Z identical, 2332 arrays) for cycles less than a day old. The laptop archive is refilled through 12/23; the cloud release `refs` keeps its gap (11/12-12/23). The live REFS step never used this archive. Check `href.log` of the 12/24 nightly for "AWS ok".

**Update 2026-12-23 (REFS step LIVE from the 12-24 00Z run, VALIDATION 237; approved by the forecaster):**
- Marginals and Slights on Days 1-3, all six runs, `scripts/live_refs.py` as the last step of `live_impact_overlay.write`. Moderates untouched (the forecaster expects REFS / RRFS should adjust them eventually, with more data: re-score arm Z1 at the end of March 2027; moved up on 12/24, see VALIDATION 264). Southeast factors stay off.
- **To do:** check the first runs (meta_impactov.json `refs_step`, log line "REFS step"); score `prob` against `pre_refs` ONCE at the end of January 2027, off if worse on both PP and warnings; the 12/22-12/24 storm around 12/27 is a look, not the decision.
- **Rollback:** create `models/REFS_LAST_OFF`, `python -m scripts.run_health write "..."`, pack and upload the static bundle. Code before it: commit bd449bf.

**Update 2026-12-23 (day; RRFS / REFS and the final steps, VALIDATION 212-224; nothing live changed at that point):**
- **Every candidate now gets the same scorecard (225, scripts/s225_scorecard.py `card()`):** UFVS with reports as a probability, PP v5.4 for size and category, warnings alone, and storm counts; Moderates by impacts only.
- **Off for now (forecaster 2026-12-23; near miss last season on the 225 card, P 89% of 90%):** Southeast Slight factors, Days 1-3, Oct-May (223: Slight CSI vs PP .274 -> .292 this fall; second look after 210, limits listed there).
- **MAIN CANDIDATE (227, 228): REFS P(> FFG) added after the final steps and smoothed (sigma 2 cells, strength 2.3).** BETTER than live on the 225 card for all six runs: overnight Day 1 / 2 (00Z REFS) and Day 3 (00Z RRFS), the Day 1 update and midday Days 2-3 (12Z REFS). Slight CSI vs PP up .011-.028, UFVS and warnings also better.
  Letting it re-rank Moderates too raises MDT+ CSI on overnight Days 1-2 and midday Days 2-3 with fewer false cells (exploratory). Nothing re-fitted from here; confirm on days from valid 12-20, the 12/22-12/24 storm first, then live code and the forecaster's OK. This replaces the readings of 213, 216, 222 and 224.
- **Checks on it (230-234):** code frozen in scripts/refs_last.py. On months its tables never saw, Slights stay BETTER on all six runs; Moderates improve on five, NOT on the Day 1 update (.179 -> .180, cool season worse), so leave them alone there. Weakest: cool-season overnight Day 1. RRFS or the older REFS run are tested fallbacks; the Day 1 update can use the 00Z REFS and need not wait for 12Z.
  Averaging two runs, a fitted ridge and trees do not beat it, and its skill levels off at about 60 training days (232, 233): new days are needed to confirm it, not to learn it better.
- **With the wider Southeast Slights (223) in the cool season the gains add up (234):** Slight CSI vs PP .272 -> .310 on Days 1-3, against .290 and .291 apart; warnings tied with the step alone (.0001 lower, so the strict rule was missed). Score live, each alone and both from valid 12-20.
- **Data flaw found and fixed (235):** about one 00Z REFS run in ten has no flash flood guidance over most of the South, East and Midwest (coded -10; 12-23 was one). It was read as zero odds. refs_last.py now fills the gaps from RRFS; overnight Day 1 improves to .351 (cool season .299). Going live therefore needs the RRFS pull on the overnight runs too. With the fix, step + Southeast factors in the cool season: .272 -> .313.
- Rarity of the rain (10-yr 24-h odds) for Moderates (236): more false Moderates, not adopted.
- First new days (12-20 to 12-22, preliminary): no warning sign, but midday Day 2 for 12-22 lost 4 of 10 warned cells (REFS was too far NE).
- HRRR added last helps only the midday Day 2 in the warm season (226); it does not replace 207. PMM on Day 1 (229): fewer false Moderates, not adopted.

**Update 2026-12-23 (overnight model tests, VALIDATION 200c-205, 198h; nothing live changed):**
- Failed: NBM rain probabilities as an input (201, 205, 205b), keeping small MDTs the previous run had (202), averaging seeds (203), the 198 refit B3 on 11/14-12/19 (198h: not worse, not clearly better; stays off).
- Summer RRFS / HRRR step (200c-200f): raw probabilities pass on Days 2 and 3, the final outlook does not (RRFS Slights .328 -> .323 on 48 days). Closed on these days; score again on June 2027 RRFS days.
- **June 2027 candidate (207, 207b, 207d with the June nudger): 12Z HRRR f25-48 in the ~17Z Day 2 update, Jun-Sep.** Slight CSI vs PP v5.3 .331 -> .345 on 212 days at the same area, all double checks hold. Oct-May fails (208). Code is ready and tested (scripts/hrrr_d2.py; the
  live_update20.py change is on local branch hrrr-midday-day2). To do: refit if the update's stack changes, score the coverage-scale map, check the first June 2027 days, the forecaster's OK.
- 00Z HRRR f37-48 in the overnight Day 2, Jun-Sep (209, 209b): Slight .330 -> .337 and all checks hold, but false Moderates 1.12 x (limit 1.10). Look again with June 2027 days, together with 207.
- Wider Southeast cool-season Slights (210): better vs PP in both seasons, but fails this season on UFVS with reports. Score the 12/22-12/24 storm both ways (scripts/s210_se_slights.py factors), for information.
- **Next (from ~12/27): score the 12/22-12/24 storm** with the plan fixed in 211: `python -m scripts.pp_live 6`, then `python -m scripts.s211_storm_score`.
- Passed as a recipe: the summer impact nudger on corrected labels (204b, NEW6). It must be fitted on the first guess that is live in spring and approved before 2027-06-01; the June version now in models/ still uses the old labels.
- Local file rebuilt: data/processed/st4_cell_daily.npz was damaged when several test processes ran dryness_for at once (it rewrites the file in place). Rebuilt from the daily files and compared day by day. Never call
  dryness_for from parallel jobs; read data/processed/dryness/ or use Dryness().grids. The fix (write beside, then swap) is on the local branch atomic-dryness, tested on copies; it is live code and waits for the forecaster's OK.
- Hatching Moderate areas cut by the 15-cell rule: tested, not supported (206).
- New local data: data/processed/nbm/ (93 MB, regenerable with scripts/s201_pull.py), s201/, s204/, s205/.

## Rules from the user (non-negotiable)
- Never delete anything without the user's explicit OK (rename/move aside instead).
- Disk: superseded, regenerable data may be deleted if free space falls below ~120 GB; never go below 100 GB. Log
  each deletion here.
  - 2026-11-10 (user OK): deleted the section 104 train / valid tables under `data/processed/s104/` (17.3 GB, all
    regenerable with `scripts/s104_base.py`); kept models, predictions, label sets, scales. Free 127 -> 143 GB.
- Online: the PUBLIC repo https://github.com/mseovino/ml-ero-outlook (code/docs; models and rolling state as
  public release assets for the cloud run; Actions logs: anyone can read all of it) and the PUBLIC map site
  https://mseovino.github.io/ml-ero-site/map/ (rendered products only, marked experimental, not an official NWS/WPC
  product). Never publish internal NWS/WPC graphics or chat screenshots the forecaster shares; NWS text (MPDs, ERDs,
  AFDs) is paraphrased, never redistributed, and never a model input.
- Downloads to the laptop need the user's explicit OK (state source and size). The laptop cannot install gh (org
  policy); do not work around it - everything goes through git branches (see "Cloud nightly pipeline").
- Nothing live changes without the user's OK. After a clear pass and rigorous double checks, deploy directly (no new
  shadow). Model A never sees WPC outlooks; category / severity judgment is Model B and doctrine.
- Check every job (monitors); never let a failure sit unnoticed. Failure-handling tests run on copies (the original
  Stage IV store was lost to a test on 2026-10-24).
- Verification must be provably correct before any claim. Pre-register rules before experiments (VALIDATION.md §10);
  compare all candidates under a pre-declared selection rule with seed checks. Record decisions in DOCTRINE.md (status
  table) separately from statistical records in VALIDATION.md, and name the truth in every verdict. Keep likelihood
  (probability) and consequence (impacts) separate.

## Current state (2026-12-24): what is live on the finished map, in order
| Step | Leads, months | Section, switch |
|---|---|---|
| Coverage first guess, capped at .69 without the High gate | Days 1-5 | 56 / 66; details below |
| Impact calibration, Moderate line (Day 2 .35, Day 3 .30, else .40), area rules | Days 1-5 | 115, 128; `models/impact_overlay.json` |
| Marginal line per lead; drier-setup Marginal line; intensity calibration | Days 1-5; 1-3; 1-3 | 175, 176, 178 |
| East cool-season Moderate limits | Days 3-5, Oct-May | 187, 189; `scripts/east_cool.py` (Day 3 outside the Northeast: only the fallback since 281) |
| East Moderates placed with a long record | Day 3, outside the Northeast, Oct-May | 281; `scripts/east_long.py`, `pre_el` = the old rules' map |
| Pacific Northwest cut | Days 4-5, Oct-May | 191a; `scripts/west_cool.py` |
| West Coast Moderates by area, LA / San Diego High | Days 1-3, Oct-May | 251d; `scripts/west_area.py` |
| Oregon / Washington Slights | Days 1-3, Oct-May | 251g; `OW_SLIGHTS` in `scripts/west_area.py` |
| Small Moderates in northern California -> Slight | Day 3, Oct-May | 294a; `NORTH_MIN` in `scripts/west_area.py` |
| REFS step (Marginals and Slights only) | Days 1-3 | 237; `scripts/live_refs.py` |
| No Marginal / Slight in the East where no model has 0.30 in of rain | Day 1, Oct-Apr | 295b; `scripts/dry_day.py`, `pre_dry` = the map before it |
| No High in the Northeast (38.5N and up, 80.5W and east) | Days 1-3, Oct-May | 311; `scripts/final_checks.py`, `pre_final` = the map before it; off: `HIGH_NE = False` |
| Boxes held at Slight by the low-instability rule stay Slight | Days 1-3, not the West Coast areas | 311b; `scripts/final_checks.py`; off: `HOLD = False` |
| At most 18 Moderate boxes in the Bay Area + rest of N California, by place | Days 2-3, Oct-May | 320b; `scripts/final_checks.py`, `scripts/north_place.npz`; off: `NORTH_CAP = 0` |
| Off: 166 upper-end step, 55b summer switch, the rest-of-West raise (194), Southeast Slights (210), refit 198 B3 | | |
| On from 2027-06-01: summer impact nudger | Days 1-3, Jun-Sep | 155 (refit 204b NEW6 due before then) |

### Configuration as held on 2026-11-02 (the coverage first guess is still this)
| Product | Status |
|---|---|
| 00Z first guess, Days 1-3 | v2.0 HFA + urban system (below), held |
| 00Z first guess, Days 4-5 | E2, held |
| Afternoon Days 2-3 | T1+Q, Q before doctrine, approved category outlines |
| Afternoon Day 1 | No update-category candidate passed (section 87) |
| Afternoon Days 4-5 | T45+Q failed validation; not adopted |
| Section 81 | Independent FFG-calibrated probability and category-promotion evaluation continues |

**00Z issued first guess (cloud, 07:05Z nightly + 07:45Z retry; unchanged by anything below):**
- Days 1-3: v2.0 HFA + urban stack (`models/V20_STACK` -> `stack_v20_hfa_u_2run.json`; sections 54, 56) -> low-rate
  maps (`models/lowrate_cal.json`; 36b R-east, 36c cool-season West) -> doctrine G-conv with the D2b ceiling
  (low-instability cells limited to Slight, min(p, 0.39); section 71; `models/doctrine_gate.json`) -> Model B HIGH
  gate -> small-area rule (`scripts/live_modelb.py`). Day 3 HIGH off since 2026-10-22.
- Days 4-5: E2 base (section 66; the previous day's 12Z EPS, falls back to v1.2), 0.14 low-instability cap.
- OFF since 2026-12-09: the section 55b summer switch (`models/V20_SEASONAL.json`, no months set). It does not activate on
  2027-06-01.
- Display only on the map: FFG-calibrated probability (sections 79-81, decision support), impact layer, limited
  calibration support flag (section 72).
- Display only: **impact-scale first guess shadow v3** (VALIDATION 115c/115e/115g, Phase 2; paused 11/26 00Z for the Carolina miss, v3 re-enabled 11/26 01Z): 
  `scripts/live_impact_overlay.py` -> day{d}_impactov.npz, map layer fg_imp; model models/impact_overlay.json.
  **v3.3 since 2026-11-29 (115l K2):** a MDT group the D20 rule removes is kept when AIFS Single >= 2 in in it (Days 1-3).
  **High-end record (VALIDATION 116):** the backtest signals earlier than the issued outlook (same-data caveat, context only); Oct-Nov 2026 is behind at SLGT
  (Southwest AR).
  - Tried and failed: shadow inputs (relative QPF, recent rain) and long-lead floors (116.5).
  - First-guess relative QPF Q1 passed the section 56 rules but failed the seed check (117.2; the seed spread of the
    stack is as large as the gain -> a bagged stack is a candidate).
  - Section 119 (2026-11-29) settled Q1. With a noise-free fit (all negatives), relative QPF adds nothing at Day 1. A
    Days 2-3-only version, Q23 (models/stack_v20_hfa_u_q23_2run.json, inactive), failed seed 2 (119.3). Only Day 2
    is consistently better. Recheck after Phase 2 adds about 60 days.
  - Section 120 (REFS): the archive covers 2026-08-13 on (108 00Z cycles), and local gaps are backfilled from AWS.
    REFS separates impacts within shadow categories in both seasons. But an adjustment fitted on Aug-Sep fails
    Oct-Nov (120.2). Wait for cool-season REFS (a possible RRFS/REFS hindcast, or our own
    archive).
  - Phase 2 scores the corrected 11/26-11/29 shadows (forecaster, 2026-11-29).
  - Days 4-5 G-cap exemption: VALIDATION 118.
  - Tooling: s116_highend (high-end scorecard), s117_replay (exact live replay from archived inputs, parity 0 from
    10/25), s118_oos.
  - Uncommitted-to-cloud code: live Q1 wiring (hfa.rq_columns, live_v20 rq block, live_modelb maps fallback,
    cloud_state st4_q2_filled.npz) is committed locally, inactive unless V20_STACK names the rq stack; not pushed while
    the static bundle lacks st4_q2_filled.npz.
  Hindcast for 10/14-11/25 and corrected reruns of 11/26-11/29 (cloud wetness-input gap; VALIDATION 115k):
  `scripts/shadow_hindcast.py`, a cloud step, inputs in the fixes release; the as-issued files are kept as *_asissued.
- **Gotcha (115k): the Stage IV daily cell archive only grows when `build_dryness.build_daily` runs while the day's
  Stage IV file is on disk (the cloud keeps them 6 days).** It now backfills missing days in the last 75 days. If
  dryness looks flat (d30 = 0), compare the cloud archive with a diag run (`diag/st4cmp` in git history).
- Map (`scripts/map_export.py`): exports every run with the v2.0 first guess (10/14 on). Runs older than 10 days
  reuse `output/live/<init>/map_frozen.json`, rebuilt when the exporter or any run file changes. Old runs on the cloud
  have no guidance layers (their inputs are kept only 2 days).

**Days 2-3 afternoon update (cloud, 16:50Z, mode update20; experimental; `scripts/live_update20.py`):**
- T1 stack on 12Z GEFS + 06Z AI inputs (section 86) -> T1 low-rate maps -> **Q** (quantile match to the 00Z first
  guess per day / region / season; `models/qmap_u20t1.json`, sha256 458c6a3b...) -> the unchanged doctrine
  (G-conv/D2b) -> Model B HIGH gate -> small-area rule. The run fails rather than publish if Q did not run or any
  doctrine / HIGH invariant is violated (recorded in `meta_update.json`: `qmap_sha256`, `invariants`).
- Category outlines on the map layer "Days 2-3 update" (purple, dashed = Marginal), drawn only for runs with Q.
  Approved by the forecaster 2026-11-02 after section 87b (P1-P3) passed.
- **Retry window (2026-11-30, forecaster OK):** if an input is late (`not produced: inputs`), the step rechecks every
  10 min until 18:30Z (17:40Z before 2026-12-09; day shift issues Days 2-3 by about 17-18:30Z); any other error stops at once. The earlier
  06Z-GEFS layer (T0+Q, section 123) failed its test and was not adopted.
- **The 2026-11-02 16:50Z run is the first verified live T1+Q category-outline publication.** It was rechecked from
  its archive by `scripts/u20_record.py` on a runner (VALIDATION.md section 87b live record;
  `output/u20_record_20261102.txt`): the Q hash matches git and the static bundle, the order is confirmed, all
  invariants are 0, and the public grid and outlines are identical to the archived probabilities.
- **Qualification:** 11/02 was a quiet day (max .31 / .26, no Moderate, no HIGH candidate, no cell lowered by D2b),
  so it confirms the order, hashes and publication path, not behaviour at the 0.39 ceiling. That rests on the 10/31
  stress test (section 87b P3: the harness reproduced the archived update exactly; Q left 43 Day 2 regime cells above
  0.39 and D2b lowered all 43; synthetic cells 0.60 -> 0.39 and 0.80 -> 0.69) and on the per-run asserts. Recheck a
  later run with `python -m scripts.u20_record YYYY-MM-DD [map.json]` through a diag/* branch (the update's inputs
  exist only in the cloud state).
- Not adopted (section 87): Day 1 update categories (failed criteria 2-3) and Days 4-5 T45+Q.

**Kept separate from the afternoon update (neither changed by it):**
- The 00Z issued first guess above.
- Section 81: the FFG-scale first guess stays in shadow (`shadow81.txt` on the status branch). Category promotion
  only through the section 81 deployment test at its endpoint (live days only, >= 60 final-UFVS days or 2027-03-01,
  whichever is later; that test is pre-registered separately); the early-promotion path was dropped (forecaster,
  2026-11-01).

**Other live jobs:** informal Day 1 16Z update (14:30Z, mode update16; not validated); viewer + public map at 22:30Z
(provisional verification after WPC's ~21Z posting). Triggers: cron-job.org only. The four laptop "ML ERO ..."
scheduled tasks were disabled 2026-11-29 (forecaster OK; still registered, re-enable with schtasks /change /enable).

**Open (in the priority order above):**
- Case review once final UFVS is in (~11/03-11/07; AUDIT_CASES.md): KC / SE KS / NE OK (we carried Moderate, WPC
  Slight, forecaster ~25%), Dakotas / MN D2b case, Palm Bay FL (valid 11/01 likely hit: Slight from Day 4, Moderate
  from Day 2; valid 11/02 likely category miss), also SE FL and MS/LA (provisional miss).
- Section 88 consequence axis: **Stage A NEGATIVE (2026-11-02)** - no duration passed the frozen test; the line ends
  (no Stage B). Hourly Stage IV 2024-10-11..2026-11-02 and the gridded R fields remain on disk (data/raw/stage4_01h,
  data/processed/s88). A new consequence question would need its own pre-registration on independent data.
- Section 84 readout ~2027-08-31. Doctrine items noted, not active: training / repeat rounds (no storm-motion term
  live; section 34 not adopted).
- Offered, parked (not priorities): P3 on the 11/01 afternoon run; ranking WPC-vs-ours disagreement; WPC reissue
  counts; the 16Z Day 1 update on the map; a ~16Z viewer job; deleting the stray release asset
  static-20261102T002345Z.tar.gz (needs OK).

## Verification truth (important)
- Current verdicts use UFVS-v2w (West Oct-May without ST4-only hits; `ERO_TRUTH=ufvs_v2w_masked`) with
  impact-weighted fair BSS, plus FFG truth / impacts where a section says so; every verdict names its truth.
- UFVS from WPC GeoJSON: `data/processed/ufvs_v2_masked.npz` = all layers with frozen-precip mask (primary since §11); `ufvs_v2.npz` = all layers unmasked, `ufvs_ffg.npz` = ST4>FFG only (what WPC's
  daily images print), `ufvs.npz` = old buggy build (kept for reference). Env `ERO_UFVS_PATH` selects one.
- Full audit 2026-10-11 (VALIDATION.md section 24): WPC's printed coverages and BSS reproduced, timing peak at
  shift 0, independent re-implementation agrees, live/backtest/viewer pipelines agree. Missing vday1 days are
  recovered from WPC's vday2-5 copies in backtests and live scoring (`scripts/fill_ufvs_missing.recover_date`).
- Live scoring waits for final UFVS (valid + 5 days, section 21). MRMS stand-in = first looks only; it under-counts
  (West Oct-May catches ~0.1x of UFVS cells).
- Frozen precipitation: `ero/ptype.py` builds per-day MRMS frozen fraction (PrecipFlag snow + typed precip at surface
  temp <= 0 C, weighted by MRMS Pass2 QPE), 0.1-degree boxes, 2021+. Applied (section 11).

## Gotchas learned the hard way
- ECMWF `.index` files before ~mid-2026 are several sub-indexes concatenated (offsets restart at 0): `aiens.download_ep`
  shifts each segment. The AWS bucket throttles ("SlowDown"); the Google mirror doesn't.
- NOAA AIGEFS `.idx` offsets are wrong for 2026-04-01..16: `aiens._scan_for_apcp` walks the GRIB headers instead.
- PowerShell `*>` writes UTF-16 logs; the watchdog decodes them.
- Write files with `encoding="utf-8"` (Windows cp1252 default breaks on symbols).
- The old laptop scheduled tasks (archive, scoring, HREF, viewer; HANDOFF_HISTORY.md) are superseded by the cloud
  pipeline and were disabled 2026-11-29 (forecaster OK).
- Static bundle: pack to a file named exactly `static.tar.gz` (the cloud downloads that asset name).
- 2026-11-04: HREF, NAM, HiResW ARW and SREF retired operationally (forecaster), replaced by RRFS / REFS. None is a
  live model input (HREF / REFS were capture-only); REFS capture continues from refs/prod. **HRRR is a live input**
  (Day 1 inputs and the HRRR-based Stage A) and was still produced on 11/04 (00Z on AWS); if HRRR is retired later,
  Day 1 loses those inputs - watch run health / input warnings and plan the replacement before it happens.

- IEM `geojson/sbw.geojson` IGNORES `phenomena=` / `significance=` query params (returns all storm-based products: marine,
  advisories, river warnings). Always filter properties.phenomena == 'FF' and significance == 'W' client-side. Cost us a
  wrong 'MHX 8 FFWs / KEY 11 FFWs' claim on 2026-11-25/27 (VALIDATION 115c.6 correction).

## Open issues from the 2026-11-09 independent audit (not fixed; each needs a forecaster decision)
Fixed on 2026-11-09 (code only, probabilities unchanged): run health now sees incomplete 18Z/00Z HRRR, a low-CAPE
rule that could not be applied or judged, missing Model B severity inputs and an AIGEFS with fewer than 31 members;
the public map header shows a stale newest run and a degraded run. Tests: `python -m unittest discover -s tests -v`.
Still open:
- **Region map and pre-2007 report labels: retested in VALIDATION 104 (2026-11-09), no candidate passed, base
  unchanged.** `region_of` still calls every cell east of 84W "NE"; switching the labels to the csu map lowered skill
  (B1 - B0c -0.0016). Part of the empty pre-2007 report layer is Storm Events time zones like "EST" with no numeric
  offset (`ERO_SE_TZ_FALLBACK=1` recovers 26,877 rows: 2005-06 report rate .0004 -> .0035, 2002-04 only -> .0003,
  so not the whole cause); recovering them gave no signal. Side finding: the deployed label
  scale was fitted on the pre-fix `ufvs.npz`; a refit helps the West, hurts the 340 changed cells. Not adopted; a
  West-only refit would need its own section and unseen truth. Switches stay default-off (`ERO_REGION_MAP`,
  `ERO_SE_TZ_FALLBACK`, `ERO_SE_LOCAL`). Gotcha: rebuilding the 10/07 v3 tables needs `ERO_ELEV_MAX_FH=84` (104.9).
- **Shipped is not what was scored (VALIDATION 105, 2026-11-10: gap MATERIAL).** The shipped stack coefficients are
  refit on fit + held-back rows; the map belongs to the fit-period models. Measured: probabilities differ little
  (mean 0.002-0.003) but 9-17% of cells >= 5% change category vs the scored model (subsample noise 1-4%), so the
  held-back scores do not stand for the shipped v2.0 / v1.2 files. Stage 2 (score both on archived live days) needs
  the cloud state: a branch-triggered cloud job, not yet written. `scripts/s105_ship_gap.py`.
- **Section 103 screen.** 10 measures, margin 0, P(delta<0) >= 80%, about 8 blocks: with no real difference each
  measure fails about 20% of the time. The protocol is frozen; only the forecaster may amend it, before the endpoint.
- **Model B HIGH threshold.** Day 1 tau ranged .36 to .59 over five seeds of v0.4d; live uses .405.
- **Scores.** `scripts/score_live.py` computes a Brier score on the stepped display value of `day{N}_modelb20.npz`;
  the "fair categorical BSS" / `res_skill` are blind to calibration; no area weighting. VALIDATION 106 (2026-11-10):
  the section 54 (HFA) and 56 (urban) verdicts hold under plain BSS and an out-of-sample categorical BSS
  (`scripts/s106_rescore.py`, needs ERO_TRUTH=ufvs_v2w_masked as those sections). Report those beside the fair BSS.
- **"corfidi" (sections 100-102)** is a proxy: 3-level cloud layer without 850 hPa, two times a day, ensemble-mean
  winds, missing -> 0. The frozen 15 m/s threshold refers to this proxy, not the standard Corfidi vector.
- **Nightly workflow** continues after a failed step and always publishes; the page header is now the safeguard.

## Possible future checks (logged, not scheduled)

- **WPC High Risk days list, 2010-2023 (from the forecaster, 2026-11-18).**
  - **Contents.** About 190 High Risk days, one row each: issuance day/time, states, Storm Data fatalities, injuries,
    property and crop damage. Events count if in or near the High or the contiguous Slight/Moderate area, 12Z-12Z.
  - **File.** `data/raw/wpc_high_risk/highriskdays.tsv`. Git-ignored, so it ships in neither the repo nor the static
    bundle; the original is in the forecaster's Downloads.
  - **Not an impact label.** It is the same NCEI Storm Data we already hold per event, summed by day and state list;
    section 88 Stage A used those fields and was negative. It holds only days WPC chose for a High, so training on it
    would break the Model A/B separation.
  - **Possible use: an evaluation-only stress test of the HIGH and Moderate calls.** Did the base model reach 40% or
    70% on these days, and where? This needs base-model forecasts for 2010-2023; whether they exist or can be
    regenerated from the 2002+ setup is not checked yet.
  - **Day assignment.**
    - Before May 2015, Day 1 issuances were rolling (06Z/15Z valid to 12Z; 18Z/03Z valid to 00Z). The file marks
      "Initial" vs "Update" and notes some short-lived Highs. Treat Update rows and the 06-15Z-only notes as
      uncertain by half a day.
    - From 2015 the column holds the issuance Day and hour. Day 0 / 01Z is the mid-period update and is not comparable
      to our Day 1; use initial Day 1-3 issuances only.
    - Highs issued only on special updates are excluded.
  - **Already visible: High-day outcomes are very skewed.** A few tropical systems (Harvey, Louisiana 2016, Irene, Ida)
    dominate damage and deaths, and many Highs had no deaths and under $1M damage. This is consistent with keeping
    severity as a separate judgment (Model B / forecaster).
  - **Priority.** Below the current direction (stabilize, verify, section 113 shadow).

## Impact-scale first guess (forecaster goal, 2026-11-25) - shadow v3 live (display only) since 2026-11-26 (VALIDATION 114-115g); Phase 2 endpoint 30 live days or 2027-01-31
**Goal (the forecaster's words, paraphrased).** A first guess the forecaster could issue as-is, with categories meaning
what an ERO means in impact terms (MRGL and SLGT included, not only MDT/HIGH), with better skill and lead time than
WPC.

**Why.** On 11/24-25 the model flagged all three of WPC's next-day upgrades a day early (NC coast, metro SE FL,
NJ-NYC), but at coverage-scale magnitudes the forecaster cannot distribute (55% VA-NYC on Day 2). The forecaster's
11/24 calls were impact-driven throughout: Keys, Bay Area, Columbia, sandy soils, Norfolk tides (AUDIT_CASES 11/24).

**Architecture.** Start with an overlay on the current model:
- recalibrate to impact truth;
- add a few impact factors: urban sensitivity, office warning practice, soil type and dryness.
Retrain only if the overlay cannot pass the scorecard. The coverage model stays untouched for UFVS.

**Phase 0: scorecard and baseline, run on the 2025-26 archive for ours and WPC Days 1-5.** Decisions so far:
- **Impact truth.** Proposed, awaiting the forecaster's OK; the strict-only variant is reported as a sensitivity run.
  - Core: FFW polygons, flash-flood LSRs and UFVS flash reports within 25 mi.
  - Plus "FLOOD" LSRs only when rain-driven: MRMS heavy rain in or next to the cell within a few hours of the
    report. This handles the FLOOD vs FLASH FLOOD office-culture split without letting in river or tidal flooding.
- **No-warning areas (e.g. the Keys).** Keep them in. Shared busts are allowed (see the bust rule), and the results
  are broken down by office so a low-warning office shows up. On 11/25 WPC issued a SE FL Slight under an FFA with
  no FFWs; check how it verified.
- **WPC comparison.** Use issued categories only; the internal percentages are not available. Score both products
  in categories, with ours binned at 5/15/40/70:
  - reliability: does each category's area verify within its band;
  - critical success index (CSI) and probability of detection (POD) per threshold;
  - a ranked score using the same category-to-value mapping for both products.
- **Lead time.** The target is a median gain of at least 1 day per impact event, at MRGL+ and SLGT+, from Day 5
  down to Day 1.
- **Busts.** These are paired:
  - a bust is a region-day at SLGT+ (separately at MDT+) with an impact hit rate below the category floor;
  - shared busts are acceptable;
  - the requirement is ML-only busts no more than WPC-only busts.
- **Pass/fail.** All thresholds are written down before any candidate is scored. Seed checks as usual.

**Phase 1.** Compare overlay candidates (raw, simple recalibration, regional, regional plus impact factors) with a
selection rule declared in advance. The winner is a shadow map layer.

**Phase 2.** Prospective use on shifts, with the endpoint set in advance (about 30 days or a set number of SLGT+
days).

**Phase 3.** Retrain only if needed.

## Deletions log
- 2026-12-27 (standing low-space rule; free space was 99.8 GB, now 116 GB): data/processed/s108/*/train.parquet and valid.parquet (21 files with their .done marks, 16.5 GB; tables of the finished section 108 test, read by scripts/s108_base.py only). Models, predictions, labels and the 2026 test table are kept. Rebuild: `python -m scripts.s108_base queue B0:0 W:0 ...`
- 2026-12-21 (forecaster OK; free space was 98.7 GB): data/processed/dataset.parquet (3,508 MB; Days 1-3 table, same columns and dates as dataset_d15m.parquet, which also has Days 4-5) and data/processed/v3_d15/train, valid, test.parquet (about 4,700 MB; replaced by v3_d15m). The v3_d15 prediction files are kept (score_d15, fit_v12, eval_retrain_m read them). Rebuild: ero/dataset.py from data/gefs; the closed cap67 / cap69-71 / longhist64 scripts need that first. Kept v3final (training table of the live v3 half; its build script is retired).
- 2026-12-02 (forecaster OK): deleted data/processed/s88 (5.5 GB), data/processed/namnest (0.5), data/processed/hrrr_12d2 (0.4), data/processed/refcst68_rows.parquet (1.3); closed research only, regenerable from scripts/s88, namnest_pull.py, refcst68.py. Free 119 -> 126 GB.
- 2026-11-26 (forecaster OK; free space was 97 GB, now 109 GB): data/processed/dataset_d15.parquet (5,729 MB; superseded by dataset_d15m, no code references), data/processed/dataset_2024cal.parquet (3,509 MB; section 57 / time_retrain experiments only), data/processed/v3_ante (3,018 MB; rejected experiment, scripts/eval_ante.py). All regenerable. Then data/processed/ablation (19,533 MB; section 57 closed 2026-10-28, no config passed, C0 stays; regenerable via scripts/ablation57.py / recursive_stack.py / time_retrain.py), free 128 GB. Keep s108 (Stage 2).
- 2026-11-29 repo cleanup (forecaster OK): removed 25 legacy scripts (not run by the pipeline, not imported, not cited in any doc or tied to a VALIDATION section; early-Oct v1-v1.3 era: ai_firstlook, blend_d15, calibrate_regions, case_diag, case_maps, case_recent, check_bulk_fc, check_ufvs_fix, check_ufvs_layers, experimental_day4, final_holdout, isaias_look, isaias_ufvs, live_cycle, live_days, pick_cases, pick_cases_masked, prelim_check, preview_d45_ai, ptype_check, ptype_map, tc_guidance, v12_informal_12z, v3_ops_only, winter_check; then live_compare, orphaned by those) and the 12 Oct 7-8 root download/retrain runners (run_*.ps1, resume_all.ps1, run_retrain_m.sh). All recoverable from git (`git show 9038b6b:scripts/<name>.py`). Index of what is left: scripts/README.md (`python -m scripts.script_index`). The four laptop "ML ERO ..." scheduled tasks were DISABLED (not deleted): the cloud does all of it, and the laptop live_archive was failing nightly on DiskFull after starting GEFS downloads.

## Cloud nightly pipeline (2026-10-19)
The deployed nightly run, scoring, HREF capture and viewer now run in GitHub Actions (`.github/workflows/nightly.yml`,
triggered only by cron-job.org workflow_dispatch: 04:50Z early + 07:05Z nightly + 07:45Z retry + 08:50Z viewer + 14:30Z update16 + 16:50Z update20 + 22:30Z viewer;
GitHub's own schedule removed 2026-10-22 - its runs fired hours late), so the laptop need not be on. Development, refits, reruns and model versions
stay on the laptop.
- State between runs: public releases `static` (models/ + 6 fixed inputs; re-upload after any deployment:
  `python -m scripts.cloud_state pack-static X.tar.gz` then `python -m scripts.cloud_upload static X.tar.gz`),
  `state` (rolling, newest 14 kept), `href` (HREF captures). The laptop cannot install gh (org policy), so uploads go
  through git: `scripts/cloud_upload.py` pushes upload/* branches, `.github/workflows/upload.yml` attaches them.
- On demand from the laptop: `git push origin master:refs/heads/run/nightly` (or `run/nightly-YYYY-MM-DD`,
  `run/viewer`); the Actions page also has a Run workflow button.
- Reading results without the API: `git fetch origin status` (STATUS.txt, logs, per-grid sums of the latest init),
  `python -m scripts.pull_cloud_results [--compare]` (last 5 inits from the `results` branch).
- Debugging on the runner: push a commit with DIAG.sh to diag/<name>; output on the `status-diag` branch.
- Linux-only fix: pyproj must load before eccodes (ero/__init__.py), else segfault / double free.
- Verified: from-scratch local run reproduced all 135 arrays of 2026-10-18; the cloud run matched the laptop on all
  75 grids (sum 1e-3, max 1e-5) and on all 290 .npz of the last 5 inits.
- Done: the public site is live. Was pending: a few nights
  of laptop/cloud side-by-side, then retire the four "ML ERO ..." scheduled tasks on the laptop.
- 2026-10-19: the first scheduled night fired no runs (07:05Z/07:40Z; no failure, no run); run by hand at 12:30Z
  (late). Added 08:35Z and 10:15Z retries. Oct 19 cloud vs laptop: 299/302 .npz identical; v1.0 day1-3 differ by
  <= 0.001 (p2 only; inputs re-downloaded and identical, so a Linux/Windows numeric effect on near-threshold tree
  splits of the old v1.0 model; deployed products identical).
- 2026-10-23: LIVE first guess now v2.0 HFA (VALIDATION.md section 54): + HRRR placement, low-end FFG (cell 5th
  percentile of the 5-km 00Z FFG, scripts/ffg_q05.py), forecast antecedent; models/V20_STACK -> stack_v20_hfa_2run.json,
  maps refit (lowrate_cal.json; pre-HFA kept as lowrate_cal_pre_hfa.json). Day 3 HIGH off since 2026-10-22.
- 2026-10-30: LIVE Days 4-5 base = E2 (VALIDATION.md section 66): v1.2 design + the previous day's 12Z EPS (low-threshold
  24-h probabilities; data/ai/ifsens_ep12_<init>.npz pulled nightly by scripts/eps12_pull.pull), models/stack_e2.json,
  W maps "w_maps_e2" in models/d45_fixes.json; falls back to v1.2 + w_maps when the EPS file is missing (run DEGRADED).
  EPS history 2023-01-18 onward is local (2023 0.4-deg files from the Planetary Computer mirror; Feb 2024 missing).
- 2026-11-13: SHADOW deployed (forecaster OK 2026-11-11, conditional on the section 108 seed check and both shadow fits;
  both met): VALIDATION 113 two-model target shadow. models/ENABLE_S112 + stack_s112_I.json / stack_s112_U.json in the
  static bundle (sha256 bd46cae4f738..., manifest note in models/MANIFEST.json). Nightly writes day{d}_s112.npz (P(impact),
  P(impact or FFG exceedance)), day{d}_v20s112w25 / w50 and day{d}_modelb20s112w25 / w50 (D2b + HIGH gate + small-area
  rule, no low-rate maps). meta_v20 "s112_parity" must stay < 1e-5 (shadow path vs live). First guess unchanged.
  Endpoint: the later of 60 counted inits and 2027-02-28; counts only before (scoring script still to write).
- 2026-11-11: section 108 W (West-only label-scale refit) PASSED the seed check (+.0092 / .0096 / .0099 on 2026); MDWST
  consistently -.003 to -.004. Not live: Stage 2 (rebuild base + chain) needs its own section and OK, combined with the
  two-model target if the 113 shadow passes. Section 112 (two-model target, w .5) failed its retrospective gates.
- DEPLOY PROCEDURE (since 2026-10-24): after ANY change in models/ or a static data file: `python -m scripts.run_health write
  "<what was approved>"`, then pack-static + cloud_upload static. The cloud blocks the archive if the bundle differs from
  models/MANIFEST.json (missing / changed / unexpected files); the site then shows STALE. Run health per run in meta.json.
- TICKET (moot since 2026-12-09, the switch is off): the dormant section 55b summer stack (models/V20_SEASONAL.json) is HFA + ECMWF ENS
  WITHOUT urban columns - refit and retest HFA + urban + ENS, or summer days silently lose the urban gain.
- 2026-10-24: LIVE first guess = v2.0 HFA + urban (section 56): models/V20_STACK -> stack_v20_hfa_u_2run.json, maps
  lowrate_cal.json (refit; pre-urban kept as lowrate_cal_hfa_pre_u.json), urban grid data/processed/urban_frac.npz in the
  static bundle. Note: a few models/ files are tracked in git (lowrate_cal.json etc.) and the cloud checkout restores them
  before the static bundle is unpacked - keep tracked copies in sync or untracked (ENABLE_V20D bit us on 2026-10-24).
- 2026-10-23: shadows retired (models/retired/); section 55b seasonal switch models/V20_SEASONAL.json was dormant until
  2027-06-01 and is OFF since 2026-12-09 (Jun-Sep valid days: HFA + ECMWF ENS instability). TODO before June 2027: recheck the 2025-vs-2026 split
  (2025 Jul-Sep slightly worse, 2026 better) and whether a weather-based key can replace the calendar.
- 2026-10-22: REFS backfilled from the AWS operational bucket (s3://noaa-rrfs-ops-pds, refs from 2026-08-12 18Z;
  scripts/refs_backfill.py, identical to the NOMADS capture for 2026-10-20 00Z) - local data/processed/refs only.
  NAM nest Day 1 APCP 2021-09-16..2026-10-10 in data/processed/namnest (poor man's HREF check: not viable).
- 2026-10-20: REFS capture added next to HREF (scripts/href_capture.py; data/processed/refs, cloud release "refs").
  REFS replaces HREF (SCN 26-48; planned Oct 6, slipped to Nov 2026); read from refs/prod, else refs/para. Same
  products/keys as HREF, forecast hours 1-60, ARI 1/2/5/10/25/50/100 yr; ~10 MB per cycle. SPC's HREF viewer archive
  (2017-) is images only; no NOAA open-data HREF archive exists (AWS has only an RRFS retro bucket), so our captures
  are the only HREF/REFS archive. First look (6 verified days): HREF P(>FFG) / P(>2-yr ARI) rank Day-1 events below the
  first guess (AUC 0.93-0.98 vs 0.987) but caught the 2026-10-20 S AZ MRGL signal the first guess missed.
- 2026-10-21: INFORMAL Day 1 16Z update (scripts/live_update.py; workflow mode update16, cron-job.org dispatch 14:30Z
  with inputs {"mode":"update16"}): the 00Z Day 1 first guess recomputed with the 06Z + 12Z HRRR (Stage A + v2.0 HRRR
  inputs) in place of 18Z + 00Z; everything else from the 00Z run; output/updates/<init>_16z; viewer row "First guess,
  Day 1 16Z update (informal ...)". Not validated (models fit on 18Z/00Z HRRR). Input timing measured 2026-10-20/21: 12Z
  HRRR f24 ~13:20-13:30Z; 06Z GEFS ~10:00Z; 06Z AIFS 12:24Z, AIGEFS 12:49Z, AIFS ENS ep 13:42Z; FFG 12Z mosaic 17:38Z
  (06Z: 11:38Z); 12Z HREF 15:14Z, REFS 15:35Z. Next: Days 2-3 (then 4-5) 2030Z update at ~19:25Z (12Z GEFS 16:44Z, 12Z
  AIFS 18:24Z, 12Z AIGEFS 19:17Z, 12Z FFG 17:38Z; 12Z AIFS ENS 20:23Z and 12Z ECMWF 19:35/20:05Z too late), then the
  01Z Day 1 update at ~00:30Z; proper 12Z/18Z-trained versions after the 12Z/18Z HRRR history backfill.
- 2026-11-30: the first early (04:50Z) run to finish before 06:40Z failed at "Publish public site": the early run
  builds no viewer page (output/viewer/index.html). Fix: in early mode the site step clones the published gh-pages,
  replaces only map/ (`cloud_state site-map`), and pushes; the viewer page stays as the nightly left it. (Since 12-23 that page is `classic.html`.)
- Section 125 rolling scorecard: `python -m scripts.s125_scorecard oos <public site map/ dir>` (see its docstring for
  the tag / IEM refresh first).
- 2026-12-01: PP-IS v5 locked (VALIDATION 128, forecaster review) and is now the default target in s124_pp / s125-127
  (outputs *_v5.txt; `PP_VERSION=v4` reproduces the v4 files). Majority-of-duration warning timing: backtest via
  data/processed/ffw_timing_lost.npz + s114_truth_v5.npz; out of sample via a separate cache
  data/processed/ffw_live_maj (live_twotruth.ffw_majority). The live table's ffw_live cache is unchanged.
  Next: pre-register a learned category layer (Model B) trained on PP v5, with an MDT-frequency cap.
- 2026-12-01: 129 (learned category layer) FAILED; chain stays. 130: live MDT gap is seasonal. DEPLOYED 128 Day 3 MDT
  change (impact_overlay.json rules mdt_t / D_n_day; static bundle re-uploaded). Two untracked research files
  (models/impact_refs_r.json, stack_v20_hfa_u_q23_2run.json) are NOT in the bundle/manifest; move them aside before
  any future `run_health write` + pack-static. Next: 131 look-only "HIGH possible" outline at Days 2-3.
- 2026-12-01 map drawing (scripts/map_export.py, display only): probability / category fills drawn from the category
  masks (blur sigma 2 fine px, closing .12 deg, each piece grown to its cells' area, issued-ERO nesting ring .25 deg),
  values extended 2 cells offshore and clipped to the coastline; "Exact 0.5 deg cells" toggle shows the raw grid.
  Front-end-only changes: `git push origin master:refs/heads/run/viewer` rebuilds the site in minutes.
- 2026-12-01 practically perfect overlay: scripts/pp_live.py (cloud step before Viewer, nightly + viewer modes; every
  non-final day since 2026-10-14, IEM LSRs fetched one ERO day per request - long requests are silently truncated) ->
  data/processed/pp_live (state); map_export pp_layer; page toggle "Practically perfect (v5)". Static bundle now has
  models/pp_v5_con_weight.npz (frozen v5 weight map; uploaded 08:33Z 12/01). Stage IV kept 10 days in state; pp_live
  re-fetches a missing Stage IV day (needed before a day can turn final).
- 2026-12-02 Days 4-5 MDT kept as is (VALIDATION 135 decision); map note when one shows; prospective log
  output/live/d45_mdt_log.csv written by pp_live (revisit at ~15-20 new cases). CSU-MLP: scripts/csu_mlp.py
  (WPC public FTP, laptop only; data/raw/csu_mlp, data/processed/csu_mlp.npz), scripts/compare4.py four-panel tool.
- 2026-12-02 high-end work (VALIDATION 136-137c): extremeness vs the GEFS model climate (scripts/s137_highsep.py,
  data/processed/s137_mclim.npz, frozen data/processed/research/s137b.json) catches AR / tropical HIGHs, not MCS ones.
  Prospective cool-season test 137c (valid 2026-12-03..2027-05-31): pp_live copies each run's inputs to
  output/live/<run>/s137_inputs.npz (cloud state); evaluate after May 2027 by downloading the state asset (public
  repo: release download works without gh). Summer 2027 test (137b) as registered.
- 2026-12-02 map drawing v3 (display only): map_export DRAW="contour" (default; ERO_MAP_DRAW=curve|blur keep the earlier
  styles): bilinear surface through grid values nudged 20% inside their band, light smoothing (1.5 fine px), points
  that slip out of their band pushed back (iterated), contours per level, true-size growth, nesting, coast clip.
  Checked on 12/01 + 11/30: every category grid point inside its outline, areas ~1.0x. Also fixed ero/plot._upsample
  (ndi.zoom stretched the grid: fills up to ~0.4 deg off toward the SE corner) -> plot.upsample_exact; affects the
  static viewer PNGs too (cached PNGs keep the old offset until re-rendered).
- 2026-11-30: the early run (~05Z) starts before the 00Z AIFS Single is posted (~05:40Z). It had no fallback, so
  r_aifs_pk6 was missing on every land cell (missing -> 0, i.e. "AIFS dry") and the first guess and shadow collapsed
  (11/30 early: shadow max ~.39 vs .52 in the 11/29 run for the same valid day). Fix (4c142b9): with ERO_EARLY=1 (set
  only in the early step) live_v20 uses aifs_single.download_fallback: the 00Z run, else the previous 12Z shifted
  12 h (file records lagged_from). A non-ok AIFS Single status is now a run-health warning in every mode.
- 2026-12-02 ~11:40Z IN PROGRESS (resume here): IEM flood reports re-pulled per day 2007-2026 (data/raw/iem_lsr_daily,
  7274 days, 0 failed; VALIDATION 139: the monthly pull was truncated on busy days). Chain started:
  `bash scripts/s139_rerun.sh <site map dir>` -> output/s139_rerun.log (repair + PP before/after, v5-ext rebuild, v5-hist
  build + agreement check (138), refit/test run_hist, re-runs of 125/127/133/134/136/137/137b; old outputs kept as
  *_pre139.txt). Next: read the log, write the 138/139 results into VALIDATION, re-run if the chain stopped. Also
  pending: 12/01 PP v5 check (scratchpad pp1201.py at 14:15Z), compare4 for 12/01 with PP, disk-cleanup list for the
  forecaster (s88 5.6 GB, namnest .5, hrrr_12d2 .4, refcst68_rows 1.3; nothing deleted).
- Chain finished 11:41Z (output/s139_rerun.log; NOT yet written into VALIDATION): repaired PP v5 backtest MDT+ days
  138 -> 151, HIGH 14 -> 16 (162 of 453 days changed); v5-ext check 100% / 100%; v5-hist USABLE (MDT+ days 94.3%, HIGH
  recall 80% / precision 71%); 138 refit on 2008-2019 PASSES the 2021-26 test (Day 2: 33/56 HIGH flagged, 81% MDT-only
  clear; Day 3 also PASS - check log); 127 re-run on repaired v5: Day 2 (.35, 15) PASS, Day 3 (.30, 20) PASS (differs
  from the deployed Day 3 .35/15 - forecaster decision); 137 / 137b still FAIL on repaired data.
- 2026-12-02 ~18:30Z: 138/139 written into VALIDATION. 12/01 PP: WPC UFVS layers still not posted (all vday copies 404);
  provisional v5-ext-recipe build (scratchpad pp1201.py -> data/processed/research/pp1201_provisional.npz): MDT over SoCal,
  no HIGH (peak PP-I .691 vs .70; no CATASTROPHIC tags; 10 serious reports). Re-check when UFVS posts. Section 140
  (live-form HIGH-possible outline, GEFS-only area) pre-registered and FAILED (flags ~120 days/yr, 6% PP HIGH): not
  shown. Pending forecaster: Day 2 MDT (.35, 15) deploy? Day 3 keep (.35, 15) or (.30, 20)? Possible 140b: gate on
  our own first-guess MDT (not pre-registered). 17:38Z update20 skipped: AIGEFS 06Z never arrived (NOAA lag, not ours).
- 2026-12-02 ~18:30Z forecaster OK: deployed Day 2 MDT (t .35, min 15) and Day 3 switched to (t .30, min 20)
  (models/impact_overlay.json note_140; live chain checked = 127 variants exactly, max diff 0 on 400/390/386 grids;
  manifest written; static.tar.gz replaced 18:30Z (first try went up as static_1202.tar.gz, unused stray asset)). 140b (HIGH possible gated on our MDT):
  FAIL (Day 2 6/16 caught vs 40%, flags 78% near MDT+; Day 3 4/16) - not shown; hidden prospective log is an option.
- 2026-12-02 ~19Z: 141 FAIL (Day 2: 12 issuances, 4 PP HIGH, 10 MDT+). 12/01 case: the 141 rule issues HIGH at Day 2
  (13 cells) and Day 3 (8 cells) over LA / Ventura / Orange (inputs from state-20261201T0841Z, downloaded with OK, only
  the needed files kept in data/processed/research/s141_live). 141b hidden log: `python -m scripts.s141_log
  <state>/output/live <state>/data/processed/pp_live` (evaluate with 137c). 142 (GEFS HIGH model on v5-hist)
  pre-registered; next: build the cell table and fit.
- 142 FAIL (GEFS-only HIGH model: Day 2 issuances 27-32% PP HIGH, 6-7/56 caught; leans on longitude / season).
  Days 2-3 stay capped; 141b hidden log is the open track. Table data/processed/research/s142_table.npz (regenerable).
- 144/144b (2026-12-04): R-east low-rate maps off on Jun-Sep valid dates (models/lowrate_cal.json regional_off_months;
  dormant until 2027-06). 145: West cool map refit on PP v5 -> keep current at all leads (R2 better on SLGT at Days
  2-3 but fails the MDT+ guard by .006 / .016). Revisit after the 2026-27 cool season with its own pre-registration.
- 2026-12-04: deleted stray release asset static/static_1202.tar.gz (misnamed duplicate of static.tar.gz; forecaster OK) via scripts.cloud_upload --delete.
- 146 (2026-12-05): lead-to-lead consistency check; Day 3 MDT dip rare in backtest (1 date) -> no fix tested; 12/06 TN is the live case; recheck at Phase 2 review.
- REFS plan (2026-12-05): Day 1 HRRR dominates impact skill (147 Part B); REFS (f1-60, Days 1-2, captured since 2026-08-13) is the Day 2 equivalent. 120.2/120.4 failed on warm-only training. Next: pre-registered REFS refit when the RRFS/REFS hindcast arrives, else once captures span a cool season (~spring 2027).
- 147 (2026-12-05): input-model skill. Rainfall: AIFS ENS > AIGEFS ~ IFS ENS > GEFS (Days 1-3); HRRR best deterministic Day 1.
  Impact (PP v5): HRRR carries Day 1; at Days 2-3 only AIFS ENS adds unique information. Table
  data/processed/research/s147_table.npz (regenerable, ~large).
- RRFS capture (2026-12-05, forecaster OK): scripts/rrfs_capture.py, 00Z run-total APCP f012/036/060/084 from
  s3://noaa-rrfs-ops-pds -> data/processed/rrfs/rrfs_<init>.npz (Days 1-3 cell mean / max). Nightly in the HREF/REFS
  step; cloud release "rrfs". Backfill 2026-08-13 onward done locally. Version caveat: pre-go-live runs may differ.
  The 2023-24 RRFS retro bucket (noaa-rrfs-pds/retro_output_final) is the final RRFS version 1 package (checked 2026-12-23), 2023-24 cases only; no public REFS before 2026-08-13.
- 12/06 TN case, Day 1 (written 2026-12-06 morning, before verification): the first guess still has a solid MDT with
  some 55%. The forecaster, watching flash flood warnings and early reports, expects the footprint of a high-end SLGT
  (~25%), with MDT-level impacts only locally if at all. When PP v5 for valid 12/06 posts, score the Day 5/4/3/2/1
  sequence (MDT extent and 55% area vs PP) and log it with the 146 consistency case and the d45_mdt_log.
  Diagnosis so far (00Z run): the impact-layer MDT reaches ~39.5N (Cincinnati / near Indianapolis) because its
  input (day1_modelb20, v2.0 based) is nearly flat TN -> IN (.69 -> .54-.60); the calibration does not add it (office
  factors lower the north; d30 ~no effect). The blended first guess (day1.npz) had Cincinnati .24. As of 16:34Z,
  15 FFWs and the flash flood LSRs were all south of ~36.3N (MS / N AL / southern middle TN), 5 of 81 MDT cells hit.
  Next (forecaster 12-06): wait for the preliminary verification of 12/06, then decide on a pre-registered MDT
  check (MDT-area verification rate and MDT size vs PP v5 by lead / region / season; candidate fixes: higher MDT bar
  at weak leads, MDT requires blend agreement, keep current).
- 148 (2026-12-07, forecaster OK): impact calibration office factor MIN30 deployed (offices with < 30 Stage IV > FFG
  cell-days use the national factor; SEW was +2.25 from 52 impacts vs 1 exceedance and ran western WA far too hot).
  Passes West / national CSI and the seed check; WA false MDT area Days 1-3 84 -> 23 cells. models/impact_overlay.json
  refit, manifest rewritten, static.tar.gz re-uploaded. Old file and two untracked research files moved to
  data/processed/research/models_aside/ (not in the bundle). Remaining: the base model still rates Olympic AR days
  high (12/09 Day 3 still MDT .42-.52 after the fix); a separate pre-registered West cool look if the forecaster wants it.
- 12/06 TN result (prelim PP v5, 2026-12-08): 280 / 180 / 58 / 6 cells MRGL / SLGT / MDT / HIGH; the 6 HIGH cells
  (35-35.5N, 85-86.5W) came from impact density alone (no CATASTROPHIC tag, no CONSIDERABLE tag). Ours: Day 1 SLGT+
  CSI .41, MDT+ .27 with 31 false MDT cells in the north; Day 2 SLGT+ .43, MDT+ .34. The forecaster's call: not a
  HIGH, a high-end MDT at most -> PP v5.1 (VALIDATION 149). The UFVS prelim LSRFLASH had only 9 points (none in
  TN / AL); follow-up CONSIDERABLE tags are not counted (initial issuance only).
- 12/06 northern bust, root cause (00Z inputs from state-20261207T0753Z): the global inputs were flat. P(> 1 in)
  55-80% and AIFS ~1.0 in everywhere from Indianapolis to Huntsville. Observed (Stage IV) was ~0.9 in north of the
  Ohio (globals right there) and 2.2-2.4 in mean / 3.4-4.3 in max in southern middle TN / N AL (globals missed the
  core). HRRR (2.6-2.8 in) and RRFS (2.7-3.9 in) had the southern core; the v2.0 stack weights HRRR lightly and RRFS
  not at all. HRRR 1-h peak / FFG1 was also ~.9 at Cincinnati / Lexington (fast line: intense briefly, ~1 in totals);
  no storm-motion input. Leads: CAM support for cool-season MDT; RRFS/REFS first look; storm motion (cl_speed is in
  the Antigravity nudger work below).
- 149 (2026-12-09, forecaster decision, no map review needed for this narrow change): PP v5.1 - a density-only HIGH
  (< 3 CATASTROPHIC tags within 2 cells) needs smoothed severity >= .15 in the cluster, else MDT. Changes HIGH on
  2 of 457 backtest days, 12 of 1856 v5-ext days; 12/06 -> MDT. pp_live picks it up next nightly (12/06 provisional
  until 12/12). v5-hist (2007-2019) keeps v5 (no tags then). Saved pp_v5ext.npz / pp_v5hist.npz are v5 builds.
- Antigravity work (forecaster's own, outside the repo, local): ~/.gemini/antigravity/brain/
  747686dc-b95e-48a7-9843-f6b05c7c7ad8/scratch/ - LightGBM residual nudger on the v2.0 stack logit (init_score),
  physics-only capped variant N2_phys_cap (depth 3, 7 leaves, <= 150 iters; top gains storm motion cl_speed,
  AIFS peak x CAPE, EC CAPE, LLJ, rain-axis focus). Probability skill up on all 3 seeds and held-back Jul-Oct 2026
  (live-chain BSS pooled .090 -> .093 impact, .115 -> .120 v2w), but impact-truth months 10/16 better (Dec-Jan worse)
  and PP v5 category CSI mixed (Day 1 SLGT/MDT slightly down, Day 3 up). No verdict recorded there yet.
- 150 (2026-12-09): that nudger (N2_phys_cap, 3-seed avg, no refit) through the deployed impact chain vs PP v5.1 -
  FAIL. Days 2-3 better (Day 3 SLGT+ +.015), Day 1 worse (SLGT+ -.005, cool MDT+ .088 -> .074). No live work. Open
  idea (needs its own pre-registration and new data): Days 2-3 only. State tarball deleted 12/09 (forecaster OK);
  12/06 00Z inputs kept in the session scratchpad (state1207/x).
- 2026-12-09 fix from the forecaster's Antigravity audit: build_v20_inputs.hrrr_grids returned 0-D NaN scalars when
  every HRRR run had a wholly missing hour (would break the Day 1 design); now returns None -> NaN grids, the
  intended missing path. Tested on a synthetic file in scratch.
- 2026-12-09 (same audit): nightly.yml "Save state" (if: always()) now refuses to pack/upload when the restore step
  did not finish (/tmp/run_start missing); before, a failed restore could publish a near-empty state as the newest
  snapshot and the 14-snapshot pruning would then drop the good ones.
- 2026-12-09 PP v5.2 (VALIDATION 151, forecaster decisions): MRGL halo sigma 4 -> 3 (MRGL+ 286 -> 259 cells/day,
  impact coverage up); West HIGH density uses unweighted impacts (12/01 S CA now HIGH; 6 West days change, all
  reviewed). Next, forecaster-agreed order: (a) Stage-2 impact nudger retest, pre-registered, through the deployed
  chain vs PP v5.2; (b) RRFS first-look use for Day 1 MDT (12/06 case: RRFS max/FFG6 separated hits from the
  northern false MDT, HRRR did not); (c) WA/Olympics AR test (climatology-relative moisture idea).
- 2026-12-09 interactive map: state / international lines now Natural Earth 10m (shared edges of the 10m admin-1
  polygons, simplified .002 deg), coastline 10m near CONUS (.006 deg); bounds.json 141 -> 392 kB (forecaster: the
  50m outlines looked low-res). scripts/map_assets_build.py; side-by-side output/map_bounds_compare.png (local).
- 2026-12-09 VALIDATION 153 (RRFS >= .8 FFG6 gate on Day 1 MDT): FAIL (pooled MDT+ CSI .153 -> .122, removes hits
  nearly as fast as false MDT). RRFS stays display-only; re-run on new cool-season days only. FFG Nov 1-Dec 5
  backfilled locally from the WPC FFG archive for this test.
- 2026-12-09 VALIDATION 154 (Pacific NW MDT needs E1 >= .97): FAIL. The region's false MDT days (12/08, 12/16,
  12/18/25, 3/13/26) all had near-record GEFS QPF vs model climate, so extremeness cannot separate them from the
  12/09-10/25 hit. Next idea for the Olympics: snow level / freezing level on the bust days (descriptive first).
- 2026-12-09 VALIDATION 152 (Stage-2 impact nudger inside deployed Candidate C): FAIL on the cool-season MDT rule
  only (summed cool MDT+ .311 -> .296); full sample strongly better (+.093 summed CSI, all seeds, bootstrap > 0),
  driven by warm-season MDT coverage. Open question for the forecaster: a warm-only (Jun-Sep) version, pre-registered
  as a prospective shadow for summer 2027 (it was chosen after seeing this result, so it cannot be tested here).
- 2026-12-09 pp_live: final (frozen) days were never rebuilt, so the site kept v5.1 PP for every day final before
  v5.2 (e.g. no 12/01 CA HIGH). Files now carry pp_version; a final day with another version is rebuilt once
  (PP_VERSION in scripts/pp_live.py; bump it with any future PP change).
- 2026-12-09 Days 2-3 update reliability: since 11/01, 28 of 39 produced; 9 lost to a missing 06Z AIGEFS, 2 to a 12Z
  GEFS still missing at 17:40Z. Now: AI inputs use the nightly's lagged fallback (AIGEFS up to 24 h, AIFS ENS ep 12 h,
  AIFS Single 6-12 h; meta_update.json lagged_inputs) and the GEFS retry window runs to 18:30Z (job timeout 150 min).
  The 12/08 on-demand rerun (22:03Z) got a FRESH 06Z AIGEFS: on outage days it is late, not absent. So the update
  retries for the fresh 06Z AI runs until 17:30Z and only then allows the lagged stand-in (past dates: at once; AIGEFS: always at once since 2026-12-24).
  Caveat: section 39 found the lagged-AIGEFS fallback slightly worse than leaving AIGEFS missing in the backtest; the
- 2026-12-18 VALIDATION 180 FLAT (research only): learning curve for the Days 1-3 stack. 75% -> 100% of training days adds nothing beyond seed noise (warm +.0003, cool -.0012 BSS); no early refit, April 2027 refit as planned.
- 2026-12-21 VALIDATION 181 FAIL (research only): MDT ceiling for low CAPE and low rain/FFG fails in all four strata (East/West x cool/warm). Backtest East cool MDT is rare (bias .28); live East Days 1-3 MDT this season is about 8x more frequent and 17% verified vs provisional PP. Next: attribute live East MDT cells to chain steps (needs its own pre-registration).
- 2026-12-21 VALIDATION 182 (descriptive): all live East MDT this season comes from the calibration step, none from rules; the Days 2-3 MDT remap makes 34% / 58% of Days 2-3 MDT, and the live calibration top end runs higher than the OOF backtest at the same coverage. Next: live fit vs OOF on the same inputs, then a pre-registered remap / top-end fix.
- 2026-12-21 VALIDATION 183 FAIL (severity rule / remap off) and 184 FAIL (higher East cool MDT bar). Live East MDT this season has bias about 1 vs provisional PP (Days 1-3 474 vs 494 cells); CORRECTED by 185: that bias came from pooling one event (12/06); East cool MDT is too large and overconfident. Score 12/21 Days 3-4 when PP is final.
- 2026-12-21 VALIDATION 185: East cool-season Day 3 without the MDT remap (R) is better in 11 of 12 events, worse in none, keeps 8 of 10 hits with 80 instead of 214 MDT cells; deployed as part of 187. Days 4-5: one past event (12/06), verified, so no statistical case for a cap.
- 2026-12-21 VALIDATION 186: seasonal office history and CAPE do not improve East cool ranking (no candidate supported). Exploratory by region: NE cool-season MDT is 0 of 123 cells (3 events); SE Days 4-5 verified. Option awaiting the forecaster: NE Oct-May MDT -> SLGT with higher-end potential + SE / MDWST Day 3 without the remap (hits 151 -> 149, cells 610 -> 417). WITHDRAWN the same day for the NE part: 2007-2025 PP reconstructions have real NE cool-season MDT events (12/18/2023, 1/9/2024). 185 R still stands.
- 2026-12-23 Nights without the AIGEFS (VALIDATION 240): shrinking the outlook back to its usual size lowers the Slight scores; nothing changed. On such a night trust the Slights, be more careful with the Moderates (false ones up by almost half). Scratch tables data/processed/s238/X1-5.npy deleted (2.4 GB; `s238_no_aigefs prep` rebuilds them).
- 2026-12-23 How easily each place floods for the same rain (VALIDATION 241, 241b): an index from 16 years of warnings and Stage IV rain adds no skill as a last step; nothing changed. Index values by place in the 241 result.
- 2026-12-23 Storm motion and instability as a last step on Slights and Marginals (VALIDATION 243): fails, cool and warm; nothing changed. Storm motion stays in the June 2027 warm-season step only.
- 2026-12-23 What forecasters write about floods we missed, caught and overdid (VALIDATION 242): 2,123 MPDs by outcome and 16 events read. Soil, streams and low FFG do not separate serious floods from nothing; burn scars are the one reason the model has no input for. MPD texts in data/raw/mpd (git-ignored), ideas only, never an input.
- 2026-12-23 Burn scars in the West as a last step (VALIDATION 244): fails; nothing changed. Perimeters in data/raw/fires (git-ignored, 14 MB, `s244_burn_scars pull`). A display-only fire outline on the map is possible if wanted.
- 2026-12-23 The CSU flood model as a second opinion (VALIDATION 245) and recent flooding nearby (246) as last steps: both fail; nothing changed. CSU adds on rain above guidance, not on impacts.
- 2026-12-23 The June impact step in the cool season, Slights and Marginals only, Days 2-3 (VALIDATION 247): fails; it stays warm season only. Its earlier gain was a larger Slight area, not better placement.
- 2026-12-23 AIFS moisture and low-level flow as a last step (VALIDATION 248): fails; nothing changed. The list of untested inputs is now empty (239-248 all failed as corrections on the finished map); what is left is more REFS / RRFS data.
- 2026-12-24 Northern California cool-season Moderates only with a sign of serious flooding (VALIDATION 249): not supported; nothing changed. The removed Moderates verify as often as the ones kept, and no-stretch loses half of the real ones. Days 2-3 percentages are stretched (a real 30% shows as 40% on Day 3). Case to score: valid 12/26, 17-cell Day 3 Moderate in the early 12/24 run.
- 2026-12-24 **PP v5.4** (VALIDATION 250, 250b, forecaster decision): serious reports are classed by `scripts/lsr_serious.py` (people in danger, or water inside homes / businesses), not bare keywords ("no injuries", Death Valley, Fire Rescue). 171 dropped, 49 added; N/C California Moderate days 29 -> 24, HIGH unchanged; 8/5/2022 kept by hand. The live PP rebuilds its days once in the first nightly / viewer run after the push. v5.3 files: data/processed/backup_pp_v53.
- 2026-12-23 Rain so far (VALIDATION 239): rain and warnings already seen by 14Z do not improve the Day 1 update for flooding after 15Z; nothing changed. Inside a Slight, rain at 80% or more of guidance by 14Z was followed by new flooding 44% of the time in summer (58% in the cool season, only 19 cells): look at it again for Moderates at the end of March 2027, together with REFS.
- 2026-12-23 AIGEFS (VALIDATION 238): the experimental bucket has been unreliable since early November (12-23: none of the 00Z-12Z runs there at 19:28Z). Tested whether the model can do without it: no, a refit without it is slightly worse, and it does not beat the live model on nights when the AIGEFS is missing. Nothing changed. **On a night with no AIGEFS at all expect a larger outlook:** in the backtest Days 1-3 Slight area +16%, Moderate area +17% and more false Moderates, with about the same Slight skill vs PP. Check `aigefs` in the nightly log before reading a jump in area as a forecast change.
- 2026-12-21 DEPLOYED (VALIDATION 187, forecaster decision; live from the 12/22 00Z run): scripts/east_cool.py, last step of the impact layer, Oct-May, not Pacific / WEST other. Day 3 without the MDT remap boost (185 R); Days 4-5 areas mostly in the NE stop at SLGT (.24); lost MDT hatched ("higher-end potential"). Code only: no model bundle change. pre_ec / hatch saved in day*_impactov.npz. Rollback ENABLED = False. Check the first run and score 12/23-12/24 when PP is final.
- 2026-12-21 DEPLOYED (VALIDATION 189 / 189b / 189c, forecaster OK; live from the 12/22 00Z run): MDT in the East cool season on Days 3-5 needs GEFS CAPE >= 150 or wet ground (NE: CAPE only); 3 in+ on wet ground keeps a Day 3 MDT outside the NE. Code plus scripts/east_soil_q80.npz (kept out of models/, so no manifest or bundle change). Rollback GATE = False. The 12/21 00Z run was redone with 187 + 189 at the forecaster's request (shadow_hindcast.RESTEP, labelled CORRECTED on the map); as issued: *_asissued in the archive and output/asissued_20261221 on the laptop. Its 17Z update was left as issued. For scoring 12/23-12/24 use the as-issued values (pre_ec). Next: the city / office boosts behind the wide 25% area.
- 2026-12-24 VALIDATION 251d (DEPLOYED 2026-12-24 with the forecaster's OK, first run 16:50Z Days 2-3 update): scripts/west_area.py redraws West Coast Moderates by area on Days 1-3 (251d, with the 44 coast and border boxes that first had no area; all West Coast boxes: false Moderates -45% last winter, -60% this fall, same events caught) and shows a Los Angeles / San Diego High when the long-record chance is 80%. Rollback: ENABLED = False in scripts/west_area.py; values before the step are kept as pre_wa. Oregon / Washington soil rule on Days 1-3 failed; California Slights / Marginals by area is a trade-off. Note: s137_mclim.npz *_rmax24 is NaN for western Oregon / Washington, so the long-history tests 142, 160, 161, 164 and 168 contain no cells there; 251 uses its own table. Research folders data/processed/s251, s251c, s251d (set S251_DIR).
- 2026-12-24 VALIDATION 251e / 251f (NOT ADOPTED): keeping a Moderate the previous run had brings back 12/21/2025 Day 1 and 12/25/2025 Day 2 but adds 19% / 43% false boxes; humidity aloft as a snow-level stand-in does not separate the empty Oregon / Washington Slights.
- 2026-12-24 VALIDATION 251g (DEPLOYED 2026-12-24 with the forecaster's OK, first run 2026-12-25 04:50Z; the 12/24 16:50Z update ran without it): Oregon / Washington Slights on Days 1-3 below a bar (our value averaged with the long-record chance of a PP Slight) become Marginals: false boxes -27% last winter, -56% this fall, no storm lost, 7% of the right boxes gone (the limit set beforehand was 5%; accepted by the forecaster). `ow_slights` in scripts/west_area.py, values ow_* in west_area.npz (`s251g_river fit_live`), parity `s251g_parity winter | fall` exact. Rollback: OW_SLIGHTS = False. River levels (USGS, data/processed/s251g, regenerable) add nothing.
- 2026-12-24 LIVE from the 12/25 update (forecaster OK): the Days 2-3 update no longer waits for a late 06Z AIGEFS; it takes the newest run at once (within 54 h, see 261)
  (scripts/live_update20.py). The two ECMWF AI feeds still wait until 17:30Z. A stand-in kept from an earlier try is now reported as one (a retry called it fresh) and
  gives way to the fresh run if that has come in (tests/test_update20_inputs.py).
- 2026-12-24 Archive: the 11/29 run was redone by every job, because the fixes release put its old files back at each start, and since 12/24 its West Coast step failed for
  want of an old input. The restore now keeps runs already corrected (cloud_state unpack-fixes), and the West Coast step starts with the 12/24 run (WEST_AREA_START). No map changes.
- 2026-12-24 Laptop data: `data/processed/dryness/20261129.npz` was zero on all land (written 11/29 during the Stage IV gap; the only one of 521). Rebuilt. Fall tests that read it
  took the ground as normal for that run (land mean .21, West .41 in truth), so they did not flatter the 12/01 storm.
- 2026-12-24 VALIDATION 262 FAIL: an AIGEFS older than 18 h does not replace a missing one in the overnight run (October-May Slights). The 6-18 h stand-ins stay: they behave like the on-time run.
- 2026-12-24 VALIDATION 265-270. 265 / 265b: REFS on Moderates FAILS for the midday updates; overnight only, 43% of Moderate boxes would be in just one of the two runs (26% now): show that with the 264 score. 266 (cool-season Slights from a run without the AIGEFS) FAILS: Days 1-3 score up but more storm-days worse than better, Days 4-5 worse. 267-270, what raises the ceiling: with the rain known and learned places a Slight can score .42-.50 (our map about .3; two ways of verifying agree at .49); most of the distance is the rain forecast; the learned converter with forecast rain gains a little in summer and nothing in the cool season. Nothing live. **To do early February 2027:** score M (269) and the Marginals of the mix (270) on valid 12/20-1/31, rules in both sections.
- 2026-12-25 **West checked on PP v5.5 and four sets of seasons** (VALIDATION 294): California is about the right size on Days 1-3 and too small on Days 4-5; Oregon / Washington is the weak spot; the Days 4-5 raise (194) fails again and stays off. Its Moderate numbers were corrected in 294a.
- 2026-12-25 VALIDATION 294a (DEPLOYED with the forecaster's OK): fewer than 8 Moderate boxes in northern California on Day 3 become Slights (5 of 5 such days wrong in three seasons, chosen after seeing them). Rollback `NORTH_MIN = 0`. Look again after this season's storms.
- 2026-12-25 VALIDATION 295 / 295b (DEPLOYED with the forecaster's OK, first run 2026-12-26 04:50Z): no Day 1 Marginal or Slight east of 95W, October-April, where the GEFS mean, HRRR and AIFS all have less than 0.30 in in the box and next to it (`scripts/dry_day.py`, last step). 12/25/2026 had three Slights in New Jersey with no rain: the first-stage model leans on the rain of the day before. Not for the West or May-September (fails). Rollback: `START` in the future.
- 2026-12-25 VALIDATION 296 / 296b (no live change): in the East, October-April, heavy rain yesterday multiplies the risk only when 0.60 in or more comes today, and then by more than our map says (1.5 to 1.9 times). Giving it more weight improves PP Slights slightly (.330 -> .335) but fails two marks. The Moderate side is open, for the 12/24 review.
- 2026-12-27 VALIDATION 297 (no live change): a least forecast rain for East winter Moderates on Days 1-2 fails; the 12/28 map looks like the 12/24 one, which was right. High to Moderate there (0 of 12 boxes right) waits for the forecaster. About page: what Moderate and High mean corrected.
- 2026-12-27 **REFS on cool-season Moderates LIVE from the 12/28 00Z run** (VALIDATION 301b, 302): overnight Days 1-3, October-May. The forecaster asked for a search for something better first (302: five rounds, nothing better) and for this one to go on otherwise. Rollback: `ON = False` in `scripts/refs_moderates.py` (no static upload). June lead: smallest Moderate area 15 boxes, June-September (302), needs the forecaster. Score on valid 12/20-12/26 once PP is final (about 1/1), with arm B of 264.
- 2026-12-27 **Case archive, local draft** (VALIDATION 300): 77 past cases with first guess, WPC, CSU-MLP, UFVS and PP side by side in one HTML file, `output/case_archive.html` (not on the site yet). After any change to the map rules or PP: `V2A_TAG=2run python -m scripts.case_archive update` (about 4 minutes; same cases, new maps and labels). After a new base model or calibration the backtest maps (`s251d/stages.npz`) have to be made first. To ask again for reports of days that were not final, delete `data/processed/s300/reports.json`.
- 2026-12-27 **PP v5.6** (VALIDATION 299, 299a, forecaster decision): a High needs an emergency in or next to it, a serious report located inside it, or three places around it (`s124_pp.high_ok`). Changes 2 of 48 past Highs (3/10/2023, 6/18/2024) and valid 12/24/2026; `PP_TRUTH=v55` gives v5.5. Look at 12/23 and 12/24 again once final: a new serious report could bring the 12/24 High back.
- 2026-12-27 VALIDATION 298 (no live change): two rules of thumb for hourly rates (850 hPa wind with CAPE; PWAT with CAPE) do not separate right from wrong winter Moderates in the East.
- 2026-12-25 **A viewer run between about 05Z and the overnight run takes the early map off the site** (the early run is not in the saved state). Push `run/early` after it (done before 06:40Z), or wait for the overnight run.
- 2026-12-24 **PP v5.5** (VALIDATION 293, 293a, forecaster decision), West only: a lone rescue needs something else for a Moderate; a Moderate also where 60% of the boxes around are warned; rain-caused areal flood warnings count at half weight in the Pacific Northwest. Evidence in `scripts/pp_west.py` (tests: `tests/test_pp_west.py`). The live PP rebuilds its days once, 15 at a time, in the first nightly / viewer run after the push. Done 12/25 (293b), with 251d / 251g for this fall; `s205/fall.npz` had PP older than v5.4 and is replaced. 251g is weaker on v5.5 (right boxes -10%): the forecaster keeps it on (12/25); score it again after 3/31/2027. v5.4 files: data/processed/backup_pp_v54.
- 2026-12-24 VALIDATION 292: PP v5.4 reviewed at the forecaster's request. **Truth fault fixed in `s253_ne_moderates.full_truth()`:** 1,048 days of 2021-10..2025-06 had the old, 10% larger Marginal area and 10/1-9 and 10/13/2026 were blank. Tests 253-291 scored again (268 and 271 not): no verdict changes. It needs `data/processed/s292/days.npz` (`s292_pp_audit build`). PP itself is unchanged; three questions wait for the forecaster: one rescue = Moderate in the West, widespread warned days without a rescue, areal flood warnings in the Pacific Northwest.
- 2026-12-24 VALIDATION 290-291b: (290) correcting the map size from how the last weeks verified fails, size errors do not last. (291) A third of our Marginal boxes are lifted to .05 by the area rules, so earlier Marginal size tests could only drop all of them. Trimming their outer edge raises every threat score in nine groups, but outside the Southeast the trimmed boxes still flood 6-11% of the time, above the 5% that defines a Marginal: trade-off, left as it is. **Candidate for the June 2027 refit:** Southeast, Jun-Sep, Days 1-2 (bar .0405 in `data/processed/s291_bars.json`).
- 2026-12-24 VALIDATION 289: size of Marginals and Slights in thirteen places noted as too hot or too cold, on more years. 0 of 52 pass: where we draw too much, drawing less does not score better; where we draw too little, the added boxes flood less often. The Gulf Coast Slights miss one mark and are the Southeast change that waits for the 12/22-24 storm.
- 2026-12-24 VALIDATION 287-288: the summer impact adjustment (switches on 2027-06-01) on summers 2022-2024, with a reduced twin built from inputs all years have. It helps in all three summers, and the corrected version (NEW6, 204b) is no worse than the one in the repository. Adding older summers to the real one does not help (FAIL), so the June plan stands: final NEW6 fit in spring, parity run, the forecaster's OK. Watch the size of the areas in June: fitted on two active summers, it may draw too much in a quiet one.
- 2026-12-24 VALIDATION 285-286: the 12Z HRRR step for the midday Day 2 update (207) on earlier years. Summers 2022-2024, never used before: PASS (Slights .195 -> .222 against PP, better in 3 of 3), so the June 2027 candidate now stands on five summers. Winters: better in 4 of 4 over GEFS alone, but almost nothing on this fall's real updates (.193 -> .197): stays off until June 2027. Nothing live changed.
- 2026-12-24 VALIDATION 283-284: old Marginal and Slight tests repeated on four more years (stand-in maps 2021-2025 and the 2007-2019 long record). Nothing changes on the live maps. Stand-ins are good enough for Marginals and Slights on Days 1-3 only, not for Moderates or Days 4-5. 2 of 135 tests pass (larger Northeast Slights) and fail the scorecard. The wider Southeast Slights of 223 meet 3 of 4 marks (warnings no better): off, shown again with the 12/22-24 storm. The 1.6 GB of input tables (`data/processed/s283/t*.npz`) were deleted afterwards; `table` rebuilds them.
- 2026-12-24 VALIDATION 282: the long record for East Moderates on Days 1-2 passes its marks on the stand-in maps but gives nothing on our own maps (same size: Days 1-3 70 -> 65 right), so it stays off until 264 is decided. The gains of 281 on the live map are probably smaller than in its table. Northeast Day 3: the long record brings nothing back; **the live Northeast rule is an open case, not settled** (it takes away 38 right of 76 boxes on 2021-2024, storms 12/18/2023 and 1/9/2024): bring it to the forecaster with 12/24/2026 once PP is final (about 12/27).
- 2026-12-24 VALIDATION 281 (**DEPLOYED with the forecaster's OK, first run 2026-12-25 04:50Z**; rollback `ENABLED = False` in `scripts/east_long.py`; compare `pre_el` with the map on new storms at the end of May 2027): East Day 3 Moderates outside the Northeast placed with a long record of GEFS reforecasts (2007-2019), as on the West Coast. P1 (half our value, half the long record) at the size of the live rule: right boxes 472 -> 553, wrong 810 -> 746 over all winters since 2021, all five marks met. Weak on our own maps (15 -> 6 right, quiet sample).
- 2026-12-24 VALIDATION 279 / 280: other options for the East Day 3 Moderate rule, tested on winters it was never scored on (2021-01..2024-04-01, a second copy of our map without AIFS). **The middle option B of 276 fails there (22% of the boxes it gives back are right) and does not go live;** 14 other options, among them a learned score, are not safely better than live either. The live rule stays. Look again after this cool season, with new storms only.
- 2026-12-24 VALIDATION 277 / 278: the live West Coast rules (251d, 251g) read the calibrated map after the Days 2-3 stretch, their lines were fitted before it. As live they score better than as fitted, so **leave them**; last-winter numbers of 251d / 251g corrected (wrong Moderates -34%, false OR / WA Slights -24%). On winter 2024-25 (copy, three storms) 251d does not help. If refitted, fit on the value after the stretch.
- 2026-12-24 VALIDATION 275 / 276 (**settled by 279 / 280: option B failed, not live**): the live East Day 3 Moderate rule (187 / 189) is right for the Northeast but was decided on a quiet winter. In winter 2024-25 (273 copy) it would have taken away 423 right Moderate boxes outside the Northeast. Recommended then: option B, outside the Northeast give a Moderate back where the ground is wet and CAPE is 150 or more. Not live.
- 2026-12-24 VALIDATION 271-274, a longer test set. `s271_longset` (1,583 days from 2021-09, GEFS + HRRR only) scores 89% of our map but puts Slights elsewhere: not for tests of rules. `s273_copy` imitates our finished map for valid 2024-04-02..2025-06-30 (450 days, one more cool season) and PASSES: use it to choose, then test on the live backtest; Moderates only just good enough. First use (274, learned places) FAILS: the gain is mostly smoothing, our map already knows most of the places. Rain cut-off bug fixed in the 268-272 code (`ground(V, lead + 1)`), no verdict changed. Nothing live.
- 2026-12-24 disk: deleted rebuildable inputs of closed tests: `s261/ag_*`, `s262/ag_*` (`fields` steps of those scripts), `s271` inputs and arms P / G / X (`gather`, `hrrr`, `fit`); kept `s271/S_*`, `truth.npz`, all score outputs.
- 2026-12-24 VALIDATION 263-264: the open fall cases rerun with today's chain (mixed, AUDIT_CASES.md); REFS on Moderates passes on top of today's chain for days up to 12/19 (October-December Moderate threat score .155 -> .241, false boxes 271 -> 118). Not live. **To do about 1/1/2027:** score valid 12/20-12/26 with final PP by the rule in 264, needs the REFS / RRFS / FFG files of inits 12/18-12/26 (12/24 on: `refs_signal.npz` in the run directories), then show the maps to the forecaster.
  Lead for a later test: in October-May the AIGEFS makes the Slights too small but nearly halves the false Moderates.
- 2026-12-24 VALIDATION 261 PASS, LIVE from the 12/25 update (forecaster OK 2026-12-24): in the Days 2-3 update an AIGEFS up to 54 h old still beats keeping the overnight map
  (Slights .309 against .300), with 16% more Moderate boxes at 54 h. The limit was 24 h (`AG_AGES` in scripts/live_update20.py).
- 2026-12-24 Open cases valid 11/17-12/15 scored on final PP (end of AUDIT_CASES.md). For the 12/22-24 storm review: 11/26 NJ/NYC was also a false Moderate (13 boxes Day 2, 8 Day 1, PP Marginal).
- 2026-12-24 When the newest Stage IV day is missing, the recent-rain grid is "normal" everywhere, as before, but the run is now flagged ("recent-rain step", on the page and in STATUS) and the grid is
  not saved, so a retry looks again (`live_impact_overlay.recent_rain`, `build_dryness.dryness_for`). Using the last day there is instead would change the map: not done, ask first.
- 2026-12-24 A missing MRMS rain file no longer stops the overnight run: `ero/mrms.antecedent` gives missing values, the run is flagged `mrms_rain: missing` and the page says so. Checked on the
  11/26, 11/28 and 11/29 runs (v2 part of the blend only): mean change at most .002, largest in one box .17, Day 1 boxes at 15% 92 -> 79 on 11/26. Nights with the file are unchanged.
- 2026-12-24 When a run or update fails, the impact step no longer redoes the previous day's map (live_impact_overlay `todays`); an older run only by its date.
- 2026-12-24 Publishing: a run that cannot be exported now marks the job as failed (map_export exit code), nothing is published when no map was built, and the map no longer
  waits for the older image viewer (cloud_state.site; tests/test_cloud_state.py).
- 2026-12-24 VALIDATION 260 FAIL (nothing changes): a Days 2-3 update without any AIGEFS is worse than keeping the overnight map (Slights .283 against .298), so it keeps stopping when no run within the limit is posted. The wait until 17:30Z for the 06Z AIGEFS never paid off in 53 days (dropped, see above).
- 2026-12-24 VALIDATION 259 FAIL (nothing live): summer errors repeat by place on today's summer map, but correcting them box by box does not improve the June 2027 version (Slights flat, Marginals +.004). Left for the June refit: the Florida peninsula by itself (Marginals 2 to 3 times PP in both summers). Open question: PP has far fewer Marginals in the northern Plains than the impact labels do.
- 2026-12-24 VALIDATION 258 (nothing live): how far Days 1-3 Moderates stretch. Position in the area and model agreement do not tell the good half from the bad half (gain +.024 at best, .05 needed). Oct-May cannot be decided yet (4 mixed storms, 8 needed); in 10 of 15 Oct-May storms no Moderate box was right at all. Lead only: REFS odds rank boxes inside a Moderate at .77 against .59 for the finished value (12 storms, the days the REFS step was built on); for the end-of-March look at REFS and Moderates.
- 2026-12-24 pipeline audit, fixes that change no map: a skipped step of the impact chain now shows in the failed steps and on the page; failed saves, results pushes and site publishes are recorded; a night without today's GEFS counts as failed; the Days 2-3 update notes older AI runs on the page and a failed rerun keeps the earlier update; the coastline files ship in `ero/natural_earth`; besides the newest 14 state snapshots the first of every week is kept.
- 2026-12-24 AIGEFS on NOMADS is NOT the one we use: same name and members, different rain (correlation .3-.9 per member, usually weaker maxima in 27 fields compared). NOMADS has every run about 4 h after start, the AWS (EAGLE) copy is often 12-48 h late. Do not swap them without a test; NOMADS keeps two days only.
- 2026-12-24 VALIDATION 257 (step 1 passes; step 2, the full live chain, FAILS mark 4 as written; nothing live): three of four marks pass (Days 4-5 Slights .192 -> .197, mostly the West), but on 9 quiet unseen fall runs the Brier score is .11% worse. Can be tried again unchanged on more unseen runs, as its own test. Finding: on Days 4-5 a box verifies less often the further the blend sits above the GEFS-only model or above the blend without the GEFS. The 69% cap did not cause the oversized 12/24 Day 4 Slight.
- 2026-12-24 VALIDATION 253 / 254 (NOT LIVE): Northeast cool season. A Moderate limit for Days 1-3 would erase 12/18/2023 and 1/9/2024: dropped. Redrawing Marginals and Slights from the long record finds more of the missed storms but draws the overdone ones larger: failed. `data/processed/s251*/truth.npz` is blank outside the West Coast on many days of 2021-10 to 2025-06: use `s253_ne_moderates.full_truth()`.
- 2026-12-24 VALIDATION 255 / 256 (NOT LIVE): Northeast. Dry ground adds nothing on top of the forecast. Moving the Marginals with the long-record trees fails on Days 1-3 and just fails on Days 4-5 (CSI .192 -> .228): parked, score the same rule again on new storms (`scripts/s256_ne_marginals.py`), 12/24/2026 first. Inputs in data/processed/s254 (regenerable).
- 2026-12-24 VALIDATION 252 (FAILED, closed): quarter-degree boxes instead of half-degree gain 0.05-0.2% on UFVS and nothing on flash flood reports and warnings; no retrain on a finer grid. `scripts/s252_quarter.py`; data in data/processed/s252 (HRRR re-pull 0.8 GB, regenerable).
- 2026-12-24 `data/processed/s226/mid2.npz` was rebuilt by accident (10:55, 386 midday Day 2 maps, same archived inputs, today's chain). Research file only; numbers printed before 12/24 from it may not reproduce exactly.
- 2026-12-21 DEPLOYED (VALIDATION 191a, forecaster OK; live from the 12/22 00Z run): scripts/west_cool.py, last step of the impact layer, Pacific Northwest box, Oct-May, Days 4-5, down only. Code plus scripts/pnw_soil_q70.npz (not in models/, so no manifest or bundle change). pre_wc saved in day*_impactov.npz, record under west_cool in meta_impactov.json. Rollback ENABLED = False. The rest-of-West raise (194) is in the same file with REST = False, awaiting a decision. Also: 10 s connection limit for the Stage IV download (the server was down on 12/21).
- 2026-12-22 VALIDATION 200 / 200b (nothing live): RRFS as a real Day 2 input, with the rain-to-flooding step learned on five years of HRRR f25-48. FAILS Oct-Dec (skill .2605 -> .2603); strong Aug-Sep (.1593 -> .1718, P(worse) 0%) and HRRR Jun-Sep agrees. Next: a Jun-Sep Day 2 candidate, own pre-registration, decided before 2027-06-01.
- 2026-12-22 VALIDATION 199 / 199b (parked, nothing live): B3 only in the interior West, Oct-May. FAILS narrowly (no gain vs warnings alone; MDT+ share right 39% -> 36%), but better in the backtest (.190 -> .210), the replay (.206 -> .246) and the unseen 12/01-12/02 event (.383 -> .410). Rerun on the next interior West event before asking again.
- 2026-12-21 VALIDATION 198 / 198b (stays OFF: failed on 11/14-12/19, 198h of 2026-12-23; first held 2026-12-22 because B3 drops the 12/21 Day 2 Louisiana Slight, still score 12/22-12/24 for both): first guess and impact calibration refit on truths with the real flash flood reports. The plain refits fail on false Moderates; B3 (remap points Day 2 .3635, Day 3 .3277) passes the backtest rules and the season replay (SLGT+ CSI .263 -> .267 backtest, .185 -> .205 this season; gain mostly interior West; MDT+ .110 -> .106). Candidate files: data/processed/s198/cand. Before 2027-06-01 the nudger must be refitted if B3 goes live.
- 2026-12-21 VALIDATION 197 (verification layer audit, nothing live): the UFVS LSRFLASH file is a gauge copy, so UFVS v2 / v2w (first-guess stack truth, official score) counts only 69% of cells near real flash flood reports. Warnings, regular reports and rain layers are right. Next: a UFVS truth with the real reports, first for scoring, then as a refit target.
- 2026-12-21 VALIDATION 196 FAIL: the Days 4-5 raise only in S CA + AZ / NM. AZ / NM added cells 22% / 18% with the real flash flood reports (11-12% on UFVS as served, see 197), S CA gains little this season. Exploratory: northern California south of 42N gains in both seasons on both truths. REST stays False.
- 2026-12-21 VALIDATION 191-195 (research, nothing live): 191a Pacific Northwest Days 4-5 lower scale PASS (Days 1-3 fail); 192 / 192b rest of the West Days 4-5 is too low, x1.5 inside existing MRGL passes; 193 only the West Days 4-5 Oct-May adopted out of 36 region / season / lead groups, 193b Southeast not adopted; 194 the West raise also passes against UFVS and event by event, the 191a cut is only borderline on UFVS last season; 195 blending with the previous run does not help.
- 2026-12-21 VALIDATION 190: Pacific Northwest Days 4-5 Slight needs wet ground (soil >= 70th percentile). 190 failed one criterion narrowly, 190b replicated on 2021-2025. On our maps it keeps all 83 backtest hits but removes only about a quarter of this season's false cells. NOT live; 191a was deployed instead. Next candidate then: v1.2 instead of E2, or soil as a stack input, for the West cool season at Days 4-5 (pre-register first). 190d = two-month review (10/14-12/19).
- 2026-12-21 VALIDATION 188: Days 4-5 with less GEFS weight (NB / MIX / LOW) not supported. But where E2 is > 1 logit above the no-GEFS model it runs far too high in the East (cool .24 forecast vs .05 observed): candidate for a gap-triggered rule.
- 2026-12-18 VALIDATION 179 FAIL (no change): West Days 4-5 scale (179b) and West MDT-needs-ratio (179c) both lower CSI. Backtest West MRGL+ bias ~1.0 at all leads; live 10/14-12/18 Days 4-5 wide (1.31/1.41) and Day 1 narrow (.78) vs provisional PP. 176+178 cost Pacific cool MRGL+ CSI ~.01 (descriptive); re-check 2027-03-31.
- 2026-12-16 DEPLOYED 178 H1 (intensity calibration below MDT remap point, Days 1-3; models/impact_overlay.json days_c1 + rules.H1_days). Each run saves prob_c0 (plain-calibration counterfactual) in day*_impactov.npz; meta h1 logs fallback. Compare prob vs prob_c0 vs PP at the 2027-03-31 re-check. Rollback: drop H1_days + static upload.
- 2026-12-16 VALIDATION 178 PASS (H1 = 157 C1 intensity calibration below MDT remap point, C0 at/above; MDT+ identical): score +.0058 (SLGT+ Day 3 +.017). Trims East-R MRGL/SLGT further (bias .90/.56) at slight East-R CSI cost. Deployed the same day (entry above).
- 2026-12-16 VALIDATION 177 FAIL (guard off / capped in regime R: +.0003 score, below .0005 bar). guard_R option left dormant in impact_overlay.rules (unset in config). Maine 16Z SLGT is an update-chain effect, not covered by the 00Z backtest.
- 2026-12-16 DEPLOYED 176 at x=.040 (forecaster: MRGL/SLGT pick most accurate): impact_overlay.json rules.M_t_R=.04, M_t_R_days [1,2,3]; live_impact_overlay builds regime R from ingr_inputs + v20_inputs_live_2run (fallback = live line; meta regime_r). Parity 10 runs OK. Guard G-prime drives much of the remaining NE MRGL and the 12/16 Maine 16Z SLGT -> section 177.
- 2026-12-16 VALIDATION 176 PASS: regime-R (CAPE<250, peak 6h <.5 FFG) MRGL line Days 1-3. Pre-declared pick x=.050 (no MRGL promotion in R); .040 best CSI and keeps East-R MRGL ~PP-sized (.050 -> .85x). Deployed at .040 the same day (entry above).
- 2026-12-14 DEPLOYED VALIDATION 175: per-lead MRGL line (models/impact_overlay.json rules.M_t_day = D1 .025, D2 .030, D3 .035, D4 .035, D5 .040). Parity on 10 runs: Day 1 identical, only intended MRGL cells drop (Days 4-5 lose 34-40% of MRGL cells on Oct-Nov runs). Rollback: remove M_t_day + run_health write + static upload.
- 2026-12-14 VALIDATION 175 result: PASS. Per-lead MRGL lines D1 .025 / D2 .030 / D3 .035 / D4 .035 / D5 .040 bring MRGL bias to ~1.24 at every lead (was up to 1.76 at Day 5) at equal or better CSI; MRGL POD down at Days 3-5. Awaiting forecaster OK to deploy.
- 2026-12-14 VALIDATION 175 pre-registered: lead-dependent MRGL line (Day 1 .025 kept; Days 2-5 t chosen to match Day 1 MRGL bias vs PP; CSI non-inferiority).
- 2026-12-14 VALIDATION 174c (descriptive): low-CAPE Mid-Atlantic/NE MRGL is ~PP-sized at Day 1 but 1.25-1.45x PP at Days 2-5, nearly all from the MRGL-line rule M(.025) (one t for all leads) promoting the flatter long-lead .025-.05 tail. Candidate: lead-dependent MRGL line (needs pre-registration).
- 2026-12-14 cloud_state: data/processed/v20_inputs_live_2run now kept 400 days in the state (was 2) so the 174b re-check has QPF/FFG ratios for every run (~0.3 MB/run).
- 2026-12-14 VALIDATION 174b (descriptive): this fall East low-CAPE MRGL/SLGT run larger than WPC and verify less often (MRGL 1.77/.39 vs 1.60/.43; SLGT 1.00/.48 vs .74/.58); the model is unchanged vs last fall, WPC tightened. Re-check 2027-03-31; possible calibration refit with CAPE + QPF/FFG.
- 2026-12-14 VALIDATION 174 result: MIXED. Impact-layer MRGL is ~1.35x PP everywhere (R and O alike); SLGT not oversized in R (.88). In R the layer is smaller and verifies more often than WPC (WPC MRGL bias 1.68, verif .40). East cool-season R verifies poorly for both. No calibration refit triggered; 12/14 Mid-Atlantic logged as a case.
- 2026-12-14 VALIDATION 174 pre-registered: are impact-layer MRGL / SLGT areas too large in regime R (CAPE < 250, peak 6-h < .5 x FFG; section 72 definition)? Prompted by 12/14 Mid-Atlantic Day 2.
- 2026-12-13 ROLLED BACK 166 the same night (models/OP166_OFF, manifest + static re-uploaded 01:42Z 12/14): it removed the 12/06 TN MDT at Days 2-1 and 81 of the 132 backtest days with a correct MDT that the issued outlook did not have. Forecaster priority: keeping those correct MDTs matters more than fewer false alarms. Next if frequency is revisited: a milder cut (~2x WPC) shown as a curve of WPC-missed hits kept vs false MDT days.
- 2026-12-13 DEPLOYED (VALIDATION 173, on judgment per the forecaster rule after 172): 166 MDT / HIGH operating point as the last step of the impact layer, Days 1-3 (scripts/op166.py, models/op166.json, live_impact_overlay; pre166 kept in impactov npz; rollback models/OP166_OFF + run_health write + static upload). Enhanced groundwork merged (ENH_LOW None). Expected: MDT days ~1.35x WPC, HIGH rare; SoCal-type HIGH not kept.
- 2026-12-13 VALIDATION 172 result: FAIL. HRRR peak rate / FFG exceedance do not separate verified from wrong live Day 1 MDT+ areas beyond live value and size (AUC gain -.05). Upper end at the input limit; per the forecaster rule, ship 166 operating point and Enhanced.
- 2026-12-13 VALIDATION 172 pre-registered: do HRRR rate / FFG-exceedance features separate verified from wrong live Day 1 MDT+ areas beyond the live value? Forecaster decision rule: if not, ship the 166 operating point and Enhanced.
- 2026-12-13 Enhanced groundwork: ero/categories.py holds the category edges and an optional Enhanced band (ENH_LOW, off). Live files (live_modelb, live_impact_overlay, live_twotruth, map_export, s114) read it. Map export verified identical to master with Enhanced off except the build time and code-hash key (the cloud will rebuild all run JSONs once after merge); with ERO_ENH_LOW=.25 the only addition is fg lines_enh. The map page does not draw lines_enh yet. Merged to master 2026-12-13 (ENH_LOW stays None until WPC publishes a definition).
- 2026-12-13 VALIDATION 171 CREST streamflow evaluation truth: wrong live MDT areas are wrong by streamflow too (only 4% flip); CREST cannot carry an MDT/HIGH truth with the PP recipe (MDT+ cells 1166 vs 4439, HIGH days 1 vs 14). The trade-off is not a PP artifact. CREST daily cell maxima kept in data/processed/crest_usf (2025-07-02..2026-12-12).
- 2026-12-13 VALIDATION 170 CPC soil moisture on the live MDT curve: FAIL (adds nothing beyond region x season; SE cool MDT cells sat on very dry soils, median 11th pct). Rerunning the live chain back to 2021 is not possible (AIFS ENS / v20 inputs start 2025-07); the upper-end sample grows only prospectively.
- 2026-12-13 VALIDATION 168 (IVT adds MDT+ skill to GEFS-only rows, no HIGH) + 169 (IVT does not move the live trade-off curve; already in the live coverage) - no live change. Global-ensemble information is exhausted at the upper end; next inputs: CAM (REFS hindcast), impact-side (burn scars, soil state).
- 2026-12-13 Forecaster decision after 163-167: keep the live map as is (MDT and HIGH unchanged). Next project: AR / IVT / duration / terrain inputs for the stratiform high end (target case 12/01/26 SoCal).
- 2026-12-13 VALIDATION 167 HIGH-potential flag FAIL: flags 125 days at 8% PP HIGH (worse than live HIGH 14%); separates CA 12/01 from FL 12/14 but not high-end days generally. Conclusion of 163-167: the live field holds no extra HIGH discrimination; HIGH needs new information (REFS for convective, IVT/duration/terrain for AR events). Deployment choice for MDT/HIGH pending with the forecaster.
- 2026-12-13 VALIDATION 166 conservative operating point (MDT ~1.4-1.5x WPC frequency): FAIL as pre-registered (criteria stricter than WPC's own day precision vs PP). Per MDT day the model matches WPC at Day 1 (.65 vs .66), slightly below Days 2-3; volume drops 278->132 days; FL 12/14 Day 2 -> no MDT; SoCal 12/01 MDT kept, HIGH removed. HIGH cannot be made honest with current inputs. Deploy-on-judgment decision pending with the forecaster.
- 2026-12-13 VALIDATION 165 reliability step on the live upper end FAIL as pre-registered: honest relabeling cuts wrong MDT+ 254->142 and wrong HIGH 56->6 but also verified MDT+ 295->207 and PP-HIGH HIGH 20->3; SE cool-season MDT is demoted robustly. Finding: the live field fixes a false-vs-verified trade-off; choosing the point is the forecaster's decision; moving the curve needs new inputs (CAM).
- 2026-12-13 VALIDATION 164 two-tier upper end (GEFS + ingredients impact model) FAIL: no transferable "is this impactful" skill. 164b: live chain is roughly reliable at MDT (.40-.70 values verify MDT nearby 36-64%) but about one category hot at HIGH (>= .70 verify HIGH 26%, cool season 0%). Open: what verification standard should a HIGH meet (forecaster decision).
- 2026-12-13 PRODUCT_PHILOSOPHY.md written with the forecaster: MRGL/SLGT are plain flood probabilities; MDT/HIGH are an impact / extent decision; numbers must mean what they say; convective vs stratiform flavors. VALIDATION 164 pre-registered (two-tier upper end).
- 2026-12-13 VALIDATION 162 (descriptive) + 163 neighbourhood demotion: wrong MDT/HIGH are small office-boosted spikes, but smoothing removes real peaks too (keeps <50% of verified MDT+ areas, removes the 12/01 SoCal HIGH) - none pass, no live change.
- 2026-12-13 VALIDATION 161 rebuild phases 2-3 FAIL: ingredient severity model + category map loses to the live chain at MDT+ (Days 1-3) and Day 1 HIGH, with more false MDT+ / HIGH. Live chain unchanged. Open forecaster decisions: deploy the clean-truth lower chain (159, the pre-June must-do); whether to stop impact-scale HIGH at Days 2-3 on the 157c / 158 / 160 evidence.
- 2026-12-13 VALIDATION 160 rebuild phase 1: forecast ingredients (moisture flux, PWAT, mean wind, CAPE) add conditional skill over rainfall-only and over where/when for MDT+ at Days 1-3 and HIGH at Day 1; HIGH at Days 2-3 does not beat rainfall-only -> no impact-scale HIGH at Days 2-3 in the rebuild. Day 1 added to the GEFS model climate (s137_mclim, other leads unchanged). Next: phase 2 severity models + category map.
- 2026-12-13 VALIDATION 159 rebuild phase 0: clean impact truth (gauge-only cells replaced by IEM flash LSRs) refit of Candidate C passes the lower-chain non-inferiority rule (Day 3 SLGT+ +.011); becomes the rebuild lower chain (deployed with phase 4). Office factor shows real skill on FFW significant tags (AUC +.013 to +.016). VALIDATION 160 (phase 1, ingredients vs rainfall-only vs where/when) pre-registered; reforecast warm-season and operational c00 ingredient pulls running (user approved downloads).
  nightly has used it since 10-21 anyway, and this display-only layer now follows the same policy.
- 2026-12-13 VALIDATION 158 layer audit of the impact-scale chain (forecaster asked, after 157 / 157b / 157c): only 4 of 9 layers earn (office factor, remap, S, M); D / K / Q / V neutral, G' slightly harmful; the calibration alone does not beat the raw coverage grid on PP-IS. Pre-registered outcome: rebuild the MDT / HIGH end as its own model at the pre-June refit. No live change.
- 2026-12-13 VALIDATION 157c: impact-scale HIGH needs Model B severity >= tau - NONE PASS (severity never reaches tau at any impact-scale HIGH cell; removes all 110 warm-season HIGH hits). Cool-season impact-scale HIGH: 0 of 43 cells on 16 days.
- 2026-12-13 VALIDATION 157b: season-split impact calibration (C4 / C5) - NONE PASS; runs hotter in the cool season. HIGH on the impact scale is P(any impact) >= .70, which is not what PP HIGH (high-end) means.
- 2026-12-13 VALIDATION 157 (forecaster asked, after a Day 2 impact-scale HIGH in north FL vs WPC 25% Slight): intensity terms (AI peak 6-h / FFG, CAPE, office x intensity, cleaned truth) in the impact calibration - NONE PASS, no live change. Cool-season impact-scale HIGH has never verified (0/43 cells, Days 1-2).
- 2026-12-09 map: "Impact-scale update" layer (fg_imp_upd) for Days 1-3. live_impact_overlay update 16z|u20 runs the
  v3.3 chain on output/updates/<init>_16z (Day 1) / _u20 (Days 2-3, only when meta status ok) after each update run;
  `backfill` (viewer step) fills older update dirs (their AIFS inputs may be gone -> QPF floor skipped, see meta
  aifs_days). Nudger in Jun-Sep falls back to Candidate C on updates (no U2 columns saved there). Display only.
- 2026-12-09 VALIDATION 156 PP v5.3: UFVS LSRFLASH == USGS layer (byte copies on WPC's server since at least 2024-06).
  PP warning-level impacts now FFW | IEM rain-driven flash LSRs (pp_live + s124_pp FLASH_SRC). Backtest PP -1 to -2.4%
  cells, MDT/HIGH days unchanged. TODO before 2027-06-01: rebuild the section 114 impact truth without the gauge-only
  cells (2.9%), refit Candidate C + nudger, pre-registered comparison.
- 2026-12-09 VALIDATION 155: the forecaster chose deploy-on-judgment, so the nudger is deployed with no shadow,
  for Jun-Sep valid days only, dormant until 2027-06-01.
  - Code: scripts/impact_nudger.py; models/impact_nudger/ (nudger.json, 9 boosters, ENABLE); final fit by
    scripts/s155_nudger_fit.py.
  - Wiring: live_impact_overlay calls impact_nudger.live_cal, whose grid replaces Candidate C ahead of the
    unchanged rules. live_v20 saves the six U2 design columns per day (nudger_u2_day<d>.npz).
  - Parity: exact. Missing ECMWF CAPE / ingredients / U2 columns -> Candidate C, reported in meta_impactov.json
    "nudger".
  - The section 55b seasonal stack switch (models/V20_SEASONAL.json) is now OFF (months []), so the nudger sits on
    the base it was fitted on. The seasonal-switch recheck for spring 2027 is moot unless someone wants 55b back
    (then refit the nudger on that base).
  - Before June 2027: look at the first few June meta_impactov.json "nudger" blocks on the cloud (ECMWF CAPE fetch
    working, no fallbacks).
