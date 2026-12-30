# ML Excessive Rainfall Outlook — first guess

A machine-learning **first-guess Excessive Rainfall Outlook (ERO)** for CONUS, Days 1–5, built for a WPC forecaster:
something to look at, put down and adjust, that flags significant events **earlier than the issued outlook** without
glaring over-forecasts. Experimental and unofficial; it never uses WPC's outlooks or NWS flood watches as an input; WPC's outlooks are only the comparison.

*Current as of 2026-12-24.* For day-to-day state, read `HANDOFF.md`.

## Start here

- **Site:** https://mseovino.github.io/ml-ero-site/ (opens the map; four pages: Map, Side by side, Scores, About)
- **Which run:**
  - each night's 00Z run appears around **05Z**, marked *"(early)"*;
  - the official run replaces it around **07Z**;
  - Day 1 gets a midday update around **16Z**, Days 2–3 around **17Z**.
- **Map, layers on the left** (one map at a time):
  - **First guess**: the impact-scale map (v3.3 + REFS step on Days 1–3), with categories meant to read like an issued ERO (below).
  - **Midday update** and **Change from the last run**.
  - **REFS**: a viewer for the newest run of NOAA's high-resolution ensemble, whatever run the outlook used. One table of
    chances, amounts down and hours across: rain over flash flood guidance (1, 3, 6 h), 0.5 to 8 inches (1, 3, 6, 12, 24 h)
    and 2 to 100-year rain (6, 24 h), plus the mean rain and, as its own layer, the probability-matched mean (higher peaks). Every run (00, 06, 12, 18Z) appears about 2 to 3 hours after its cycle
    for Day 1 and about 40 minutes later for Day 2; earlier runs stay one click away (all runs for 3 days, 00Z and 12Z for 7). The map shows the highest
    window of the day at each spot; a **time slider** (with play, or **,** and **.**) steps through the single windows, and the
    point details chart them for the chosen spot.
  - **Guidance and other layers**: rain and instability fields, the coverage-scale first guess (v2.0), and the
    first guess without the REFS step.
- **Compare with:** the WPC outlook (each issuance), observed flooding (UFVS), and **Practically perfect (v5)** for finished
  days (dotted category outlines with the evidence behind them; provisional about a day after the valid day, final after
  about 6). **Map options** adds NWS offices, raw grid cells and opacity.
- **Point details:** select a point for its values on every day and layer, and all its REFS chances.
- **Side by side:** Days 1–5 of one run, or one date as each run saw it. **Scores:** our map and WPC's outlook on the same days since July 2025, by category at the same cutoffs, against two yardsticks: observed flooding (UFVS, and on its own the part that was reported or measured) for Marginal and Slight, PP for Moderate and High. Charts by lead day, season and the seven ERO verification regions; WPC is context, not a contest. The numbers are made on the laptop (`scripts/score_record.py`) once observations are final; the last weeks of the flood model underneath are at the bottom. **About:** what the
  layers mean, update times and shortcuts.
- **How the fills are drawn** (display only; the forecast is the 0.5° grid, and point values are exact): contoured
  like an analysis through the grid-point values (a smooth surface through each point's probability, nudged inside
  its own category so no point changes category), each piece drawn at the true size of its cells, and nested like an
  issued ERO (each category inside the next one down, with a ring of at least 0.25°). Every grid point is checked to
  sit in its own category. Coastal areas are drawn to the shoreline.
- **Run menu:** every nightly run since 10/14 (the start of the current model). For runs before 11/26 the first guess was
  added afterward, and the status button says so. Guidance fields are kept only for recent runs.
- **Keyboard shortcuts:** **1–5** days, **←/→** previous / next day, **↑/↓** newer / older run for the same valid date
  (dprog/dt; **L** turns that lock off), **R** REFS and back, **F** cycles the outlook maps, **W / O / P / C / E** toggle
  WPC, observed, practically perfect, NWS offices and raw cells.
- **Older image viewer:** https://mseovino.github.io/ml-ero-site/classic.html (coverage-scale model and earlier versions).
- **How it was trained, inputs and weights:** `MODEL_CARD.md`.
- **Four-panel comparison (local tool):** `python -m scripts.compare4 <site map dir> YYYYMMDD DAY` draws the
  impact-scale map, WPC 08Z, CSU-MLP (GEFS v2022, from WPC's public FTP; `scripts/csu_mlp.py`) and practically
  perfect v5 with its evidence markers for one valid day and lead. CSU-MLP is used for comparison only, never as an
  input, and is not shown on the public site.

## The first guess (live, issued nightly)

Days 1–3 run through this chain:
1. **v2.0** logistic stack: GEFS, AI ensembles (AIFS ENS, AIGEFS), time-lagged HRRR rates, flash flood guidance
   ratios, AIFS Single, urban share.
2. **Low-rate calibration maps.**
3. The **D2b ceiling**: low-instability cells are limited to Slight.
4. The **Model B HIGH gate**: a separate severity model, Stage IV >= Atlas 14 100-yr within 100 km.
5. A **small-area rule**.

HIGH is possible on **Day 1 only** (Days 2–3 HIGH are off). Days 4–5 use the **E2** base (previous day's 12Z
ECMWF ENS) with a low-instability cap.

It is calibrated to **UFVS coverage** (rain over FFG, ARI exceedance, reports). That makes it a strong early detector,
but it reads about a category hot and broad against how EROs are issued in impact terms.

## The impact-scale first guess (v3.3; since 2026-11-26, the default map since 2026-12-01)

The goal: categories that mean what an issued ERO means in **impact** terms (`VALIDATION.md` sections 114–115j).
Since 2026-12-01 it is the default map on the public site, and it is judged against **PP-IS v5**, a forecaster-reviewed
practically perfect ERO (section 128).

**How it is built:**
- **Calibration.** It recalibrates the first guess to an impact truth: FFWs, flash-flood LSRs, and rain-driven flood
  LSRs. Inputs are region x season, 30-day dryness, urban share and an office warning-practice factor (logistic +
  isotonic, leave-one-month-out).
- **Warm-season nudger (Jun-Sep valid days, Days 1-3; first active 2027-06-01; sections 152 / 155).** A LightGBM
  correction to the calibration, using storm motion, instability (GEFS and ECMWF CAPE), moisture, and AIFS / AIGEFS /
  HRRR rain-shape inputs. It mainly adds warm-season MDT coverage. If an input is missing it falls back to the plain
  calibration, and Oct-May is unchanged. Rollback: delete `models/impact_nudger/ENABLE`.
- **Rules, applied in order:**
  - small-area rules: isolated SLGT under 15 cells -> MRGL; isolated MDT under 20 cells -> SLGT unless the peak is
    70% or more;
  - the MRGL line: cells from the line up to 5% are raised to MRGL. The line is set per lead (since 2026-12-14,
    `VALIDATION.md` 175): 2.5% at Day 1, 3% at Day 2, 3.5% at Days 3-4, 4% at Day 5, so the MRGL area is about the same
    size relative to the truth at every lead (one 2.5% line made Days 2-5 MRGL progressively too broad). Since
    2026-12-16 (`VALIDATION.md` 176) the line is 4% at Days 1-3 in low-instability, under-FFG cells (GEFS CAPE < 250
    J/kg and peak 6-h AI rain < half the 6-h FFG), where weak MRGLs verified worst. Since 2026-12-16
    (`VALIDATION.md` 178), below the MDT line the Days 1-3 calibration also uses CAPE and peak 6-h rain vs FFG (more
    MRGL / SLGT with instability and heavy rates, less without); MDT and HIGH are unchanged by construction, and each
    run also saves the plain-calibration result (`prob_c0`) for live verification;
  - a guard: never more than one category below the first guess (capped at SLGT);
  - a QPF floor: first guess >= 30% and AIFS >= 2 in -> at least SLGT;
  - a **severity override**: where Model B reaches its HIGH threshold, a calibrated MDT the area rules removed is
    restored;
  - **heavy-QPF corroboration** (v3.3): a small MDT the area rule removed is kept where AIFS Single has 2 in or more
    (Days 1-3; `VALIDATION.md` 115l);
  - **Days 2-3 MDT** (since 2026-12-02, `VALIDATION.md` 127 re-run in 139): a calibrated value of .35 (Day 2) / .30
    (Day 3) maps to MDT (.40 at Day 1); the MDT small-area minimum is 15 cells at Day 2 and 20 at Days 1 and 3. Scored
    against PP v5, this roughly doubles the MDT area toward v5's (more of v5's MDT caught, more MDT that does not verify).
- **MDT / HIGH operating point: OFF** (deployed and rolled back 2026-12-13, `models/OP166_OFF`: it removed correct MDTs, e.g. 12/06/26 Tennessee at Days 2-1). Kept dormant for reference (Days 1-3; `VALIDATION.md` 166, 172, 173; `scripts/op166.py`,
  `models/op166.json`). Applied last, to cells at MDT or above. Each cell's chance of a practically perfect MDT (and
  HIGH) nearby comes from its value, the lead day and region x season. A cell keeps MDT only above a per-day threshold
  set so MDT days run at about 1.35 x WPC's MDT-day frequency in the 2025-07 .. 2026-09 backtest (Day 1 20%, Day 2 8%,
  Day 3 3.7% of days; a product setting, never a model input); HIGH needs a second threshold the same way. Everything
  else becomes .39 (SLGT). Backtest: MDT days 278 -> about 130 with the same share verified (.67 vs .68; WPC .70);
  HIGH days 114 -> about 13. It removes most cool-season Southeast MDTs and would not have kept the 12/01/26 SoCal HIGH
  (MDT kept). The inputs cannot tell right from wrong MDT areas (sections 165-172), so this is a frequency choice: as
  conservative as WPC, a little more frequent. Days 4-5 unchanged. It is off because `models/OP166_OFF` exists; after changing that file, run
  `run_health write` and re-upload the static bundle. The value before this step is kept as `pre166` in
  `day{d}_impactov.npz`.
- **East cool-season MDT limits** (since the 2026-12-22 00Z run, Oct-May, `VALIDATION.md` 185, 187; `scripts/east_cool.py`): Day 3 MDT
  needs a calibrated .40 (no remap boost); on Days 4-5 an area mostly in the Northeast stops at a plain SLGT. Cells that lose MDT are
  hatched as "higher-end potential". Rollback: `ENABLED = False` in that file.
  Since the same run (`VALIDATION.md` 189, 189b, 189c), an East cool-season MDT on Days 3-5 also needs GEFS-mean CAPE of at least 150 J/kg or
  soil moisture in the cell's top 20% (in the Northeast only CAPE counts); on Day 3 outside the Northeast, 3 in or more of GEFS-mean rain on such
  wet ground keeps an MDT. Rollback of this part only: `GATE = False`.
- **East Day 3 Moderates placed with a long record** (outside the Northeast, Oct-May, from the 2026-12-25 00Z run, `VALIDATION.md` 281; `scripts/east_long.py`): replaces the Day 3
  part of the rules above there. A box our map has at Moderate stays one where our own value, averaged with what the same kind of forecast led to in 2007-2019, passes one bar; the
  number of Moderates stays about the same. Over winters since 2021 (mostly stand-ins for our map) 43% of the boxes were right against 37%. The Northeast, Highs and Days 4-5 keep the old
  rules. The map of the old rules is kept as `pre_el` in `day3_impactov.npz` to compare the two on new storms. Missing inputs: the old rules. Rollback: `ENABLED = False`.
- **Pacific Northwest, Days 4-5** (since the 2026-12-22 00Z run, Oct-May, `VALIDATION.md` 191, 194; `scripts/west_cool.py`): the impact-scale
  values are turned down north of 45N and west of 120W, more on dry ground (x .35) than on wet ground (x .85), because Slight areas there ran too hot.
  In the backtest 72 of 83 SLGT hits are kept. The values before this step are kept as `pre_wc` in `day{d}_impactov.npz`. Rollback: `ENABLED = False`.
- **West Coast Moderates by area, Days 1-3** (Oct-May, `VALIDATION.md` 251; `scripts/west_area.py`): the coast is split into seven areas (Los Angeles / San Diego,
  Bay Area, rest of Northern California, Central, deserts, west and east Oregon / Washington). In each, our value is averaged with what the same kind of forecast led to there
  since 2007, and a Moderate has to pass that area's bar. In the replay of last winter false Moderate cells fall by about a third (278) with the same events caught (this fall 60%). In Los Angeles / San Diego a High is
  shown when the long record alone gives 80% or more. In Oregon / Washington the weakest Slights become Marginals
  (251g: false Slight cells down 24% last winter and 56% this fall, 7% of the right ones lost). Other Slights and all Marginals are unchanged. On Day 3, fewer than 8 Moderate boxes in northern California become Slights (294a, from 12/25/2026).
  Values before the step: `pre_wa`. Rollback: `ENABLED = False`.
- **REFS step, Days 1-3** (from the 2026-12-24 00Z run, `VALIDATION.md` 227-237; `scripts/live_refs.py`, `scripts/refs_last.py`): the last step but one.
  Marginal and Slight cells are re-ranked by the REFS chance of rain above flash flood guidance (cells where REFS shows more than is usual at that
  level go up, less go down; the number of cells drawn stays about the same over a season). High is never changed or added; Moderates only as in the next point. Overnight Days 1-2 use the
  00Z REFS (gaps filled from the RRFS), overnight Day 3 the 00Z RRFS, the Day 1 update the 12Z REFS if posted (else 00Z), the Days 2-3 update the
  12Z REFS. RRFS is the stand-in when REFS is missing; with neither the map stays as it was. The map without the step is kept as `pre_refs` and shown
  as its own comparison layer; the signal is kept in `refs_signal.npz`. To be scored once at the end of January 2027. Rollback: create `models/REFS_LAST_OFF`, then `run_health write`
  and re-upload the static bundle.
- **REFS on Moderates, October-May, overnight Days 1-3** (from the 2026-12-28 00Z run, `VALIDATION.md` 301b, 302; `scripts/refs_moderates.py`): the same REFS / RRFS odds decide which boxes are
  Moderate, up or down, and Moderate areas under 4 boxes are shown as Slight. Highs stay and none are added; Marginals and Slights stay as the step above leaves them. On October-December 2026
  (days already seen, one fall) 71% of Moderate areas were near a practically perfect Moderate, against 52% without it, with about as many real ones found (25 against 23 of 47). Not in the
  daytime updates (failed there), so the two maps can differ more on Moderates. Record in `meta_impactov.json` (`moderates`). Rollback: `ON = False`.
- **Dry-day step, Day 1** (from the 2026-12-26 00Z run, `VALIDATION.md` 295, 295b; `scripts/dry_day.py`): after the REFS step. October-April, east of 95W, a Marginal or Slight box is taken off
  when the GEFS mean, the HRRR and the AIFS all have less than 0.30 in in the box and its eight neighbors (5 of 482 such boxes had a flash flood warning or report, 2021-2026).
  The model learned from the rain of the day before and has no check of its own that it will rain. Values before the step: `pre_dry`. Rollback: `START` in the future.
- **No High in the Northeast, Days 1-3** (from the 2026-12-28 00Z run, `VALIDATION.md` 311; `scripts/final_checks.py`): the last step. October-May, a High area that lies mostly in the Northeast is drawn as Moderate. A forecaster's decision, not a tested gain; Highs elsewhere stay.
- **Held boxes stay Slight, Days 1-3** (from the 2026-12-28 00Z run, `VALIDATION.md` 311b; same file): a box the low-instability rule held at Slight is not made Moderate by a later step. Not in the West Coast areas.
- **Northern California Moderates, Days 2-3** (from the 2026-12-28 00Z run, `VALIDATION.md` 320b; same file, `scripts/north_place.npz`): October-May, at most 18 Moderate boxes in the Bay Area and the rest of northern California. The boxes where PP has most often been a Moderate since 2007 stay, the others become Slights. It makes the area smaller; it does not remove days on which no Moderate verifies.
- **Days 4-5** (`VALIDATION.md` 133): MRGL / SLGT are the useful categories. An MDT at Days 4-5 is rare (Day 4 3%,
  Day 5 1% of days) and has marked a real significant event nearby every time in the backtest (SLGT or worse; MDT+
  8 of 12 at Day 4), but its placement is loose: read it as "significant event likely in this region" (the map adds this note
  when one is showing). Every new one is logged against PP v5 (`VALIDATION.md` 135).
- **HIGH** at Days 2-3 is rare by design: the inputs at those leads cannot tell HIGH days from big MDT days
  (`VALIDATION.md` 129 and the HIGH-separation check).

**How it is scored (since 2026-12-01, `VALIDATION.md` 128, 131):** category CSI against PP-IS v5, a practically
perfect ERO built from FFWs, damage tags and flood reports after each event and reviewed map by map by WPC forecasters.
WPC's issued EROs are scored the same way **for context, not as a contest**: PP v5 is built from the same impact data
the model is trained on, while WPC forecasts with different information and goals, so the comparison leans toward
this model. Read the numbers as "how close to an impact-based practically perfect ERO", not "better than WPC".

Backtest Jul 2025 – Oct 2026, CSI vs PP v5, Day 1 / 2 / 3 (`output/s125_scorecard_v5.txt`; Day 3 before the 128 MDT change):
- SLGT+: shadow .334 / .299 / .252; WPC .301 / .236 / .173.
- MDT+: shadow .165 / .122 / .071; WPC .095 / .054 / .038. The shadow draws MDT smaller than PP v5 in the cool season.
- Live out of sample (Oct 14 – Nov 24 2026, 42 days, an active fall): Day 1 MDT+ shadow .102, WPC .183.

The rule rounds were developed on that backtest, so the real test is **prospective** (rolling 125 scorecard vs PP v5).
Case-by-case notes are in `AUDIT_CASES.md`.

## Verification

- **Coverage truth:** WPC's Unified Flood Verification System (UFVS), 40 km neighbourhood, 12Z–12Z, with a
  frozen-precipitation mask. Final scores wait for the final posting (valid + 5 days); audited in `VALIDATION.md`
  section 24.
- **Impact truth** (section 114): FFW polygons, flash-flood LSRs, and FLOOD LSRs with Stage IV >= 1 in within 25 km
  (rain-driven only). Strict and broad variants are reported alongside.
- **Practically perfect ERO, PP-IS v5** (sections 124, 128): the reference for category scores. Built from the
  impact truth (warnings counted on the ERO day holding most of their duration), damage tags weighted by how
  selectively each area uses them, and IEM flood reports; nested like an issued ERO and reviewed map by map by
  forecasters. Changes come only from forecaster review, never from product scores. v5.1 (section 149): a HIGH
  reached by impact density alone also needs nearby severity evidence (serious reports or damage tags), else MDT.
  v5.3 (section 156): flash-flood reports come from IEM (rain-driven) instead of the UFVS LSRFLASH layer, which WPC
  serves as a copy of the USGS gauge layer. v5.4 (section 250b): which flood reports count as serious (people in
  danger, or water inside homes or businesses) is checked wording by wording, not by bare keywords. v5.5 (section 293), west of 104W only: a lone rescue
  needs something else near it for a MDT, very widespread warnings make one, and rain-caused areal flood warnings
  count in the Pacific Northwest. v5.6 (section 299): a HIGH needs a flash flood emergency in or next to it, a serious report inside it, or serious
  reports from three places around it; otherwise it is a MDT.
  v5.2 (section 151): tighter MRGL halo (about 9% less MRGL area, slightly more impacts inside); in the West the
  HIGH density check counts warning-only cells fully (MRGL-MDT keep the half weight).
- **Scoring policy** (section 131): closeness to PP v5 is the headline; WPC is scored the same way for context only.
- **Every test is pre-registered** in `VALIDATION.md` before it runs; failures stay in the record.

## Documents

| File | What is in it |
|---|---|
| `MODEL_CARD.md` | How every layer was trained: data, inputs, weights, thresholds (generated from the live model files by `scripts/model_card.py`) |
| `HANDOFF.md` | Current state, rules, gotchas, deployment procedure, deletions log |
| `VALIDATION.md` | Every pre-registered test and its result, sections 1–293 (impact-scale work: 114–115l; high-end work: 116–122; Days 2–3 update timing: 123; practically perfect ERO: 124, 128; scorecards and MDT sizing: 125–127, 130; learned category layer (failed): 129; scoring policy: 131; impact-scale upper end, layer audit, rebuild, two-tier upper end and input checks (IVT, soil, CREST, HRRR): 157–172; MRGL lines: 175–178; West lead and MDT checks: 179; learning curve: 180; low-instability MDT ceiling (failed): 181; live East MDT source and ceilings (all failed): 182–184; East and Pacific Northwest cool-season rules: 185–194; corrected truth and refits: 195–199; RRFS / HRRR / NBM inputs: 200–207; REFS and RRFS as a last step, fixed scorecard, go-live: 212–237) |
| `AUDIT_CASES.md` | Live case log: forecasts vs WPC vs what happened, including forecaster reasoning |
| `DESIGN_TARGET.md` | What the target should be, including the ERO definition from WPC training |
| `UPPER_END_REBUILD.md` | Design (2026-12-13) for rebuilding the impact-scale MDT / HIGH end after VALIDATION 157-158: coverage stays, severity model on the long record, small category map on PP-IS |
| `PRODUCT_PHILOSOPHY.md` | What the impact-scale first guess is for: MRGL/SLGT as plain flood probabilities, MDT/HIGH as an impact decision, how best is judged (2026-12-13) |
| `DOCTRINE.md` | The doctrine layers (low-CAPE ceiling D2b, Days 4–5 cap) and why they are rules rather than model fits |
| `REVIEW81.md` | Forecaster's daily review log of the FFG-scale shadow (section 81) |
| `HANDOFF_HISTORY.md` | Superseded "current state" notes, moved out of `HANDOFF.md` (history only) |
| `EXPERIMENTS.md` | Early experiment log (v1–v3 era, Oct 2026; history only) |
| `scripts/README.md` | Index of every script: live pipeline, research record by section, data builders, legacy |

## How it runs

- **Cloud:** GitHub Actions (`.github/workflows/nightly.yml`), triggered from cron-job.org:

  | Run | Time |
  |---|---|
  | Early | 04:50Z |
  | Nightly | 07:05Z (retry 07:45Z) |
  | Day 1 16Z update | 14:30Z |
  | Days 2–3 update | 16:50Z |
  | Viewer refreshes | 08:50Z / 22:30Z |

- **Impact-scale update layer** (2026-12-09, display only): both updates also run the impact-scale v3.3 chain
  (`live_impact_overlay update 16z|u20`), shown on the map as "Impact-scale update" (Day 1 from the 16Z update, Days
  2-3 from the ~17Z update). The 00Z first guess, archive and scoring are unchanged.
- **State between runs:** public releases (`static` = models and fixed inputs, `state`, `fixes`).
- **Results:** mirrored to the `results` branch; run reports on `status`.
- **Laptop:** development, refits and backtests; deploys go through git only (see `HANDOFF.md`, cloud pipeline).
- **REFS layers:** their own small job (`.github/workflows/refs.yml`, `scripts/refs_layers.py`), four times a day; display only,
  and it cannot delay or change a forecast run. A snow overlay marks where the members have snow; the chances themselves count snow as rain.
- **Front-end-only changes** (map page, viewer text): `git push origin master:refs/heads/run/viewer` rebuilds and
  republishes the site in minutes without a model run.

## Data

| Piece | Source |
|---|---|
| GEFS v12 (0.5°, 00Z, 31 members) | AWS `noaa-gefs-pds` |
| GEFSv12 reforecast 2002–2019 | AWS `noaa-gefs-retrospective` |
| AI ensembles (AIFS ENS, AIGEFS), AIFS Single | ECMWF open data, NOAA AWS |
| HRRR (18Z + 00Z, hourly) | AWS `noaa-hrrr-bdp-pds` |
| RRFS / REFS (last step of the impact-scale map, Days 1-3; also captured) | AWS `noaa-rrfs-ops-pds` |
| Flash flood guidance | WPC 5-km FFG mosaic |
| 100-yr rainfall | NOAA Atlas 14 |
| Observed rainfall | Stage IV; MRMS for early looks |
| Truth / comparison | WPC UFVS; WPC issued EROs; IEM FFW polygons and LSRs |

## Repository layout

- `ero/`: core library (grids, ingest, verification).
  - `ero/categories.py`: the ERO category edges (MRGL .05, SLGT .15, MDT .40, HIGH .70) in one place, and an optional Enhanced band for WPC's Enhanced category (launch 2027-04-05). `ENH_LOW = None` keeps Enhanced off and every output unchanged. Category codes 0-4 never change: Enhanced is a sub-band of SLGT, reported as a separate mask (`enh_mask`, `enh_cells` in the impact-overlay meta, `lines_enh` on the map). To turn it on, set `ENH_LOW` once WPC publishes a numeric definition.
- `scripts/`: training, live runs, scoring, viewer and map. **`scripts/README.md`** lists every script by group
  (regenerate with `python -m scripts.script_index`).
- Key live scripts:
  - `scripts/live_archive.py`
  - `scripts/live_modelb.py`
  - `scripts/live_impact_overlay.py` + `scripts/impact_overlay.py` (shadow)
  - `scripts/map_export.py` + `scripts/map_page.html` (map)
- `data/`, `models/` and `output/` are local or cloud state; only a few small model files and text outputs are in the repository.
